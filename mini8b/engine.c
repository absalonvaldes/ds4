/* mini8b - a minimal, readable inference engine for Llama-architecture models.
 *
 * Goal: be a learning platform, not a competitor to llama.cpp. The whole
 * forward pass lives in this single file, in fp32, with no SIMD and no
 * quantization yet. Correctness first; speed and memory come in later milestones
 * (see README.md). Because it is fp32, only SMALL Llama-arch models fit in 8GB
 * today; running a real 8B in 8GB is the int4 milestone.
 *
 * Supported architecture: Llama 3.x / Qwen2-style transformers:
 *   - RMSNorm, SwiGLU MLP, RoPE (HF "rotate_half" convention), GQA.
 *
 * Weight file layout is defined by export.py (a 256-byte header followed by
 * fp32 tensors grouped by type). Weights are mmap'd, so the OS pages them in on
 * demand and we never copy the whole model into our own heap.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

/* ----------------------------------------------------------------------------
 * Model configuration (mirrors the export.py header).
 * -------------------------------------------------------------------------- */
typedef struct {
    int dim;          /* hidden size (token embedding width) */
    int hidden_dim;   /* MLP intermediate size */
    int n_layers;     /* number of transformer blocks */
    int n_heads;      /* number of attention query heads */
    int n_kv_heads;   /* number of key/value heads (GQA: <= n_heads) */
    int vocab_size;   /* tokenizer vocabulary size */
    int seq_len;      /* max sequence length we allocate KV cache for */
    float rope_theta; /* RoPE base frequency (Llama3 = 500000) */
    int shared_classifier; /* 1 if lm_head is tied to the embedding table */
} Config;

/* All weights are pointers into the single mmap'd region, grouped by type so a
 * layer's tensor is found by simple indexing (e.g. wq + layer*dim*dim). */
typedef struct {
    float *token_embedding; /* [vocab, dim] */
    float *rms_att;         /* [layer, dim] */
    float *wq;              /* [layer, n_heads*head_dim, dim] */
    float *wk;              /* [layer, n_kv_heads*head_dim, dim] */
    float *wv;              /* [layer, n_kv_heads*head_dim, dim] */
    float *wo;              /* [layer, dim, n_heads*head_dim] */
    float *rms_ffn;         /* [layer, dim] */
    float *w1;              /* [layer, hidden, dim]  (gate) */
    float *w2;              /* [layer, dim, hidden]  (down) */
    float *w3;              /* [layer, hidden, dim]  (up) */
    float *rms_final;       /* [dim] */
    float *wcls;            /* [vocab, dim]  (== token_embedding if shared) */
} Weights;

/* Scratch activation buffers, one inference timeline. All sized in floats. */
typedef struct {
    float *x;       /* [dim]    residual stream */
    float *xb;      /* [dim]    norm output / generic */
    float *xb2;     /* [dim]    attention output / generic */
    float *hb;      /* [hidden] MLP gate branch */
    float *hb2;     /* [hidden] MLP up branch */
    float *q;       /* [dim]    query for current token */
    float *att;     /* [n_heads, seq_len] attention scores */
    float *logits;  /* [vocab] */
    float *key_cache;   /* [layer, seq_len, n_kv_heads*head_dim] */
    float *value_cache; /* [layer, seq_len, n_kv_heads*head_dim] */
} RunState;

typedef struct {
    Config config;
    Weights weights;
    RunState state;
    int fd;            /* mmap file descriptor */
    float *mapped;     /* base of the mmap'd weights file */
    size_t mapped_len; /* bytes mapped */
} Transformer;

/* ----------------------------------------------------------------------------
 * Loading.
 * -------------------------------------------------------------------------- */
static void map_weights(Weights *w, const Config *c, float *p) {
    int head_dim = c->dim / c->n_heads;
    unsigned long long L = (unsigned long long)c->n_layers;
    unsigned long long dim = c->dim, hidden = c->hidden_dim, vocab = c->vocab_size;
    unsigned long long qd = (unsigned long long)c->n_heads * head_dim;
    unsigned long long kvd = (unsigned long long)c->n_kv_heads * head_dim;

    w->token_embedding = p; p += vocab * dim;
    w->rms_att = p;         p += L * dim;
    w->wq = p;              p += L * qd * dim;
    w->wk = p;              p += L * kvd * dim;
    w->wv = p;              p += L * kvd * dim;
    w->wo = p;              p += L * dim * qd;
    w->rms_ffn = p;         p += L * dim;
    w->w1 = p;              p += L * hidden * dim;
    w->w2 = p;              p += L * dim * hidden;
    w->w3 = p;              p += L * hidden * dim;
    w->rms_final = p;       p += dim;
    w->wcls = c->shared_classifier ? w->token_embedding : p;
}

static void alloc_state(RunState *s, const Config *c) {
    int head_dim = c->dim / c->n_heads;
    int kv_dim = c->n_kv_heads * head_dim;
    s->x = calloc(c->dim, sizeof(float));
    s->xb = calloc(c->dim, sizeof(float));
    s->xb2 = calloc(c->dim, sizeof(float));
    s->hb = calloc(c->hidden_dim, sizeof(float));
    s->hb2 = calloc(c->hidden_dim, sizeof(float));
    s->q = calloc(c->dim, sizeof(float));
    s->att = calloc((size_t)c->n_heads * c->seq_len, sizeof(float));
    s->logits = calloc(c->vocab_size, sizeof(float));
    s->key_cache = calloc((size_t)c->n_layers * c->seq_len * kv_dim, sizeof(float));
    s->value_cache = calloc((size_t)c->n_layers * c->seq_len * kv_dim, sizeof(float));
    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 || !s->q ||
        !s->att || !s->logits || !s->key_cache || !s->value_cache) {
        fprintf(stderr, "failed to allocate run state\n");
        exit(1);
    }
}

static void load_model(Transformer *t, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open model %s\n", path); exit(1); }

    /* Header: magic, version, then the Config integers and rope_theta. */
    uint32_t magic, version;
    if (fread(&magic, 4, 1, f) != 1 || magic != 0x4d4c3842u) { /* "ML8B" */
        fprintf(stderr, "bad magic in %s\n", path); exit(1);
    }
    if (fread(&version, 4, 1, f) != 1 || version != 1) {
        fprintf(stderr, "unsupported version %u\n", version); exit(1);
    }
    Config *c = &t->config;
    int header_ints[8];
    if (fread(header_ints, sizeof(int), 8, f) != 8) { fprintf(stderr, "bad header\n"); exit(1); }
    c->dim = header_ints[0];
    c->hidden_dim = header_ints[1];
    c->n_layers = header_ints[2];
    c->n_heads = header_ints[3];
    c->n_kv_heads = header_ints[4];
    c->vocab_size = header_ints[5];
    c->seq_len = header_ints[6];
    c->shared_classifier = header_ints[7];
    if (fread(&c->rope_theta, sizeof(float), 1, f) != 1) { fprintf(stderr, "bad header\n"); exit(1); }
    fclose(f);

    /* mmap the whole file; weights start after a fixed 256-byte header. */
    t->fd = open(path, O_RDONLY);
    if (t->fd < 0) { fprintf(stderr, "cannot reopen %s\n", path); exit(1); }
    struct stat st;
    fstat(t->fd, &st);
    t->mapped_len = st.st_size;
    void *m = mmap(NULL, t->mapped_len, PROT_READ, MAP_PRIVATE, t->fd, 0);
    if (m == MAP_FAILED) { fprintf(stderr, "mmap failed\n"); exit(1); }
    t->mapped = (float *)m;
    map_weights(&t->weights, c, (float *)((char *)m + 256));
    alloc_state(&t->state, c);
}

/* ----------------------------------------------------------------------------
 * Math primitives. Deliberately scalar and obvious; SIMD is a later milestone.
 * -------------------------------------------------------------------------- */
static void rmsnorm(float *o, const float *x, const float *w, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / n + 1e-5f);
    for (int i = 0; i < n; i++) o[i] = w[i] * (ss * x[i]);
}

/* out[d_out] = W[d_out, d_in] @ x[d_in]. W is row-major. This is the hot loop;
 * 90%+ of generation time lives here. First optimization target. */
static void matmul(float *out, const float *x, const float *w, int d_in, int d_out) {
    for (int i = 0; i < d_out; i++) {
        const float *row = w + (long)i * d_in;
        float v = 0.0f;
        for (int j = 0; j < d_in; j++) v += row[j] * x[j];
        out[i] = v;
    }
}

static void softmax(float *x, int n) {
    float max = x[0];
    for (int i = 1; i < n; i++) if (x[i] > max) max = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - max); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

/* HF-style RoPE: rotate the two halves of a head vector (not interleaved
 * pairs). Must match how export.py stores wq/wk, which is the raw HF layout. */
static void rope(float *vec, int head_dim, int pos, float theta) {
    int half = head_dim / 2;
    for (int j = 0; j < half; j++) {
        float freq = powf(theta, -2.0f * j / head_dim);
        float ang = pos * freq;
        float c = cosf(ang), s = sinf(ang);
        float a = vec[j], b = vec[j + half];
        vec[j] = a * c - b * s;
        vec[j + half] = b * c + a * s;
    }
}

/* ----------------------------------------------------------------------------
 * Forward pass for a single token at absolute position `pos`. Returns logits.
 * -------------------------------------------------------------------------- */
static float *forward(Transformer *t, int token, int pos) {
    Config *p = &t->config;
    Weights *w = &t->weights;
    RunState *s = &t->state;
    int dim = p->dim;
    int head_dim = dim / p->n_heads;
    int kv_dim = p->n_kv_heads * head_dim;
    int kv_mul = p->n_heads / p->n_kv_heads; /* query heads per kv head */
    int hidden = p->hidden_dim;
    float scale = 1.0f / sqrtf((float)head_dim);

    /* token embedding -> residual stream */
    memcpy(s->x, w->token_embedding + (long)token * dim, dim * sizeof(float));

    for (int l = 0; l < p->n_layers; l++) {
        /* ---- attention ---- */
        rmsnorm(s->xb, s->x, w->rms_att + (long)l * dim, dim);

        /* k,v are written straight into the cache slot for this position */
        float *kc = s->key_cache + (long)l * p->seq_len * kv_dim + (long)pos * kv_dim;
        float *vc = s->value_cache + (long)l * p->seq_len * kv_dim + (long)pos * kv_dim;
        matmul(s->q, s->xb, w->wq + (long)l * dim * dim, dim, dim);
        matmul(kc, s->xb, w->wk + (long)l * kv_dim * dim, dim, kv_dim);
        matmul(vc, s->xb, w->wv + (long)l * kv_dim * dim, dim, kv_dim);

        /* RoPE on each query head and each kv head at this position */
        for (int h = 0; h < p->n_heads; h++) rope(s->q + h * head_dim, head_dim, pos, p->rope_theta);
        for (int h = 0; h < p->n_kv_heads; h++) rope(kc + h * head_dim, head_dim, pos, p->rope_theta);

        /* per-head causal attention over positions [0, pos] */
        for (int h = 0; h < p->n_heads; h++) {
            float *qh = s->q + h * head_dim;
            int kvh = h / kv_mul;
            float *att = s->att + (long)h * p->seq_len;
            for (int u = 0; u <= pos; u++) {
                float *k = s->key_cache + (long)l * p->seq_len * kv_dim + (long)u * kv_dim + kvh * head_dim;
                float sc = 0.0f;
                for (int i = 0; i < head_dim; i++) sc += qh[i] * k[i];
                att[u] = sc * scale;
            }
            softmax(att, pos + 1);
            float *out = s->xb2 + h * head_dim;
            memset(out, 0, head_dim * sizeof(float));
            for (int u = 0; u <= pos; u++) {
                float *v = s->value_cache + (long)l * p->seq_len * kv_dim + (long)u * kv_dim + kvh * head_dim;
                float a = att[u];
                for (int i = 0; i < head_dim; i++) out[i] += a * v[i];
            }
        }

        /* output projection + residual */
        matmul(s->xb, s->xb2, w->wo + (long)l * dim * dim, dim, dim);
        for (int i = 0; i < dim; i++) s->x[i] += s->xb[i];

        /* ---- MLP (SwiGLU) ---- */
        rmsnorm(s->xb, s->x, w->rms_ffn + (long)l * dim, dim);
        matmul(s->hb, s->xb, w->w1 + (long)l * hidden * dim, dim, hidden);
        matmul(s->hb2, s->xb, w->w3 + (long)l * hidden * dim, dim, hidden);
        for (int i = 0; i < hidden; i++) {
            float g = s->hb[i];
            g *= 1.0f / (1.0f + expf(-g)); /* SiLU */
            s->hb[i] = g * s->hb2[i];
        }
        matmul(s->xb2, s->hb, w->w2 + (long)l * dim * hidden, hidden, dim);
        for (int i = 0; i < dim; i++) s->x[i] += s->xb2[i];
    }

    rmsnorm(s->x, s->x, w->rms_final, dim);
    matmul(s->logits, s->x, w->wcls, dim, p->vocab_size);
    return s->logits;
}

/* ----------------------------------------------------------------------------
 * Sampling.
 * -------------------------------------------------------------------------- */
static uint64_t rng_state = 0x853c49e6748fea9bULL;
static float rng_float(void) {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return ((rng_state * 0x2545F4914F6CDD1DULL) >> 40) / (float)(1 << 24);
}

static int argmax(const float *v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[best]) best = i;
    return best;
}

/* temperature + top-p (nucleus) sampling */
static int sample(float *logits, int n, float temperature, float topp) {
    if (temperature <= 0.0f) return argmax(logits, n);
    for (int i = 0; i < n; i++) logits[i] /= temperature;
    softmax(logits, n);

    /* index-sort by probability is overkill for v0; do a simple threshold walk */
    int *idx = malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) idx[i] = i;
    /* partial selection sort of the top mass; fine for a learning engine */
    float cumulative = 0.0f;
    int last = n - 1;
    for (int i = 0; i < n && cumulative < topp; i++) {
        int max_j = i;
        for (int j = i + 1; j < n; j++) if (logits[idx[j]] > logits[idx[max_j]]) max_j = j;
        int tmp = idx[i]; idx[i] = idx[max_j]; idx[max_j] = tmp;
        cumulative += logits[idx[i]];
        last = i;
    }
    float r = rng_float() * cumulative;
    float c = 0.0f;
    int chosen = idx[0];
    for (int i = 0; i <= last; i++) {
        c += logits[idx[i]];
        if (r <= c) { chosen = idx[i]; break; }
    }
    free(idx);
    return chosen;
}

/* ----------------------------------------------------------------------------
 * Tokenizer: byte-level BPE loaded from tokenizer.bin (see export.py).
 * NOTE: v0 does not implement the regex pre-tokenizer, so encodings can differ
 * slightly from the reference HF tokenizer. Good enough to learn; a known
 * limitation tracked in the README.
 * -------------------------------------------------------------------------- */
typedef struct {
    int vocab_size;
    char **token;     /* raw bytes for each id */
    int *token_len;
    int byte_fallback[256]; /* id of the single-byte token for each byte */
    int bos_id, eos_id;
    /* merge hash map: key (left<<32|right) -> rank, result */
    int merge_cap;
    uint64_t *merge_key;
    int *merge_rank;
    int *merge_result;
} Tokenizer;

static uint64_t mk_key(int a, int b) { return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b; }

static void merge_put(Tokenizer *tk, uint64_t key, int rank, int result) {
    uint64_t h = key * 0x9E3779B97F4A7C15ULL;
    int mask = tk->merge_cap - 1;
    int i = (int)(h >> 33) & mask;
    while (tk->merge_result[i] != -1) i = (i + 1) & mask;
    tk->merge_key[i] = key;
    tk->merge_rank[i] = rank;
    tk->merge_result[i] = result;
}

static int merge_get(const Tokenizer *tk, int a, int b, int *rank) {
    uint64_t key = mk_key(a, b);
    uint64_t h = key * 0x9E3779B97F4A7C15ULL;
    int mask = tk->merge_cap - 1;
    int i = (int)(h >> 33) & mask;
    while (tk->merge_result[i] != -1) {
        if (tk->merge_key[i] == key) { *rank = tk->merge_rank[i]; return tk->merge_result[i]; }
        i = (i + 1) & mask;
    }
    return -1;
}

static void load_tokenizer(Tokenizer *tk, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open tokenizer %s\n", path); exit(1); }
    int header[4];
    if (fread(header, sizeof(int), 4, f) != 4) { fprintf(stderr, "bad tokenizer header\n"); exit(1); }
    tk->vocab_size = header[0];
    int n_merges = header[1];
    tk->bos_id = header[2];
    tk->eos_id = header[3];

    tk->token = malloc(tk->vocab_size * sizeof(char *));
    tk->token_len = malloc(tk->vocab_size * sizeof(int));
    for (int i = 0; i < tk->vocab_size; i++) {
        int len;
        if (fread(&len, sizeof(int), 1, f) != 1) { fprintf(stderr, "bad vocab\n"); exit(1); }
        tk->token[i] = malloc(len + 1);
        if (fread(tk->token[i], 1, len, f) != (size_t)len) { fprintf(stderr, "bad vocab\n"); exit(1); }
        tk->token[i][len] = '\0';
        tk->token_len[i] = len;
    }
    if (fread(tk->byte_fallback, sizeof(int), 256, f) != 256) { fprintf(stderr, "bad byte table\n"); exit(1); }

    /* build merge hash map sized to next power of two >= 2*n_merges */
    int cap = 1;
    while (cap < n_merges * 2) cap <<= 1;
    if (cap < 16) cap = 16;
    tk->merge_cap = cap;
    tk->merge_key = malloc(cap * sizeof(uint64_t));
    tk->merge_rank = malloc(cap * sizeof(int));
    tk->merge_result = malloc(cap * sizeof(int));
    for (int i = 0; i < cap; i++) tk->merge_result[i] = -1;
    for (int r = 0; r < n_merges; r++) {
        int triple[3];
        if (fread(triple, sizeof(int), 3, f) != 3) { fprintf(stderr, "bad merges\n"); exit(1); }
        merge_put(tk, mk_key(triple[0], triple[1]), r, triple[2]);
    }
    fclose(f);
}

/* Greedy byte-level BPE: start from raw bytes, repeatedly merge the adjacent
 * pair with the lowest merge rank until no merge applies. O(n^2), fine here. */
static int encode(const Tokenizer *tk, const char *text, int *out, int max_out) {
    int n = 0;
    for (const unsigned char *p = (const unsigned char *)text; *p && n < max_out; p++)
        out[n++] = tk->byte_fallback[*p];

    while (1) {
        int best_rank = 0x7fffffff, best_pos = -1, best_res = -1;
        for (int i = 0; i < n - 1; i++) {
            int rank;
            int res = merge_get(tk, out[i], out[i + 1], &rank);
            if (res >= 0 && rank < best_rank) { best_rank = rank; best_pos = i; best_res = res; }
        }
        if (best_pos < 0) break;
        out[best_pos] = best_res;
        memmove(&out[best_pos + 1], &out[best_pos + 2], (n - best_pos - 2) * sizeof(int));
        n--;
    }
    return n;
}

static void print_token(const Tokenizer *tk, int id) {
    if (id < 0 || id >= tk->vocab_size) return;
    fwrite(tk->token[id], 1, tk->token_len[id], stdout);
    fflush(stdout);
}

/* ----------------------------------------------------------------------------
 * Generation loop.
 * -------------------------------------------------------------------------- */
static void generate(Transformer *t, Tokenizer *tk, const char *prompt,
                     int steps, float temperature, float topp) {
    int max_tok = t->config.seq_len;
    int *tokens = malloc(max_tok * sizeof(int));
    int n = 0;
    tokens[n++] = tk->bos_id;
    n += encode(tk, prompt, tokens + n, max_tok - n);

    long start = 0;
    int next, token = tokens[0];
    for (int pos = 0; pos < steps && pos < max_tok; pos++) {
        float *logits = forward(t, token, pos);
        if (pos < n - 1) {
            next = tokens[pos + 1]; /* still ingesting the prompt */
        } else {
            next = sample(logits, t->config.vocab_size, temperature, topp);
            if (next == tk->eos_id) { printf("\n"); break; }
            print_token(tk, next);
        }
        token = next;
        if (start == 0) start = (long)time(NULL);
    }
    printf("\n");
    free(tokens);
}

int main(int argc, char **argv) {
    const char *model_path = NULL, *tok_path = "tokenizer.bin", *prompt = "Hello";
    int steps = 256;
    float temperature = 1.0f, topp = 0.9f;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model_path = argv[++i];
        else if (!strcmp(argv[i], "-z") && i + 1 < argc) tok_path = argv[++i];
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) temperature = atof(argv[++i]);
        else if (!strcmp(argv[i], "-P") && i + 1 < argc) topp = atof(argv[++i]);
        else if (!strcmp(argv[i], "-s") && i + 1 < argc) rng_state = strtoull(argv[++i], NULL, 10);
    }
    if (!model_path) {
        fprintf(stderr, "usage: %s -m model.bin [-z tokenizer.bin] [-p prompt] "
                        "[-n steps] [-t temp] [-P topp] [-s seed]\n", argv[0]);
        return 1;
    }

    Transformer t;
    Tokenizer tk;
    load_model(&t, model_path);
    load_tokenizer(&tk, tok_path);
    fprintf(stderr, "[mini8b] dim=%d layers=%d heads=%d/%d vocab=%d ctx=%d\n",
            t.config.dim, t.config.n_layers, t.config.n_heads, t.config.n_kv_heads,
            t.config.vocab_size, t.config.seq_len);

    generate(&t, &tk, prompt, steps, temperature, topp);
    return 0;
}
