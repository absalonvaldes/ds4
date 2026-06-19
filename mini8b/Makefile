# mini8b - minimal Llama-arch inference engine (learning platform)
CC      ?= cc
CFLAGS  ?= -O3 -Wall -Wextra -std=c11
LDLIBS  := -lm

engine: engine.c
	$(CC) $(CFLAGS) -o engine engine.c $(LDLIBS)

# Faster math, less portable. Use once correctness is established.
fast: engine.c
	$(CC) -O3 -ffast-math -march=native -funroll-loops -Wall -std=c11 -o engine engine.c $(LDLIBS)

clean:
	rm -f engine

.PHONY: fast clean
