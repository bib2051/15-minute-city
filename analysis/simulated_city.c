/* simulated_city.c - a city without structure. simulated_city.py compiles and calls model_city().

   The city is a grid of L x L intersections. The streets between neighbors are 50 to 150 m long (uniform, 100 m on
   average), every intersection has the same number of residents, and each of the K needs has a random number of
   amenities (Poisson, lam per intersection) at random intersections. A buffer of 20 intersections (2 km) around the
   city has amenities too, as in the real cities. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define BUFFER 20
#define MIN_PER_STREET 1.2 /* 100 m at 5 km/h, in minutes */

/* ---- random numbers: xoshiro256**, seeded with splitmix64 ---- */
static uint64_t s[4], seed_state;

static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static uint64_t next_random(void) {
    uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return r;
}

static uint64_t next_seed(void) {
    uint64_t z = (seed_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double uniform(void) { return (next_random() >> 11) * (1.0 / 9007199254740992.0); }

/* ---- a binary heap of (walking time, node) for the shortest paths ---- */
typedef struct {
    float d;
    int v;
} item;

static void push(item* H, int* hn, float d, int v) {
    int i = (*hn)++;
    while (i) {
        int p = (i - 1) / 2;
        if (H[p].d <= d) break;
        H[i] = H[p];
        i = p;
    }
    H[i].d = d;
    H[i].v = v;
}

static item pop(item* H, int* hn) {
    item r = H[0], x = H[--*hn];
    int i = 0, n = *hn;
    for (;;) {
        int c = 2 * i + 1;
        if (c >= n) break;
        if (c + 1 < n && H[c + 1].d < H[c].d) c++;
        if (H[c].d >= x.d) break;
        H[i] = H[c];
        i = c;
    }
    if (n) H[i] = x;
    return r;
}

/* a shorter walk to node w was found */
static void relax(float* d, item* H, int* hn, int w, float t) {
    if (t < d[w]) {
        d[w] = t;
        push(H, hn, t, w);
    }
}

static int root(int* p, int x) {
    while (p[x] != x) {
        p[x] = p[p[x]];
        x = p[x];
    }
    return x;
}

static const float* key;
static int by_time(const void* a, const void* b) {
    float x = key[*(const int*)a], y = key[*(const int*)b];
    return (x > y) - (x < y);
}

/* One simulated city. out[] receives
     0       amenities of a need inside the city (mean over the needs)
     1 to 3  critical time, and coverage and largest area at the critical time
     4, 5    coverage and largest area at 15 minutes
     6       median walk to the farthest need
     7 to 25 share of the covered residents on islands when the coverage first reaches 0.05, 0.10, ..., 0.95
   Returns 0, or 1 if a need has no amenity, or 2 if there is not enough memory. */
int model_city(int L, int K, double lam, uint64_t seed, double* out) {
    int M = BUFFER, G = L + 2 * M, N = G * G, n = L * L, rc = 0, hn = 0;
    seed_state = seed;
    for (int i = 0; i < 4; i++) s[i] = next_seed();
    float *d = malloc(4 * (size_t)N), *mx = calloc(N, 4); /* time to one need, and to the farthest need so far */
    float *right = malloc(4 * (size_t)N), *up = malloc(4 * (size_t)N); /* streets to the right and upper neighbor */
    float* m = malloc(4 * (size_t)n);
    item* H = malloc(sizeof(item) * (size_t)N * 8);
    int *p = malloc(4 * (size_t)n), *sz = malloc(4 * (size_t)n), *o = malloc(4 * (size_t)n);
    if (!d || !mx || !right || !up || !m || !H || !p || !sz || !o) {
        rc = 2;
        goto end;
    }
    for (int i = 0; i < N; i++) {
        right[i] = (0.5 + uniform()) * MIN_PER_STREET;
        up[i] = (0.5 + uniform()) * MIN_PER_STREET;
    }

    /* walking time to the farthest need */
    double inside = 0;
    for (int k = 0; k < K; k++) {
        for (int i = 0; i < N; i++) d[i] = 1e9;
        hn = 0;
        double acc = 0;
        int any = 0;
        for (;;) { /* a Poisson number of amenities: exponential steps until N is passed */
            acc -= log(1 - uniform()) / lam;
            if (acc >= N) break;
            int a = (int)(uniform() * N), x = a % G - M, y = a / G - M;
            any = 1;
            if (x >= 0 && x < L && y >= 0 && y < L) inside++;
            if (d[a] > 0) {
                d[a] = 0;
                push(H, &hn, 0, a);
            }
        }
        if (!any) {
            rc = 1;
            goto end;
        }
        while (hn) {
            item t = pop(H, &hn);
            if (t.d > d[t.v]) continue;
            int x = t.v % G, y = t.v / G;
            if (x < G - 1) relax(d, H, &hn, t.v + 1, t.d + right[t.v]);
            if (x) relax(d, H, &hn, t.v - 1, t.d + right[t.v - 1]);
            if (y < G - 1) relax(d, H, &hn, t.v + G, t.d + up[t.v]);
            if (y) relax(d, H, &hn, t.v - G, t.d + up[t.v - G]);
        }
        for (int i = 0; i < N; i++) {
            if (d[i] > mx[i]) mx[i] = d[i];
        }
    }
    for (int y = 0; y < L; y++) {
        for (int x = 0; x < L; x++) m[y * L + x] = mx[(y + M) * G + x + M];
    }

    /* occupy the intersections in the order of their walking time, read on a grid of 0.25 min */
    for (int i = 0; i < n; i++) {
        p[i] = -1;
        o[i] = i;
    }
    key = m;
    qsort(o, n, 4, by_time);
    double S = 0, best = -1;
    int big = 0, occ = 0, j = 0, cg = 1;
    out[0] = inside / K;
    out[6] = m[o[n / 2]];
    for (int g = 0;; g++) {
        double t = 0.25 * g;
        while (j < n && m[o[j]] <= t) {
            int i = o[j++], x = i % L, y = i / L;
            p[i] = i;
            sz[i] = 1;
            occ++;
            S += 1;
            if (!big) big = 1;
            int nb[4] = {x ? i - 1 : -1, x < L - 1 ? i + 1 : -1, y ? i - L : -1, y < L - 1 ? i + L : -1};
            for (int e = 0; e < 4; e++) {
                if (nb[e] < 0 || p[nb[e]] < 0) continue;
                int a = root(p, i), b = root(p, nb[e]);
                if (a == b) continue;
                S += 2.0 * sz[a] * sz[b];
                p[b] = a;
                sz[a] += sz[b];
                if (sz[a] > big) big = sz[a];
            }
            while (cg < 20 && occ >= 0.05 * cg * n) {
                out[6 + cg] = 1 - (double)big / occ;
                cg++;
            }
        }
        double chi = (S - (double)big * big) / n;
        if (chi > best * (1 + 1e-12)) { /* the earliest peak counts */
            best = chi;
            out[1] = t;
            out[2] = (double)occ / n;
            out[3] = (double)big / n;
        }
        if (g == 60) { /* 15 minutes */
            out[4] = (double)occ / n;
            out[5] = (double)big / n;
        }
        if (j >= n && g >= 60) break;
    }
end:
    free(d);
    free(mx);
    free(right);
    free(up);
    free(m);
    free(H);
    free(p);
    free(sz);
    free(o);
    return rc;
}
