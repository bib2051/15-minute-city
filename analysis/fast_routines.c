/* fast_routines.c - two loops that are too slow in Python. fast_routines.py compiles and calls them.

   The street network is given as a sparse matrix in CSR form: the neighbors of node v are idx[ptr[v]] to
   idx[ptr[v + 1] - 1]. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ---- a binary heap of (distance, node, amenity), smallest distance first ---- */
typedef struct {
    double d;
    int32_t v, f;
} item;

typedef struct {
    item* a;
    size_t n, cap;
} heap;

static int push(heap* h, double d, int32_t v, int32_t f) {
    if (h->n == h->cap) {
        size_t c = h->cap ? 2 * h->cap : 1 << 16;
        item* b = (item*)realloc(h->a, c * sizeof(item));
        if (!b) return 0;
        h->a = b;
        h->cap = c;
    }
    size_t i = h->n++;
    while (i) {
        size_t p = (i - 1) / 2;
        if (h->a[p].d <= d) break;
        h->a[i] = h->a[p];
        i = p;
    }
    h->a[i].d = d;
    h->a[i].v = v;
    h->a[i].f = f;
    return 1;
}

static item pop(heap* h) {
    item r = h->a[0], x = h->a[--h->n];
    size_t i = 0, n = h->n;
    for (;;) {
        size_t c = 2 * i + 1;
        if (c >= n) break;
        if (c + 1 < n && h->a[c + 1].d < h->a[c].d) c++;
        if (h->a[c].d >= x.d) break;
        h->a[i] = h->a[c];
        i = c;
    }
    if (n) h->a[i] = x;
    return r;
}

/* Sum of the walking distances from every node to its k nearest amenities.

   It is a Dijkstra search that starts at all amenities at once and lets every node be reached k times. A park has
   several entry points (sv = node, sf = number of the amenity), and it may count only once for a node, so the
   amenities that a node has already seen are kept.
   sum[v] is the sum of the distances, cnt[v] the number of amenities found (less than k if the city has fewer).
   Returns 1 if there is not enough memory. */
int knn(int64_t n, const int32_t* ptr, const int32_t* idx, const double* len, int64_t ns, const int32_t* sv,
        const int32_t* sf, int32_t k, double* sum, int32_t* cnt) {
    int32_t* seen = (int32_t*)malloc((size_t)n * k * sizeof(int32_t));
    if (!seen) return 1;
    heap h = {0, 0, 0};
    for (int64_t i = 0; i < n; i++) {
        sum[i] = 0;
        cnt[i] = 0;
    }
    for (int64_t i = 0; i < ns; i++) {
        if (!push(&h, 0, sv[i], sf[i])) goto no_memory;
    }
    while (h.n) {
        item t = pop(&h);
        int32_t c = cnt[t.v];
        if (c >= k) continue;
        int32_t* s = seen + (size_t)t.v * k;
        int known = 0;
        for (int32_t j = 0; j < c; j++) {
            if (s[j] == t.f) {
                known = 1;
                break;
            }
        }
        if (known) continue;
        s[c] = t.f;
        cnt[t.v] = c + 1;
        sum[t.v] += t.d;
        for (int32_t e = ptr[t.v]; e < ptr[t.v + 1]; e++) {
            if (cnt[idx[e]] < k && !push(&h, t.d + len[e], idx[e], t.f)) goto no_memory;
        }
    }
    free(seen);
    free(h.a);
    return 0;

no_memory:
    free(seen);
    free(h.a);
    return 1;
}

/* root of the tree of x (union-find, with path halving) */
static int32_t root(int32_t* p, int32_t x) {
    while (p[x] != x) {
        p[x] = p[p[x]];
        x = p[x];
    }
    return x;
}

/* The whole percolation curve in one pass.

   The nodes are occupied one by one in the order of their walking time m (order holds the nodes sorted by m), and
   union-find joins neighboring occupied nodes. w is the number of residents of a node.
   At every walking time taus[i]:     Lt = residents of the largest area, Ct = covered residents,
                                      St = sum of the squared numbers of residents of all areas (for chi)
   When Ct first reaches covs[i]:     Lc and Cc, the same two numbers (-1 if it is never reached)
   taus and covs must be sorted. Returns 1 if there is not enough memory. */
int sweep(int64_t n, const int32_t* ptr, const int32_t* idx, const double* w, int64_t no, const int32_t* order,
          const double* m, int64_t nt, const double* taus, double* Lt, double* Ct, double* St, int64_t nc,
          const double* covs, double* Lc, double* Cc) {
    int32_t* p = (int32_t*)malloc((size_t)n * sizeof(int32_t));
    double* s = (double*)malloc((size_t)n * sizeof(double));
    if (!p || !s) {
        free(p);
        free(s);
        return 1;
    }
    for (int64_t i = 0; i < n; i++) p[i] = -1; /* -1 = not occupied yet */
    double L = 0, C = 0, S = 0;
    int64_t it = 0, ic = 0;
    for (int64_t i = 0; i < no; i++) {
        int32_t v = order[i];
        while (it < nt && taus[it] < m[v]) {
            Lt[it] = L;
            Ct[it] = C;
            St[it] = S;
            it++;
        }
        p[v] = v;
        s[v] = w[v];
        C += w[v];
        S += w[v] * w[v];
        if (s[v] > L) L = s[v];
        for (int32_t e = ptr[v]; e < ptr[v + 1]; e++) {
            int32_t u = idx[e];
            if (p[u] < 0) continue;
            int32_t a = root(p, v), b = root(p, u);
            if (a == b) continue;
            if (s[a] < s[b]) {
                int32_t t = a;
                a = b;
                b = t;
            }
            S += 2 * s[a] * s[b]; /* (a + b)^2 = a^2 + b^2 + 2ab */
            p[b] = a;
            s[a] += s[b];
            if (s[a] > L) L = s[a];
        }
        while (ic < nc && C >= covs[ic]) {
            Lc[ic] = L;
            Cc[ic] = C;
            ic++;
        }
    }
    for (; it < nt; it++) {
        Lt[it] = L;
        Ct[it] = C;
        St[it] = S;
    }
    for (; ic < nc; ic++) {
        Lc[ic] = -1;
        Cc[ic] = -1;
    }
    free(p);
    free(s);
    return 0;
}
