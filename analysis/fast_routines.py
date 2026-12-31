"""
fast_routines.py - Python side of fast_routines.c.

    Sweep     the largest area, the coverage and the susceptibility of a city at any walking times, and the islands
              at any coverage, in one pass over the intersections
    knn_sum   for every intersection, the sum of the walking distances to its k nearest amenities

The C code is compiled once, into Results/analysis/lib. Without a C compiler (cc, gcc or clang), slower Python
versions are used, which are fine for small cities.
"""
import ctypes
import heapq
import os
import shutil
import subprocess
import sys
import zlib

import numpy as np

from common import HERE, out_path
import connector_sites as cs

_LIB = {}


def compile_c(name):
    """Compiles <name>.c of this folder and loads it. None if this computer has no C compiler."""
    if name in _LIB:
        return _LIB[name]
    source = os.path.join(HERE, name + '.c')
    with open(source, 'rb') as f:
        version = zlib.crc32(f.read())             # a changed C file is compiled again
    so = os.path.abspath(out_path(f'{name}_{sys.platform}_{version:08x}.so', 'lib'))
    if not os.path.exists(so):
        tmp = so + f'.{os.getpid()}'
        for cc in ('cc', 'gcc', 'clang'):
            if shutil.which(cc) and subprocess.run([cc, '-O3', '-shared', '-fPIC', '-o', tmp, source, '-lm'],
                                                   capture_output=True).returncode == 0:
                os.replace(tmp, so)
                break
    _LIB[name] = ctypes.CDLL(so) if os.path.exists(so) else None
    return _LIB[name]


def routines():
    """knn() and sweep() of fast_routines.c, or None without a C compiler."""
    lib = compile_c('fast_routines')
    if lib is not None:
        lib.knn.restype = lib.sweep.restype = ctypes.c_int
    return lib


def pointer(x, t):
    """Address of an array for the C code."""
    return x.ctypes.data_as(ctypes.POINTER(t))


class Sweep:
    """Percolation curve of one city: A is its street network, w the residents of every intersection."""

    def __init__(self, A, w):
        A = A.tocsr()
        self.A, self.w, self.W = A, np.ascontiguousarray(w, float), float(w.sum())
        self.ptr, self.idx = A.indptr.astype(np.int32), A.indices.astype(np.int32)

    def __call__(self, m_min, taus=(), covs=()):
        """m_min: walking time of every intersection to its farthest need.
        Returns the largest area, the coverage and chi at the walking times `taus`, and the share of the covered
        residents who live on islands when the coverage first reaches each value of `covs`."""
        taus, covs = np.asarray(taus, float), np.asarray(covs, float)
        W, lib = self.W, routines()
        fin = np.flatnonzero(np.isfinite(m_min))
        order = fin[np.argsort(m_min[fin], kind='stable')].astype(np.int32)      # first occupied first
        if lib is None:
            return self._slow(m_min, order, taus, covs)
        o = np.argsort(covs)
        want = np.where(np.isfinite(covs[o]) & (covs[o] > 0), covs[o] * W * (1 - 1e-12), np.inf)      # residents
        nt, nc = len(taus), len(covs)
        L, C, S = (np.zeros(max(nt, 1)) for _ in range(3))
        Lc, Cc = np.full(max(nc, 1), -1.0), np.full(max(nc, 1), -1.0)
        m, d, i = np.ascontiguousarray(m_min, float), ctypes.c_double, ctypes.c_int32
        t, q = (taus if nt else np.zeros(1)), (np.ascontiguousarray(want) if nc else np.zeros(1))
        if lib.sweep(ctypes.c_int64(len(m)), pointer(self.ptr, i), pointer(self.idx, i), pointer(self.w, d),
                     ctypes.c_int64(len(order)), pointer(order, i), pointer(m, d), ctypes.c_int64(nt), pointer(t, d),
                     pointer(L, d), pointer(C, d), pointer(S, d), ctypes.c_int64(nc), pointer(q, d), pointer(Lc, d),
                     pointer(Cc, d)):
            raise MemoryError('sweep ran out of memory')
        F, ok = np.full(nc, np.nan), Cc[:nc] > 0
        F[o[ok]] = np.maximum(0.0, 1 - Lc[:nc][ok] / Cc[:nc][ok])
        return L[:nt] / W, C[:nt] / W, (S[:nt] - L[:nt] ** 2) / W, F

    def _slow(self, m_min, order, taus, covs):
        """The same without the C code."""
        P, C, X, F = [], [], [], []
        for t in taus:
            _, cw = cs._components(self.A, m_min <= t, self.w)
            L = cw.max() if cw.size else 0.0
            P.append(L / self.W)
            C.append(cw.sum() / self.W)
            X.append(((cw ** 2).sum() - L ** 2) / self.W)
        cum = np.cumsum(self.w[order])
        for c in covs:
            i = int(np.searchsorted(cum, c * self.W * (1 - 1e-12))) if np.isfinite(c) and c > 0 else len(cum)
            if i >= len(cum):
                F.append(np.nan)
                continue
            mask = np.zeros(len(m_min), bool)
            mask[order[:i + 1]] = True
            F.append(max(0.0, 1 - cs.largest_cluster(self.A, mask, self.w) / cum[i]))
        return np.array(P), np.array(C), np.array(X), np.array(F)


def knn_sum(A, src_node, src_feat, k=20):
    """For every intersection: the sum of the walking distances to its k nearest amenities, and how many were found.
    src_node are the entry points of the amenities and src_feat the number of the amenity they belong to."""
    A = A.tocsr()
    n = A.shape[0]
    ptr, idx, val = A.indptr.astype(np.int32), A.indices.astype(np.int32), A.data.astype(np.float64)
    sv, sf = np.asarray(src_node, np.int32), np.asarray(src_feat, np.int32)
    s, c = np.zeros(n), np.zeros(n, np.int32)
    lib = routines()
    if lib is not None:
        i, d = ctypes.c_int32, ctypes.c_double
        rc = lib.knn(ctypes.c_int64(n), pointer(ptr, i), pointer(idx, i), pointer(val, d), ctypes.c_int64(len(sv)),
                     pointer(sv, i), pointer(sf, i), i(k), pointer(s, d), pointer(c, i))
        if rc:
            raise MemoryError('knn ran out of memory')
        return s, c
    if n * k > 2_000_000:
        raise RuntimeError('no C compiler found: this city is too large for the slow version')
    seen = [set() for _ in range(n)]
    h = [(0.0, int(v), int(f)) for v, f in zip(sv, sf)]
    heapq.heapify(h)
    while h:
        d, v, f = heapq.heappop(h)
        if c[v] >= k or f in seen[v]:
            continue
        seen[v].add(f)
        c[v] += 1
        s[v] += d
        for e in range(ptr[v], ptr[v + 1]):
            if c[idx[e]] < k:
                heapq.heappush(h, (d + val[e], int(idx[e]), f))
    return s, c
