# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""Flooding normalised min-sum BP with optional per-fault memory (DMem-BP).

Written from the formulas in the Relay-BP paper (arXiv 2506.01779) and the
GPU BP-SF paper (arXiv 2610.13879, Eqs. 4-10):

    lam_j(t)  = (1 - g_j) * llr_j + g_j * out_j(t-1)
    c2v(t)    = (-1)^s_i * a_t * prod sign(v2c) * min |v2c|      (other edges)
    out_j(t)  = lam_j(t) + sum of c2v(t)
    v2c(t)    = out_j(t) - c2v(t)
    guess_j   = 1 if out_j(t) <= 0 else 0

g = 0 gives plain min-sum BP.  a_t = 1 - 2^-t when alpha <= 0, else alpha.
Messages always restart from the channel values; out(0) is the channel value
or a vector handed in by the caller (the "posterior memory").
"""
import numpy as np
cimport cython
from libc.math cimport fabs, ldexp, copysign

# The memory mix, compiled so that the compiler may not fuse the multiply and
# the add into one rounded operation (used in ibm mode only, where every bit
# has to agree with IBM's code; the Rust compiler never fuses).
cdef extern from *:
    """
    #if defined(__GNUC__) && !defined(__clang__)
    #pragma GCC push_options
    #pragma GCC optimize ("fp-contract=off")
    #endif
    #if defined(__clang__)
    #pragma clang fp contract(off)
    #endif
    static double dm_mix_strict(double g, double prior, double post) {
        volatile double a = prior * (1.0 - g);
        volatile double b = post * g;
        return a + b;
    }
    #if defined(__GNUC__) && !defined(__clang__)
    #pragma GCC pop_options
    #endif
    """
    double dm_mix_strict(double g, double prior, double post) nogil


cdef class DMem:
    cdef readonly int M, N, E
    cdef int[::1] rptr, ecol, cptr, cedge, erow, order
    cdef double[::1] llr0, c2v, v2c, out, gam
    cdef unsigned char[::1] hard, syn, ng
    cdef double[::1] mn1, mn2
    cdef int[::1] a1
    cdef readonly int max_col_deg
    cdef int[::1] osc
    cdef readonly long total_iters

    def __init__(self, H, priors):
        H = H.tocsr().copy()
        H.sort_indices()
        self.M, self.N = H.shape
        self.E = H.nnz
        idx = np.asarray(H.indices, dtype=np.int64)
        self.rptr = np.ascontiguousarray(H.indptr, dtype=np.int32)
        self.ecol = np.ascontiguousarray(idx, dtype=np.int32)
        self.cedge = np.ascontiguousarray(np.argsort(idx, kind="stable"), dtype=np.int32)
        cnt = np.bincount(idx, minlength=self.N)
        self.cptr = np.ascontiguousarray(np.concatenate([[0], np.cumsum(cnt)]), dtype=np.int32)
        self.erow = np.ascontiguousarray(np.repeat(np.arange(self.M), np.diff(H.indptr)), dtype=np.int32)
        self.order = np.arange(self.N, dtype=np.int32)
        pr = np.asarray(priors, dtype=np.float64)
        self.llr0 = np.ascontiguousarray(np.log((1.0 - pr) / pr))
        self.c2v = np.zeros(self.E)
        self.v2c = np.zeros(self.E)
        self.out = np.zeros(self.N)
        self.gam = np.zeros(self.N)
        self.hard = np.zeros(self.N, dtype=np.uint8)
        self.syn = np.zeros(self.M, dtype=np.uint8)
        self.osc = np.zeros(self.N, dtype=np.int32)
        self.total_iters = 0
        self.mn1 = np.zeros(self.M)
        self.mn2 = np.zeros(self.M)
        self.a1 = np.zeros(self.M, dtype=np.int32)
        self.ng = np.zeros(self.M, dtype=np.uint8)
        self.max_col_deg = int(cnt.max())
        if self.max_col_deg > 64:
            raise ValueError("a fault touches more than 64 checks")

    def run(self, syndrome, int max_iter, gamma=None, init_out=None,
            double alpha=-1.0, bint count_osc=False, bint ibm=False):
        """One run.  Returns (converged, steps, guess, out, osc or None).
        guess / out / osc are fresh numpy arrays.
        ibm=True does the arithmetic exactly as IBM's relay-bp package does:
        a message of exactly zero counts as positive (here: as negative, the
        ldpc library's rule), and the messages back to the checks are built
        from running sums in both directions (here: total minus own message).
        Same method, but then the two give the same numbers bit for bit."""
        cdef int M = self.M, N = self.N, E = self.E
        cdef int i, j, e, k, t, arg, sgn, par, ok = 0, h, steps = 0
        cdef double x, ax, m1, m2, a, lam, tot, mag
        cdef bint use_g = gamma is not None, neg
        cdef double[::1] llr0 = self.llr0, c2v = self.c2v, v2c = self.v2c
        cdef double[::1] out = self.out, gam = self.gam
        cdef int[::1] rptr = self.rptr, ecol = self.ecol, cptr = self.cptr
        cdef int[::1] cedge = self.cedge, osc = self.osc
        cdef unsigned char[::1] hard = self.hard, syn = self.syn

        cdef unsigned char[::1] s_in = np.ascontiguousarray(syndrome, dtype=np.uint8)
        cdef double[::1] g_in, o_in
        if s_in.shape[0] != M:
            raise ValueError("syndrome length")
        syn[:] = s_in
        if use_g:
            g_in = np.ascontiguousarray(gamma, dtype=np.float64)
            if g_in.shape[0] != N:
                raise ValueError("gamma length")
            gam[:] = g_in
        if init_out is None:
            out[:] = llr0
        else:
            o_in = np.ascontiguousarray(init_out, dtype=np.float64)
            if o_in.shape[0] != N:
                raise ValueError("init_out length")
            out[:] = o_in
        if count_osc:
            osc[:] = 0

        with nogil:
            for e in range(E):
                v2c[e] = llr0[ecol[e]]
            for j in range(N):
                hard[j] = 0
            for t in range(1, max_iter + 1):
                steps = t
                if alpha > 0:
                    a = alpha
                elif t < 60:
                    a = 1.0 - ldexp(1.0, -t)
                else:
                    a = 1.0
                # checks -> faults
                for i in range(M):
                    m1 = 1e300
                    m2 = 1e300
                    arg = -1
                    sgn = syn[i]
                    for e in range(rptr[i], rptr[i + 1]):
                        x = v2c[e]
                        ax = fabs(x)
                        if ibm:
                            neg = copysign(1.0, x) < 0
                        else:
                            neg = x <= 0
                        if neg:
                            sgn ^= 1
                        if ax < m1:
                            m2 = m1
                            m1 = ax
                            arg = e
                        elif ax < m2:
                            m2 = ax
                    for e in range(rptr[i], rptr[i + 1]):
                        if ibm:
                            mag = m2 if fabs(v2c[e]) == m1 else m1
                            neg = copysign(1.0, v2c[e]) < 0
                        else:
                            mag = m2 if e == arg else m1
                            neg = v2c[e] <= 0
                        if neg != (sgn == 1):
                            c2v[e] = -(a * mag)
                        else:
                            c2v[e] = a * mag
                # faults: memory, total, messages back, guess
                for j in range(N):
                    if use_g:
                        if ibm:
                            lam = dm_mix_strict(gam[j], llr0[j], out[j])
                        else:
                            lam = (1.0 - gam[j]) * llr0[j] + gam[j] * out[j]
                    else:
                        lam = llr0[j]
                    tot = lam
                    if ibm:
                        for k in range(cptr[j], cptr[j + 1]):
                            e = cedge[k]
                            v2c[e] = tot
                            tot = tot + c2v[e]
                        out[j] = tot
                        x = 0.0
                        for k in range(cptr[j + 1] - 1, cptr[j] - 1, -1):
                            e = cedge[k]
                            v2c[e] = v2c[e] + x
                            x = x + c2v[e]
                    else:
                        for k in range(cptr[j], cptr[j + 1]):
                            tot = tot + c2v[cedge[k]]
                        out[j] = tot
                        for k in range(cptr[j], cptr[j + 1]):
                            e = cedge[k]
                            v2c[e] = tot - c2v[e]
                    h = 1 if tot <= 0 else 0
                    if count_osc and h != hard[j]:
                        osc[j] += 1
                    hard[j] = h
                # does the guess explain the syndrome?
                ok = 1
                for i in range(M):
                    par = syn[i]
                    for e in range(rptr[i], rptr[i + 1]):
                        par ^= hard[ecol[e]]
                    if par:
                        ok = 0
                        break
                if ok:
                    break
        self.total_iters += steps
        return (bool(ok), steps, np.array(self.hard, dtype=np.uint8),
                np.array(self.out), np.array(self.osc) if count_osc else None)

    def run_serial_ref(self, syndrome, int max_iter, unsigned long long seed,
                   double alpha=-1.0, bint count_osc=False, bint shuffle=True):
        """Serial-schedule min-sum BP, a port of bp_decode_serial in the
        repository's bp.hpp: faults are updated one after another, each using
        the newest messages; with shuffle=True the order is a new random
        permutation in every step (what the repository does for its default
        random_schedule_seed=0, there seeded from the clock, here from seed).
        Returns (converged, steps, guess, out, osc or None)."""
        cdef int M = self.M, N = self.N, E = self.E
        cdef int i, j, e, e2, k, t, idx, sgn, par, ok = 0, h, steps = 0, tmpi
        cdef double x, ax, m, a, tot, c, temp
        cdef unsigned long long st = seed * 6364136223846793005ULL + 1442695040888963407ULL
        cdef unsigned long long r
        cdef double[::1] llr0 = self.llr0, c2v = self.c2v, v2c = self.v2c, out = self.out
        cdef int[::1] rptr = self.rptr, ecol = self.ecol, cptr = self.cptr
        cdef int[::1] cedge = self.cedge, osc = self.osc, erow = self.erow, order = self.order
        cdef unsigned char[::1] hard = self.hard, syn = self.syn
        cdef unsigned char[::1] s_in = np.ascontiguousarray(syndrome, dtype=np.uint8)
        if s_in.shape[0] != M:
            raise ValueError("syndrome length")
        syn[:] = s_in
        if count_osc:
            osc[:] = 0
        if st == 0:
            st = 88172645463325252ULL
        with nogil:
            for e in range(E):
                v2c[e] = llr0[ecol[e]]
            for j in range(N):
                hard[j] = 0
                order[j] = j
            for t in range(1, max_iter + 1):
                steps = t
                if alpha > 0:
                    a = alpha
                elif t < 60:
                    a = 1.0 - ldexp(1.0, -t)
                else:
                    a = 1.0
                if shuffle:
                    for idx in range(N - 1, 0, -1):
                        st ^= st >> 12
                        st ^= st << 25
                        st ^= st >> 27
                        r = (st * 2685821657736338717ULL) >> 11
                        k = <int>(r % <unsigned long long>(idx + 1))
                        tmpi = order[idx]
                        order[idx] = order[k]
                        order[k] = tmpi
                for idx in range(N):
                    j = order[idx]
                    tot = llr0[j]
                    for k in range(cptr[j], cptr[j + 1]):
                        e = cedge[k]
                        i = erow[e]
                        sgn = syn[i]
                        m = 1.7976931348623157e308
                        for e2 in range(rptr[i], rptr[i + 1]):
                            if e2 != e:
                                x = v2c[e2]
                                ax = fabs(x)
                                if ax < m:
                                    m = ax
                                if x <= 0:
                                    sgn ^= 1
                        c = -a * m if sgn else a * m
                        c2v[e] = c
                        v2c[e] = tot
                        tot = tot + c
                    out[j] = tot
                    h = 1 if tot <= 0 else 0
                    if count_osc and h != hard[j]:
                        osc[j] += 1
                    hard[j] = h
                    temp = 0.0
                    for k in range(cptr[j + 1] - 1, cptr[j] - 1, -1):
                        e = cedge[k]
                        v2c[e] = v2c[e] + temp
                        temp = temp + c2v[e]
                ok = 1
                for i in range(M):
                    par = syn[i]
                    for e in range(rptr[i], rptr[i + 1]):
                        par ^= hard[ecol[e]]
                    if par:
                        ok = 0
                        break
                if ok:
                    break
        self.total_iters += steps
        return (bool(ok), steps, np.array(self.hard, dtype=np.uint8),
                np.array(self.out), np.array(self.osc) if count_osc else None)

    cdef void _rescan(self, int i) noexcept nogil:
        """Two smallest |message| of check i, who holds the smallest, and the
        parity of the number of messages <= 0."""
        cdef int e, arg = -1
        cdef double m1 = 1.7976931348623157e308, m2 = 1.7976931348623157e308, x, ax
        cdef unsigned char neg = 0
        for e in range(self.rptr[i], self.rptr[i + 1]):
            x = self.v2c[e]
            ax = fabs(x)
            if x <= 0:
                neg ^= 1
            if ax < m1:
                m2 = m1
                m1 = ax
                arg = e
            elif ax < m2:
                m2 = ax
        self.mn1[i] = m1
        self.mn2[i] = m2
        self.a1[i] = arg
        self.ng[i] = neg

    def run_serial(self, syndrome, int max_iter, unsigned long long seed,
                   double alpha=-1.0, bint count_osc=False, bint shuffle=True):
        """Same result as run_serial_ref, bit for bit, but each check keeps
        its two smallest messages and sign parity up to date instead of
        being scanned again for every message (about 10x faster)."""
        cdef int M = self.M, N = self.N, E = self.E
        cdef int i, j, e, k, kk, t, idx, sgn, par, ok = 0, h, steps = 0, tmpi, deg
        cdef double x, m, a, tot, c, temp, old, new, ao, an
        cdef double pre[64]
        cdef unsigned long long st = seed * 6364136223846793005ULL + 1442695040888963407ULL
        cdef unsigned long long r
        cdef double[::1] llr0 = self.llr0, c2v = self.c2v, v2c = self.v2c, out = self.out
        cdef double[::1] mn1 = self.mn1, mn2 = self.mn2
        cdef int[::1] rptr = self.rptr, ecol = self.ecol, cptr = self.cptr, a1 = self.a1
        cdef int[::1] cedge = self.cedge, osc = self.osc, erow = self.erow, order = self.order
        cdef unsigned char[::1] hard = self.hard, syn = self.syn, ng = self.ng
        cdef unsigned char[::1] s_in = np.ascontiguousarray(syndrome, dtype=np.uint8)
        if s_in.shape[0] != M:
            raise ValueError("syndrome length")
        syn[:] = s_in
        if count_osc:
            osc[:] = 0
        if st == 0:
            st = 88172645463325252ULL
        with nogil:
            for e in range(E):
                v2c[e] = llr0[ecol[e]]
            for i in range(M):
                self._rescan(i)
            for j in range(N):
                hard[j] = 0
                order[j] = j
            for t in range(1, max_iter + 1):
                steps = t
                if alpha > 0:
                    a = alpha
                elif t < 60:
                    a = 1.0 - ldexp(1.0, -t)
                else:
                    a = 1.0
                if shuffle:
                    for idx in range(N - 1, 0, -1):
                        st ^= st >> 12
                        st ^= st << 25
                        st ^= st >> 27
                        r = (st * 2685821657736338717ULL) >> 11
                        k = <int>(r % <unsigned long long>(idx + 1))
                        tmpi = order[idx]
                        order[idx] = order[k]
                        order[k] = tmpi
                for idx in range(N):
                    j = order[idx]
                    tot = llr0[j]
                    deg = cptr[j + 1] - cptr[j]
                    for kk in range(deg):
                        e = cedge[cptr[j] + kk]
                        i = erow[e]
                        x = v2c[e]
                        m = mn2[i] if a1[i] == e else mn1[i]
                        sgn = syn[i] ^ ng[i] ^ (1 if x <= 0 else 0)
                        c = -a * m if sgn else a * m
                        c2v[e] = c
                        pre[kk] = tot
                        tot = tot + c
                    out[j] = tot
                    h = 1 if tot <= 0 else 0
                    if count_osc and h != hard[j]:
                        osc[j] += 1
                    hard[j] = h
                    temp = 0.0
                    for kk in range(deg - 1, -1, -1):
                        e = cedge[cptr[j] + kk]
                        i = erow[e]
                        old = v2c[e]
                        new = pre[kk] + temp
                        temp = temp + c2v[e]
                        v2c[e] = new
                        if (old <= 0) != (new <= 0):
                            ng[i] ^= 1
                        ao = fabs(old)
                        an = fabs(new)
                        if a1[i] == e:
                            if an <= mn2[i]:
                                mn1[i] = an
                            else:
                                self._rescan(i)
                        elif an < mn1[i]:
                            mn2[i] = mn1[i]
                            mn1[i] = an
                            a1[i] = e
                        elif an < mn2[i]:
                            mn2[i] = an
                        elif ao <= mn2[i] and an > mn2[i]:
                            self._rescan(i)
                ok = 1
                for i in range(M):
                    par = syn[i]
                    for e in range(rptr[i], rptr[i + 1]):
                        par ^= hard[ecol[e]]
                    if par:
                        ok = 0
                        break
                if ok:
                    break
        self.total_iters += steps
        return (bool(ok), steps, np.array(self.hard, dtype=np.uint8),
                np.array(self.out), np.array(self.osc) if count_osc else None)
