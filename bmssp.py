"""A reference (correctness-first) implementation of the BMSSP recursion of
Duan, Mao, Mao, Shu & Yin, "Breaking the Sorting Barrier for Directed Single-Source
Shortest Paths" (STOC 2025, arXiv:2504.17033), Algorithms 1-3.

It follows the paper's control flow exactly (FindPivots, BaseCase, Pull / Insert /
BatchPrepend, partial executions), but the partial-sorting structure of Lemma 3.3 is
replaced by a plain dictionary whose Pull sorts its contents. That keeps the code
short and obviously correct; it does NOT reproduce the O(m log^{2/3} n) running time.
Operation counters let us measure how much work each component does."""
import heapq
import math
from collections import Counter


class SimpleD:
    """stand-in for the block data structure of Lemma 3.3 (same interface)."""

    def __init__(self, M, B, stats):
        self.M, self.B, self.val, self.stats = M, B, {}, stats

    def insert(self, key, value):
        self.stats["D_insert"] += 1
        if value < self.val.get(key, math.inf):
            self.val[key] = value

    def batch_prepend(self, pairs):
        for key, value in pairs:
            self.stats["D_prepend"] += 1
            if value < self.val.get(key, math.inf):
                self.val[key] = value

    def pull(self):
        items = sorted(self.val.items(), key=lambda kv: kv[1])
        S = [k for k, _ in items[: self.M]]
        for k in S:
            del self.val[k]
        x = items[self.M][1] if len(items) > self.M else self.B
        self.stats["D_pulled"] += len(S)
        return x, S

    def __len__(self):
        return len(self.val)


class BMSSPSolver:
    def __init__(self, adj, s=0, k=None, t=None):
        self.adj, self.n = adj, len(adj)
        L = math.log2(max(self.n, 2))
        self.k = k if k is not None else max(1, int(L ** (1 / 3)))
        self.t = t if t is not None else max(1, int(L ** (2 / 3)))
        self.d = [math.inf] * self.n
        self.pred = [None] * self.n
        self.d[s] = 0.0
        self.s = s
        self.stats = Counter()

    # ---- Algorithm 1 -------------------------------------------------------
    def find_pivots(self, B, S):
        d, adj, k = self.d, self.adj, self.k
        W = set(S)
        layer = set(S)
        for _ in range(k):
            nxt = set()
            for u in layer:
                for v, w in adj[u]:
                    self.stats["relax"] += 1
                    if d[u] + w <= d[v]:
                        d[v] = d[u] + w
                        self.pred[v] = u
                        if d[u] + w < B:
                            nxt.add(v)
            W |= nxt
            layer = nxt
            if len(W) > k * len(S):
                self.stats["pivots_all"] += 1
                return set(S), W
        # forest F of tight edges inside W
        children = {u: [] for u in W}
        has_parent = set()
        for u in W:
            for v, w in adj[u]:
                if v in W and d[v] == d[u] + w and self.pred[v] == u:
                    children[u].append(v)
                    has_parent.add(v)
        P = set()
        for u in S:
            if u in has_parent:
                continue
            size, stack = 0, [u]
            while stack and size < k:
                x = stack.pop()
                size += 1
                stack.extend(children[x])
            if size >= k:
                P.add(u)
        self.stats["pivots_reduced"] += 1
        self.stats["S_total"] += len(S)
        self.stats["P_total"] += len(P)
        return P, W

    # ---- Algorithm 2 -------------------------------------------------------
    def base_case(self, B, S):
        d, adj, k = self.d, self.adj, self.k
        (x,) = S
        U0 = {x}
        heap = [(d[x], x)]
        settled = set()
        while heap and len(U0) < k + 1:
            du, u = heapq.heappop(heap)
            self.stats["base_heap_ops"] += 1
            if u in settled or du > d[u]:
                continue
            settled.add(u)
            U0.add(u)
            for v, w in adj[u]:
                self.stats["relax"] += 1
                if d[u] + w <= d[v] and d[u] + w < B:
                    d[v] = d[u] + w
                    self.pred[v] = u
                    heapq.heappush(heap, (d[v], v))
                    self.stats["base_heap_ops"] += 1
        if len(U0) <= k:
            return B, U0
        Bp = max(d[v] for v in U0)
        return Bp, {v for v in U0 if d[v] < Bp}

    # ---- Algorithm 3 -------------------------------------------------------
    def bmssp(self, l, B, S):
        self.stats["calls"] += 1
        if l == 0:
            return self.base_case(B, S)
        d, adj, k, t = self.d, self.adj, self.k, self.t
        P, W = self.find_pivots(B, S)
        D = SimpleD(2 ** ((l - 1) * t), B, self.stats)
        for x in P:
            D.insert(x, d[x])
        last_Bp = min((d[x] for x in P), default=B)
        U = set()
        while len(U) < k * 2 ** (l * t) and len(D):
            Bi, Si = D.pull()
            Bpi, Ui = self.bmssp(l - 1, Bi, set(Si))
            U |= Ui
            K = []
            for u in Ui:
                for v, w in adj[u]:
                    self.stats["relax"] += 1
                    val = d[u] + w
                    if val <= d[v]:
                        d[v] = val
                        self.pred[v] = u
                        if Bi <= val < B:
                            D.insert(v, val)
                        elif Bpi <= val < Bi:
                            K.append((v, val))
            K.extend((x, d[x]) for x in Si if Bpi <= d[x] < Bi)
            D.batch_prepend(K)
            last_Bp = Bpi
        Bp = min(last_Bp, B)
        U |= {x for x in W if d[x] < Bp}
        return Bp, U

    def solve(self):
        L = math.log2(max(self.n, 2))
        top = math.ceil(L / self.t)
        Bp, U = self.bmssp(top, math.inf, {self.s})
        return self.d, Bp, U
