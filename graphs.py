"""Graph families used in the experiments. All graphs are directed adjacency lists
adj[u] = [(v, w), ...] with real, non-negative weights (floats), so that path lengths
are distinct with probability 1 (Assumption 2.1 of Duan et al., 2025)."""
import math
import random


def star(n, rng):
    """source 0 -> 1..n. Distances are the edge weights; ordering them = sorting."""
    adj = [[] for _ in range(n + 1)]
    for v in range(1, n + 1):
        adj[0].append((v, rng.random()))
    return adj


def path(n, rng):
    adj = [[] for _ in range(n)]
    for v in range(n - 1):
        adj[v].append((v + 1, rng.random()))
    return adj


def broom(n, handle, rng):
    """a path of `handle` vertices followed by a star with n - handle leaves.
    Every valid distance order is: the handle in path order, then the leaves in
    any order -> (n - handle)! possible orders."""
    adj = [[] for _ in range(n)]
    for v in range(handle - 1):
        adj[v].append((v + 1, rng.random()))
    hub = handle - 1
    for v in range(handle, n):
        adj[hub].append((v, rng.random()))
    return adj


def random_sparse(n, out_deg, rng):
    """directed G(n, d): a Hamiltonian path for reachability plus random arcs."""
    adj = [[] for _ in range(n)]
    perm = list(range(n))
    rng.shuffle(perm)
    perm.remove(0)
    perm = [0] + perm
    for a, b in zip(perm, perm[1:]):
        adj[a].append((b, rng.random()))
    for u in range(n):
        for _ in range(out_deg - 1):
            adj[u].append((rng.randrange(n), rng.random()))
    return adj


def grid(side, rng):
    """side x side bidirected grid (4-neighbour), source at a corner."""
    n = side * side
    adj = [[] for _ in range(n)]
    for r in range(side):
        for c in range(side):
            u = r * side + c
            for dr, dc in ((0, 1), (1, 0)):
                rr, cc = r + dr, c + dc
                if rr < side and cc < side:
                    v = rr * side + cc
                    adj[u].append((v, rng.random()))
                    adj[v].append((u, rng.random()))
    return adj


def geometric(n, rng, k_near=4):
    """road-like: points in the unit square, each linked (both ways) to its
    k nearest neighbours, weight = Euclidean distance. Grid-bucket kNN, ~O(n)."""
    pts = [(rng.random(), rng.random()) for _ in range(n)]
    cells = max(1, int(math.sqrt(n / 4)))
    buckets = {}
    for i, (x, y) in enumerate(pts):
        buckets.setdefault((int(x * cells), int(y * cells)), []).append(i)
    adj = [[] for _ in range(n)]
    for i, (x, y) in enumerate(pts):
        cx, cy = int(x * cells), int(y * cells)
        cand = []
        rad = 1
        while len(cand) < k_near + 1:
            cand = [j for dx in range(-rad, rad + 1) for dy in range(-rad, rad + 1)
                    for j in buckets.get((cx + dx, cy + dy), [])]
            rad += 1
        cand.sort(key=lambda j: (pts[j][0] - x) ** 2 + (pts[j][1] - y) ** 2)
        for j in cand[1:k_near + 1]:
            d = math.dist(pts[i], pts[j])
            adj[i].append((j, d))
            adj[j].append((i, d))
    # make sure everything is reachable from 0: chain components lightly
    seen = {0}
    stack = [0]
    while stack:
        u = stack.pop()
        for v, _ in adj[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    prev = 0
    for v in range(n):
        if v not in seen:
            adj[prev].append((v, 1.0 + rng.random()))
            prev = v
    return adj


def edges(adj):
    return sum(len(a) for a in adj)


def caterpillar(n, rng):
    """a light chain with one heavy pendant per chain vertex. The pendants enter the
    heap early but leave it last, so the heap is large while the chain is processed,
    although every chain vertex has a tiny working set."""
    L = n // 2
    adj = [[] for _ in range(2 * L)]
    for i in range(L - 1):
        adj[i].append((i + 1, rng.random()))
    for i in range(L):
        adj[i].append((L + i, float(L) + rng.random()))
    return adj
