import random, math, sys
from graphs import random_sparse, grid, geometric, path, star
from dijkstra import dijkstra
from bmssp import BMSSPSolver

def check(adj):
    ref, _, _ = dijkstra(adj)
    sol = BMSSPSolver(adj)
    d, Bp, U = sol.solve()
    ok = all((math.isinf(a) and math.isinf(b)) or abs(a - b) < 1e-9 for a, b in zip(ref, d))
    return ok, sol

rng = random.Random(7)
fails = 0; total = 0
for trial in range(400):
    kind = trial % 5
    n = rng.randint(2, 400)
    if kind == 0: adj = random_sparse(n, rng.randint(1, 4), rng)
    elif kind == 1: adj = grid(max(2, int(math.sqrt(n))), rng)
    elif kind == 2: adj = geometric(max(6, n), rng)
    elif kind == 3: adj = path(n, rng)
    else: adj = star(n, rng)
    ok, sol = check(adj); total += 1
    if not ok:
        fails += 1
        if fails < 4: print("FAIL", kind, n)
print("checked", total, "failures", fails)
