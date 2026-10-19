"""Reproduces every number and figure in the report.
Usage:  python experiments.py            (full run, ~10-15 min on a laptop)
        python experiments.py --quick    (smaller sizes, ~1 min)"""
import argparse, csv, math, os, random, time
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from graphs import star, path, broom, random_sparse, grid, geometric, caterpillar, edges
from dijkstra import dijkstra, working_set_profile
from bmssp import BMSSPSolver

BLUE, AMBER, TEAL, CORAL, GREY, INK = "#2454C7", "#C97A1F", "#127F6B", "#BD4430", "#8A9890", "#121A17"
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "axes.edgecolor": "#4B5750", "axes.labelcolor": INK, "xtick.color": "#4B5750", "ytick.color": "#4B5750",
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "axes.grid": True,
    "grid.color": "#E3E7E1", "grid.linewidth": 0.6,
})
OUT = "results"; FIG = "figures"
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)


def save_csv(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def log2_factorial(x):
    return math.lgamma(x + 1) / math.log(2)


# ------------------------------------------------------------------ E1
def exp1(n, seeds):
    """broom family: how Dijkstra's heap work tracks log2(#distance orders)."""
    rows = []
    for frac in [i / 10 for i in range(11)]:
        handle = max(1, int(round(frac * (n - 1))))
        cmp_, ws_, hb_ = [], [], []
        for sd in seeds:
            adj = broom(n, handle, random.Random(sd))
            _, _, st = dijkstra(adj)
            prof = working_set_profile(adj)
            cmp_.append(st["comparisons"]); ws_.append(prof["ws_bits"]); hb_.append(prof["heap_bits"])
        rows.append(dict(handle_frac=frac, leaves=n - handle, lower_bound_bits=log2_factorial(n - handle),
                         comparisons=mean(cmp_), working_set_bits=mean(ws_), heap_size_bits=mean(hb_)))
    save_csv("e1_broom.csv", rows)
    fam = []
    side = int(math.sqrt(n))
    gens = [("path", lambda r: path(n, r)), ("star", lambda r: star(n - 1, r)),
            ("grid", lambda r: grid(side, r)), ("random (d=3)", lambda r: random_sparse(n, 3, r)),
            ("geometric", lambda r: geometric(n, r)), ("caterpillar", lambda r: caterpillar(n, r))]
    for name, g in gens:
        cmp_, ws_, hb_, nn = [], [], [], []
        for sd in seeds:
            adj = g(random.Random(sd)); _, order, st = dijkstra(adj); prof = working_set_profile(adj)
            cmp_.append(st["comparisons"]); ws_.append(prof["ws_bits"]); hb_.append(prof["heap_bits"]); nn.append(len(order))
        N = mean(nn)
        fam.append(dict(family=name, n=int(N), comparisons_per_vertex=mean(cmp_) / N,
                        heap_bits_per_vertex=mean(hb_) / N, working_set_bits_per_vertex=mean(ws_) / N, log2n=math.log2(N)))
    save_csv("e1_families.csv", fam)

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(width_ratios=[1.15, 1]))
    x = [r["lower_bound_bits"] / n for r in rows]
    ax[0].plot(x, [r["comparisons"] / n for r in rows], "o-", color=BLUE, ms=3.5, lw=1.2, label="binary-heap comparisons")
    ax[0].plot(x, [r["working_set_bits"] / n for r in rows], "s-", color=TEAL, ms=3.2, lw=1.2, label=r"working-set cost $\sum_x\log_2 W(x)$")
    ax[0].plot([0, max(x)], [0, max(x)], "--", color=GREY, lw=0.9, label=r"$y=x$ (information bound)")
    ax[0].set_xlabel(r"$\log_2(\#\,\mathrm{distance\ orders})\,/\,n$")
    ax[0].set_ylabel("work per vertex")
    ax[0].set_title("(a) broom graphs, handle 0%–100%", fontsize=9.5)
    ax[0].legend(fontsize=7.6, loc="upper left")
    names = [f["family"] for f in fam]; xs = range(len(names)); wdt = 0.36
    ax[1].bar([i - wdt / 2 for i in xs], [f["heap_bits_per_vertex"] for f in fam], wdt, color=AMBER, label=r"$\sum_x\log_2 h(x)\,/\,n$")
    ax[1].bar([i + wdt / 2 for i in xs], [f["working_set_bits_per_vertex"] for f in fam], wdt, color=TEAL, label=r"$\sum_x\log_2 W(x)\,/\,n$")
    ax[1].set_xticks(list(xs)); ax[1].set_xticklabels(names, rotation=20, fontsize=8)
    ax[1].set_title(f"(b) six topologies, n ≈ {n}", fontsize=9.5); ax[1].legend(fontsize=7.4, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    ax[1].set_ylim(0, max(f["heap_bits_per_vertex"] for f in fam) * 1.35)
    ax[1].set_ylabel("bits per vertex")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_e1_working_set.pdf")); plt.close(fig)
    return rows, fam


# ------------------------------------------------------------------ E2
def frontier_state(adj, dist, b, B):
    """state assumed by FindPivots: everything with d < b is complete and relaxed."""
    n = len(adj)
    dhat = [math.inf] * n
    complete = [v for v in range(n) if dist[v] < b]
    for v in complete:
        dhat[v] = dist[v]
    for u in complete:
        for v, w in adj[u]:
            if dhat[u] + w < dhat[v]:
                dhat[v] = dhat[u] + w
    S = {v for v in range(n) if b <= dhat[v] < B}
    Utilde = sum(1 for v in range(n) if b <= dist[v] < B)
    return dhat, S, Utilde


def exp2(n, seeds, ks):
    side = int(math.sqrt(n))
    gens = [("random (d=3)", lambda r: random_sparse(n, 3, r), BLUE), ("geometric", lambda r: geometric(n, r), AMBER),
            ("grid", lambda r: grid(side, r), CORAL)]
    windows = [(0.1, 0.3), (0.3, 0.5), (0.5, 0.7)]
    rows = []
    for name, g, _ in gens:
        for sd in seeds:
            adj = g(random.Random(sd)); dist, order, _ = dijkstra(adj)
            ds = sorted(dist[v] for v in order)
            for (qa, qb) in windows:
                b, B = ds[int(qa * len(ds))], ds[int(qb * len(ds))]
                for k in ks:
                    dhat, S, Ut = frontier_state(adj, dist, b, B)
                    if not S:
                        continue
                    solver = BMSSPSolver(adj, k=k, t=1)
                    solver.d = list(dhat)
                    P, W = solver.find_pivots(B, set(S))
                    done = sum(1 for v in W if b <= dist[v] < B and abs(solver.d[v] - dist[v]) < 1e-12)
                    rows.append(dict(family=name, seed=sd, window=f"{qa}-{qb}", k=k, S=len(S), P=len(P), W=len(W), Utilde=Ut,
                                     shrink=len(P) / len(S), P_over_U=len(P) / max(1, Ut), S_over_U=len(S) / max(1, Ut), all_kept=int(len(P) == len(S) and len(W) > k * len(S)),
                                     frac_complete=done / max(1, Ut)))
    save_csv("e2_find_pivots.csv", rows)
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6))
    for name, _, col in gens:
        sub = lambda k: [r for r in rows if r["family"] == name and r["k"] == k]
        ax[0].plot(ks, [mean(r["shrink"] for r in sub(k)) for k in ks], "o-", color=col, ms=3, lw=1.1, label=name)
        ax[1].plot(ks, [mean(r["P_over_U"] for r in sub(k)) for k in ks], "o-", color=col, ms=3, lw=1.1, label=name)
        ax[2].plot(ks, [mean(r["frac_complete"] for r in sub(k)) for k in ks], "o-", color=col, ms=3, lw=1.1, label=name)
    for a_ in ax[:2]:
        a_.plot(ks, [1 / k for k in ks], "--", color=GREY, lw=0.9, label=r"$1/k$")
        a_.set_xlabel("rounds $k$")
    ax[0].set_ylabel(r"$|P|\,/\,|S|$"); ax[0].set_title("(a) pivots kept per frontier vertex", fontsize=9)
    ax[1].set_ylabel(r"$|P|\,/\,|\widetilde U|$"); ax[1].set_title(r"(b) pivots per vertex of interest", fontsize=9)
    ax[1].set_yscale("log")
    ax[2].set_xlabel("rounds $k$"); ax[2].set_ylabel(r"share of $\widetilde U$ complete"); ax[2].set_title("(c) finished by $k$ rounds", fontsize=9)
    ax[2].set_ylim(0, 1.02); ax[0].legend(fontsize=7, loc="center right")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_e2_find_pivots.pdf")); plt.close(fig)
    return rows


# ------------------------------------------------------------------ E3
def exp3():
    import numpy as np
    L = np.logspace(0, math.log10(2 ** 14), 400)   # log2 n from 4 to 16384
    rows = [dict(C=C, crossover_log2n=C ** 3) for C in (1, 2, 3, 5)]
    save_csv("e3_crossover.csv", rows)
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.plot(L, L, color=INK, lw=1.4, label=r"Dijkstra: $\log_2 n$ per vertex")
    for C, col in ((1, TEAL), (2, BLUE), (3, AMBER), (5, CORAL)):
        ax.plot(L, C * L ** (2 / 3), color=col, lw=1.1, label=fr"$C\cdot\log_2^{{2/3}} n$, $C={C}$")
        ax.plot([C ** 3], [C ** 3], "o", color=col, ms=4)
    ax.axvline(math.log2(1e6), color=GREY, ls=":", lw=0.9); ax.text(math.log2(1e6) * 1.06, 1.3, r"$n=10^6$", fontsize=8, color="#4B5750")
    ax.axvline(math.log2(1e12), color=GREY, ls=":", lw=0.9); ax.text(math.log2(1e12) * 1.06, 3.2, r"$n=10^{12}$", fontsize=8, color="#4B5750")
    ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
    ax.set_xlabel(r"$\log_2 n$"); ax.set_ylabel("cost per vertex (model units)")
    ax.legend(fontsize=7.4, loc="upper left"); ax.set_title(r"crossover at $\log_2 n = C^3$, i.e. $n=2^{C^3}$", fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_e3_crossover.pdf")); plt.close(fig)
    return rows


# ------------------------------------------------------------------ E4
def exp4(sizes, seeds):
    rows = []
    for n in sizes:
        for sd in seeds:
            rng = random.Random(sd)
            adj = random_sparse(n, 3, rng)
            ref, _, st = dijkstra(adj)
            sol = BMSSPSolver(adj)
            t0 = time.time(); d, _, _ = sol.solve(); el = time.time() - t0
            ok = all(abs(a - b) < 1e-9 for a, b in zip(ref, d))
            m = edges(adj); s = sol.stats
            rows.append(dict(n=n, seed=sd, k=sol.k, t=sol.t, correct=int(ok), relax_per_edge=s["relax"] / m,
                             pivot_ratio=(s["P_total"] / s["S_total"]) if s["S_total"] else float("nan"),
                             D_ops_per_vertex=(s["D_insert"] + s["D_prepend"]) / n, dijkstra_pushes_per_vertex=st["pushes"] / n,
                             model_cost_bmssp=(s["D_insert"] * sol.t + s["D_prepend"] * max(1.0, math.log2(sol.k)) + s["relax"]) / n,
                             model_cost_dijkstra=(st["pushes"] * math.log2(n) + m) / n,
                             calls=s["calls"], seconds=el))
    save_csv("e4_bmssp_profile.csv", rows)
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6))
    ns = sorted(set(r["n"] for r in rows))
    g = lambda key: [mean(r[key] for r in rows if r["n"] == n) for n in ns]
    ax[0].plot(ns, g("relax_per_edge"), "o-", color=BLUE, ms=3, lw=1.1, label="BMSSP")
    ax[0].axhline(1, color=GREY, ls="--", lw=0.9, label="Dijkstra")
    ax[0].set_ylabel("edge relaxations / $m$"); ax[0].set_title("(a) relaxation work", fontsize=9); ax[0].legend(fontsize=7)
    ax[1].plot(ns, g("D_ops_per_vertex"), "o-", color=AMBER, ms=3, lw=1.1, label=r"BMSSP: $\mathcal{D}$ inserts+prepends")
    ax[1].plot(ns, g("dijkstra_pushes_per_vertex"), "s-", color=TEAL, ms=3, lw=1.1, label="Dijkstra: heap pushes")
    ax[1].set_ylabel("operations / $n$"); ax[1].set_title("(b) priority-structure traffic", fontsize=9); ax[1].legend(fontsize=7)
    ax[2].plot(ns, g("model_cost_bmssp"), "o-", color=AMBER, ms=3, lw=1.1, label="BMSSP (unit costs of Lemma 3.3)")
    ax[2].plot(ns, g("model_cost_dijkstra"), "s-", color=TEAL, ms=3, lw=1.1, label=r"Dijkstra ($\log_2 n$ per push)")
    ax[2].set_ylabel("model cost / $n$"); ax[2].set_title("(c) modelled cost", fontsize=9); ax[2].legend(fontsize=7)
    for a_ in ax:
        a_.set_xscale("log", base=2); a_.set_xlabel("$n$")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_e4_bmssp.pdf")); plt.close(fig)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    seeds = [1, 2, 3] if not a.quick else [1]
    t0 = time.time()
    exp1(4096 if not a.quick else 1024, seeds); print("E1 done", round(time.time() - t0, 1))
    exp2(2 ** 14 if not a.quick else 2 ** 11, seeds, list(range(1, 9))); print("E2 done", round(time.time() - t0, 1))
    exp3(); print("E3 done")
    exp4([2 ** e for e in (range(8, 17) if not a.quick else range(8, 13))], seeds); print("E4 done", round(time.time() - t0, 1))
