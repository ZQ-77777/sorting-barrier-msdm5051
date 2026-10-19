# Is Dijkstra Optimal? — The Sorting Barrier, Universal Optimality, and an AI-Assisted Deep Dive

Code, raw results and LaTeX source for a deep-research report written for
**MSDM5051 (HKUST)**, on the priority-queue, shortest-path and complexity topics.

- Report (PDF): [`report/sorting_barrier_report.pdf`](report/sorting_barrier_report.pdf)
- Code: [`code/`](code/) — pure Python 3.10+; `numpy` and `matplotlib` only for plots

## Quick start

```bash
cd code
pip install -r requirements.txt
python verify_bmssp.py          # 400 random graphs: BMSSP distances == Dijkstra   (~5 s)
python experiments.py --quick   # all experiments at small sizes                   (~10 s)
python experiments.py           # sizes used in the report; rewrites results/ and figures/  (~30 s)
```

## What is where

| path | content |
|---|---|
| `code/graphs.py` | graph families: star, path, broom, caterpillar, grid, random sparse, geometric |
| `code/dijkstra.py` | binary-heap Dijkstra with comparison counting; heap-size and working-set cost measures |
| `code/bmssp.py` | reference implementation of FindPivots / BaseCase / BMSSP (Duan et al., STOC 2025, Alg. 1–3) |
| `code/verify_bmssp.py` | randomized differential test against Dijkstra |
| `code/experiments.py` | experiments E1–E4 of the report |
| `code/results/*.csv` | raw numbers behind every table and figure |
| `code/figures/*.pdf` | figures as included in the report |
| `report/` | LaTeX source (`main.tex`) and compiled PDF |

## Notes on scope

- **Working set.** `dijkstra.py` uses the definition of Haeupler et al. (arXiv:2311.11793v4, Sec. 4.2):
  the working set of item *x* is every item inserted from the time *x* is inserted until *x* is deleted,
  including *x*. E1 reports Σ log₂ W(x) and Σ log₂ h(x) as *cost measures*; neither is a measured run time.
- **BMSSP.** `bmssp.py` follows the control flow of the paper (including `≤` relaxations and partial
  executions), but replaces the block data structure of Lemma 3.3 by a dictionary whose `pull` sorts.
  It is used to test correctness and count operations, not to time the algorithm.
- **Testing.** Agreement with Dijkstra on 472 graphs is evidence, not a proof of correctness.

## Compiling the report

```bash
cd report
latexmk -pdf main.tex      # or: pdflatex main; bibtex main; pdflatex main; pdflatex main
```
On Overleaf: upload the files in `report/`, set `main.tex` as the main document, compiler pdfLaTeX.

## References

- R. Duan, J. Mao, X. Mao, X. Shu, L. Yin. *Breaking the Sorting Barrier for Directed Single-Source Shortest Paths.* STOC 2025. arXiv:2504.17033
- B. Haeupler, R. Hladík, V. Rozhoň, R. E. Tarjan, J. Tětek. *Universal Optimality of Dijkstra via Beyond-Worst-Case Heaps.* FOCS 2024. arXiv:2311.11793

## AI use

The code and report were developed with the assistance of Claude (Anthropic); see Section 8 and
Appendix C of the report.

## License

Code: MIT (see `LICENSE`). Report text and figures: © 2026 Zhang Qi, all rights reserved.
