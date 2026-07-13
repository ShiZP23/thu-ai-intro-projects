# Connect Four AI with Alpha-Beta Pruning

This project implements an adversarial-search agent for a generalized Connect Four environment with variable board sizes and one forbidden cell.

## Strategy

- Minimax search with alpha-beta pruning.
- Dynamic search depth based on board area.
- Center-first move ordering to increase pruning efficiency.
- A symmetric heuristic for four-in-a-row, open triples, open pairs, and center control.
- Immediate win and threat detection, plus a legal-move fallback.

## Evaluation

The final strategy was evaluated against 50 platform agents in two games per opponent:

- Wins: **74**
- Losses: **26**
- Draws: **0**
- Invalid moves, timeouts, or crashes: **0**

The depth study produced 62, 72, 74, and 68 wins for progressively deeper search settings, showing the trade-off between look-ahead and the three-second decision budget.

## Build Check

The online-judge harness loads the exported `getPoint` and `clearPoint` functions. To compile the strategy and judge helpers locally:

```bash
make
```

Course-provided competition binaries and batch-evaluation infrastructure are intentionally excluded.
