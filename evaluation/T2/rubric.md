# Track T2 Scoring Rubric (`L2`)

Track T2 (`N = 100`, balanced across $\mathrm{CN} \in \{3, 4, 5, 6\}$ with `25` items per bin; `450` true copies) contributes **3 atomic metrics**:

1. **`count_macro_exact` — Copy-number macro exact accuracy:**
   - Exact integer match $\mathbb{I}[\hat{c}_i = c_i]$ averaged within each CN bin (`3`, `4`, `5`, `6+`) and macro-averaged across the 4 bins. Truncated partial-copy decoys (`46%–56%` query length) are excluded from ground-truth `count`.
2. **`boundary_edge_graded` (Original) vs. `T2 exact` (Revised sensitivity):**
   - **Original (`boundary_edge_graded`):** greedy one-to-one matching of predicted `[start, end]` intervals to true copy spans requiring $\mathrm{IoU} \ge 0.5$; matched pairs receive $\exp(-\bar{e} / 80)$ where $\bar{e} = \frac{1}{2}(|\hat{s} - s| + |\hat{e} - e|)$, divided by $\max(|\mathcal{C}_{\text{true}}|, |\mathcal{C}_{\text{pred}}|, 1)$.
   - **Revised sensitivity (`T2 exact`, `0-bp` all-copy window recovery):** replaces `boundary_edge_graded` with the fraction of windows in which $|\mathcal{C}_{\text{pred}}| = |\mathcal{C}_{\text{true}}|$ and every copy matches at `0-bp` endpoint tolerance ($\max(|\hat{s}-s|, |\hat{e}-e|) = 0$ under greedy $\mathrm{IoU} \ge 0.5$). The full `0, 1, 2, 5, 10, 20, 40, 80 bp` sweep is reported in Figure 2 and Table 8.
3. **`psv_f1` — Paralogous sequence variant F1 (`±2 bp`):**
   - One-to-one greedy matching between predicted and ground-truth PSV calls within `|pos_pred - pos_true| <= 2` bp in query coordinates with at least `2` concordant nucleotide alleles. Empty `alleles: []` entries are flagged and rejected by `score_v1_strict.py`.

**Track composite:** $S_{\text{T2}} = 100 \times \frac{1}{3}\left(\texttt{count\_macro\_exact} + \texttt{boundary} + \texttt{psv\_f1}\right)$.
