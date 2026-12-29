# Track T1 Scoring Rubric (`L1`)

Track T1 (`N = 160`: `100` `t1a` + `60` `t1b`) contributes **4 atomic metrics** averaged with equal weight (`25%` each) in `Equal-Mean`:

1. **`t1a_gini` — Clipped Gini discrimination (`n = 100`):**
   - Compute exact Mann–Whitney AUROC over `50` positive paralog pairs (`y = 1`) and `50` negative controls (`y = 0`; `25` partial chimeras + `25` `24-bp` block-shuffled decoys), defaulting missing predictions to `p = 0.5`.
   - $\mathrm{Gini}_{\text{clipped}} = \max(0,\, 2 \cdot \mathrm{AUROC} - 1) \in [0, 1]$. (`t1a_auroc` is recorded as a diagnostic auxiliary field.)
2. **`t1a_brier_skill` — Clipped Brier skill score (`n = 100`):**
   - $\mathrm{BS} = \frac{1}{100}\sum_{i=1}^{100} (p_i - y_i)^2$, scaled against the uninformative `p = 0.5` baseline (`0.25`):
   - $\mathrm{BrierSkill} = \max(0,\, 1 - 4 \cdot \mathrm{BS}) \in [0, 1]$.
3. **`t1b_group_f1` — Strict cluster-level F1 (`n = 60`):**
   - Greedy one-to-one matching between predicted interval groups and ground-truth family clusters using multi-interval union IoU (`multi_iou >= 0.85`).
   - Per-item $\mathrm{F1} = \frac{2 \cdot \text{matched}}{|\mathcal{G}_{\text{pred}}| + |\mathcal{G}_{\text{true}}|}$, averaged over all `60` items.
4. **`t1b_ari` — Clipped Adjusted Rand Index (`n = 60`):**
   - Evaluates partition agreement over the `8` exact segment intervals in each `t1b` window; unmapped segments receive distinct singleton labels so omissions earn no spurious clustering agreement.
   - $\mathrm{ARI}_{\text{clipped}} = \max(0,\, \mathrm{ARI}(y_{\text{true}}, y_{\text{pred}}))$, averaged over `60` items.

**Track composite:** $S_{\text{T1}} = 100 \times \frac{1}{4}\left(\texttt{t1a\_gini} + \texttt{t1a\_brier\_skill} + \texttt{t1b\_group\_f1} + \texttt{t1b\_ari}\right)$.
