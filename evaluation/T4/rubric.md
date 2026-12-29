# Track T4 Scoring Rubric (`L5` / payload key `t5`)

Track T4 (`N = 100`: `20` `no_xover`, `50` `xover`, `30` `double_xover` over `8`-candidate `4-kb` 1000 Genomes windows) contributes **3 atomic metrics**:

1. **`mode_and_parents_exact` (Original) vs. `T4 compatible` (Revised sensitivity):**
   - **Original (`mode_and_parents_exact`):** `1.0` iff predicted `mode` and ordered parental indices (`parent1 = rank[0]`, plus `parent2` for `xover` / `double_xover`) match the simulator history record.
   - **Revised sensitivity (`T4 compatible`):** because `38 / 100` simulated offspring admit multiple generator-permitted `(mode, parent1, parent2)` histories that produce the exact same noiseless `4,000-bp` sequence prior to noise addition, `T4 compatible` awards credit when the predicted history belongs to the noiseless equivalence class (`figure_data/tableS5_t4_recombination_compatibility_counts.csv`).
2. **`switch_bp_strict` — Tiered EBI switch-point localization (`N = 100`):**
   - Gated on `exact == 1.0` (`1.0` directly for correct `no_xover` calls). For `xover` (and averaged across `switch_bp` and `switch_bp_2` for `double_xover`), graded by base-pair distance $d$ to the true crossover EBI:
     - $d = 0 \Rightarrow 1.00$; $1 \le d \le 50 \Rightarrow 0.70$; $51 \le d \le 150 \Rightarrow 0.35$; $151 \le d \le 300 \Rightarrow 0.10$; $d > 300 \Rightarrow 0.00$.
3. **`haplotype_brier_skill` — Confidence calibration skill (`N = 100`):**
   - $\max\left(0,\, 1 - 4 \cdot (\texttt{confidence} - \texttt{exact})^2\right)$ per item, averaged over `100` items.

**Track composite:** $S_{\text{T4}} = 100 \times \frac{1}{3}\left(\texttt{mode\_and\_parents\_exact} + \texttt{switch\_bp\_strict} + \texttt{haplotype\_brier\_skill}\right)$.
