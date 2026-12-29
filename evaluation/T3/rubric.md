# Track T3 Scoring Rubric (`L3`)

Track T3 (`N = 120`: `35` `gc`, `25` `del`, `25` `dup`, `15` `inv`, `20` `none` negative controls) contributes **4 atomic metrics**:

1. **`event_macro_f1` — 5-class macro-averaged F1:**
   - Computed over the 5 structural classes `["gc", "del", "dup", "inv", "none"]` with `zero_division=0`.
   - **Strict abstain-zero invariant (`score_v1_strict.py`):** missing, truncated, or empty predictions are mapped to `"__abstain__"` rather than `"none"`, ensuring an all-abstain submission scores `0.00` instead of receiving `9.76` points of default `"none"` credit. Explicit valid `"none"` predictions continue to earn full credit on negative-control items.
2. **`event_and_donor_acc` — Joint event and donor accuracy (`N = 120`):**
   - Requires exact `event` match on `"none"` controls, and joint `(event, donor)` match on all `100` positive rearrangements.
3. **`ebi_hit_rate` — Equivalent breakpoint interval hit rate (`n = 100` positives):**
   - Evaluated strictly over the `100` positive rearrangement items (gated on `event == ev_true`):
     - Single-breakpoint events (`del`, `dup`, `inv`): `1.0` iff `left_bp` overlaps ground-truth `left_ebi` (`dist_to_ebi == 0`).
     - Dual-breakpoint micro-gene conversions (`gc`): `0.5 * (hit(left_bp, left_ebi) + hit(right_bp, right_ebi))`.
4. **`winkler_compactness` — Distance- and width-penalized interval score (`N = 120`):**
   - Rewards narrow intervals overlapping the true EBI: $\exp\left(-(w + 10 d) / 600\right)$ where $w = \max(0, \hat{e} - \hat{s})$ is interval width and $d$ is base-pair distance to the EBI (averaged across left and right junctions for `gc`; `1.0` for correct `"none"` calls).

**Track composite:** $S_{\text{T3}} = 100 \times \frac{1}{4}\left(\texttt{event\_macro\_f1} + \texttt{event\_and\_donor\_acc} + \texttt{ebi\_hit\_rate} + \texttt{winkler\_compactness}\right)$.
