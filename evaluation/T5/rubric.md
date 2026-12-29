# Track T5 & Control T5-VF Scoring Rubric (`L6` / payload key `t6`)

Track T5 (`N = 75` fixed-flank main items across `25` STRchive loci) and its paired control suite `T5-VF` (`n = 75` variable-flank `450–2,200 bp` items across the same `25` loci) share **4 atomic metrics**:

1. **`canonical_motif_acc` — Rotation- and strand-invariant motif accuracy:**
   - Canonicalizes motifs to the lexicographically smallest cyclic rotation across forward and reverse-complement strands (`canon_motif("AAAAG") == canon_motif("CTTTT") != canon_motif("AAGGG")`). Evaluates `canonical_motif` if supplied, otherwise `candidate_motifs[motif_idx]`. (`heldout_7motifs_acc` is logged separately over the `21` items with withheld motifs.)
2. **`composition_acc` — Repeat structure and interruption accuracy:**
   - Exact match on `composition` $\in \{\texttt{"pure"}, \texttt{"interrupted"}, \texttt{"compound"}\}$. For `"interrupted"` items, exact class match earns `0.5` plus up to `0.5` graded accuracy on interruption count: $0.5 + 0.5 \cdot \max\left(0,\, 1 - |\hat{k} - k| / \max(1, k)\right)$.
3. **`boundary_1motif_acc` — Primary repeat array boundary accuracy (`±1 motif`):**
   - `1.0` iff both predicted endpoints of `array_span` fall within $\pm |\text{canonical\_motif}|$ bp of ground truth (`|s_pred - s_true| <= L_motif` and `|e_pred - e_true| <= L_motif`). (`boundary_iou_f1` is also logged.)
   - *Shortcut control:* always compare fixed-flank `T5` against variable-flank `T5-VF` (`data/challenge/t5_varflank/`), which eliminates the `[1500, L - 1500]` fixed-flank coordinate shortcut.
4. **`count_dual_track` — Motif-gated dual-tolerance repeat copy accuracy:**
   - Gated on `canonical_motif_acc == 1.0`. Full credit (`1.0`) when $|\hat{c} - c| \le \max(1, \mathrm{round}(0.03 c))$; partial credit (`0.5`) when $|\hat{c} - c| \le \max(3, \mathrm{round}(0.08 c))$; `0.0` otherwise.

**Track composite:** $S_{\text{T5}} = 100 \times \frac{1}{4}\left(\texttt{canonical\_motif\_acc} + \texttt{composition\_acc} + \texttt{boundary\_1motif\_acc} + \texttt{count\_dual\_track}\right)$.
