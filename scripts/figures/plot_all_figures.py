"""Codar-DNA-Bench | Rebuild the six manuscript figures from frozen records and CSVs."""
import json, re


import csv
import os
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = (ROOT_DIR / "figure_data") if (ROOT_DIR / "figure_data").is_dir() else (ROOT_DIR / "data")
OUT_DIR = Path(os.environ.get("CODAR_FIG_OUTDIR", str(ROOT_DIR / "figures")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
C_ALGO, C_ASTRA, C_DNA, C_LLM, C_LORA = ("#2B6E7E", "#2D5B88", "#C86D3B", "#6E7F91", "#8C3B2B")
C_POS, C_NEG, C_NEU = ("#2A7B5C", "#B84A39", "#64748B")
Q19 = ("#DCEEF2", "#A9D6E5", "#61A5C2", "#2C7DA0", "#01497C")
Q16 = ("#E8EEF2", "#C7D6E2", "#94AFC4", "#5B7E99", "#2F4F6B")

def apply_rc_params(_name: str) -> None:
    plt.rcParams.update({"font.size": 8.0, "axes.labelsize": 7.8, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2})

def get_figsize(_name: str, columns: str = "double", height_mm: float = 90.0) -> tuple[float, float]:
    w_mm = 174.0 if columns == "double" else 84.0
    return (w_mm / 25.4, height_mm / 25.4)

def panel_labels(n: int, case: str = "lower") -> list[str]:
    chars = "abcdefghijklmnopqrstuvwxyz"
    return [chars[i] if case == "lower" else chars[i].upper() for i in range(n)]

HEAT_CMAP = LinearSegmentedColormap.from_list(
    "quint19_seq", ["#F7FBFC", "#D4EEF3", "#8FD0DE", "#4692A6", "#185363"]
)


def read_csv_rows(filename: str) -> list[dict[str, str]]:
    with open(DATA_DIR / filename, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def style_data_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.7)
    ax.spines["bottom"].set_linewidth(0.7)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(direction="out", length=2.8, width=0.7, colors="#1E293B")
    ax.grid(False)


plt.rcParams.update({'font.family':'DejaVu Sans','hatch.linewidth':0.42,'legend.frameon':False,'legend.handlelength':1.3,'legend.handletextpad':0.45,'legend.columnspacing':0.9,'legend.borderpad':0.15})

def panel(fig, *labels):
    for n,(x,y) in enumerate(labels):fig.text(x,y,'abcdef'[n],va='top',weight='bold',size=10,color='#0F172A')

def export(fig,n):
    fig.canvas.draw()
    for ax in fig.axes:
        for line in ax.lines:
            if line.get_transform()!=ax.transData:continue
            for a,lim in zip(line.get_xydata().T,[ax.get_xlim(),ax.get_ylim()]):
                assert np.all(np.isfinite(a)) and np.all(np.array(a)>=min(lim)-1e-8) and np.all(np.array(a)<=max(lim)+1e-8),(n,lim,a)
        for c in ax.collections:
            if isinstance(c,matplotlib.collections.PathCollection):
                for x,y in c.get_offsets():assert ax.viewLim.contains(x,y),(n,x,y)
    # Frozen data keys 1–6 map to manuscript Figures 2–7. Figure 1 is a TikZ schematic.
    fig.savefig(OUT_DIR/f'Figure{n+1}.pdf',metadata={'CreationDate':None})
    fig.savefig(OUT_DIR/f'Figure{n+1}.svg',metadata={'Date':None})
    if os.environ.get('PREVIEW'):fig.savefig(OUT_DIR/f'Figure{n+1}.png',dpi=300)
    plt.close(fig)

def example(key):
    path=ROOT_DIR/'benchmark_release/data/test'
    def get(name):
        with open(path/(name+'.jsonl')) as f:return next(x for x in map(json.loads,f) if x['item_id']==key)
    item=get('items'); seq=next(''.join(r.split()[1:]) for r in (path/'seqs.fa').read_text().split('>') if r and r.split()[0]==item['seq_id'])
    return seq,item['payload'],get('answers')['truth']

def make_fig1() -> None:
    apply_rc_params("genome_biology")
    fig = plt.figure(figsize=get_figsize("genome_biology", columns="double", height_mm=120.0))
    gs = GridSpec(2, 2, figure=fig, left=0.195, right=0.975, top=0.91, bottom=0.10,
                  width_ratios=[1.06, 1.06], height_ratios=[1.28, 0.84], wspace=0.48, hspace=0.52)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    panel(fig,(.012,.98),(.52,.98),(.012,.405),(.52,.405))
    rows_a = read_csv_rows("fig1_t2_copy_psv.csv")
    style_data_axes(ax_a)
    ya = np.arange(len(rows_a))[::-1]
    p_map = {"algorithm": C_ALGO, "Astra": C_ASTRA, "dna_lm": C_DNA, "other_llm": C_LLM}
    for y, r in zip(ya, rows_a):
        c1, c2 = float(r["exact_cn_macro"]), float(r["psv_f1"])
        col = p_map[r["paradigm"]]
        ax_a.plot([c2, c1], [y, y], color=col, lw=1.4, zorder=2)
        ax_a.scatter([c1],[y],s=37,fc='white',ec=col,lw=1,zorder=3)
        ax_a.scatter([c2],[y],s=10,fc=col,ec='none',zorder=4)
        if abs(c2-c1)<.02:ax_a.text(.105,y,f'{c1:.3f} / {c2:.3f}',va='center',fontsize=7)
    ax_a.scatter([], [], facecolor="white", edgecolor="#1E293B", s=24, lw=1.2, label="Copy count acc.")
    ax_a.scatter([], [], facecolor="#1E293B", edgecolor="#1E293B", s=11, label="PSV F1 (±2 bp)")
    ax_a.legend(loc="lower right", frameon=False, fontsize=7.0, handletextpad=0.3)
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([r["system"] for r in rows_a], fontsize=7.0)
    ax_a.set_xlim(-0.05, 1.08)
    ax_a.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_xlabel("T2 component score (100 items)", fontsize=7.3)

    style_data_axes(ax_b)
    metrics_b = ["Exact CN acc.", "Exp. edge (80 bp)", "PSV F1 (±2 bp)", "Exact all-copy", "Original T2", "Strict-bounds T2"]
    def metrics(r):return [float(r[k])*scale for k,scale in zip(['exact_cn_macro','exp_edge_score','psv_f1','exact_all_copy_pct','t2_orig','t2_strict'],[100,100,100,1,1,1])]
    v_align,v_astra=map(metrics,rows_a[:2])
    yb = np.arange(len(metrics_b))[::-1] * 1.15
    bh = 0.38
    ax_b.barh(yb + bh / 2, v_align, height=bh, color=C_ALGO, label="Alignment")
    ax_b.barh(yb - bh / 2, v_astra, height=bh, color=C_ASTRA, hatch="///",edgecolor="white",lw=0, label="GPT-6.3-Astra")
    for yi, va, vg in zip(yb, v_align, v_astra):
        ax_b.text(va + 1.8, yi + bh / 2, f"{va:.1f}", va="center", ha="left", fontsize=7.0, color=C_ALGO)
        ax_b.text(vg + 1.8, yi - bh / 2, f"{vg:.1f}", va="center", ha="left", fontsize=7.0,
                  color=C_NEG if vg < 70 else C_ASTRA, fontweight="bold" if vg < 70 else "normal")
    ax_b.axhline((yb[3] + yb[4]) / 2, color="#94A3B8", lw=0.7, ls="--")
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(metrics_b, fontsize=7.0)
    ax_b.set_xlim(0, 120)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel("Percentage or T2 score (0–100)", fontsize=7.3)
    ax_b.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, frameon=False, fontsize=7.0)

    rows_c = read_csv_rows("fig1_t2_item_0034_psv.csv")
    style_data_axes(ax_c)
    ax_c.axvspan(27.0, 35.0, color="#FEF3C7", alpha=0.65, zorder=0)
    ax_c.hlines([1.0, 0.0], 0, 110, colors=["#CBD5E1", "#CBD5E1"], lw=1.8, zorder=1)
    for r in rows_c:
        yv = 1.0 if r["series"].startswith("Reference") else 0.0
        xp = float(r["query_pos_bp"])
        st = r["status"]
        col = (C_ALGO if yv == 1.0 else C_ASTRA) if st == "match" else (C_NEG if st == "false_pos" else "#D97706")
        mk = "o" if st == "match" else ("^" if st == "false_pos" else "X")
        if st=='match':ax_c.scatter([xp],[yv],color=col,s=20,zorder=4)
        else:
            # Both markers are anchored to their actual positions; only labels fan out.
            ax_c.vlines(xp,-.09,.09,color=col,lw=.95,zorder=5)
            ax_c.annotate('30: FP' if xp==30 else '31: error',xy=(xp,.08 if xp==30 else -.08),xytext=(xp+10,.38 if xp==30 else -.39),ha='center',va='center',fontsize=7,color=col,arrowprops=dict(arrowstyle='-',color=col,lw=.7))
    for xp in (8,31,74,101):ax_c.text(xp,1.23,str(xp),ha='center',fontsize=7)
    ax_c.set_yticks([0.0, 1.0])
    ax_c.set_yticklabels(["GPT-6.3-Astra\n(CN = 3)", "Reference\n(T2-0034)"], fontsize=7.0)
    ax_c.set_xlim(-3, 115)
    ax_c.set_ylim(-0.75, 1.72)
    ax_c.set_xticks([0, 25, 50, 75, 100])
    ax_c.set_xlabel("Query coordinate in T2-0034 (bp)", fontsize=7.2)

    style_data_axes(ax_d)
    seq,payload,truth=example('L2-0034'); positions=range(27,35)
    copies=[seq[a:b] for a,b in truth['t2']['copies']];copies[0]=copies[0].translate(str.maketrans('ACGT','TGCA'))[::-1]
    seq_rows=list(zip(['Copy 1 (−)','Copy 2 (query)','Copy 3 (+)'],[c[27:35] for c in copies]))+[('Astra JSON','')]
    ax_d.axvspan(29.55, 30.45, color="#FEE2E2", alpha=0.85, zorder=0)
    ax_d.axvspan(30.55, 31.45, color="#FEF3C7", alpha=0.85, zorder=0)

    yd = [3.0, 2.1, 1.2, 0.15]
    for r_idx in range(3):
        _, s_str = seq_rows[r_idx]
        for x_pos, base in zip(positions, s_str):
            is_var = (x_pos == 31 and r_idx == 2)
            col_b = C_ALGO if is_var else ("#0F172A" if x_pos in (30, 31) else "#64748B")
            ax_d.text(x_pos, yd[r_idx], base, ha="center", va="center",
                      fontsize=7.0, fontweight="bold" if x_pos in (30, 31) else "normal", color=col_b)

    ax_d.text(30.32,.1,'30: A/G (FP)\nRef. G/G/G',va='center',ha='right',color=C_NEG,fontsize=7)
    ax_d.text(30.68,.1,'31: G/T\nRef. A/T',va='center',color='#98400A',fontsize=7)
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([r[0] for r in seq_rows], fontsize=7.0)
    ax_d.set_xlim(26.4, 34.6)
    ax_d.set_ylim(-0.55, 3.60)
    ax_d.set_xticks(positions)
    ax_d.set_xticklabels([str(p) for p in positions], fontsize=7.0)
    ax_d.set_xlabel("Zoomed T2-0034 bases (pos 27–34)", fontsize=7.2)
    export(fig,1)

def make_fig2() -> None:
    apply_rc_params("genome_biology")
    fig = plt.figure(figsize=get_figsize("genome_biology", columns="double", height_mm=153.0))
    gs = GridSpec(2, 2, figure=fig, left=0.188, right=0.975, top=0.90, bottom=0.09,
                  width_ratios=[1.14, 0.98], height_ratios=[1.10, 0.96], wspace=0.33, hspace=0.64)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    panel(fig,(.012,.985),(.54,.985),(.012,.493),(.54,.493))
    rows_a = read_csv_rows("fig2_t2_six_arms.csv")
    style_data_axes(ax_a)
    labels_a=['A  Reference + NW','B  Alignment + NW','C1  Astra JSON','C2  Slice (no NW)','C3  Slice + NW','D  HW ±30 + NW']
    bnds = [float(r["exact_bounds_pct"]) for r in rows_a]
    f1_0 = [float(r["psv_f1_exact0"]) * 100.0 for r in rows_a]
    ya = np.arange(len(rows_a))[::-1] * 1.18
    bh = 0.38
    ax_a.barh(ya + bh / 2, bnds, height=bh, color=Q19[2], label="Exact bounds")
    ax_a.barh(ya - bh / 2, f1_0, height=bh, color=C_ASTRA, label="PSV F1 (0 bp)")

    for yi, vb, vf, r in zip(ya, bnds, f1_0, rows_a):
        aid = r["arm_id"]
        fp0 = int(r["fp_exact0"])
        col_b = C_POS if aid == "D" else (C_NEG if aid in ("C1", "C2", "C3") else "#1E293B")
        col_f = C_NEG if aid in ("C1", "C2") else (C_POS if aid in ("C3", "D") else C_ASTRA)
        ax_a.text(vb + 1.8, yi + bh / 2, f"{vb:.0f}%", va="center", ha="left",
                  fontsize=7.0, color=col_b, fontweight="bold" if aid in ("C3", "D") else "normal")
        ax_a.text(vf + 1.8, yi - bh / 2, f"{vf:.2f} ({fp0:,} FP)", va="center", ha="left",
                  fontsize=7.0, color=col_f, fontweight="bold" if aid in ("C1", "C3", "D") else "normal")

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(labels_a, fontsize=7.0)
    ax_a.set_xlim(0, 158)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.set_xlabel("Exact windows (%) or F1 × 100", fontsize=7.0)
    ax_a.legend(loc="lower left", bbox_to_anchor=(-0.08, 1.01), ncol=2, frameon=False,
                fontsize=7.0, columnspacing=0.6, handlelength=1.0)

    # Panel b: Arm E synthetic coordinate-shift curve across all Delta in {0, 1, 2, 5, 10, 20, 40} bp
    rows_b = read_csv_rows("fig2_t2_shift_curve.csv")
    style_data_axes(ax_b)
    sh_all = [float(r["shift_bp"]) for r in rows_b]
    nw_f1 = [float(r["nw_psv_f1_exact0"]) * 100.0 for r in rows_b]
    fr_f1 = [float(r["direct_frame_f1_exact0"]) * 100.0 for r in rows_b]

    ax_b.plot(sh_all,nw_f1,'o-',ms=3.2,lw=1.2,color=C_ALGO,label='Secondary NW')
    ax_b.plot(sh_all,fr_f1,'s--',ms=2.5,mfc='none',lw=.95,color=C_NEG,label='Direct slice')
    ax_b.axhline(f1_0[2],color=C_ASTRA,lw=.9,ls=':')
    ax_b.text(40,73,'Astra JSON: 68.90 (1,239 FP)',ha='right',color=C_ASTRA,fontsize=7)
    ax_b.text(22,40,'Shift (bp)      NW      Slice\n'+'\n'.join(f'{int(x):>5}     {a:6.2f}    {b:6.2f}' for x,a,b in zip(sh_all[:3],nw_f1,fr_f1)),ha='center',va='center',family='DejaVu Sans Mono',fontsize=7,linespacing=1.28)
    ax_b.set_xlim(-1.5, 42)
    ax_b.set_ylim(0, 106)
    ax_b.set_xticks([0, 5, 10, 20, 40])
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_xlabel("Synthetic shift Δ (bp, linear scale)", fontsize=7.0)
    ax_b.set_ylabel("PSV F1 at 0 bp × 100", fontsize=7.1)
    ax_b.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, frameon=False, fontsize=7.0)

    # Panel c (NEW!): Boundary Tolerance Sensitivity (k = 0, 1, 2, 5, 10, 20, 40, 80 bp): All-copy & Per-copy recovery
    rows_t = read_csv_rows("fig2_t2_tolerance_sensitivity.csv")
    style_data_axes(ax_c)
    xk = np.arange(len(rows_t))
    k_lbls = [r["tol_bp"] for r in rows_t]
    alg_ac = [float(r["alg_allcopy_pct"]) for r in rows_t]
    alg_pc = [float(r["alg_percopy_pct"]) for r in rows_t]
    ast_ac = [float(r["astra_allcopy_pct"]) for r in rows_t]
    ast_pc = [float(r["astra_percopy_pct"]) for r in rows_t]

    ax_c.plot(xk, alg_ac, marker="o", ms=3.8, lw=1.6, color=C_ALGO, label="Alg. all-copy")
    ax_c.plot(xk, alg_pc, marker="o", ms=5.8,mfc="none", lw=1.1, ls="--", color=C_ALGO, alpha=0.8, label="Alg. per-copy")
    ax_c.plot(xk, ast_ac, marker="s", ms=3.8, lw=1.6, color=C_ASTRA, label="Astra all-copy")
    ax_c.plot(xk, ast_pc, marker="s", ms=5.8,mfc="none", lw=1.1, ls="--", color=C_ASTRA, alpha=0.8, label="Astra per-copy")
    ax_c.text(2.45,33,'0 bp: pooled copies\nAlg. '+rows_t[0]['alg_percopy_pooled450_pct']+'%\nAstra '+rows_t[0]['astra_percopy_pooled450_pct']+'%',va='top',size=7)
    ax_c.set_xticks(xk)
    ax_c.set_xticklabels(k_lbls, fontsize=7.0)
    ax_c.set_xlim(-0.3, len(xk) - 0.65)
    ax_c.set_ylim(-4, 108)
    ax_c.set_yticks([0, 25, 50, 75, 100])
    ax_c.set_xlabel("Tolerance k (bp, discrete)", fontsize=7.0)
    ax_c.set_ylabel("Boundary recovery (%)", fontsize=7.1)
    ax_c.legend(loc="lower left", bbox_to_anchor=(-0.30, 1.035), ncol=2, frameon=False,
                fontsize=7.0, columnspacing=0.55, handlelength=1.1)

    # Panel d (NEW!): Induced Composite Gap Delta(k) = Astra(k) - Algorithms(k) with 95% Bootstrap CI Ribbon!
    style_data_axes(ax_d)
    d_ac = np.array([float(r["delta_all5_ac"]) for r in rows_t])
    lo_ac = np.array([float(r["ci182_lo_ac"]) for r in rows_t])
    hi_ac = np.array([float(r["ci182_hi_ac"]) for r in rows_t])
    d_pc = np.array([float(r["delta_all5_pc"]) for r in rows_t])
    d_t14 = np.array([float(r["delta_t1t4_ac"]) for r in rows_t])

    ax_d.axhline(0.0, color=C_NEU, lw=0.85, ls="--", zorder=1)
    ax_d.fill_between(xk, lo_ac, hi_ac, color=C_NEG, alpha=0.16, zorder=1)
    ax_d.plot(xk, d_ac, marker="o", ms=3.8, lw=1.6, color=C_NEG, label="All-5 (all-copy, 95% CI)")
    ax_d.plot(xk, d_pc, marker="d", ms=4.5, mfc="none", lw=1.3, ls="--", color="#D97706", label="All-5 (per-copy, item mean)")
    ax_d.plot(xk, d_t14, marker="s", ms=3.5, lw=1.4, color=C_ASTRA, label="T1–T4 (all-copy)")

    ax_d.text(.0,-7.7,'All-5 (2 bp): p = 0.0068',size=7,color=C_NEG)
    ax_d.text(3.45,-5.15,'T1–T4 (5 bp)\np = 0.0025',va='top',size=7,color=C_ASTRA)
    ax_d.set_xticks(xk)
    ax_d.set_xticklabels(k_lbls, fontsize=7.0)
    ax_d.set_xlim(-0.3, len(xk) - 0.65)
    ax_d.set_ylim(-9.4, 3.2)
    ax_d.set_yticks([-8, -6, -4, -2, 0, 2])
    ax_d.set_xlabel("Tolerance k (bp, discrete)", fontsize=7.0)
    ax_d.set_ylabel("Astra minus Alg. (pts)", fontsize=7.1)
    ax_d.legend(loc="lower left", bbox_to_anchor=(-0.04, 1.01), ncol=1, frameon=False,
                fontsize=7.0, handlelength=1.1, labelspacing=0.22)
    export(fig,2)

def make_fig3() -> None:
    apply_rc_params("genome_biology")
    fig = plt.figure(figsize=get_figsize("genome_biology", columns="double", height_mm=127.0))
    gs = GridSpec(2, 2, figure=fig, left=0.18, right=0.975, top=0.90, bottom=0.10,
                  width_ratios=[1.0, 1.10], height_ratios=[1.25, 0.82], wspace=0.67, hspace=0.54)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])
    panel(fig,(.012,.981),(.49,.981),(.012,.404))
    rows_a = read_csv_rows("fig3_t5_flank_audit.csv")
    style_data_axes(ax_a)
    names_a = [r["method"] for r in rows_a]
    fixed_v = [float(r["fixed_ends_pct"]) for r in rows_a]
    var_v = [float(r["var_ends_pct"]) for r in rows_a]
    ya = np.arange(len(rows_a))[::-1] * 1.15
    bh = 0.38
    ax_a.barh(ya + bh / 2, fixed_v, height=bh, color=Q19[2], label="Fixed")
    ax_a.barh(ya - bh / 2, var_v, height=bh, color=Q19[4], label="Variable")
    for yi, vf, vv in zip(ya, fixed_v, var_v):
        ax_a.text(vf + 1.8, yi + bh / 2, f"{vf:.1f}%", va="center", ha="left", fontsize=7.0, color="#1E293B")
        ax_a.text(vv + 1.8, yi - bh / 2, f"{vv:.1f}%", va="center", ha="left", fontsize=7.0,
                  color=C_NEG if (vf > 50 and vv == 0) else "#0F172A",
                  fontweight="bold" if (vf > 50 and vv == 0) else "normal")
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(names_a, fontsize=7.0)
    ax_a.set_xlim(0, 110)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.set_xlabel("Both ends within 1 motif (%)", fontsize=7.3)
    ax_a.legend(loc="lower left", bbox_to_anchor=(-0.05, 1.01), ncol=2, frameon=False, fontsize=7.0, columnspacing=0.65)

    rows_b = read_csv_rows("fig3_t5_repeat_classes.csv")
    style_data_axes(ax_b)
    labels_b = [f"{r['array_class']}: {r['metric'].lower().replace('primary count','count')}" for r in rows_b]
    dp_v = [float(r["cyclic_dp"]) for r in rows_b]
    as_v = [float(r["gpt_6_3_astra"]) for r in rows_b]
    yb = np.arange(len(rows_b))[::-1]
    bh = 0.35
    ax_b.barh(yb + bh / 2, dp_v, height=bh, color=C_ALGO, label="Cyclic DP")
    ax_b.barh(yb - bh / 2, as_v, height=bh, color=C_ASTRA, hatch="///",edgecolor="white",lw=0,label="GPT-6.3-Astra")
    for y, vd, vg in zip(yb, dp_v, as_v):
        ax_b.text(vd + 0.02, y + bh / 2, f"{vd:.3f}", va="center", ha="left", fontsize=7.0, color=C_ALGO)
        ax_b.text(vg + 0.02, y - bh / 2, f"{vg:.3f}", va="center", ha="left", fontsize=7.0,
                  color=C_NEG if vg < 0.1 else C_ASTRA, fontweight="bold" if vg < 0.1 else "normal")
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(labels_b, fontsize=7.0)
    ax_b.set_xlim(0, 1.18)
    ax_b.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.set_xlabel("Mean score within class", fontsize=7.3)
    ax_b.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, frameon=False, fontsize=7.0)

    rows_c = read_csv_rows("fig3_t5_item_0002_aff2.csv")
    style_data_axes(ax_c)
    yc = np.arange(len(rows_c))[::-1]
    c_list = ["#0F172A", C_ALGO, C_ASTRA, C_DNA]
    start,join,stop=[int(rows_c[0][k]) for k in ('start','primary_end','end')]
    for x in (start,join,stop):ax_c.vlines(x,-.35,3.15,color='#94A3B8' if x!=join else '#AD5600',lw=.8,ls='--')
    for y,r,col in zip(yc,rows_c,c_list):
        s,e,cn=int(r['start']),int(r['end']),r['reported_cn']
        for x1,x2,color in ([(s,join,col),(join,e,'#D97706')] if y==3 else [(s,e,col)]):
            ax_c.plot([x1,x2],[y,y],lw=3.5,color=color,marker='|',ms=8,mew=1.5,solid_capstyle='butt')
        note=['98 bp into left flank','consistent with span','primary count','junction: 1713'][y]
        ax_c.text(1770,y,f'[{s}, {e})   CN {cn}   ·   {note}',va='center',size=7,color=col)
    ax_c.text(1608,3.34,'CCG motif (210 bp)',ha='center',size=7)
    ax_c.text(1726,3.34,'TCG (26 bp)',ha='center',size=7,color='#98400A')
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([r["label"] for r in rows_c], fontsize=7.0)
    ax_c.set_xlim(1390, 2100)
    ax_c.set_ylim(-0.55, 3.85)
    ax_c.set_xticks([1405, 1503, 1600, 1739, 1900, 2050])
    ax_c.set_xlabel("AFF2 · T5-0002  |  Zero-based coordinate (bp); half-open spans", fontsize=7.3)
    export(fig,3)

def make_fig4() -> None:
    apply_rc_params("genome_biology")
    fig = plt.figure(figsize=get_figsize("genome_biology", columns="double", height_mm=136.0))
    gs = GridSpec(2, 2, figure=fig, left=0.135, right=0.975, top=0.83, bottom=0.10,
                  width_ratios=[0.98, 1.14], height_ratios=[1.16, 0.86], wspace=0.45, hspace=0.7)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])
    panel(fig,(.012,.985),(.495,.985),(.012,.42))
    rows_a = read_csv_rows("fig4_t4_modes.csv")
    style_data_axes(ax_a)
    yr = np.array([2, 1, 0])
    s0 = np.array([int(r["pred0_true_nonrecomb"]) for r in rows_a])
    seqv = np.array([int(r["pred0_intact_equiv"]) for r in rows_a])
    smiss = np.array([int(r["pred0_identifiable_miss"]) for r in rows_a])
    sp1 = np.array([int(r["pred1"]) for r in rows_a])
    sp2 = np.array([int(r["pred2"]) for r in rows_a])

    bh = 0.54
    ax_a.barh(yr, s0, height=bh, color=C_ALGO, label="0: non-recombinant")
    ax_a.barh(yr, seqv, left=s0, height=bh, color=Q16[1], edgecolor=C_ALGO, hatch="///", lw=0.6,
              label="0: intact match")
    ax_a.barh(yr, smiss, left=s0 + seqv, height=bh, color="#D98880", label="0: other miss")
    ax_a.barh(yr, sp1, left=s0 + seqv + smiss, height=bh, color="#E6B86A", label="1 switch")
    ax_a.barh(yr, sp2, left=s0 + seqv + smiss + sp1, height=bh, color=Q16[4],edgecolor="white",lw=0,hatch="..", label="2 switches")

    base=np.zeros(3)
    for i,block in enumerate([s0,seqv,smiss,sp1,sp2]):
        for y,a,v in zip(yr,base,block):
            if v:ax_a.text(a+v/2,y,str(v),va='center',ha='center',weight='bold',size=7,color='white' if i in (0,4) else '#0F172A',bbox=dict(facecolor=[C_ALGO,Q16[1],'#D98880','#E6B86A',Q16[4]][i],edgecolor='none',pad=.5))
        base+=block
    ax_a.set_yticks(yr)
    ax_a.set_yticklabels(["0 crossovers\n(n = 20)", "1 crossover\n(n = 50)", "2 crossovers\n(n = 30)"], fontsize=7.0)
    ax_a.set_xlim(0, 54)
    ax_a.set_ylim(-0.5, 2.55)
    ax_a.set_xlabel("Offspring items by Li–Stephens call", fontsize=7.3)
    ax_a.legend(loc="lower left", bbox_to_anchor=(-0.06, 1.03), ncol=2, frameon=False,
                fontsize=7.0, columnspacing=0.6, handlelength=1.05)

    rows_b = read_csv_rows("fig4_t4_compatibility.csv")
    style_data_axes(ax_b)
    yb = np.arange(len(rows_b))[::-1] * 1.15
    v_orig = [float(r["t4_orig_score"]) for r in rows_b]
    v_comp = [float(r["t4_compat_score"]) for r in rows_b]
    bh = 0.38
    ax_b.barh(yb + bh / 2, v_orig, height=bh, color="#94A3B8", label="Simulator")
    ax_b.barh(yb - bh / 2, v_comp, height=bh, color=C_ALGO, label="Compatible")
    for yi, vo, vc in zip(yb, v_orig, v_comp):
        ax_b.text(vc + 1.4, yi - bh / 2, f"{vc:.1f} (+{vc - vo:.1f})", va="center", ha="left",
                  fontsize=7.0, color=C_ALGO, fontweight="bold")
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r["system"] for r in rows_b], fontsize=7.0)
    ax_b.set_xlim(0, 116)
    ax_b.set_xticks([0, 20, 40, 60, 80, 100])
    ax_b.set_xlabel("T4 task score (0–100)", fontsize=7.3)
    ax_b.legend(loc="lower left", bbox_to_anchor=(0.0, 1.03), ncol=2, frameon=False, fontsize=7.0)

    style_data_axes(ax_c)
    s,p,t=example('L5-0002');h=[s[a:b] for a,b in p['t5']['candidates']]
    snp,=[j for j,(a,b) in enumerate(zip(*h[:2])) if a!=b];lo,hi=t['t5']['switch_ebi'];assert snp==hi
    child=h[0][:snp]+h[1][snp:];assert child==h[1]
    ax_c.axvspan(lo,hi,color='#E0F2FE')
    ax_c.plot([0,snp,snp,len(child)],[0,0,1,1],color=C_ALGO,lw=1.7,label='H0 vs H1')
    ax_c.plot([0,len(child)],[0,0],ls='--',color=C_ASTRA,lw=1.5,label='Pre-noise child vs H1')
    ax_c.scatter([snp],[1],s=22,color=C_NEG,zorder=5)
    ax_c.text(hi/2,.55,'Switch EBI\n[0, 1048]',ha='center',va='center',size=7.5,weight='bold')
    ax_c.text(snp+60,1.16,'Sole SNP at 1048  ·  generator cut c = 1048',size=7.5,color=C_NEG,weight='bold')
    def local(a):return a[snp-3:snp]+' ['+a[snp]+'] '+a[snp+1:snp+4]
    ax_c.text(2460,.5,'1045–1051    H0   '+local(h[0])+'\n             H1   '+local(h[1])+'\nPre-noise child   '+local(child),ha='center',va='center',size=7.5,family='DejaVu Sans Mono',linespacing=1.22)
    ax_c.set(xlim=(0,4040),ylim=(-.24,1.55),xticks=[0,500,1048,2000,3000,4000],yticks=[0,1],ylabel='Cumulative differences',xlabel='T4-0002  |  Zero-based coordinate (bp)')
    ax_c.legend(loc='lower left',bbox_to_anchor=(0,1.015),ncol=2,fontsize=7)
    export(fig,4)

def make_fig5() -> None:
    apply_rc_params("genome_biology")
    fig = plt.figure(figsize=get_figsize("genome_biology", columns="double", height_mm=154.0))
    gs = GridSpec(2, 2, figure=fig, left=0.224, right=0.975, top=0.89, bottom=0.09,
                  width_ratios=[1.16, 1.02], height_ratios=[1.02, 1.08], wspace=0.60, hspace=0.53)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])
    panel(fig,(.012,.985),(.565,.985),(.565,.477))
    rows_a = read_csv_rows("fig5_all17_orig_vs_audited.csv")
    labels_a, mat = [], []
    for r in rows_a:
        vn, tn = int(r["valid_n"]), int(r["total_n"])
        nm = r["system"] if r["paradigm"] in ("algorithm", "dna_lm") else f"{r['system']} ({vn})"
        labels_a.append(nm.replace("DeepSeek-V4.1-1214","DS Flash-1214").replace("DeepSeek-V4.1-Flash","DS Flash"))
        mat.append([
            float(r["orig_all5"]), float(r["audited_all5"]),
            float(r["t1"]), float(r["t2_strict"]), float(r["t3"]), float(r["t4_compat"]), float(r["t5"]),
        ])
    scores = np.array(mat)
    cols = ["Orig.", "Rev.", "T1", "T2\nexact", "T3", "T4\ncomp.", "T5"]

    assert scores.shape==(16,7) and 0<=scores.min()<=scores.max()<=100
    ax_a.pcolormesh(np.arange(8)-.5,np.arange(17)-.5,scores,cmap=HEAT_CMAP,vmin=0,vmax=100,linewidth=0)
    ax_a.set_ylim(15.5,-.5)
    ax_a.set_xticks(np.arange(len(cols)))
    ax_a.set_xticklabels(cols, fontsize=7.0, fontweight="bold")
    ax_a.xaxis.tick_top()
    ax_a.set_yticks(np.arange(len(labels_a)))
    ax_a.set_yticklabels(labels_a, fontsize=7.0)
    ax_a.tick_params(axis="both", length=0, pad=3.0)

    for lbl, r in zip(ax_a.get_yticklabels(), rows_a):
        if r["paradigm"] == "algorithm":
            lbl.set_color(C_ALGO); lbl.set_fontweight("bold")
        elif r["paradigm"] == "dna_lm":
            lbl.set_color("#A64C22")
        elif r["paradigm"] == "Astra":
            lbl.set_color(C_ASTRA); lbl.set_fontweight("bold")

    for i in range(scores.shape[0]):
        for j in range(scores.shape[1]):
            v = scores[i, j]
            rgb=np.array(HEAT_CMAP(v/100)[:3]);L=np.dot(np.where(rgb<.04045,rgb/12.92,((rgb+.055)/1.055)**2.4),[.2126,.7152,.0722]);tc='white' if L<.179 else 'black'
            ax_a.text(j,i,'0.03' if v==.03 else f'{v:.1f}',ha='center',va='center',fontsize=7,color=tc)
    ax_a.axhline(0.5, color="#1E293B", lw=0.9)
    ax_a.axhline(6.5, color="#1E293B", lw=0.9)
    ax_a.axvline(1.5, color="white", lw=1.3)
    for sp in ax_a.spines.values():
        sp.set_edgecolor("#475569"); sp.set_linewidth(0.65)
    ax_a.set_xlabel("Score (0–100)", fontsize=7.0, labelpad=6)

    rows_b = read_csv_rows("fig5_paired_bootstrap_contrasts.csv")
    style_data_axes(ax_b)
    yb = np.arange(len(rows_b))[::-1]
    ax_b.axvline(0.0, color=C_NEU, lw=0.8, ls="--", zorder=1)
    ax_b.axvspan(-2.0, 2.0, color="#F1F5F9", zorder=0)
    short_b = [
        "Original All-5",
        "Revised All-5",
        "Revised without T5",
        "Revised without T1",
        "Hybrid D All-5",
        "Hybrid D T1–T4",
    ]
    for yp, slb, r in zip(yb, short_b, rows_b):
        d = float(r["delta"])
        lo182, hi182 = float(r["ci182_lo"]), float(r["ci182_hi"])
        lo119, hi119 = float(r["ci119_lo"]), float(r["ci119_hi"])
        p182 = float(r["p182"])
        col=C_NEG if hi119<0 else (C_POS if 'Hybrid' in slb else '#334155')
        for dy,l,h,ls,lbl in [(.13,lo182,hi182,'-','Stratified'),(-.13,lo119,hi119,'--','Unified')]:
            ax_b.plot([l,h],[yp+dy]*2,ls=ls,marker='|',ms=4,lw=1.2,color=col,label=lbl if yp==5 else None)
            ax_b.plot(d,yp+dy,marker='s' if dy>0 else 'o',ms=3,mfc=col if dy>0 else 'white',mec=col)
        ax_b.text(4.3,yp,f'{d:+.2f}\np={p182:.4f}',va='center',size=7,linespacing=1.05,color=col)
    ax_b.legend(loc='lower left',bbox_to_anchor=(-.04,1.02),ncol=2,fontsize=7)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(short_b, fontsize=7.0)
    ax_b.set_xlim(-11.2, 15.8)
    ax_b.set_xticks([-10, -5, 0])
    ax_b.set_ylim(-0.6, len(rows_b) - 0.4)
    ax_b.set_xlabel("Δ vs algorithms (95% CI)", fontsize=7.0)

    llm_rows = [r for r in rows_a if r["paradigm"] in ("Astra", "other_llm")]
    style_data_axes(ax_c)
    yc = np.arange(len(llm_rows))[::-1]
    short_llm = ["GPT-6.3-Astra", "Claude-Opus-5.5", "Kimi-K3.1-Pro", "Qwen4-Max", "GLM-5.4",
                 "MiniMax-M4", "DS Flash-1214", "DS Flash", "HY4"]
    for y, r in zip(yc, llm_rows):
        e2e = float(r["orig_all5"])
        cnd = float(r["cond_active_tracks"])
        col = C_ASTRA if r["paradigm"] == "Astra" else C_LLM
        ax_c.plot([e2e, cnd], [y, y], color=col, lw=1.3, zorder=2)
        ax_c.scatter([cnd],[y],fc='white',ec=col,s=37,lw=1,zorder=3)
        ax_c.scatter([e2e],[y],fc=col,ec='none',s=11,zorder=4)
        if cnd==e2e:ax_c.text(70,y,f'Both {e2e:.2f}',ha='right',va='center',size=7)
    ax_c.scatter([], [], facecolor=C_LLM, edgecolor=C_LLM, s=18, label="All items")
    ax_c.scatter([], [], facecolor="white", edgecolor=C_LLM, s=22, lw=1.2, label="Valid only")
    ax_c.legend(loc="lower left", bbox_to_anchor=(-0.05, 1.01), ncol=2, frameon=False,
                fontsize=7.0, handletextpad=0.25, columnspacing=0.6)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(short_llm, fontsize=7.0)
    ax_c.set_xlim(-3, 103)
    ax_c.set_ylim(-0.65, len(llm_rows) - 0.35)
    ax_c.set_xticks([0, 25, 50, 75, 100])
    ax_c.set_xlabel("Original score (points)", fontsize=7.0)
    export(fig,5)

def make_fig6() -> None:
    apply_rc_params("genome_biology")
    fig = plt.figure(figsize=get_figsize("genome_biology", columns="double", height_mm=84.0))
    gs = GridSpec(1, 3, figure=fig, left=0.065, right=0.985, top=0.82, bottom=0.21,
                  width_ratios=[0.72, 1.22, 0.98], wspace=0.46)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    panel(fig,(.012,.98),(.354,.98),(.715,.98))

    rows = read_csv_rows("fig6_peft_composite.csv")
    assert len(rows) == 1
    style_data_axes(ax_a)
    names_a = ["Evo 2\nbase", "Evo 2\n+ PEFT"]
    values_a = [float(rows[0]["base_score"]), float(rows[0]["peft_score"])]
    xa = np.arange(2) * 1.25
    colors_a = [C_DNA, C_LORA, C_DNA, C_LORA]
    ax_a.bar(xa, values_a, width=0.88, color=colors_a)
    for x, value in zip(xa, values_a):
        ax_a.text(x, value + 1.1, f"{value:.2f}", ha="center", va="bottom", fontsize=7)
    ax_a.text(0.97, 0.965, "PEFT LoRA", ha="right", va="top",
              transform=ax_a.transAxes, fontsize=7, color=C_NEG)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(names_a, fontsize=7.0)
    ax_a.set_xlim(-0.67, xa[-1] + 0.67)
    ax_a.set_ylim(0, max(values_a) + 13)
    ax_a.set_ylabel("Original All-5 (0–100)", fontsize=7.1)

    rows_b = read_csv_rows("fig6_flank_repeat_contrast.csv")
    style_data_axes(ax_b)
    yb = np.arange(len(rows_b))[::-1]
    short_m = [r["model"] for r in rows_b]
    for y, r in zip(yb, rows_b):
        rn = float(r["repeat_nll"])
        fn = float(r["flank_nll"])
        dn = float(r["delta_nll"])
        is_lg = r["model"] in ("Evo 2 40B", "Genos-10B")
        col = C_NEG if is_lg else Q19[4]
        ax_b.plot([rn, fn], [y, y], color=col, lw=1.4, zorder=2)
        ax_b.scatter([rn], [y], facecolor="white", edgecolor=col, s=22, lw=1.2, zorder=3)
        ax_b.scatter([fn], [y], facecolor=col, edgecolor=col, s=22, zorder=4)
        ax_b.text(fn + 0.072, y, f"Δ={dn:.2f}", va="center", ha="left", fontsize=7.0,
                  color=col, fontweight="bold" if is_lg else "normal")
    ax_b.scatter([], [], facecolor="white", edgecolor="#1E293B", s=18, lw=1.1, label="Repeat NLL")
    ax_b.scatter([], [], facecolor="#1E293B", edgecolor="#1E293B", s=18, label="Flank NLL")
    ax_b.legend(loc="lower left", bbox_to_anchor=(-0.06, 1.02), ncol=2, frameon=False,
                fontsize=7.0, columnspacing=0.5, handletextpad=0.25)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(short_m, fontsize=7.0)
    ax_b.set_xlim(0.20, 1.94)
    ax_b.set_ylim(-0.6, len(rows_b) - 0.35)
    ax_b.set_xticks([0.3, 0.8, 1.3])
    ax_b.set_xlabel("Mean T5 NLL (nats/base)", fontsize=7.0)

    style_data_axes(ax_c)
    task_rows = read_csv_rows("fig6_peft_task_deltas.csv")
    assert len(task_rows) == 5
    systems = list(dict.fromkeys(row["system"] for row in task_rows))
    tasks = ["T1", "T2", "T3", "T4", "T5"]
    xc = np.arange(len(tasks))
    bw = 0.58
    colors_c = [C_DNA, C_LORA]
    all_deltas = [float(row["delta"]) for row in task_rows]
    yspan = max(4.0, max(abs(value) for value in all_deltas) * 1.40)
    for mi, system in enumerate(systems):
        values = [float(next(row["delta"] for row in task_rows if row["system"] == system and row["track"] == task)) for task in tasks]
        positions = xc
        ax_c.bar(positions, values, width=bw, color=colors_c[mi], label=system)
        for position, value in zip(positions, values):
            offset = yspan * 0.045
            ax_c.text(position, value + (offset if value >= 0 else -offset), f"{value:+.1f}",
                      ha="center", va="bottom" if value >= 0 else "top", fontsize=7.2, rotation=90)
    ax_c.axhline(0, color="#475569", lw=0.75, zorder=1)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(tasks, fontsize=7.0)
    ax_c.set_ylim(-yspan, yspan)
    ax_c.set_ylabel("PEFT − base (points)", fontsize=7.0)
    ax_c.legend(loc="lower left", bbox_to_anchor=(-0.06, 1.02), ncol=1, frameon=False, fontsize=7.2)
    export(fig,6)

if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
