"""
Generate ONLY the 3 highest-impact, publication-grade scientific figures
(both 600-DPI lossless PNG for Word and 100% vector PDF for PDF embedding):
  - fig1_physics_washout_kbar: Optical path + specimens + RGB washout + G^2 turnover vs k_bar
  - fig2_ml_boundaries:        Exp 1 high-load extrapolation + 5-porous unseen LOSO zero-shot
  - fig3_real_disk_validation: Real washed-out disk reversal + high-load extrap + 3-axis lighting stress
"""
import os
import sys
import numpy as np
import pandas as pd
from PIL import Image
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import GradientBoostingRegressor

PAPER_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(PAPER_DIR)
RES_DIR = os.path.join(PAPER_DIR, "results")
FIG_DIR = os.path.join(PAPER_DIR, "figures")
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
REAL_DIR = os.path.join(DATA_DIR, "real_experiment")
os.makedirs(FIG_DIR, exist_ok=True)

sys.path.insert(0, BASE_DIR)
from extract_features import build_specimen_geometry, extract_single_image_features, get_feature_groups
from run_paper_experiments import compute_2d_fringe_frequency, detect_single_image_disk_roi

plt.rcParams.update({
    "font.family": ["SimSun", "Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "axes.linewidth": 0.8,
    "axes.labelsize": 9.5,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "legend.fontsize": 8.0,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#cccccc",
    "legend.fancybox": False,
    "grid.alpha": 0.22,
    "grid.linestyle": ":",
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE   = "#1b4f8a"
C_CYAN   = "#5c92c4"
C_ORANGE = "#c85a17"
C_PURPLE = "#5b3a8c"
C_RED    = "#b8292f"
C_PINK   = "#9e2a6b"
C_GREEN  = "#246b45"
C_GRAY   = "#666666"


def save_fig(fig, name):
    png_path = os.path.join(FIG_DIR, name)
    pdf_path = os.path.join(FIG_DIR, os.path.splitext(name)[0] + ".pdf")
    fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved 600-DPI PNG + Vector PDF:", png_path)


def panel_tag(ax, label, x=-0.13, y=1.04):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=10.0, fontweight="bold",
            va="bottom", ha="left", color="black")


# =========================================================================
# FIG 1: Optical Path, Representative Specimens, White-Light Washout & k_bar
# =========================================================================
def make_fig1():
    lut = pd.read_csv(os.path.join(RES_DIR, "white_light_lut.csv"))
    sim = pd.read_csv(os.path.join(RES_DIR, "synthetic_washout_sweep.csv"))
    df_man = pd.read_csv(os.path.join(DATA_DIR, "all_cleaned_manifest.csv"))

    fig = plt.figure(figsize=(11.6, 5.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.88, 1.18], width_ratios=[1.08, 1.0], wspace=0.24, hspace=0.34)

    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 9.2); ax.set_ylim(0.3, 3.4); ax.axis("off")
    ax.text(0.0, 3.15, "(a)", fontsize=10.0, fontweight="bold", va="bottom", ha="left")
    ax.plot([0.5, 8.6], [1.80, 1.80], color="#888888", ls="-.", lw=0.8, zorder=1)

    elems = [
        (0.30, 0.90, 1.25, "#f7f7f7", "白光\n光源", r"$I_0(\lambda)$", False),
        (1.65, 0.28, 1.55, "#e6eef6", r"$P$", r"$0^\circ$", True),
        (2.45, 0.24, 1.55, "#edf5ef", r"$Q_1$", r"$+45^\circ$", True),
        (3.45, 0.90, 1.25, "#f9ecec", "试样", "", False),
        (5.05, 0.24, 1.55, "#edf5ef", r"$Q_2$", r"$-45^\circ$", True),
        (5.85, 0.28, 1.55, "#e6eef6", r"$A$", r"$90^\circ/0^\circ$", True),
        (6.75, 0.95, 1.15, "#f2f2f2", "CMOS\n相机", "", False),
    ]
    for x, w, h, fc, lbl, sub, above in elems:
        ax.add_patch(Rectangle((x, 1.80 - h / 2), w, h, facecolor=fc, edgecolor="#222222", lw=0.95, zorder=3))
        if above:
            ax.text(x + w / 2, 1.80 + h / 2 + 0.12, lbl, ha="center", va="bottom", fontsize=8.8)
        else:
            ax.text(x + w / 2, 1.80, lbl, ha="center", va="center", fontsize=8.3, zorder=4)
        if sub:
            ax.text(x + w / 2, 1.80 - h / 2 - 0.14, sub, ha="center", va="top", fontsize=7.8, color="#333333")

    ax.annotate("", xy=(3.90, 2.48), xytext=(3.90, 3.12), arrowprops=dict(arrowstyle="-|>", color="#222222", lw=1.3))
    ax.annotate("", xy=(3.90, 1.12), xytext=(3.90, 0.48), arrowprops=dict(arrowstyle="-|>", color="#222222", lw=1.3))
    ax.text(4.12, 2.86, r"$F$", fontsize=9.2, va="center")
    ax.text(4.12, 0.72, r"$F$", fontsize=9.2, va="center")
    for x0, x1 in [(1.22, 1.62), (1.96, 2.42), (2.72, 3.42), (4.38, 5.02), (5.32, 5.82), (6.16, 6.72)]:
        ax.annotate("", xy=(x1, 1.80), xytext=(x0, 1.80), arrowprops=dict(arrowstyle="-|>", color="#555555", lw=0.85), zorder=2)
    ax.add_patch(Rectangle((8.05, 1.25), 1.05, 1.10, facecolor="#f7f7f7", edgecolor="#222222", lw=0.95, zorder=3))
    ax.annotate("", xy=(8.02, 1.80), xytext=(7.73, 1.80), arrowprops=dict(arrowstyle="-|>", color="#555555", lw=0.85))
    ax.text(8.575, 1.80, "特征提取\n与回归", ha="center", va="center", fontsize=8.0, zorder=4)

    gs_sp = gs[0, 1].subgridspec(1, 4, wspace=0.08)
    for idx, (e, ttl) in enumerate([(1, "Exp 1"), (3, "Exp 3"), (7, "Exp 7")]):
        axi = fig.add_subplot(gs_sp[0, idx])
        sub = df_man[df_man["experiment_id"] == e]
        rec = sub.iloc[int(np.argmin(np.abs(sub["normalized_load"].values - 0.75)))]
        im = np.array(Image.open(os.path.join(DATA_DIR, f"cleaned_experiment_{e}", rec["clean_filename"])))
        rm = sio.loadmat(os.path.join(DATA_DIR, f"cleaned_experiment_{e}", "Template.mat"))["Plantilla"].astype(bool)
        ys, xs = np.where(rm)
        vis = im.copy(); vis[~rm] = (vis[~rm] * 0.15).astype(np.uint8)
        axi.imshow(vis[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
        axi.set_xlabel(ttl, fontsize=8.4, labelpad=2)
        axi.set_xticks([]); axi.set_yticks([])
        for sp in axi.spines.values():
            sp.set_linewidth(0.6)
        if idx == 0:
            axi.text(-0.08, 1.16, "(b)", transform=axi.transAxes, fontsize=10.0, fontweight="bold", va="bottom", ha="left")

    axr = fig.add_subplot(gs_sp[0, 3])
    im708 = np.array(Image.open(os.path.join(REAL_DIR, "708.jpg")))
    roi = detect_single_image_disk_roi(im708)
    cy, cx, rx = int(roi["cy"]), int(roi["cx"]), int(roi["rx"] * 1.15)
    axr.imshow(im708[max(0, cy - rx):min(im708.shape[0], cy + rx), max(0, cx - rx):min(im708.shape[1], cx + rx)])
    axr.set_xlabel(r"自建圆盘 ($F=708$)", fontsize=8.2, labelpad=2)
    axr.set_xticks([]); axr.set_yticks([])
    for sp in axr.spines.values():
        sp.set_linewidth(0.6)

    ax = fig.add_subplot(gs[1, 0])
    panel_tag(ax, "(c)", x=-0.13, y=1.03)
    m_n = lut["N"] <= 10.0; N = lut.loc[m_n, "N"].values
    ax.plot(N, lut.loc[m_n, "I_R"], color=C_RED, lw=1.15, alpha=0.88, label=r"$I_R$")
    ax.plot(N, lut.loc[m_n, "I_G"], color=C_GREEN, lw=1.35, alpha=0.92, label=r"$I_G$")
    ax.plot(N, lut.loc[m_n, "I_B"], color=C_BLUE, lw=1.15, alpha=0.88, label=r"$I_B$")
    ax.plot(N, 0.5 + 0.5 * lut.loc[m_n, "V_G_theory"], "k--", lw=1.05, label=r"$0.5 \pm 0.5 A(N)$")
    ax.plot(N, 0.5 - 0.5 * lut.loc[m_n, "V_G_theory"], "k--", lw=1.05)
    ax.axvline(4.0, color="#888888", ls=":", lw=0.9)
    ax.axvspan(4.0, 10.0, color="#f5f5f5", alpha=0.75, zorder=0)
    ax.text(7.0, 0.90, r"$N \geq 4$", ha="center", va="top", fontsize=8.5, color="#444444")
    ax.set_xlim(0, 10); ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel(r"等差条纹级数 $N$ ($\lambda_0 = 550\ \mathrm{nm}$)")
    ax.set_ylabel(r"归一化光强 $I_c / I_{0,c}$")
    ax.legend(loc="lower right", ncol=2, handlelength=1.8, columnspacing=1.0)
    ax.grid(True)

    ax = fig.add_subplot(gs[1, 1])
    panel_tag(ax, "(d)", x=-0.13, y=1.03)
    n0s = sim["N0"].values
    norm01 = lambda v: (v - v.min()) / (v.max() - v.min() + 1e-12)
    ax.plot(n0s, norm01(sim["G2_gray_rms"].values), "o--", color=C_RED, lw=1.4, ms=3.8, label=r"$\sqrt{\langle G^2 \rangle}$")
    ax.plot(n0s, norm01(sim["amp_opp_whole"].values), "s--", color=C_ORANGE, lw=1.4, ms=3.8, label="未归一化颜色梯度")
    ax.plot(n0s, norm01(sim["k2d_reg_whole"].values), "D-", color=C_BLUE, lw=1.7, ms=4.0, label=r"$\bar{k}$ (全区)")
    ax.plot(n0s, norm01(sim["k2d_reg_flank"].values), "^-", color=C_GREEN, lw=1.5, ms=4.2, label=r"$\bar{k}_{\mathrm{flank}}$ (侧翼)")
    ax.axvline(4.0, color="#888888", ls=":", lw=0.9)
    ax.axvspan(4.0, 14.3, color="#f5f5f5", alpha=0.75, zorder=0)
    ax.set_xlim(-0.2, 14.3); ax.set_ylim(-0.04, 1.06)
    ax.set_xlabel(r"圆盘中心等差条纹级数 $N_0$")
    ax.set_ylabel("归一化特征响应")
    ax.legend(loc="lower right", handlelength=2.0)
    ax.grid(True)

    save_fig(fig, "fig1_physics_washout_kbar.png")


# =========================================================================
# FIG 2: The Two Core Out-of-Distribution ML Boundaries (1x2)
#   (a) Exp 1 High-Load Extrapolation (Physics-Ridge penetrates vs GBDT caps vs CNN drops)
#   (b) 5-Porous Unseen Geometry LOSO Zero-Shot (Physics-Ridge + Tare outperforms CNN & GBDT)
# =========================================================================
def make_fig2():
    clean1 = os.path.join(DATA_DIR, "cleaned_experiment_1")
    man1 = pd.read_csv(os.path.join(clean1, "cleaned_manifest.csv"))
    geo1 = build_specimen_geometry(os.path.join(clean1, "Template.mat"))
    f_rows, r_rows = [], []
    for _, row in man1.iterrows():
        im = np.array(Image.open(os.path.join(clean1, row["clean_filename"])))
        fd = extract_single_image_features(im, geo1)
        fd["load_step"] = int(row["load_step"])
        f_rows.append(fd)
        r_rows.append(compute_2d_fringe_frequency(
            im, geo1["mask"],
            sub_masks={"inner": geo1["ring_inner"], "mid": geo1["ring_mid"], "outer": geo1["ring_outer"]},
            eps_reg=0.015,
        ))
    df1 = pd.concat([pd.DataFrame(f_rows), pd.DataFrame(r_rows)], axis=1)
    y1 = df1["load_step"].values.astype(np.float64)

    feat_cols = [c for c in f_rows[0].keys() if c != "load_step"]
    grps = get_feature_groups(feat_cols)
    ray_cols = list(r_rows[0].keys())
    orig_phys = grps["phys_grad_cols"] + grps["phys_freq_cols"] + ["hist_Sat_gt03_ratio", "hist_Sat_inner_vs_outer"]

    ext_tr = np.arange(len(df1)) < 72
    est_orig = Pipeline([("s", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(-2, 3, 40)))])
    est_orig.fit(df1.loc[ext_tr, orig_phys].values, y1[ext_tr])
    p_orig = est_orig.predict(df1[orig_phys].values)

    est_unif = Pipeline([("s", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(-2, 3, 40)))])
    est_unif.fit(df1.loc[ext_tr, orig_phys + ray_cols].values, y1[ext_tr])
    p_unif = est_unif.predict(df1[orig_phys + ray_cols].values)

    df_det = pd.read_csv(os.path.join(OUT_DIR, "stage2_predictions_detail.csv"))
    df_loso = pd.read_csv(os.path.join(OUT_DIR, "all9_loso_generalization_metrics.csv"))
    df_loso_k = pd.read_csv(os.path.join(RES_DIR, "loso_kbar_comparison.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.45), gridspec_kw={"wspace": 0.25})

    # (a) Exp 1 High-Load Extrapolation
    ax = axes[0]
    panel_tag(ax, "(a)", x=-0.13, y=1.03)
    zm = y1 >= 360; zm_d = df_det["load_step"].values >= 360
    ax.plot(y1[zm], y1[zm], "k--", lw=1.1, label=r"$y = x$")
    ax.axvline(526, color="#777777", ls=":", lw=1.0)
    ax.axvspan(526, 705, color="#f5f5f5", alpha=0.75, zorder=0)
    ax.plot(y1[zm], p_unif[zm], "o-", color=C_BLUE, lw=1.7, ms=3.5, label=r"Physics-Ridge ($+\bar{k}$)")
    ax.plot(y1[zm], p_orig[zm], "s--", color=C_CYAN, lw=1.35, ms=3.0, label="Physics-Ridge")
    ax.plot(df_det.loc[zm_d, "load_step"], df_det.loc[zm_d, "extrap_pred_GBDT"], "^-", color=C_ORANGE, lw=1.5, ms=3.5, label="GBDT")
    ax.plot(df_det.loc[zm_d, "load_step"], df_det.loc[zm_d, "extrap_pred_CNN_2D"], "d-", color=C_PURPLE, lw=1.5, ms=3.5, label="2D-CNN")
    ax.set_xlim(360, 705); ax.set_ylim(250, 720)
    ax.set_xlabel("真实载荷步")
    ax.set_ylabel("外推预测载荷步")
    ax.legend(loc="lower left", fontsize=7.8, handlelength=2.0)
    ax.grid(True)

    # (b) 5-Porous Unseen Geometry LOSO Zero-Shot
    ax = axes[1]
    panel_tag(ax, "(b)", x=-0.13, y=1.03)
    cats = ["2D-CNN", "GBDT", r"Physics-Ridge ($+\bar{k}$)"]
    no_tare = [
        float(df_loso.loc[df_loso["Model_Config"] == "CNN_2D (No Tare)", "Mean_LOSO_MAE_pct"].values[0]),
        float(df_loso.loc[df_loso["Model_Config"] == "GBDT (No Tare)", "Mean_LOSO_MAE_pct"].values[0]),
        float(df_loso.loc[df_loso["Model_Config"] == "Physics_Ridge (No Tare)", "Mean_LOSO_MAE_pct"].values[0]),
    ]
    with_tare = [
        float(df_loso.loc[df_loso["Model_Config"] == "CNN_2D (With F=0 Tare)", "Mean_LOSO_MAE_pct"].values[0]),
        float(df_loso.loc[df_loso["Model_Config"] == "GBDT (With F=0 Tare)", "Mean_LOSO_MAE_pct"].values[0]),
        float(df_loso_k.loc[df_loso_k["Config"].str.startswith("Unified"), "Mean_MAE_pct"].values[0]),
    ]
    xp = np.arange(len(cats))
    b1 = ax.bar(xp - 0.17, no_tare, width=0.32, color="#d9d9d9", edgecolor="#333333", lw=0.7, hatch="///", label="无空载清零")
    b2 = ax.bar(xp + 0.17, with_tare, width=0.32, color=[C_PURPLE, C_ORANGE, C_BLUE], alpha=0.88, edgecolor="#222222", lw=0.7, label="单帧空载清零")
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.1f}%", ha="center", fontsize=8.1, color="#444444")
    for b, val in zip(b2, with_tare):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.4, f"{val:.2f}%", ha="center", fontsize=8.2)
    ax.set_xticks(xp); ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0, 26.5)
    ax.set_ylabel("未知几何零样本 MAE (% FS)")
    ax.legend(loc="upper right", handlelength=1.8)
    ax.grid(axis="y")

    save_fig(fig, "fig2_ml_boundaries.png")


# =========================================================================
# FIG 3: In-House Washed-Out Brazilian Disk Validation (Streamlined 1x3!)
#   (a) Real washout gradient reversal vs k_flank & MultiPolar zero-shot (+ ROI inset)
#   (b) High-load washed-out extrapolation (Train F <= 472 -> Predict 583, 708)
#   (c) 3-axis photometric stress test (Dimming / Stray light / White balance)
# =========================================================================
def make_fig3():
    df_real = pd.read_csv(os.path.join(RES_DIR, "real_disk_features.csv"))
    df_rl = pd.read_csv(os.path.join(RES_DIR, "real_photometric_stress.csv"))
    F = df_real["load"].values
    ks_115 = df_real["k_flank_w115"].values

    ext_k = np.polyval(np.polyfit(ks_115[F <= 472], F[F <= 472], 1), ks_115)
    transfer_c = ["zs_joint_self", "phys_k_rg_flank", "phys_zc_rg"]
    phys_c = [c for c in df_real.columns if c.startswith("phys_")]

    def fit_ext(factory, cols):
        me = factory(); me.fit(df_real.loc[F <= 472, cols].values, F[F <= 472])
        return me.predict(df_real[cols].values)

    ext_tp = fit_ext(lambda: Pipeline([("s", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(-2, 2, 40)))]), transfer_c)
    ext_gb = fit_ext(lambda: GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=2, random_state=42), phys_c)

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.45), gridspec_kw={"wspace": 0.28})

    # (a) Real washout gradient reversal vs k_flank & MultiPolar zero-shot
    ax = axes[0]
    panel_tag(ax, "(a)", x=-0.16, y=1.03)
    norm01 = lambda v: (v - v.min()) / (v.max() - v.min() + 1e-12)
    ax.plot(F, norm01(df_real["amp_grad_whole"].values), "o--", color=C_RED, lw=1.45, ms=4.2, label="未归一化梯度")
    ax.plot(F, norm01(ks_115), "s-", color=C_BLUE, lw=1.65, ms=4.2, label=r"$\bar{k}_{\mathrm{flank}}$")
    ax.plot(F, norm01(df_real["zs_joint_self"].values), "^-", color=C_PINK, lw=1.45, ms=4.4, label="MultiPolar 零样本")
    ax.set_xlabel(r"实测增量载荷 $F$")
    ax.set_ylabel("归一化特征响应")
    ax.set_ylim(-0.06, 1.08)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.56), fontsize=7.5, handlelength=1.7)
    ax.grid(True)

    ins = ax.inset_axes([0.62, 0.05, 0.34, 0.42])
    im708 = np.array(Image.open(os.path.join(REAL_DIR, "708.jpg")))
    roi = detect_single_image_disk_roi(im708)
    cy, cx, rx = roi["cy"], roi["cx"], roi["rx"]
    pad = 470
    x0c, x1c = max(0, int(cx - pad)), min(im708.shape[1], int(cx + pad))
    y0c, y1c = max(0, int(cy - pad)), min(im708.shape[0], int(cy + pad))
    ins.imshow(im708[y0c:y1c, x0c:x1c])
    c_x, c_y = cx - x0c, cy - y0c
    sy0, sy1 = c_y - 0.32 * rx, c_y + 0.32 * rx
    sx0, sx1 = c_x - 0.91 * rx, c_x + 0.91 * rx
    ws = sx1 - sx0
    ins.add_patch(Rectangle((sx0, sy0), 0.36 * ws, sy1 - sy0, fill=False, edgecolor="#7ae582", lw=1.2))
    ins.add_patch(Rectangle((sx0 + 0.64 * ws, sy0), 0.36 * ws, sy1 - sy0, fill=False, edgecolor="#7ae582", lw=1.2))
    ins.add_patch(Rectangle((sx0 + 0.36 * ws, sy0), 0.28 * ws, sy1 - sy0, fill=False, edgecolor="#ff758f", lw=1.0, ls="--"))
    ins.set_xticks([]); ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_edgecolor("#cccccc"); sp.set_linewidth(0.7)

    # (b) High-load washed-out extrapolation
    ax = axes[1]
    panel_tag(ax, "(b)", x=-0.16, y=1.03)
    ax.plot([25, 745], [25, 745], "k--", lw=1.1, label=r"$y = x$")
    ax.axvline(472, color="#777777", ls=":", lw=1.0)
    ax.axvspan(472, 745, color="#f5f5f5", alpha=0.75, zorder=0)
    ax.plot(F, ext_tp, "s-", color=C_PINK, lw=1.55, ms=4.2, label="Transfer-Physics")
    ax.plot(F, ext_k, "o-", color=C_BLUE, lw=1.55, ms=4.2, label=r"$\bar{k}_{\mathrm{flank}}$")
    ax.plot(F, ext_gb, "^-", color=C_ORANGE, lw=1.45, ms=4.5, label="GBDT")
    ax.set_xlim(25, 745); ax.set_ylim(25, 770)
    ax.set_xlabel(r"真实增量载荷 $F$")
    ax.set_ylabel(r"外推预测载荷 $\hat{F}$")
    ax.legend(loc="upper left", fontsize=7.6, handlelength=1.7)
    ax.grid(True)

    # (c) 3-axis photometric stress test
    ax = axes[2]
    panel_tag(ax, "(c)", x=-0.16, y=1.03)
    modes = ["Nominal", "Dim_70pct", "Dim_40pct", "Stray_+15", "Stray_+35", "WB_Warm", "WB_Cool"]
    m_lbls = ["正常", "降亮\n70%", "降亮\n40%", "杂散光\n+15", "杂散光\n+35", "暖色温", "冷色温"]
    xp = np.arange(len(modes))
    base_y = [df_rl.loc[df_rl["Model"].str.startswith("Baseline"), f"{m}_MAE"].values[0] for m in modes]
    gb_y   = [df_rl.loc[df_rl["Model"].str.startswith("GBDT"), f"{m}_MAE"].values[0] for m in modes]
    k115_y = [df_rl.loc[df_rl["Model"].str.startswith("Scalar"), f"{m}_MAE"].values[0] for m in modes]
    ax.plot(xp, base_y, "o--", color=C_RED, lw=1.55, ms=4.4, label="Baseline")
    ax.plot(xp, gb_y, "^-.", color=C_ORANGE, lw=1.45, ms=4.4, label="GBDT")
    ax.plot(xp, k115_y, "D-", color=C_BLUE, lw=1.7, ms=4.2, label=r"$\bar{k}_{\mathrm{flank}}$")
    ax.set_yscale("log")
    ax.set_xticks(xp); ax.set_xticklabels(m_lbls, fontsize=7.6)
    ax.set_ylim(2.0, 2200)
    ax.set_ylabel("跨光照盲测 MAE")
    ax.legend(loc="lower left", fontsize=7.6, handlelength=1.9)
    ax.grid(True, which="both", alpha=0.22)

    save_fig(fig, "fig3_real_disk_validation.png")


if __name__ == "__main__":
    # Clean out old obsolete figure names before writing the 3 streamlined figures
    for old_f in os.listdir(FIG_DIR):
        os.remove(os.path.join(FIG_DIR, old_f))
    make_fig1()
    make_fig2()
    make_fig3()
    print("\nALL 3 STREAMLINED VECTOR FIGURES GENERATED!")
