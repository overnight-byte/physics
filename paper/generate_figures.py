"""
Generate the 4 publication-grade 300-DPI figures for the 4-page two-column paper:
  - paper/figures/fig1_physics_washout_kbar.png
  - paper/figures/fig2_exp1_interp_extrap.png
  - paper/figures/fig3_all9_and_loso.png
  - paper/figures/fig4_real_disk_validation.png
"""
import os
import sys
import numpy as np
import pandas as pd
from PIL import Image
import scipy.io as sio
from scipy.ndimage import gaussian_filter, uniform_filter1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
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
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "font.serif": ["Times New Roman", "SimSun"],
    "axes.unicode_minus": False,
    "axes.linewidth": 0.95,
    "axes.labelsize": 9.8,
    "axes.titlesize": 10.3,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 7.9,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#cbd5e0",
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
})

C_BLUE   = "#1f5a99"
C_CYAN   = "#5a9bd4"
C_ORANGE = "#d95f02"
C_PURPLE = "#6b46c1"
C_RED    = "#c53030"
C_PINK   = "#b83280"
C_GREEN  = "#276749"
C_GRAY   = "#718096"


def save_fig(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Saved:", path)


def make_fig1():
    lut = pd.read_csv(os.path.join(RES_DIR, "white_light_lut.csv"))
    sim = pd.read_csv(os.path.join(RES_DIR, "synthetic_washout_sweep.csv"))
    df_man = pd.read_csv(os.path.join(DATA_DIR, "all_cleaned_manifest.csv"))

    fig = plt.figure(figsize=(12.2, 5.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.95, 1.15], width_ratios=[1.12, 1.0], wspace=0.22, hspace=0.34)

    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10.6); ax.set_ylim(0.2, 3.6); ax.axis("off")
    ax.set_title("(a) 白光圆偏振光弹光路与物理引导 ML 流程", fontweight="bold", loc="left", pad=4)
    ax.plot([0.5, 9.8], [1.85, 1.85], color="#a0aec0", ls="-.", lw=1.0, zorder=1)
    elems = [
        (0.25, 0.85, 1.45, "#fefcbf", "白光\n光源", "$I_0$", False),
        (1.55, 0.34, 1.65, "#bee3f8", "$P$", "0°", True),
        (2.40, 0.30, 1.65, "#c6f6d5", "$Q_1$", "+45°", True),
        (3.35, 0.90, 1.45, "#fed7d7", "受载\n试样", "", False),
        (4.85, 0.30, 1.65, "#c6f6d5", "$Q_2$", "-45°", True),
        (5.65, 0.34, 1.65, "#bee3f8", "$A$", "90°/0°", True),
        (6.55, 0.95, 1.35, "#e9d8fd", "RGB\n相机", "单帧图", False),
    ]
    for x, w, h, fc, lbl, sub, above in elems:
        rect = FancyBboxPatch((x, 1.85 - h / 2), w, h, boxstyle="round,pad=0.04,rounding_size=0.07",
                              facecolor=fc, edgecolor="#2d3748", lw=1.1, zorder=3)
        ax.add_patch(rect)
        if above:
            ax.text(x + w / 2, 1.85 + h / 2 + 0.12, lbl, ha="center", va="bottom", fontsize=8.4, fontweight="bold")
        else:
            ax.text(x + w / 2, 1.85, lbl, ha="center", va="center", fontsize=8.2, fontweight="bold", zorder=4)
        if sub:
            ax.text(x + w / 2, 1.85 - h / 2 - 0.16, sub, ha="center", va="top", fontsize=7.6, color="#2d3748")
    ax.annotate("", xy=(3.80, 2.64), xytext=(3.80, 3.25), arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=1.8))
    ax.annotate("", xy=(3.80, 1.06), xytext=(3.80, 0.45), arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=1.8))
    ax.text(4.02, 2.98, "载荷 $F$", fontsize=8.3, color=C_RED, fontweight="bold")
    for x0, x1 in [(1.14, 1.50), (1.94, 2.34), (2.75, 3.30), (4.30, 4.79), (5.20, 5.59), (6.04, 6.49)]:
        ax.annotate("", xy=(x1, 1.85), xytext=(x0, 1.85), arrowprops=dict(arrowstyle="-|>", color="#4a5568", lw=1.0), zorder=2)

    box_ml = FancyBboxPatch((7.90, 0.72), 2.58, 2.25, boxstyle="round,pad=0.06,rounding_size=0.10",
                            facecolor="#edf2f7", edgecolor=C_BLUE, lw=1.3, zorder=3)
    ax.add_patch(box_ml)
    ax.annotate("", xy=(7.86, 1.85), xytext=(7.54, 1.85), arrowprops=dict(arrowstyle="-|>", color=C_BLUE, lw=1.6))
    ax.text(9.19, 2.62, "物理特征 / ML 反演", ha="center", fontsize=8.3, fontweight="bold", color=C_BLUE)
    ax.text(9.19, 2.12, "提取条纹频率 $\\bar{k}$", ha="center", fontsize=7.8)
    ax.text(9.19, 1.66, "Ridge / GBDT / CNN", ha="center", fontsize=7.0)
    ax.text(9.19, 1.12, "→ 自动输出载荷 $\\hat{F}$", ha="center", fontsize=8.0, fontweight="bold", color=C_RED)

    gs_sp = gs[0, 1].subgridspec(1, 4, wspace=0.08)
    for idx, (e, ttl) in enumerate([(1, "Exp 1\n方板圆孔(暗)"), (3, "Exp 3\n圆盘孔(明)"), (7, "Exp 7\n多孔盘(暗)")]):
        axi = fig.add_subplot(gs_sp[0, idx])
        sub = df_man[df_man["experiment_id"] == e]
        rec = sub.iloc[int(np.argmin(np.abs(sub["normalized_load"].values - 0.75)))]
        im = np.array(Image.open(os.path.join(DATA_DIR, f"cleaned_experiment_{e}", rec["clean_filename"])))
        rm = sio.loadmat(os.path.join(DATA_DIR, f"cleaned_experiment_{e}", "Template.mat"))["Plantilla"].astype(bool)
        ys, xs = np.where(rm)
        vis = im.copy(); vis[~rm] = (vis[~rm] * 0.18).astype(np.uint8)
        axi.imshow(vis[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
        axi.set_title(ttl, fontsize=8.2, pad=3); axi.axis("off")
        if idx == 1:
            axi.text(1.05, 1.48, "(b) 代表性试样（公开集 MultiPolar + 自建洗白圆盘）",
                     transform=axi.transAxes, ha="center", fontsize=10.3, fontweight="bold", color="#1a202c")
    axr = fig.add_subplot(gs_sp[0, 3])
    im708 = np.array(Image.open(os.path.join(REAL_DIR, "708.jpg")))
    roi = detect_single_image_disk_roi(im708)
    cy, cx, rx = int(roi["cy"]), int(roi["cx"]), int(roi["rx"] * 1.15)
    axr.imshow(im708[max(0, cy - rx):min(im708.shape[0], cy + rx), max(0, cx - rx):min(im708.shape[1], cx + rx)])
    axr.set_title("自建圆盘\n$F=708$(洗白)", fontsize=8.2, pad=3, color=C_RED, fontweight="bold"); axr.axis("off")

    ax = fig.add_subplot(gs[1, 0])
    m_n = lut["N"] <= 10.0; N = lut.loc[m_n, "N"].values
    ax.plot(N, lut.loc[m_n, "I_R"], color="#e53e3e", lw=1.35, alpha=0.88, label="红 $I_R$")
    ax.plot(N, lut.loc[m_n, "I_G"], color="#2f855a", lw=1.55, alpha=0.92, label="绿 $I_G$")
    ax.plot(N, lut.loc[m_n, "I_B"], color="#2b6cb0", lw=1.35, alpha=0.88, label="蓝 $I_B$")
    ax.plot(N, 0.5 + 0.5 * lut.loc[m_n, "V_G_theory"], "k--", lw=1.3, label="对比度包络 $A(N)$")
    ax.plot(N, 0.5 - 0.5 * lut.loc[m_n, "V_G_theory"], "k--", lw=1.3)
    ax.axvspan(4.0, 10.0, color="#fff5f5", alpha=0.75, zorder=0)
    ax.text(7.0, 0.93, "高阶洗白区 ($N\\geq 4$)\n三色抵消发白，振幅 $A(N)$ 衰减", ha="center", va="top",
            fontsize=8.0, color=C_RED, bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_RED, alpha=0.88))
    ax.set_xlim(0, 10); ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("等差条纹级数 $N$（$\\lambda_0=550\\,\\mathrm{nm}$）")
    ax.set_ylabel("归一化透射光强 $I_c/I_{0,c}$")
    ax.set_title("(c) 白光三色叠加导致高阶对比度衰减（洗白）", fontweight="bold")
    ax.legend(loc="lower right", ncol=2, fontsize=7.6); ax.grid(True)

    ax = fig.add_subplot(gs[1, 1])
    n0s = sim["N0"].values
    norm01 = lambda v: (v - v.min()) / (v.max() - v.min() + 1e-12)
    ax.plot(n0s, norm01(sim["G2_gray_rms"].values), "o--", color=C_RED, lw=1.8, ms=4.5,
            label="传统梯度 $\\sqrt{\\langle G^2\\rangle}$ (峰值 $N_0=3.5$, 反转 $r=-0.98$)")
    ax.plot(n0s, norm01(sim["amp_opp_whole"].values), "s--", color=C_ORANGE, lw=1.8, ms=4.5,
            label="未归一化颜色梯度 (峰值 $N_0=5.0$, 反转 $r=-0.99$)")
    ax.plot(n0s, norm01(sim["k2d_reg_whole"].values), "D-", color=C_BLUE, lw=2.2, ms=4.8,
            label="本文条纹频率 $\\bar{k}$ (约去 $A$, 全程单调 $r=+0.984$)")
    ax.plot(n0s, norm01(sim["k2d_reg_flank"].values), "*-", color=C_GREEN, lw=1.9, ms=6.2,
            label="圆盘侧翼频率 $\\bar{k}_{\\mathrm{flank}}$ (高阶 $r=+0.994$)")
    ax.axvspan(4.0, 14.0, color="#fff5f5", alpha=0.55, zorder=0)
    ax.axvline(4.0, color=C_RED, ls="-.", lw=1.1, alpha=0.8)
    ax.set_xlim(-0.2, 14.3); ax.set_ylim(-0.04, 1.08)
    ax.set_xlabel("圆盘中心等差条纹级数 $N_0 \\propto F$")
    ax.set_ylabel("归一化特征响应 [0, 1]")
    ax.set_title("(d) 传统梯度高阶反转 vs 归一化频率 $\\bar{k}$ 线性增长", fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.3); ax.grid(True)

    save_fig(fig, "fig1_physics_washout_kbar.png")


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
    df_int = pd.read_csv(os.path.join(OUT_DIR, "stage2_interpolation_metrics.csv"))
    df_kb = pd.read_csv(os.path.join(RES_DIR, "exp1_kbar_benchmark.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.65))

    ax = axes[0]
    norm01 = lambda v: (v - v.min()) / (v.max() - v.min() + 1e-12)
    ax.plot(y1, norm01(df1["base_Gray_mean"].values), "--", color=C_GRAY, lw=1.4, label="普通灰度均值 ($r=+0.07$)")
    ax.plot(y1, norm01(df1["phys_grad_opp_inner"].values), "-", color=C_ORANGE, lw=1.9, label="孔周梯度 ($r=+0.971$)")
    m_hi = y1 >= 300
    ax.plot(y1[m_hi], norm01(df1.loc[m_hi, "ray2d_k_g_mid"].values) * 0.72 + 0.25, "-", color=C_BLUE, lw=2.1,
            label="条纹频率 $\\bar{k}$ (高载 $r=+0.882$)")
    ax.axvline(526, color=C_RED, ls=":", lw=1.2)
    ax.axvspan(526, 700, color="#fff5f5", alpha=0.6)
    ax.text(612, 0.22, "高载外推区\n梯度趋缓\n$\\bar{k}$ 持续攀升", ha="center", va="center", fontsize=7.6, color=C_RED,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#feb2b2", alpha=0.88))
    ax.set_xlabel("载荷步 Load Step"); ax.set_ylabel("归一化响应 [0, 1]")
    ax.set_title("(a) 灰度折叠 vs 物理特征互补", fontweight="bold", fontsize=9.8)
    ax.legend(fontsize=7.3, loc="upper left"); ax.grid(True)

    ax = axes[1]
    labels = ["Boosting:\nGBDT", "原物理回归\n(无 $\\bar{k}$)", "普通颜色\nBaseline", "Physics-Ridge\n(+$\\bar{k}$)", "端到端\n2D-CNN"]
    unif_mae = float(df_kb.loc[df_kb["Model"].str.startswith("Unified"), "Interp_MAE"].values[0])
    maes = [
        float(df_int.loc[df_int["Model_Key"] == "GBDT", "MAE"].values[0]),
        float(df_int.loc[df_int["Model_Key"] == "Physics_Ridge", "MAE"].values[0]),
        float(df_int.loc[df_int["Model_Key"] == "Linear_Baseline", "MAE"].values[0]),
        unif_mae,
        float(df_int.loc[df_int["Model_Key"] == "CNN_2D", "MAE"].values[0]),
    ]
    yp = np.arange(len(labels))
    bars = ax.barh(yp, maes, height=0.58, color=[C_ORANGE, C_CYAN, C_GRAY, C_BLUE, C_PURPLE], alpha=0.90, edgecolor="#2d3748", lw=0.6)
    for bar, v in zip(bars, maes):
        ax.text(v + 0.28, bar.get_y() + bar.get_height() / 2, f"{v:.2f} ({v/693*100:.2f}%)",
                va="center", fontsize=8.0, fontweight="bold" if v < 5 else "normal")
    ax.set_yticks(yp); ax.set_yticklabels(labels, fontsize=8.2); ax.set_xlim(0, 15.5)
    ax.set_xlabel("量程内插 MAE (载荷步 / %FS)")
    ax.set_title("(b) 题库内插：2D-CNN 精度最高", fontweight="bold", fontsize=9.8); ax.grid(axis="x")

    ax = axes[2]
    zm = y1 >= 360; zm_d = df_det["load_step"].values >= 360
    ax.plot(y1[zm], y1[zm], "k--", lw=1.5, label="理想真值 ($y=x$)")
    ax.axvline(526, color=C_RED, ls="-.", lw=1.2); ax.axhline(526, color="#feb2b2", ls=":", lw=1.1)
    ax.axvspan(526, 705, color="#fff5f5", alpha=0.65)
    ax.plot(y1[zm], p_unif[zm], "o-", color=C_BLUE, lw=2.2, ms=3.8, label="Physics-Ridge (+$\\bar{k}$): MAE=23.9")
    ax.plot(y1[zm], p_orig[zm], "s--", color=C_CYAN, lw=1.6, ms=3.4, label="原 Physics-Ridge (无$\\bar{k}$): MAE=68.8")
    ax.plot(df_det.loc[zm_d, "load_step"], df_det.loc[zm_d, "extrap_pred_GBDT"], "^-", color=C_ORANGE, lw=1.8, ms=3.6, label="GBDT (决策树严格封顶 $\\leq 504$)")
    ax.plot(df_det.loc[zm_d, "load_step"], df_det.loc[zm_d, "extrap_pred_CNN_2D"], "d-", color=C_PURPLE, lw=1.8, ms=3.6, label="2D-CNN (分布外 OOD 退化)")
    ax.set_xlim(360, 705); ax.set_ylim(250, 720)
    ax.set_xlabel("真实载荷步 (训练上限=526)"); ax.set_ylabel("超量程外推预测载荷步")
    ax.set_title("(c) 超量程外推“三岔口”分化", fontweight="bold", fontsize=9.8)
    ax.legend(fontsize=7.0, loc="lower left"); ax.grid(True)

    fig.tight_layout()
    save_fig(fig, "fig2_exp1_interp_extrap.png")


def make_fig3():
    df_per = pd.read_csv(os.path.join(OUT_DIR, "all9_per_specimen_mae.csv"))
    df_loso = pd.read_csv(os.path.join(OUT_DIR, "all9_loso_generalization_metrics.csv"))
    df_loso_k = pd.read_csv(os.path.join(RES_DIR, "loso_kbar_comparison.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.65), gridspec_kw={"width_ratios": [1.15, 1.0]})

    ax = axes[0]
    keys = ["Linear_Baseline", "Physics_Ridge", "GBDT", "CNN_2D"]
    y_lbls = ["Baseline\n(11.33%)", "Physics-Ridge\n(4.72%)", "GBDT\n(3.71%)", "Universal CNN\n(1.08%)"]
    mat = df_per.set_index("Model_Key").loc[keys, [f"Exp{e}_MAE" for e in range(1, 10)]].values
    im = ax.imshow(mat, cmap="YlGnBu_r", aspect="auto", vmin=0.3, vmax=14.0)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            ax.text(c, r, f"{v:.1f}", ha="center", va="center", fontsize=8.4,
                    color="white" if v < 5.5 else "#1a202c", fontweight="bold")
    ax.set_yticks(np.arange(len(keys))); ax.set_yticklabels(y_lbls, fontsize=8.6)
    ax.set_xticks(np.arange(9)); ax.set_xticklabels([f"E{e}" for e in range(1, 10)], fontsize=8.8)
    cb = plt.colorbar(im, ax=ax, fraction=0.042, pad=0.03); cb.set_label("MAE (% FS)", fontsize=8.5)
    ax.set_title("(a) 9 类异构试样联合反演 MAE 热力图（已知几何：CNN 最优）", fontweight="bold", fontsize=9.9)

    ax = axes[1]
    cats = ["Universal\n2D-CNN", "Boosting:\nGBDT", "Physics-Ridge\n(+$\\bar{k}$)"]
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
    b1 = ax.bar(xp - 0.18, no_tare, width=0.34, color="#feb2b2", edgecolor=C_RED, lw=0.8, label="无空载清零（加工残余条纹干扰）")
    b2 = ax.bar(xp + 0.18, with_tare, width=0.34, color=[C_PURPLE, C_ORANGE, C_BLUE], alpha=0.92, edgecolor="#2d3748", lw=0.7,
                label="单帧 $F=0$ 空载清零（消除残余偏置）")
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.35, f"{b.get_height():.1f}%", ha="center", fontsize=8.3, color=C_RED)
    for b, val in zip(b2, with_tare):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.35, f"{val:.2f}%", ha="center", fontsize=8.5,
                fontweight="bold" if val < 9.5 else "normal")
    ax.set_xticks(xp); ax.set_xticklabels(cats, fontsize=8.9); ax.set_ylim(0, 27.0)
    ax.set_ylabel("5 折未知多孔盘零样本 MAE (% FS)")
    ax.set_title("(b) 未知新几何零样本（LOSO）：物理模型反超 CNN", fontweight="bold", fontsize=9.9)
    ax.legend(fontsize=7.9, loc="upper right"); ax.grid(axis="y")

    fig.tight_layout()
    save_fig(fig, "fig3_all9_and_loso.png")


def make_fig4():
    df_real = pd.read_csv(os.path.join(RES_DIR, "real_disk_features.csv"))
    df_rl = pd.read_csv(os.path.join(RES_DIR, "real_photometric_stress.csv"))
    F = df_real["load"].values
    ks_115 = df_real["k_flank_w115"].values

    loo_k = np.array([np.polyval(np.polyfit(ks_115[np.arange(len(F)) != i], F[np.arange(len(F)) != i], 1), ks_115[i]) for i in range(len(F))])
    ext_k = np.polyval(np.polyfit(ks_115[F <= 472], F[F <= 472], 1), ks_115)

    transfer_c = ["zs_joint_self", "phys_k_rg_flank", "phys_zc_rg"]
    phys_c = [c for c in df_real.columns if c.startswith("phys_")]

    def run_loo_ext(factory, cols):
        loo = np.zeros(len(F))
        for i in range(len(F)):
            tr = np.arange(len(F)) != i
            m = factory(); m.fit(df_real.loc[tr, cols].values, F[tr])
            loo[i] = float(m.predict(df_real.loc[[i], cols].values)[0])
        me = factory(); me.fit(df_real.loc[F <= 472, cols].values, F[F <= 472])
        return loo, me.predict(df_real[cols].values)

    loo_tp, ext_tp = run_loo_ext(lambda: Pipeline([("s", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(-2, 2, 40)))]), transfer_c)
    loo_gb, ext_gb = run_loo_ext(lambda: GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=2, random_state=42), phys_c)

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 6.4))

    ax = axes[0, 0]
    norm01 = lambda v: (v - v.min()) / (v.max() - v.min() + 1e-12)
    ax.plot(F, norm01(df_real["amp_grad_whole"].values), "o--", color=C_RED, lw=2.0, ms=5.4,
            label="普通像素梯度 ($r=-0.941$，实测洗白反转!)")
    ax.plot(F, norm01(ks_115), "s-", color=C_BLUE, lw=2.2, ms=5.4,
            label="侧翼条纹频率 $\\bar{k}_{\\mathrm{flank}}$ ($r=+0.9971$)")
    ax.plot(F, norm01(df_real["zs_joint_self"].values), "*-", color=C_PINK, lw=2.1, ms=7.4,
            label="MultiPolar 预训练零样本 ($r=+0.9982$)")
    ax.set_xlabel("实测增量外加载荷 $F$"); ax.set_ylabel("归一化响应 [0, 1]")
    ax.set_title("(a) 自建洗白圆盘：实测梯度反转 vs $\\bar{k}$ / 零样本迁移", fontweight="bold", fontsize=9.8)
    ax.legend(fontsize=7.3, loc="center left", bbox_to_anchor=(0.01, 0.55)); ax.grid(True)

    ins = ax.inset_axes([0.66, 0.04, 0.31, 0.44])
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
    ins.add_patch(Rectangle((sx0, sy0), 0.36 * ws, sy1 - sy0, fill=False, edgecolor="#68d391", lw=1.6))
    ins.add_patch(Rectangle((sx0 + 0.64 * ws, sy0), 0.36 * ws, sy1 - sy0, fill=False, edgecolor="#68d391", lw=1.6))
    ins.add_patch(Rectangle((sx0 + 0.36 * ws, sy0), 0.28 * ws, sy1 - sy0, fill=False, edgecolor="#fc8181", lw=1.3, ls="--"))
    ins.set_title("绿框:侧翼 / 红框:洗白核", fontsize=6.8, pad=1.5, color="#1a202c"); ins.axis("off")

    ax = axes[0, 1]
    ax.plot([25, 740], [25, 740], "k--", lw=1.4, label="理想预测线 ($y=x$)")
    ax.plot(F, loo_k, "o-", color=C_BLUE, lw=2.1, ms=5.6, label="单标量 $\\bar{k}_{\\mathrm{flank}}$ ($R^2=0.991$, MAE=15.1)")
    ax.plot(F, loo_tp, "*-", color=C_PINK, lw=2.0, ms=7.4, label="Transfer-Physics ($R^2=0.991$, MAE=16.4)")
    ax.plot(F, loo_gb, "^-", color=C_ORANGE, lw=1.9, ms=5.6, label="Boosting: GBDT ($R^2=0.926$, MAE=47.2)")
    ax.set_xlim(25, 740); ax.set_ylim(25, 755)
    ax.set_xlabel("实测真实增量载荷 $F$"); ax.set_ylabel("9 折留一盲测预测载荷 $\\hat{F}$")
    ax.set_title("(b) 实测 9 折留一盲测（LOOCV）对比", fontweight="bold", fontsize=9.8)
    ax.legend(fontsize=7.6, loc="upper left"); ax.grid(True)

    ax = axes[1, 0]
    ax.plot([25, 740], [25, 740], "k--", lw=1.4, label="理想真值线 ($y=x$)")
    ax.axvline(472, color=C_RED, ls="-.", lw=1.4, label="训练上限 ($F=472$)")
    ax.axhline(472, color="#feb2b2", ls=":", lw=1.2)
    ax.axvspan(472, 745, color="#fff5f5", alpha=0.68)
    ax.plot(F, ext_tp, "*-", color=C_PINK, lw=2.2, ms=7.4, label=f"Transfer-Physics (708→{ext_tp[-1]:.1f}, MAE=21.1)")
    ax.plot(F, ext_k, "o-", color=C_BLUE, lw=2.0, ms=5.4, label=f"单标量 $\\bar{{k}}_{{\\mathrm{{flank}}}}$ (708→{ext_k[-1]:.1f}, MAE=40.8)")
    ax.plot(F, ext_gb, "^-", color=C_ORANGE, lw=2.0, ms=5.4, label=f"GBDT (水平封顶 {ext_gb[-1]:.1f}, MAE=173.7)")
    ax.text(608, 130, "高载洗白外推区\n($F=583, 708$)", ha="center", fontsize=8.2, color=C_RED,
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#feb2b2", alpha=0.9))
    ax.set_xlim(25, 745); ax.set_ylim(25, 780)
    ax.set_xlabel("实测真实增量载荷 $F$（仅 $48\\sim 472$ 参与训练）"); ax.set_ylabel("超量程外推预测载荷 $\\hat{F}$")
    ax.set_title("(c) 实测高载洗白外推：GBDT 封顶 vs 物理穿透", fontweight="bold", fontsize=9.8)
    ax.legend(fontsize=7.5, loc="upper left"); ax.grid(True)

    ax = axes[1, 1]
    modes = ["Nominal", "Dim_70pct", "Dim_40pct", "Stray_+15", "Stray_+35", "WB_Warm", "WB_Cool"]
    m_lbls = ["正常", "降亮\n70%", "降亮\n40%", "杂散\n+15", "杂散\n+35", "偏暖", "偏冷"]
    xp = np.arange(len(modes))
    base_y = [df_rl.loc[df_rl["Model"].str.startswith("Baseline"), f"{m}_MAE"].values[0] for m in modes]
    gb_y   = [df_rl.loc[df_rl["Model"].str.startswith("GBDT"), f"{m}_MAE"].values[0] for m in modes]
    k115_y = [df_rl.loc[df_rl["Model"].str.startswith("Scalar"), f"{m}_MAE"].values[0] for m in modes]
    ax.plot(xp, base_y, "o--", color=C_RED, lw=2.1, ms=5.5, label="Baseline (14.2→960.5 崩塌!)")
    ax.plot(xp, gb_y, "^-.", color=C_ORANGE, lw=1.8, ms=5.2, label="GBDT (物理特征: 39.2~51.8)")
    ax.plot(xp, k115_y, "D-", color=C_BLUE, lw=2.3, ms=5.5, label="单标量 $\\bar{k}_{\\mathrm{flank}}$ (14.8~16.6, 0 漂移)")
    ax.annotate("67.6×!", xy=(2, 1020), xytext=(2.0, 1550), ha="center",
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2), fontsize=8.4, color=C_RED, fontweight="bold")
    ax.annotate("49.5×!", xy=(4, 750), xytext=(4.3, 1280), ha="center",
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2), fontsize=8.4, color=C_RED, fontweight="bold")
    ax.set_yscale("log"); ax.set_xticks(xp); ax.set_xticklabels(m_lbls, fontsize=8.2); ax.set_ylim(2.2, 2700)
    ax.set_ylabel("跨光照 9 折留一 MAE (对数坐标)")
    ax.set_title("(d) 三轴光度扰动：基线崩塌 50–68× vs $\\bar{k}$ 零漂移", fontweight="bold", fontsize=9.8)
    ax.legend(fontsize=7.4, loc="lower left"); ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "fig4_real_disk_validation.png")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("\nALL 4 PAPER FIGURES GENERATED SUCCESSFULLY!")
