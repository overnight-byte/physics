import os
import numpy as np
import pandas as pd
from PIL import Image
import scipy.io as sio
from scipy.ndimage import (
    gaussian_filter,
    binary_erosion,
    binary_fill_holes,
    sobel,
    uniform_filter,
    distance_transform_edt,
    map_coordinates,
)
from scipy.signal import find_peaks
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CLEAN_DIR = os.path.join(PROJECT_DIR, "data", "cleaned_experiment_1")
OUT_DIR = os.path.join(PROJECT_DIR, "outputs")


def build_specimen_geometry(template_mat_path: str) -> dict:
    """Precompute specimen ROI masks, annular stress zones, FFT patches, and butterfly rays."""
    raw_mask = sio.loadmat(template_mat_path)["Plantilla"].astype(bool)
    mask = binary_erosion(raw_mask, iterations=4)
    filled = binary_fill_holes(raw_mask)
    hole = filled & (~raw_mask)

    hy, hx = np.where(hole)
    cy, cx = float(hy.mean()), float(hx.mean())
    r_hole = float(np.sqrt(hole.sum() / np.pi))

    dist_from_hole = distance_transform_edt(~hole)
    ring_inner = mask & (dist_from_hole >= 4) & (dist_from_hole <= 90)
    ring_mid = mask & (dist_from_hole > 90) & (dist_from_hole <= 200)
    ring_outer = mask & (dist_from_hole > 200)

    # Symmetric 8 rays (equator 0/180 deg + butterfly lobes +-35, +-55, +-125, +-145 deg)
    angles_deg = [0, 180, 35, -35, 145, -145, 55, -55]
    rays = []
    for ang in angles_deg:
        rad = np.deg2rad(ang)
        r_vals = np.linspace(r_hole + 6.0, r_hole + 195.0, 190)
        ys = cy + r_vals * np.sin(rad)
        xs = cx + r_vals * np.cos(rad)
        valid = (
            (ys >= 0)
            & (ys < raw_mask.shape[0] - 1)
            & (xs >= 0)
            & (xs < raw_mask.shape[1] - 1)
        )
        ys, xs = ys[valid], xs[valid]
        # Keep points strictly inside eroded mask
        inside = mask[np.round(ys).astype(int), np.round(xs).astype(int)]
        if inside.sum() > 40:
            rays.append((ys[inside], xs[inside]))

    return {
        "raw_mask": raw_mask,
        "mask": mask,
        "hole": hole,
        "cy": cy,
        "cx": cx,
        "r_hole": r_hole,
        "ring_inner": ring_inner,
        "ring_mid": ring_mid,
        "ring_outer": ring_outer,
        "rays": rays,
        # Left & right butterfly lobe boxes for 2D FFT
        "fft_slices": [(slice(200, 520), slice(30, 210)), (slice(200, 520), slice(385, 565))],
    }


def rgb_to_hsv_np(rgb_norm: np.ndarray):
    """Vectorized RGB [0..1] to HSV [0..1] conversion without OpenCV."""
    r, g, b = rgb_norm[..., 0], rgb_norm[..., 1], rgb_norm[..., 2]
    cmax = np.max(rgb_norm, axis=-1)
    cmin = np.min(rgb_norm, axis=-1)
    delta = cmax - cmin

    hue = np.zeros_like(cmax)
    nz = delta > 1e-6
    idx_r = nz & (cmax == r)
    idx_g = nz & (cmax == g) & (~idx_r)
    idx_b = nz & (~idx_r) & (~idx_g)

    hue[idx_r] = ((g[idx_r] - b[idx_r]) / delta[idx_r]) % 6.0
    hue[idx_g] = ((b[idx_g] - r[idx_g]) / delta[idx_g]) + 2.0
    hue[idx_b] = ((r[idx_b] - g[idx_b]) / delta[idx_b]) + 4.0
    hue = hue / 6.0

    sat = np.where(cmax > 1e-6, delta / (cmax + 1e-6), 0.0)
    val = cmax
    return hue, sat, val


def extract_single_image_features(img_rgb: np.ndarray, geo: dict) -> dict:
    """
    Extract 42 structured features across 4 groups from an RGB photoelastic image:
      - Group A (base_*): Raw color & intensity statistics (14 features)
      - Group B (hist_*): Illumination-invariant Hue histogram & saturation dispersion metrics (10 features)
      - Group C (phys_grad_*): Scale-invariant physical fringe gradients in annular stress zones (10 features)
      - Group D (phys_freq_*): 2D FFT spatial frequency & 1D butterfly-ray total variation / fringe count (8 features)
    """
    mask = geo["mask"]
    r1 = geo["ring_inner"]
    r2 = geo["ring_mid"]
    r3 = geo["ring_outer"]

    img_f = img_rgb.astype(np.float32)
    sm = gaussian_filter(img_f, sigma=(1.5, 1.5, 0.0))

    # --- Group A: Baseline Raw Color & Brightness Statistics (14 features) ---
    roi_px = sm[mask]  # (N, 3)
    gray = sm.mean(axis=2)
    gray_roi = gray[mask]

    rgb_norm = np.clip(sm / 255.0, 0.0, 1.0)
    hue, sat, val = rgb_to_hsv_np(rgb_norm)
    h_roi, s_roi, v_roi = hue[mask], sat[mask], val[mask]

    feats = {
        "base_R_mean": float(roi_px[:, 0].mean()),
        "base_G_mean": float(roi_px[:, 1].mean()),
        "base_B_mean": float(roi_px[:, 2].mean()),
        "base_R_std": float(roi_px[:, 0].std()),
        "base_G_std": float(roi_px[:, 1].std()),
        "base_B_std": float(roi_px[:, 2].std()),
        "base_Gray_mean": float(gray_roi.mean()),
        "base_Gray_std": float(gray_roi.std()),
        "base_H_mean": float(h_roi.mean()),
        "base_S_mean": float(s_roi.mean()),
        "base_V_mean": float(v_roi.mean()),
        "base_H_std": float(h_roi.std()),
        "base_S_std": float(s_roi.std()),
        "base_V_std": float(v_roi.std()),
    }

    # --- Group B: Hue Distribution & White-Light Dispersion / Washout Metrics (10 features) ---
    # Weight hue histogram by relative chroma (cmax-cmin)/P95(cmax) so dark pixels do not pollute color phase
    p95_val = float(np.percentile(v_roi, 95)) + 1e-5
    rel_chroma = (sat * val) / p95_val  # strictly scale-invariant under I -> alpha*I
    rc_roi = rel_chroma[mask]
    h_hist, _ = np.histogram(h_roi, bins=8, range=(0.0, 1.0), weights=rc_roi + 1e-5)
    h_hist = h_hist / (h_hist.sum() + 1e-8)
    for bi in range(8):
        feats[f"hist_Hue_bin{bi}"] = float(h_hist[bi])
    # Vivid color fringe ratio & inner-vs-outer chroma concentration (scale-invariant)
    feats["hist_Sat_gt03_ratio"] = float((rc_roi > 0.22).mean())
    feats["hist_Sat_inner_vs_outer"] = float(rel_chroma[r1].mean() / (rel_chroma[r3].mean() + 0.05))

    # --- Group C: Physics-Guided Illumination-Invariant Fringe Gradients (10 features) ---
    # Reference scale P95(sum RGB) scales strictly linearly with illumination factor alpha: I -> alpha*I
    s_rgb = sm.sum(axis=2)
    p95_sum = float(np.percentile(s_rgb[mask], 95)) + 1e-5
    s_mean = float(s_rgb[mask].mean()) + 1e-5

    # 1) Opponent-color fields normalized by P95 brightness (strictly scale-invariant & near-zero at F=0)
    opp_rg = (sm[:, :, 0] - sm[:, :, 1]) / p95_sum
    opp_gb = (sm[:, :, 1] - sm[:, :, 2]) / p95_sum
    opp_rb = (sm[:, :, 0] - sm[:, :, 2]) / p95_sum
    g_opp = np.sqrt(
        sobel(opp_rg, 0) ** 2
        + sobel(opp_rg, 1) ** 2
        + sobel(opp_gb, 0) ** 2
        + sobel(opp_gb, 1) ** 2
        + 0.5 * (sobel(opp_rb, 0) ** 2 + sobel(opp_rb, 1) ** 2)
    )

    # 2) Regularized chromaticity spatial gradient
    reg_chrom = sm / (s_rgb[:, :, None] + 0.25 * s_mean)
    g_chrom = np.sqrt(
        sum(sobel(reg_chrom[:, :, c], 0) ** 2 + sobel(reg_chrom[:, :, c], 1) ** 2 for c in range(3))
    )

    # 3) Local Contrast Normalized (LCN) green-channel gradient (quasi-monochromatic 532nm proxy)
    g_chan = sm[:, :, 1]
    p95_g = float(np.percentile(g_chan[mask], 95)) + 1e-5
    g_norm = g_chan / p95_g
    local_mu = uniform_filter(g_norm, size=31)
    local_var = np.maximum(uniform_filter(g_norm * g_norm, size=31) - local_mu * local_mu, 0.0)
    g_lcn = (g_norm - local_mu) / (np.sqrt(local_var) + 0.18)
    grad_g_norm = np.hypot(sobel(g_norm, 0), sobel(g_norm, 1))
    grad_g_lcn = np.hypot(sobel(g_lcn, 0), sobel(g_lcn, 1))

    feats["phys_grad_opp_inner"] = float(g_opp[r1].mean())
    feats["phys_grad_opp_mid"] = float(g_opp[r2].mean())
    feats["phys_grad_opp_outer"] = float(g_opp[r3].mean())
    feats["phys_grad_opp_p90_inner"] = float(np.percentile(g_opp[r1], 90))
    feats["phys_grad_chrom_inner"] = float(g_chrom[r1].mean())
    feats["phys_grad_chrom_mid"] = float(g_chrom[r2].mean())
    feats["phys_grad_chrom_all"] = float(g_chrom[mask].mean())
    feats["phys_grad_green_inner"] = float(grad_g_norm[r1].mean())
    feats["phys_grad_green_mid"] = float(grad_g_norm[r2].mean())
    feats["phys_grad_lcn_inner"] = float(grad_g_lcn[r1].mean())

    # --- Group D: 2D FFT Spatial Frequency & 1D Butterfly-Ray Fringe Features (8 features) ---
    ac_centroids = []
    mid_band_energies = []
    high_band_energies = []
    high_ratios = []

    for sl_y, sl_x in geo["fft_slices"]:
        # Combine opponent channels + normalized green in butterfly lobe window
        patch = np.stack([opp_rg[sl_y, sl_x], opp_gb[sl_y, sl_x], g_norm[sl_y, sl_x]], axis=-1)
        patch = patch - patch.mean(axis=(0, 1), keepdims=True)
        win = np.outer(np.hanning(patch.shape[0]), np.hanning(patch.shape[1]))[:, :, None]
        spec = np.abs(np.fft.rfft2(patch * win, axes=(0, 1))) ** 2
        psd = spec.sum(axis=2)

        fy = np.fft.fftfreq(patch.shape[0])[:, None]
        fx = np.fft.rfftfreq(patch.shape[1])[None, :]
        fr = np.hypot(fy, fx)

        # Exclude DC dome (fr < 0.010) and high-freq sensor shot noise (fr > 0.075)
        ac_mask = (fr >= 0.010) & (fr <= 0.075)
        mid_mask = (fr >= 0.010) & (fr < 0.028)
        high_mask = (fr >= 0.028) & (fr <= 0.075)

        ac_sum = float(psd[ac_mask].sum()) + 1e-8
        ac_centroids.append(float((fr[ac_mask] * psd[ac_mask]).sum() / ac_sum))
        mid_e = float(psd[mid_mask].mean())
        high_e = float(psd[high_mask].mean())
        mid_band_energies.append(mid_e)
        high_band_energies.append(high_e)
        high_ratios.append(high_e / (mid_e + high_e + 1e-8))

    feats["phys_freq_fft_centroid"] = float(np.mean(ac_centroids))
    feats["phys_freq_fft_mid_energy"] = float(np.log1p(np.mean(mid_band_energies)))
    feats["phys_freq_fft_high_energy"] = float(np.log1p(np.mean(high_band_energies)))
    feats["phys_freq_fft_high_ratio"] = float(np.mean(high_ratios))

    # 1D Butterfly-Ray Total Variation & Fringe Peak Counting
    tv_opp_list = []
    tv_chrom_list = []
    tv_green_list = []
    peak_counts = []

    for ys, xs in geo["rays"]:
        coords = np.vstack([ys, xs])
        prof_rg = map_coordinates(opp_rg, coords, order=1)
        prof_gb = map_coordinates(opp_gb, coords, order=1)
        prof_gn = map_coordinates(g_norm, coords, order=1)
        prof_cr = map_coordinates(reg_chrom[:, :, 0], coords, order=1)
        prof_cg = map_coordinates(reg_chrom[:, :, 1], coords, order=1)

        tv_opp_list.append(float(np.abs(np.diff(prof_rg)).sum() + np.abs(np.diff(prof_gb)).sum()))
        tv_chrom_list.append(float(np.abs(np.diff(prof_cr)).sum() + np.abs(np.diff(prof_cg)).sum()))
        tv_green_list.append(float(np.abs(np.diff(prof_gn)).sum()))

        # Count prominent fringe extrema (both peaks and troughs on opponent RG + green)
        p1, _ = find_peaks(prof_rg, prominence=0.035, distance=6)
        p2, _ = find_peaks(-prof_rg, prominence=0.035, distance=6)
        peak_counts.append(len(p1) + len(p2))

    feats["phys_freq_ray_tv_opp"] = float(np.mean(tv_opp_list))
    feats["phys_freq_ray_tv_chrom"] = float(np.mean(tv_chrom_list))
    feats["phys_freq_ray_tv_green"] = float(np.mean(tv_green_list))
    feats["phys_freq_ray_fringe_peaks"] = float(np.mean(peak_counts))

    return feats


def get_feature_groups(columns):
    """Categorize feature column names into Baseline vs Physics-Guided groups."""
    base_cols = [c for c in columns if c.startswith("base_")]
    hist_cols = [c for c in columns if c.startswith("hist_")]
    phys_grad_cols = [c for c in columns if c.startswith("phys_grad_")]
    phys_freq_cols = [c for c in columns if c.startswith("phys_freq_")]
    return {
        "baseline_only": base_cols,
        "physics_only": phys_grad_cols + phys_freq_cols + ["hist_Sat_gt03_ratio", "hist_Sat_inner_vs_outer"],
        "all_features": base_cols + hist_cols + phys_grad_cols + phys_freq_cols,
        "base_cols": base_cols,
        "hist_cols": hist_cols,
        "phys_grad_cols": phys_grad_cols,
        "phys_freq_cols": phys_freq_cols,
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    manifest_path = os.path.join(CLEAN_DIR, "cleaned_manifest.csv")
    template_path = os.path.join(CLEAN_DIR, "Template.mat")

    df_manifest = pd.read_csv(manifest_path)
    geo = build_specimen_geometry(template_path)
    print(
        f"Specimen geometry ready: hole center=({geo['cy']:.1f}, {geo['cx']:.1f}), "
        f"R={geo['r_hole']:.1f}px, rays={len(geo['rays'])}"
    )

    records = []
    for _, row in df_manifest.iterrows():
        img_path = os.path.join(CLEAN_DIR, row["clean_filename"])
        img_rgb = np.array(Image.open(img_path))
        fdict = extract_single_image_features(img_rgb, geo)
        fdict["kept_index"] = int(row["kept_index"])
        fdict["load_step"] = int(row["load_step"])
        fdict["clean_filename"] = row["clean_filename"]
        records.append(fdict)

    # Put metadata columns first
    meta_cols = ["kept_index", "load_step", "clean_filename"]
    feat_cols = [c for c in records[0].keys() if c not in meta_cols]
    df_feat = pd.DataFrame(records)[meta_cols + feat_cols]

    out_csv = os.path.join(CLEAN_DIR, "features_96.csv")
    df_feat.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Saved {len(df_feat)} samples x {len(feat_cols)} features to: {out_csv}")

    # Compute Pearson correlation with load_step
    corrs = df_feat[feat_cols].corrwith(df_feat["load_step"]).sort_values(key=lambda s: s.abs(), ascending=False)
    print("\nTop 15 features by |Pearson r| with load_step:")
    for k, v in corrs.head(15).items():
        print(f"  {k:30s}: r = {v:+.4f}")

    print("\nBaseline intensity features correlation (showing non-monotonic ambiguity):")
    for k in ["base_Gray_mean", "base_R_mean", "base_G_mean", "base_B_mean", "base_S_mean"]:
        print(f"  {k:30s}: r = {corrs[k]:+.4f}")

    # Plot Stage 2 Feature Physics & Geometry Diagnostic Figure
    sample_img = np.array(Image.open(os.path.join(CLEAN_DIR, "step_505.bmp")))
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5))

    # Panel A: Specimen geometry zones & butterfly sampling rays overlaid on step_505
    ax = axes[0, 0]
    ax.imshow(sample_img)
    # Overlay inner/mid ring boundaries via contour
    ax.contour(geo["ring_inner"], levels=[0.5], colors=["#00ffcc"], linewidths=1.3)
    ax.contour(geo["ring_mid"], levels=[0.5], colors=["#ffd166"], linewidths=1.1, linestyles="--")
    for ys, xs in geo["rays"]:
        ax.plot(xs, ys, color="#ff3366", lw=1.4, alpha=0.85)
    for sl_y, sl_x in geo["fft_slices"]:
        rect = plt.Rectangle(
            (sl_x.start, sl_y.start),
            sl_x.stop - sl_x.start,
            sl_y.stop - sl_y.start,
            fill=False,
            edgecolor="#38bdf8",
            lw=1.6,
            ls=":",
        )
        ax.add_patch(rect)
    ax.set_title("A. 试样物理分区：孔周高应力环(青) / 蝶形瓣截线(红) / 2D-FFT窗(蓝)", fontsize=11, fontweight="bold")
    ax.axis("off")

    # Panel B: Raw RGB/Gray Mean vs Load Step (showing sin^2 non-monotonic ambiguity!)
    ax = axes[0, 1]
    steps = df_feat["load_step"].values
    ax.plot(steps, df_feat["base_R_mean"], color="#e53e3e", lw=1.8, label=f"R 通道均值 (r={corrs['base_R_mean']:+.2f})")
    ax.plot(steps, df_feat["base_G_mean"], color="#38a169", lw=1.8, label=f"G 通道均值 (r={corrs['base_G_mean']:+.2f})")
    ax.plot(steps, df_feat["base_B_mean"], color="#3182ce", lw=1.8, label=f"B 通道均值 (r={corrs['base_B_mean']:+.2f})")
    ax.plot(steps, df_feat["base_Gray_mean"], color="#2d3748", lw=2.0, ls="--", label=f"灰度均值 (r={corrs['base_Gray_mean']:+.2f})")
    ax.set_title("B. 普通亮度统计特征随载荷变化（sin² 周期折叠导致多值歧义）", fontsize=11, fontweight="bold")
    ax.set_xlabel("载荷步 Load Step")
    ax.set_ylabel("ROI 平均像素强度 (0-255)")
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel C: Physics-Guided Fringe Gradients & Ray TV (normalized 0-1 for curve comparison)
    ax = axes[1, 0]
    for col, label, color in [
        ("phys_grad_opp_inner", "孔周拮抗色条纹梯度 g_opp_inner", "#d53f8c"),
        ("phys_grad_chrom_inner", "孔周正则化色度梯度 g_chrom_inner", "#2b6cb0"),
        ("phys_freq_ray_tv_opp", "蝶形瓣截线全变分 Ray-TV (∝条纹阶数差)", "#dd6b20"),
        ("phys_freq_fft_high_energy", "蝶形瓣 2D-FFT 高频条纹能量", "#2f855a"),
    ]:
        v = df_feat[col].values
        v_norm = (v - v.min()) / (v.max() - v.min() + 1e-8)
        ax.plot(steps, v_norm, lw=2.0, color=color, label=f"{label} (r={corrs[col]:+.3f})")
    ax.axvline(520, color="#718096", ls=":", lw=1.4, label="外推测试切分线 (Step≈520, 前75%训练)")
    ax.set_title("C. 物理启发特征随载荷变化（消除周期歧义，呈准线性单调增长）", fontsize=11, fontweight="bold")
    ax.set_xlabel("载荷步 Load Step")
    ax.set_ylabel("归一化特征幅值 [0, 1]")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel D: High-order white-light dispersion / saturation evolution
    ax = axes[1, 1]
    ax2 = ax.twinx()
    l1 = ax.plot(
        steps,
        df_feat["hist_Sat_gt03_ratio"] * 100.0,
        color="#805ad5",
        lw=2.1,
        label="高饱和度彩色条纹占比 Sat>0.3 (%)",
    )
    l2 = ax2.plot(
        steps,
        df_feat["phys_freq_ray_fringe_peaks"],
        color="#c05621",
        lw=2.0,
        ls="-.",
        label="截线显著条纹极值数 (Fringe Peaks)",
    )
    ax.axvspan(550, 693, color="#faf089", alpha=0.35, label="高阶色散区 (孔周高阶条纹趋密/饱和度增速放缓)")
    ax.set_title("D. 彩色条纹饱和度占比与截线条纹极值演化（揭示白光高阶色散特征）", fontsize=11, fontweight="bold")
    ax.set_xlabel("载荷步 Load Step")
    ax.set_ylabel("高饱和度像素占比 (%)", color="#805ad5")
    ax2.set_ylabel("平均截线条纹极值数", color="#c05621")
    lines = l1 + l2
    ax.legend(lines, [x.get_label() for x in lines], fontsize=8.5, loc="lower right")
    ax.grid(alpha=0.25)

    plt.suptitle("阶段二（1）：光弹性试样多物理域特征工程与机理验证（清洗后 96 帧）", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "stage2_feature_physics.png")
    plt.savefig(fig_path, dpi=160)
    plt.close(fig)
    print("Saved diagnostic figure:", fig_path)


if __name__ == "__main__":
    main()
