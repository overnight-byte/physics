import os
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image
import scipy.io as sio
from scipy.ndimage import (
    gaussian_filter,
    binary_erosion,
    sobel,
    uniform_filter,
    distance_transform_edt,
)
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
OUT_DIR = os.path.join(PROJECT_DIR, "outputs")


def build_universal_geometry(template_mat_path: str) -> dict:
    """
    Build geometry-agnostic masks, boundary stress-concentration zones,
    grid chord slices, and pure geometric descriptors for ANY 2D photoelastic specimen.
    Works seamlessly for hole plates, rings, solid disks, and arbitrary multi-pore disks.
    """
    raw_mask = sio.loadmat(template_mat_path)["Plantilla"].astype(bool)
    mask = binary_erosion(raw_mask, iterations=3)
    ys, xs = np.where(mask)
    bbox = (int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max()))

    # Crop to specimen tight bounding box for fast downstream feature computation
    y0, y1, x0, x1 = bbox
    raw_crop = raw_mask[y0 : y1 + 1, x0 : x1 + 1]
    mask_crop = mask[y0 : y1 + 1, x0 : x1 + 1]

    # Distance from every solid pixel to nearest free boundary / pore wall
    dist_map = distance_transform_edt(raw_crop)
    # Characteristic half-width of solid ligaments
    char_scale = max(float(np.hypot(y1 - y0, x1 - x0)), 1.0)
    mean_dist = float(dist_map[mask_crop].mean())
    p90_dist = float(np.percentile(dist_map[mask_crop], 90))

    # Boundary stress-concentration zone (near pore walls / contact edges) vs deeper bulk zone
    split_d = float(np.clip(np.median(dist_map[mask_crop]), 8.0, 28.0))
    zone_bound = mask_crop & (dist_map <= split_d)
    zone_bulk = mask_crop & (dist_map > split_d)
    if zone_bound.sum() < 50:
        zone_bound = mask_crop
    if zone_bulk.sum() < 50:
        zone_bulk = mask_crop

    # Perimeter estimation via morphological boundary (raw_crop ^ eroded_1px)
    er1 = binary_erosion(raw_crop, iterations=1)
    perim_px = float((raw_crop & (~er1)).sum())
    area_px = float(raw_crop.sum()) + 1e-5

    # Pure geometry descriptors (known from specimen mask alone, zero label leakage!)
    geo_scalars = {
        "geo_mask_ratio": float(raw_mask.mean()),
        "geo_perim_area_norm": float(perim_px * char_scale / area_px),
        "geo_ligament_norm": float(mean_dist / char_scale),
        "geo_max_bulk_norm": float(p90_dist / char_scale),
    }

    return {
        "raw_mask": raw_mask,
        "bbox": bbox,
        "raw_crop": raw_crop,
        "mask_crop": mask_crop,
        "zone_bound": zone_bound,
        "zone_bulk": zone_bulk,
        "geo_scalars": geo_scalars,
    }


def rgb_to_hsv_fast(rgb_norm: np.ndarray):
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
    return hue, sat, cmax


def extract_universal_image_features(img_rgb: np.ndarray, ugeo: dict) -> dict:
    """
    Extract 44 universal geometry-agnostic features from an arbitrary photoelastic specimen:
      - Group A (base_*): 12 raw RGB/HSV/Gray statistics (baseline control)
      - Group B (hist_*): 10 relative-chroma weighted Hue histogram & dispersion metrics
      - Group C (phys_grad_*): 12 illumination- & bright/dark-field-invariant gradient quantiles (mean, P75, P90, P95, boundary vs bulk)
      - Group D (phys_freq_*): 6 masked 2D-FFT radial spectral bands & 2D masked chord total variation
      - Group E (geo_*): 4 dimensionless specimen geometry descriptors from Template.mat
    """
    y0, y1, x0, x1 = ugeo["bbox"]
    mask = ugeo["mask_crop"]
    zb = ugeo["zone_bound"]
    zk = ugeo["zone_bulk"]

    crop_f = img_rgb[y0 : y1 + 1, x0 : x1 + 1, :].astype(np.float32)
    sm = gaussian_filter(crop_f, sigma=(1.3, 1.3, 0.0))

    # --- Group A: Raw Color & Brightness Statistics (12 features) ---
    roi_px = sm[mask]
    gray = sm.mean(axis=2)
    gray_roi = gray[mask]
    rgb_norm = np.clip(sm / 255.0, 0.0, 1.0)
    hue, sat, val = rgb_to_hsv_fast(rgb_norm)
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
        "base_S_std": float(s_roi.std()),
    }

    # --- Group B: Illumination-Invariant Chroma & Hue Distribution (10 features) ---
    p95_val = float(np.percentile(v_roi, 95)) + 1e-5
    rel_chroma = (sat * val) / p95_val
    rc_roi = rel_chroma[mask]
    h_hist, _ = np.histogram(h_roi, bins=8, range=(0.0, 1.0), weights=rc_roi + 1e-5)
    h_hist = h_hist / (h_hist.sum() + 1e-8)
    for bi in range(8):
        feats[f"hist_Hue_bin{bi}"] = float(h_hist[bi])
    feats["hist_vivid_ratio"] = float((rc_roi > 0.20).mean())
    feats["hist_chroma_p90"] = float(np.percentile(rc_roi, 90))

    # --- Group C: Universal Force-Chain & Boundary Fringe Gradients (12 features) ---
    # Note: Spatial derivatives of normalized RGB / opponent colors have IDENTICAL magnitude formulas
    # in both Dark-Field (sin^2) and Bright-Field (cos^2 = 1 - sin^2 -> same |grad|)!
    s_rgb = sm.sum(axis=2)
    p95_sum = float(np.percentile(s_rgb[mask], 95)) + 1e-5
    s_mean = float(s_rgb[mask].mean()) + 1e-5

    opp_rg = (sm[:, :, 0] - sm[:, :, 1]) / p95_sum
    opp_gb = (sm[:, :, 1] - sm[:, :, 2]) / p95_sum
    opp_rb = (sm[:, :, 0] - sm[:, :, 2]) / p95_sum

    # Erode 1 more px for gradient evaluation so zero-padded mask borders NEVER contaminate gradients!
    grad_mask = binary_erosion(mask, iterations=2)
    if grad_mask.sum() < 50:
        grad_mask = mask
    zb_g = zb & grad_mask
    zk_g = zk & grad_mask
    if zb_g.sum() < 20:
        zb_g = grad_mask
    if zk_g.sum() < 20:
        zk_g = grad_mask

    g_opp = np.sqrt(
        sobel(opp_rg, 0) ** 2
        + sobel(opp_rg, 1) ** 2
        + sobel(opp_gb, 0) ** 2
        + sobel(opp_gb, 1) ** 2
        + 0.5 * (sobel(opp_rb, 0) ** 2 + sobel(opp_rb, 1) ** 2)
    )

    reg_chrom = sm / (s_rgb[:, :, None] + 0.25 * s_mean)
    g_chrom = np.sqrt(
        sum(sobel(reg_chrom[:, :, c], 0) ** 2 + sobel(reg_chrom[:, :, c], 1) ** 2 for c in range(3))
    )

    g_chan = sm[:, :, 1] / (float(np.percentile(sm[:, :, 1][mask], 95)) + 1e-5)
    lmu = uniform_filter(g_chan, size=25)
    lvar = np.maximum(uniform_filter(g_chan * g_chan, size=25) - lmu * lmu, 0.0)
    g_lcn = (g_chan - lmu) / (np.sqrt(lvar) + 0.16)
    grad_g = np.hypot(sobel(g_chan, 0), sobel(g_chan, 1))
    grad_lcn = np.hypot(sobel(g_lcn, 0), sobel(g_lcn, 1))

    g_opp_roi = g_opp[grad_mask]
    g_chr_roi = g_chrom[grad_mask]

    feats["phys_grad_opp_mean"] = float(g_opp_roi.mean())
    feats["phys_grad_opp_p75"] = float(np.percentile(g_opp_roi, 75))
    feats["phys_grad_opp_p90"] = float(np.percentile(g_opp_roi, 90))
    feats["phys_grad_opp_p95"] = float(np.percentile(g_opp_roi, 95))
    feats["phys_grad_opp_bound"] = float(g_opp[zb_g].mean())
    feats["phys_grad_opp_bulk"] = float(g_opp[zk_g].mean())

    feats["phys_grad_chrom_mean"] = float(g_chr_roi.mean())
    feats["phys_grad_chrom_p90"] = float(np.percentile(g_chr_roi, 90))
    feats["phys_grad_chrom_bound"] = float(g_chrom[zb_g].mean())
    feats["phys_grad_green_mean"] = float(grad_g[grad_mask].mean())
    feats["phys_grad_green_p90"] = float(np.percentile(grad_g[grad_mask], 90))
    feats["phys_grad_lcn_p90"] = float(np.percentile(grad_lcn[grad_mask], 90))

    # --- Group D: Masked 2D-FFT Spectral Energy & Grid-Chord Total Variation (6 features) ---
    # Zero out outside grad_mask after removing specimen mean so mask silhouette edges are minimized,
    # using soft distance-tapered window inside specimen!
    soft_win = np.clip(distance_transform_edt(mask) / 8.0, 0.0, 1.0)
    f_in = np.stack(
        [
            (opp_rg - opp_rg[mask].mean()) * soft_win,
            (opp_gb - opp_gb[mask].mean()) * soft_win,
            (g_chan - g_chan[mask].mean()) * soft_win,
        ],
        axis=-1,
    )
    # Resize/pad or evaluate normalized cycles/pixel directly via fftfreq
    spec = np.abs(np.fft.rfft2(f_in, axes=(0, 1))) ** 2
    psd = spec.sum(axis=2) / (float(soft_win.sum()) + 1e-5)
    fy = np.fft.fftfreq(f_in.shape[0])[:, None]
    fx = np.fft.rfftfreq(f_in.shape[1])[None, :]
    fr = np.hypot(fy, fx)

    ac_m = (fr >= 0.012) & (fr <= 0.085)
    mid_m = (fr >= 0.012) & (fr < 0.032)
    hi_m = (fr >= 0.032) & (fr <= 0.085)
    ac_sum = float(psd[ac_m].sum()) + 1e-8

    feats["phys_freq_fft_centroid"] = float((fr[ac_m] * psd[ac_m]).sum() / ac_sum)
    feats["phys_freq_fft_mid"] = float(np.log1p(psd[mid_m].mean()))
    feats["phys_freq_fft_high"] = float(np.log1p(psd[hi_m].mean()))
    feats["phys_freq_fft_hi_ratio"] = float(psd[hi_m].mean() / (psd[mid_m].mean() + psd[hi_m].mean() + 1e-8))

    # 2D Grid-Chord Total Variation: average |diff| along valid interior horizontal & vertical steps
    valid_v = grad_mask[1:, :] & grad_mask[:-1, :]
    valid_h = grad_mask[:, 1:] & grad_mask[:, :-1]
    tv_opp_v = np.abs(opp_rg[1:, :] - opp_rg[:-1, :])[valid_v].mean() + np.abs(opp_gb[1:, :] - opp_gb[:-1, :])[valid_v].mean()
    tv_opp_h = np.abs(opp_rg[:, 1:] - opp_rg[:, :-1])[valid_h].mean() + np.abs(opp_gb[:, 1:] - opp_gb[:, :-1])[valid_h].mean()
    # Multiply by characteristic specimen size so TV measures TOTAL fringe count across the specimen!
    char_len = np.sqrt(float(mask.sum()))
    feats["phys_freq_chord_tv_opp"] = float(0.5 * (tv_opp_v + tv_opp_h) * char_len)
    tv_g = 0.5 * (
        np.abs(g_chan[1:, :] - g_chan[:-1, :])[valid_v].mean()
        + np.abs(g_chan[:, 1:] - g_chan[:, :-1])[valid_h].mean()
    )
    feats["phys_freq_chord_tv_green"] = float(tv_g * char_len)

    # --- Group E: Specimen Geometry Scalars (4 features) ---
    feats.update(ugeo["geo_scalars"])
    return feats


def get_universal_feature_groups(columns):
    base_cols = [c for c in columns if c.startswith("base_")]
    hist_cols = [c for c in columns if c.startswith("hist_")]
    phys_grad_cols = [c for c in columns if c.startswith("phys_grad_")]
    phys_freq_cols = [c for c in columns if c.startswith("phys_freq_")]
    geo_cols = [c for c in columns if c.startswith("geo_")]
    return {
        "base_cols": base_cols,
        "physics_linear_cols": phys_grad_cols + phys_freq_cols + ["hist_vivid_ratio", "hist_chroma_p90"] + geo_cols,
        "invariant_tree_cols": hist_cols + phys_grad_cols + phys_freq_cols + geo_cols,
        "all_cols": base_cols + hist_cols + phys_grad_cols + phys_freq_cols + geo_cols,
    }


def main():
    t0 = time.time()
    manifest_df = pd.read_csv(os.path.join(DATA_DIR, "all_cleaned_manifest.csv"))

    # Prebuild geometry per experiment (1..9)
    ugeos = {}
    for exp_id in range(1, 10):
        tpath = os.path.join(DATA_DIR, f"cleaned_experiment_{exp_id}", "Template.mat")
        ugeos[exp_id] = build_universal_geometry(tpath)

    def process_row(row_tuple):
        idx, row = row_tuple
        exp_id = int(row["experiment_id"])
        fpath = os.path.join(DATA_DIR, f"cleaned_experiment_{exp_id}", row["clean_filename"])
        im = np.array(Image.open(fpath))
        fd = extract_universal_image_features(im, ugeos[exp_id])
        meta = {
            "global_index": idx,
            "experiment_id": exp_id,
            "specimen_type": row["specimen_type"],
            "kept_index": int(row["kept_index"]),
            "load_step": int(row["load_step"]),
            "active_step": int(row["active_step"]),
            "normalized_load": float(row["normalized_load"]),
            "clean_filename": row["clean_filename"],
        }
        meta.update(fd)
        return meta

    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(process_row, manifest_df.iterrows()))

    df_out = pd.DataFrame(records)
    out_csv = os.path.join(DATA_DIR, "features_all_719.csv")
    df_out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Extracted {len(df_out)} samples x {len(df_out.columns)-8} universal features in {time.time()-t0:.1f}s -> {out_csv}")

    # Check within-experiment & global correlation with normalized_load!
    feat_cols = [c for c in df_out.columns if c not in ("global_index", "experiment_id", "specimen_type", "kept_index", "load_step", "active_step", "normalized_load", "clean_filename")]
    global_corrs = df_out[feat_cols].corrwith(df_out["normalized_load"]).sort_values(key=lambda s: s.abs(), ascending=False)
    print("\nTop 12 Universal Features by Global |Pearson r| across ALL 719 multi-specimen frames:")
    for k, v in global_corrs.head(12).items():
        print(f"  {k:28s}: global r = {v:+.4f}")

    print("\nMean Within-Experiment |r| for key features vs Baseline Gray_mean:")
    for col in ["phys_grad_opp_p90", "phys_freq_chord_tv_opp", "phys_grad_chrom_p90", "base_Gray_mean"]:
        per_exp_r = [df_out[df_out["experiment_id"] == e][col].corr(df_out[df_out["experiment_id"] == e]["normalized_load"]) for e in range(1, 10)]
        print(f"  {col:28s}: per-exp r = {[round(x, 3) for x in per_exp_r]} | mean r = {np.mean(per_exp_r):+.4f}")


if __name__ == "__main__":
    main()
