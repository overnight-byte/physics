"""
Core Physics & Validation Suite Aligned 1-to-1 with the 4-Page Paper:
  "基于物理引导机器学习的白光光弹性载荷反演与适用边界探究"

Reproduces all paper physics simulations, amplitude-normalized fringe frequency (k_bar)
experiments, and in-house washed-out Brazilian disk validations into paper/results/:
  1. White-Light RGB Washout Sweep (N0 = 0..14): demonstrates classic G^2 turnover vs k_bar linearity.
  2. MultiPolar Exp 1 (+k_bar): 7-fold interpolation & 75%->25% extrapolation breakthrough.
  3. MultiPolar 5-Porous LOSO (+k_bar) & Dark<->Bright Cross-Polarity Transfer (Exp 2 <-> Exp 3).
  4. In-House Washed-Out Brazilian Disk (F = 48..708):
       - Strict single-image percentile-adaptive disk ROI segmentation
       - Real washout gradient reversal (r = -0.941) vs scalar flank k_bar (r = +0.9971) & MultiPolar zero-shot (r = +0.9982)
       - 9-fold blind LOOCV & high-load extrapolation (F <= 472 -> 583, 708)
       - 3-axis photometric stress test (Dimming 70%/40%, Stray light +15/+35, White-balance Warm/Cool)
       - Cross-device two-point calibration (Span >= 200) & heavy read-noise stability (sigma_n = 15)
"""
import os
import sys
import glob
import itertools
import warnings
import numpy as np
import pandas as pd
from PIL import Image
import scipy.io as sio
from scipy.ndimage import (
    gaussian_filter, binary_erosion, sobel, uniform_filter, uniform_filter1d
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
REAL_DIR = os.path.join(DATA_DIR, "real_experiment")
RES_DIR = os.path.join(PROJECT_DIR, "paper", "results")
os.makedirs(RES_DIR, exist_ok=True)
SEED = 42

sys.path.insert(0, PROJECT_DIR)
from extract_features import build_specimen_geometry, extract_single_image_features, get_feature_groups
from extract_universal_features import build_universal_geometry, extract_universal_image_features


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


# =========================================================================
# Core Physics Operators: 2D Fringe Frequency k_bar & Single-Image Disk ROI
# =========================================================================
def compute_2d_fringe_frequency(
    img_rgb: np.ndarray,
    mask: np.ndarray,
    sub_masks: dict = None,
    win_frac: float = 0.22,
    eps_reg: float = 0.018,
) -> dict:
    """
    Amplitude-normalized 2D fringe frequency:
        k_bar = RMS(grad c_AC) / sqrt(RMS(c_AC)^2 + eps_reg^2) * L_char
    Cancels illumination scale I_0, additive stray light beta, bright/dark polarity,
    and white-light high-order washout attenuation A(N).
    """
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    crop = img_rgb[y0:y1 + 1, x0:x1 + 1, :].astype(np.float64)
    mc = mask[y0:y1 + 1, x0:x1 + 1]
    grad_m = binary_erosion(mc, iterations=2)
    if grad_m.sum() < 50:
        grad_m = mc

    sm = gaussian_filter(crop, sigma=(1.2, 1.2, 0.0))
    s_rgb = sm.sum(axis=2)
    span_s = max(float(np.percentile(s_rgb[mc], 95)) - float(np.percentile(s_rgb[mc], 5)), 15.0)

    opp_rg = (sm[:, :, 0] - sm[:, :, 1]) / (span_s + 1e-5)
    opp_gb = (sm[:, :, 1] - sm[:, :, 2]) / (span_s + 1e-5)
    opp_rb = (sm[:, :, 0] - sm[:, :, 2]) / (span_s + 1e-5)
    g_p05 = float(np.percentile(sm[:, :, 1][mc], 5))
    g_p95 = float(np.percentile(sm[:, :, 1][mc], 95))
    g_ch = (sm[:, :, 1] - g_p05) / max(g_p95 - g_p05, 5.0)

    char_len = np.sqrt(float(mc.sum()))
    win = int(np.clip(round(char_len * win_frac), 25, 95))
    if win % 2 == 0:
        win += 1

    m_f = mc.astype(np.float64)
    denom_w = uniform_filter(m_f, size=win) + 1e-6

    def masked_ac(field):
        return (field - uniform_filter(field * m_f, size=win) / denom_w) * m_f

    rg_ac, gb_ac, rb_ac, g_ac = masked_ac(opp_rg), masked_ac(opp_gb), masked_ac(opp_rb), masked_ac(g_ch)

    def k2d(f, mz, eps):
        dx = np.zeros_like(f)
        dy = np.zeros_like(f)
        dx[:, 1:-1] = 0.5 * (f[:, 2:] - f[:, :-2])
        dy[1:-1, :] = 0.5 * (f[2:, :] - f[:-2, :])
        return float(np.sqrt(float(np.mean((dx ** 2 + dy ** 2)[mz])) / (float(np.mean((f ** 2)[mz])) + eps ** 2)) * char_len)

    out = {
        "ray2d_k_rg_all": k2d(rg_ac, grad_m, eps_reg),
        "ray2d_k_gb_all": k2d(gb_ac, grad_m, eps_reg),
        "ray2d_k_rb_all": k2d(rb_ac, grad_m, eps_reg),
        "ray2d_k_g_all": k2d(g_ac, grad_m, eps_reg * 1.5),
    }

    dx_rg, dy_rg = np.zeros_like(rg_ac), np.zeros_like(rg_ac)
    dx_gb, dy_gb = np.zeros_like(gb_ac), np.zeros_like(gb_ac)
    dx_rg[:, 1:-1] = 0.5 * (rg_ac[:, 2:] - rg_ac[:, :-2])
    dy_rg[1:-1, :] = 0.5 * (rg_ac[2:, :] - rg_ac[:-2, :])
    dx_gb[:, 1:-1] = 0.5 * (gb_ac[:, 2:] - gb_ac[:, :-2])
    dy_gb[1:-1, :] = 0.5 * (gb_ac[2:, :] - gb_ac[:-2, :])
    g2_sum = dx_rg ** 2 + dy_rg ** 2 + dx_gb ** 2 + dy_gb ** 2
    ac2_sum = rg_ac ** 2 + gb_ac ** 2
    out["ray2d_k_opp_all"] = float(np.sqrt(np.mean(g2_sum[grad_m]) / (np.mean(ac2_sum[grad_m]) + 2 * eps_reg ** 2)) * char_len)

    if sub_masks:
        for name, smask_full in sub_masks.items():
            sm_c = smask_full[y0:y1 + 1, x0:x1 + 1] & grad_m
            if sm_c.sum() < 30:
                sm_c = grad_m
            out[f"ray2d_k_opp_{name}"] = float(
                np.sqrt(np.mean(g2_sum[sm_c]) / (np.mean(ac2_sum[sm_c]) + 2 * eps_reg ** 2)) * char_len
            )
            out[f"ray2d_k_g_{name}"] = k2d(g_ac, sm_c, eps_reg * 1.5)
    return out


def detect_single_image_disk_roi(img_rgb: np.ndarray) -> dict:
    """Strict single-image percentile-adaptive circular disk segmentation (scale & offset invariant)."""
    H, W, _ = img_rgb.shape
    gray = img_rgb.astype(np.float32).mean(axis=2)
    w_lim = int(W * 0.82)
    roi_search = gray[:, :w_lim]
    bg = float(np.percentile(roi_search, 15))
    hi = float(np.percentile(roi_search, 95))
    thresh = bg + 0.32 * max(hi - bg, 10.0)
    bright = np.zeros((H, W), dtype=bool)
    bright[:, :w_lim] = roi_search > thresh
    ys, _ = np.where(bright)
    cy = float(np.median(ys))
    band = bright[int(cy - 15):int(cy + 15), :]
    col_hits = np.where(band.mean(axis=0) > 0.5)[0]
    rx = 0.5 * float(col_hits[-1] - col_hits[0])
    cx = 0.5 * float(col_hits[0] + col_hits[-1])

    yy, xx = np.ogrid[:H, :W]
    dist_c = np.hypot(yy - cy, xx - cx)
    raw_disk_mask = (dist_c <= 0.96 * rx) & bright
    opt_mask = (dist_c <= 0.93 * rx) & (np.abs(yy - cy) <= 0.75 * rx) & bright
    flank_mask = opt_mask & (np.abs(xx - cx) >= 0.42 * rx)
    center_mask = opt_mask & (np.abs(xx - cx) < 0.35 * rx) & (np.abs(yy - cy) < 0.45 * rx)
    return {
        "cy": cy, "cx": cx, "rx": rx,
        "raw_disk_mask": raw_disk_mask, "opt_mask": opt_mask,
        "flank_mask": flank_mask, "center_mask": center_mask,
    }


def perturb_image(im_u8: np.ndarray, mode: str) -> np.ndarray:
    f = im_u8.astype(np.float32)
    if mode == "Nominal":
        out = f
    elif mode == "Dim_70pct":
        out = f * 0.70
    elif mode == "Dim_40pct":
        out = f * 0.40
    elif mode == "Stray_+15":
        out = f + 15.0
    elif mode == "Stray_+35":
        out = f + 35.0
    elif mode == "WB_Warm":
        out = f.copy(); out[:, :, 0] *= 1.15; out[:, :, 2] *= 0.85
    elif mode == "WB_Cool":
        out = f.copy(); out[:, :, 0] *= 0.85; out[:, :, 2] *= 1.15
    else:
        raise ValueError(f"Unknown photometric mode: {mode}")
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


# =========================================================================
# 1. White-Light RGB Washout Simulation (Fig 1c-d)
# =========================================================================
def run_white_light_washout_sim():
    print("\n[1/4] Running White-Light RGB Washout Simulation (N0 = 0..14)...")
    lams = np.linspace(380.0, 740.0, 361)
    centers, sigmas = (605.0, 540.0, 462.0), (34.0, 36.0, 28.0)
    S = np.zeros((3, len(lams)), dtype=np.float64)
    for c, (mu, sig) in enumerate(zip(centers, sigmas)):
        w = np.exp(-0.5 * ((lams - mu) / sig) ** 2)
        S[c] = w / np.trapz(w, lams)

    N_grid = np.linspace(0.0, 20.0, 4001)
    disp = (550.0 / lams) * (1.0 + 0.03 * (550.0 / lams - 1.0))
    trans = np.sin(np.pi * N_grid[:, None] * disp[None, :]) ** 2
    rgb_lut = np.stack([np.trapz(trans * S[c][None, :], lams, axis=1) for c in range(3)], axis=-1)

    N_sub = N_grid[::10]
    pd.DataFrame({
        "N": N_sub,
        "I_R": rgb_lut[::10, 0], "I_G": rgb_lut[::10, 1], "I_B": rgb_lut[::10, 2],
        "V_G_theory": np.exp(-2.0 * (np.pi ** 2) * ((sigmas[1] / centers[1]) ** 2) * (N_sub ** 2)),
    }).to_csv(os.path.join(RES_DIR, "white_light_lut.csv"), index=False)

    # Diametrically compressed circular disk stress field
    coords = np.linspace(-1.0, 1.0, 361)
    X, Y = np.meshgrid(coords, coords)
    disk_mask = (X ** 2 + Y ** 2) <= 0.999 ** 2
    eps_c2 = 0.045 ** 2
    r1_sq, r2_sq = X ** 2 + (1.0 - Y) ** 2 + eps_c2, X ** 2 + (1.0 + Y) ** 2 + eps_c2
    sx = -2.0 * (X ** 2 * (1.0 - Y) / (r1_sq ** 2) + X ** 2 * (1.0 + Y) / (r2_sq ** 2) - 0.5)
    sy = -2.0 * ((1.0 - Y) ** 3 / (r1_sq ** 2) + (1.0 + Y) ** 3 / (r2_sq ** 2) - 0.5)
    txy = 2.0 * (X * (1.0 - Y) ** 2 / (r1_sq ** 2) - X * (1.0 + Y) ** 2 / (r2_sq ** 2))
    diff = np.sqrt((sx - sy) ** 2 + 4.0 * (txy ** 2))
    tau_tilde = diff / diff[180, 180]
    tau_tilde[~disk_mask] = 0.0

    opt_mask = (X ** 2 + Y ** 2 <= 0.80 ** 2) & (np.abs(Y) <= 0.65)
    flank_mask = opt_mask & (np.abs(X) >= 0.36)

    rows = []
    for N0 in np.linspace(0.0, 14.0, 29):
        N_map = np.clip(N0 * tau_tilde, 0.0, 19.99)
        img = np.stack([np.interp(N_map, N_grid, rgb_lut[:, c]) for c in range(3)], axis=-1)
        rng = np.random.default_rng(int(N0 * 100) + 7)
        img_obs = np.clip(gaussian_filter(img, sigma=(0.8, 0.8, 0.0)) + rng.normal(0, 0.004, img.shape), 0.0, 1.0)
        img_obs[~disk_mask] = 0.0

        gray = img_obs.mean(axis=2)
        rg = img_obs[:, :, 0] - img_obs[:, :, 1]
        gb = img_obs[:, :, 1] - img_obs[:, :, 2]

        gx_g, gy_g = sobel(gray, 1) / 8.0, sobel(gray, 0) / 8.0
        g2_gray = float(np.sqrt(np.mean((gx_g ** 2 + gy_g ** 2)[opt_mask])))
        gx_rg, gy_rg = sobel(rg, 1) / 8.0, sobel(rg, 0) / 8.0
        gx_gb, gy_gb = sobel(gb, 1) / 8.0, sobel(gb, 0) / 8.0
        amp_opp = float(np.sqrt(gx_rg ** 2 + gy_rg ** 2 + gx_gb ** 2 + gy_gb ** 2)[opt_mask].mean())

        rg_ac = rg - uniform_filter(rg, size=65)
        gb_ac = gb - uniform_filter(gb, size=65)

        def k2_reg(f1, f2, m, eps=0.025):
            dx1, dy1 = np.zeros_like(f1), np.zeros_like(f1)
            dx2, dy2 = np.zeros_like(f2), np.zeros_like(f2)
            dx1[:, 1:-1] = 0.5 * (f1[:, 2:] - f1[:, :-2]); dy1[1:-1, :] = 0.5 * (f1[2:, :] - f1[:-2, :])
            dx2[:, 1:-1] = 0.5 * (f2[:, 2:] - f2[:, :-2]); dy2[1:-1, :] = 0.5 * (f2[2:, :] - f2[:-2, :])
            return float(np.sqrt(np.mean((dx1 ** 2 + dy1 ** 2 + dx2 ** 2 + dy2 ** 2)[m]) / (np.mean((f1 ** 2 + f2 ** 2)[m]) + eps ** 2)))

        rows.append({
            "N0": round(float(N0), 2),
            "G2_gray_rms": g2_gray,
            "amp_opp_whole": amp_opp,
            "k2d_reg_whole": k2_reg(rg_ac, gb_ac, opt_mask),
            "k2d_reg_flank": k2_reg(rg_ac, gb_ac, flank_mask),
        })
    df_sim = pd.DataFrame(rows)
    df_sim.to_csv(os.path.join(RES_DIR, "synthetic_washout_sweep.csv"), index=False)
    for col in ["G2_gray_rms", "amp_opp_whole", "k2d_reg_whole", "k2d_reg_flank"]:
        v = df_sim[col].values
        pk = df_sim["N0"].iloc[int(np.argmax(v))]
        r_all = float(np.corrcoef(df_sim["N0"], v)[0, 1])
        m_hi = df_sim["N0"] >= 4.0
        r_hi = float(np.corrcoef(df_sim.loc[m_hi, "N0"], v[m_hi])[0, 1])
        print(f"  {col:15s} | peak N0={pk:4.1f} | r(0..14)={r_all:+.4f} | r(4..14)={r_hi:+.4f}")


# =========================================================================
# 2. MultiPolar Exp 1 (+k_bar) Interp & Extrapolation (Table 1, Fig 2)
# =========================================================================
def run_exp1_kbar():
    print("\n[2/4] Running MultiPolar Exp 1 (+k_bar) Interpolation & Extrapolation...")
    clean1 = os.path.join(DATA_DIR, "cleaned_experiment_1")
    man1 = pd.read_csv(os.path.join(clean1, "cleaned_manifest.csv"))
    geo1 = build_specimen_geometry(os.path.join(clean1, "Template.mat"))

    f_rows, r_rows = [], []
    for _, row in man1.iterrows():
        im = np.array(Image.open(os.path.join(clean1, row["clean_filename"])))
        fd = extract_single_image_features(im, geo1)
        fd["kept_index"] = int(row["kept_index"])
        fd["load_step"] = int(row["load_step"])
        fd["clean_filename"] = row["clean_filename"]
        f_rows.append(fd)
        r_rows.append(compute_2d_fringe_frequency(
            im, geo1["mask"],
            sub_masks={"inner": geo1["ring_inner"], "mid": geo1["ring_mid"], "outer": geo1["ring_outer"]},
            eps_reg=0.015,
        ))

    df1 = pd.DataFrame(f_rows)
    df1.to_csv(os.path.join(clean1, "features_96.csv"), index=False, encoding="utf-8-sig")
    df_full = pd.concat([df1, pd.DataFrame(r_rows)], axis=1)
    y1 = df_full["load_step"].values.astype(np.float64)

    feat_cols = [c for c in df1.columns if c not in ("kept_index", "load_step", "clean_filename")]
    grps = get_feature_groups(feat_cols)
    ray_cols = list(r_rows[0].keys())
    orig_phys = grps["phys_grad_cols"] + grps["phys_freq_cols"] + ["hist_Sat_gt03_ratio", "hist_Sat_inner_vs_outer"]

    block_ids = np.arange(len(df1)) // 6
    ext_tr = np.arange(len(df1)) < 72
    ext_te = ~ext_tr

    out_rows = []
    for name, cols in [
        ("Baseline (Raw RGB/Gray)", grps["base_cols"]),
        ("Orig Physics-Ridge (No k_bar)", orig_phys),
        ("Unified Physics-Ridge (+k_bar)", orig_phys + ray_cols),
    ]:
        oof = np.full(len(df1), np.nan)
        for fold in range(7):
            te = np.isin(block_ids, [fold + 1, fold + 8])
            est = Pipeline([("s", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(-2, 3, 40)))])
            est.fit(df_full.loc[~te, cols].values, y1[~te])
            oof[te] = est.predict(df_full.loc[te, cols].values)
        ev = ~np.isnan(oof)

        est_e = Pipeline([("s", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(-2, 3, 40)))])
        est_e.fit(df_full.loc[ext_tr, cols].values, y1[ext_tr])
        p_ext = est_e.predict(df_full.loc[ext_te, cols].values)

        out_rows.append({
            "Model": name,
            "Interp_R2": round(float(r2_score(y1[ev], oof[ev])), 4),
            "Interp_MAE": round(float(mean_absolute_error(y1[ev], oof[ev])), 2),
            "Interp_MAE_pct": round(float(mean_absolute_error(y1[ev], oof[ev]) / 693.0 * 100.0), 2),
            "Extrap_MAE": round(float(mean_absolute_error(y1[ext_te], p_ext)), 2),
            "Extrap_PredMax": round(float(p_ext.max()), 1),
            "Extrap_Trend_r": round(float(np.corrcoef(y1[ext_te], p_ext)[0, 1]), 4),
        })
    df_res = pd.DataFrame(out_rows)
    df_res.to_csv(os.path.join(RES_DIR, "exp1_kbar_benchmark.csv"), index=False, encoding="utf-8-sig")
    print(df_res.to_string(index=False))


# =========================================================================
# 3. MultiPolar 5-Porous LOSO (+k_bar) & Bright<->Dark Transfer (Table 2, Fig 3)
# =========================================================================
def run_loso_and_polarity_kbar():
    print("\n[3/4] Running 5-Porous LOSO (+k_bar) & Bright<->Dark Zero-Shot Transfer...")
    df719 = pd.read_csv(os.path.join(DATA_DIR, "features_all_719.csv"))
    ugeos = {e: build_universal_geometry(os.path.join(DATA_DIR, f"cleaned_experiment_{e}", "Template.mat")) for e in range(1, 10)}

    ray_rows = []
    for _, row in df719.iterrows():
        e = int(row["experiment_id"])
        im = np.array(Image.open(os.path.join(DATA_DIR, f"cleaned_experiment_{e}", row["clean_filename"])))
        ug = ugeos[e]
        y0, y1b, x0, x1b = ug["bbox"]
        zb_full = np.zeros_like(ug["raw_mask"], dtype=bool); zb_full[y0:y1b + 1, x0:x1b + 1] = ug["zone_bound"]
        zk_full = np.zeros_like(ug["raw_mask"], dtype=bool); zk_full[y0:y1b + 1, x0:x1b + 1] = ug["zone_bulk"]
        m_full = np.zeros_like(ug["raw_mask"], dtype=bool); m_full[y0:y1b + 1, x0:x1b + 1] = ug["mask_crop"]
        ray_rows.append(compute_2d_fringe_frequency(im, m_full, sub_masks={"bound": zb_full, "bulk": zk_full}, eps_reg=0.018))

    df_ext = pd.concat([df719, pd.DataFrame(ray_rows)], axis=1)
    ray_cols = list(ray_rows[0].keys())
    phys_orig = [c for c in df719.columns if c.startswith(("phys_grad_", "phys_freq_"))] + ["hist_vivid_ratio", "hist_chroma_p90"]
    phys_plus = phys_orig + ray_cols

    for c in phys_plus:
        df_ext[f"tare_{c}"] = 0.0
    for e in range(1, 10):
        m = df_ext["experiment_id"] == e
        f0 = df_ext.loc[m, phys_plus].iloc[0]
        for c in phys_plus:
            df_ext.loc[m, f"tare_{c}"] = df_ext.loc[m, c] - float(f0[c])

    exp_ids = df_ext["experiment_id"].values
    y_pct = df_ext["normalized_load"].values * 100.0

    loso_rows = []
    for label, cols in [
        ("Orig_Physics_Ridge (No Tare)", phys_orig),
        ("Orig_Physics_Ridge (With F=0 Tare)", [f"tare_{c}" for c in phys_orig]),
        ("Unified_Physics_kbar (With F=0 Tare)", [f"tare_{c}" for c in phys_plus]),
    ]:
        maes, r2s = [], []
        rec = {"Config": label}
        for e_te in range(5, 10):
            te = exp_ids == e_te
            tr = (exp_ids >= 5) & (~te)
            est = Pipeline([("s", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(0, 4, 40)))])
            est.fit(df_ext.loc[tr, cols].values, y_pct[tr])
            p = np.clip(est.predict(df_ext.loc[te, cols].values), 0.0, 105.0)
            m_e, r_e = float(mean_absolute_error(y_pct[te], p)), float(r2_score(y_pct[te], p))
            maes.append(m_e); r2s.append(r_e)
            rec[f"Exp{e_te}_MAE"] = round(m_e, 2)
        rec["Mean_MAE_pct"] = round(float(np.mean(maes)), 2)
        rec["Mean_R2"] = round(float(np.mean(r2s)), 4)
        loso_rows.append(rec)
    df_loso = pd.DataFrame(loso_rows)
    df_loso.to_csv(os.path.join(RES_DIR, "loso_kbar_comparison.csv"), index=False, encoding="utf-8-sig")
    print(df_loso.to_string(index=False))

    # Bright (Exp 3) <-> Dark (Exp 2) Cross-Polarity Zero-Shot
    base_cols = [c for c in df719.columns if c.startswith("base_")]
    pol_rows = []
    for tr_e, te_e, direction in [(3, 2, "Bright(Exp3)->Dark(Exp2)"), (2, 3, "Dark(Exp2)->Bright(Exp3)")]:
        tr, te = (exp_ids == tr_e), (exp_ids == te_e)
        for mname, cols in [
            ("Baseline (Raw)", base_cols),
            ("Physics-Ridge", phys_orig),
            ("k_bar Only (F=0 Tare)", [f"tare_{c}" for c in ray_cols]),
        ]:
            est = Pipeline([("s", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(-1, 3.5, 40)))])
            est.fit(df_ext.loc[tr, cols].values, y_pct[tr])
            p_raw = est.predict(df_ext.loc[te, cols].values)
            p_clip = np.clip(p_raw, 0.0, 105.0)
            pol_rows.append({
                "Direction": direction, "Model": mname,
                "ZeroShot_r": round(float(np.corrcoef(y_pct[te], p_raw)[0, 1]), 4),
                "MAE_pct": round(float(mean_absolute_error(y_pct[te], p_clip)), 2),
                "R2": round(float(r2_score(y_pct[te], p_clip)), 4),
            })
    df_pol = pd.DataFrame(pol_rows)
    df_pol.to_csv(os.path.join(RES_DIR, "cross_polarity_exp2_exp3.csv"), index=False, encoding="utf-8-sig")
    print(df_pol.to_string(index=False))


# =========================================================================
# 4. In-House Washed-Out Brazilian Disk Validation (Fig 4)
# =========================================================================
def _fit_719_physics_ridge():
    df = pd.read_csv(os.path.join(DATA_DIR, "features_all_719.csv"))
    phys_cols = [c for c in df.columns if c.startswith(("phys_grad_", "phys_freq_"))] + ["hist_vivid_ratio", "hist_chroma_p90"]
    geo_cols = [c for c in df.columns if c.startswith("geo_")]
    tare_cols = []
    for c in phys_cols:
        tc = f"tare_{c}"
        tare_cols.append(tc)
        df[tc] = 0.0
    for e in sorted(df["experiment_id"].unique()):
        m = df["experiment_id"] == e
        f0 = df.loc[m, phys_cols].iloc[0]
        for c in phys_cols:
            df.loc[m, f"tare_{c}"] = df.loc[m, c] - float(f0[c])
    inter_cols = []
    for gc in ["geo_mask_ratio", "geo_ligament_norm"]:
        for pc in ["tare_phys_grad_opp_p90", "tare_phys_grad_chrom_p90", "tare_phys_freq_chord_tv_opp"]:
            ic = f"inter_{pc}_x_{gc}"
            df[ic] = df[pc] * df[gc]
            inter_cols.append(ic)
    cols_joint = phys_cols + tare_cols + geo_cols + inter_cols
    est = Pipeline([("s", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(0, 4, 40)))])
    est.fit(df[cols_joint].values, df["normalized_load"].values * 100.0)
    return est, cols_joint, phys_cols


def extract_real_disk_features(im: np.ndarray, flank_win: int = 115) -> tuple:
    roi = detect_single_image_disk_roi(im)
    opt_mask, flank_mask, center_mask = roi["opt_mask"], roi["flank_mask"], roi["center_mask"]
    cy, cx, rx = roi["cy"], roi["cx"], roi["rx"]
    sm = gaussian_filter(im.astype(np.float64), sigma=(1.8, 1.8, 0.0))

    px = sm[opt_mask]
    cmax, cmin = sm.max(axis=2), sm.min(axis=2)
    chroma = (cmax - cmin) / (cmax + 5.0)
    feats = {
        "base_R_mean": float(px[:, 0].mean()), "base_G_mean": float(px[:, 1].mean()), "base_B_mean": float(px[:, 2].mean()),
        "base_R_std": float(px[:, 0].std()), "base_G_std": float(px[:, 1].std()), "base_B_std": float(px[:, 2].std()),
        "base_Chroma_mean": float(chroma[opt_mask].mean()), "base_Chroma_center": float(chroma[center_mask].mean()),
    }

    p95_s = float(np.percentile(sm.sum(axis=2)[opt_mask], 95)) + 1e-5
    opp_rg = (sm[:, :, 0] - sm[:, :, 1]) / p95_s
    opp_gb = (sm[:, :, 1] - sm[:, :, 2]) / p95_s
    feats["amp_grad_whole"] = float(np.hypot(sobel(opp_rg, axis=1), sobel(opp_gb, axis=1))[opt_mask].mean())

    strip = sm[int(cy - 0.32 * rx):int(cy + 0.32 * rx), int(cx - 0.91 * rx):int(cx + 0.91 * rx), :]
    rg, gb, rb, g_ch = strip[:, :, 0] - strip[:, :, 1], strip[:, :, 1] - strip[:, :, 2], strip[:, :, 0] - strip[:, :, 2], strip[:, :, 1]

    def rk(a):
        return float(np.sqrt(np.mean(np.diff(a, axis=1) ** 2)) / (np.sqrt(np.mean(a ** 2)) + 1e-5))

    Ws = rg.shape[1]
    fl_l, fl_r = slice(0, int(0.36 * Ws)), slice(int(0.64 * Ws), Ws)

    # Optimal W=115 scalar flank k_bar
    rg_ac_115 = rg - uniform_filter1d(rg, size=flank_win, axis=1)
    feats["k_flank_w115"] = 0.5 * (rk(rg_ac_115[:, fl_l]) + rk(rg_ac_115[:, fl_r]))

    # Multi-channel W=85 physics features for Transfer-Physics & GBDT
    rg_ac = rg - uniform_filter1d(rg, size=85, axis=1)
    gb_ac = gb - uniform_filter1d(gb, size=85, axis=1)
    rb_ac = rb - uniform_filter1d(rb, size=85, axis=1)
    g_ac = g_ch - uniform_filter1d(g_ch, size=85, axis=1)
    feats["phys_k_rg_full"] = rk(rg_ac)
    feats["phys_k_gb_full"] = rk(gb_ac)
    feats["phys_k_rb_full"] = rk(rb_ac)
    feats["phys_k_green_full"] = rk(g_ac)
    feats["phys_k_rg_flank"] = 0.5 * (rk(rg_ac[:, fl_l]) + rk(rg_ac[:, fl_r]))
    feats["phys_k_gb_flank"] = 0.5 * (rk(gb_ac[:, fl_l]) + rk(gb_ac[:, fl_r]))
    feats["phys_zc_rg"] = float((np.diff(np.sign(rg_ac), axis=1) != 0).sum(axis=1).mean())
    feats["phys_zc_rb"] = float((np.diff(np.sign(rb_ac), axis=1) != 0).sum(axis=1).mean())

    rg_unit = rg_ac / (np.sqrt(np.mean(rg_ac ** 2, axis=1, keepdims=True)) + 1e-5)
    psd_x = (np.abs(np.fft.rfft(rg_unit * np.hanning(Ws)[None, :], axis=1)) ** 2).mean(axis=0)
    fx = np.fft.rfftfreq(Ws)
    fv, fh = (fx >= 0.005) & (fx <= 0.065), (fx >= 0.013) & (fx <= 0.055)
    feats["phys_fft_x_centroid"] = float((fx[fv] * psd_x[fv]).sum() / (psd_x[fv].sum() + 1e-8))
    feats["phys_fft_x_high_ratio"] = float(psd_x[fh].sum() / (psd_x[fv].sum() + 1e-8))
    feats["phys_washout_index"] = float(chroma[flank_mask].mean() / (chroma[center_mask].mean() + 1e-4))
    return feats, roi


def run_real_disk_validation():
    print("\n[4/4] Running In-House Washed-Out Disk Validation & 3-Axis Photometric Stress Test...")
    est_719, cols_joint, phys_c = _fit_719_physics_ridge()

    img_paths = sorted(glob.glob(os.path.join(REAL_DIR, "*.jpg")), key=lambda p: float(os.path.splitext(os.path.basename(p))[0]))
    loads = np.array([float(os.path.splitext(os.path.basename(p))[0]) for p in img_paths])
    raw_imgs = [np.array(Image.open(p)) for p in img_paths]

    real_rows, univ_rows = [], []
    tmp_mat = os.path.join(RES_DIR, "_tmp_mask.mat")
    for im, lv in zip(raw_imgs, loads):
        fd, roi = extract_real_disk_features(im, flank_win=115)
        fd["load"] = lv
        real_rows.append(fd)
        sio.savemat(tmp_mat, {"Plantilla": roi["raw_disk_mask"].astype(np.uint8)})
        univ_rows.append(extract_universal_image_features(im, build_universal_geometry(tmp_mat)))
    if os.path.exists(tmp_mat):
        os.remove(tmp_mat)

    df_real = pd.DataFrame(real_rows)
    df_u = pd.DataFrame(univ_rows)
    for c in phys_c:
        df_u[f"tare_{c}"] = df_u[c]
    for gc in ["geo_mask_ratio", "geo_ligament_norm"]:
        for pc in ["tare_phys_grad_opp_p90", "tare_phys_grad_chrom_p90", "tare_phys_freq_chord_tv_opp"]:
            df_u[f"inter_{pc}_x_{gc}"] = df_u[pc] * df_u[gc]
    df_real["zs_joint_self"] = est_719.predict(df_u[cols_joint].values)
    df_real.to_csv(os.path.join(RES_DIR, "real_disk_features.csv"), index=False, encoding="utf-8-sig")

    print(f"  Amp Gradient vs Load       : r = {np.corrcoef(loads, df_real['amp_grad_whole'])[0, 1]:+.4f} (washout reversal!)")
    print(f"  Scalar Flank k_bar (W=115) : r = {np.corrcoef(loads, df_real['k_flank_w115'])[0, 1]:+.4f}")
    print(f"  MultiPolar 719 Zero-Shot   : r = {np.corrcoef(loads, df_real['zs_joint_self'])[0, 1]:+.4f}")

    # LOOCV & High-Load Extrapolation (48..472 -> 583, 708)
    base_c = [c for c in df_real.columns if c.startswith("base_")]
    phys_c_real = [c for c in df_real.columns if c.startswith("phys_")]
    transfer_c = ["zs_joint_self", "phys_k_rg_flank", "phys_zc_rg"]
    tr_ext, te_ext = loads <= 472, loads > 472

    metric_rows = []
    # Scalar k_flank (W=115)
    kv = df_real["k_flank_w115"].values
    loo_k = np.array([np.polyval(np.polyfit(kv[np.arange(len(loads)) != i], loads[np.arange(len(loads)) != i], 1), kv[i]) for i in range(len(loads))])
    ext_k = np.polyval(np.polyfit(kv[tr_ext], loads[tr_ext], 1), kv)
    metric_rows.append({
        "Model": "Scalar_k_flank (W=115)",
        "LOOCV_R2": round(float(r2_score(loads, loo_k)), 4),
        "LOOCV_MAE": round(float(mean_absolute_error(loads, loo_k)), 2),
        "LOOCV_MAE_pct": round(float(mean_absolute_error(loads, loo_k) / 708.0 * 100.0), 2),
        "Extrap_708_Pred": round(float(ext_k[-1]), 1),
        "Extrap_MAE": round(float(mean_absolute_error(loads[te_ext], ext_k[te_ext])), 1),
    })

    for mname, fn, cols in [
        ("Transfer_Physics (MultiPolar)", lambda: Pipeline([("s", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(-2, 2, 40)))]), transfer_c),
        ("Baseline (Raw RGB/Chroma)", lambda: Pipeline([("s", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(-1, 3, 30)))]), base_c),
        ("GBDT (Physics Features)", lambda: GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=2, random_state=SEED), phys_c_real),
    ]:
        loo = np.zeros(len(loads))
        for i in range(len(loads)):
            tr = np.arange(len(loads)) != i
            est = fn(); est.fit(df_real.loc[tr, cols].values, loads[tr])
            loo[i] = float(est.predict(df_real.loc[[i], cols].values)[0])
        est_e = fn(); est_e.fit(df_real.loc[tr_ext, cols].values, loads[tr_ext])
        pe = est_e.predict(df_real[cols].values)
        metric_rows.append({
            "Model": mname,
            "LOOCV_R2": round(float(r2_score(loads, loo)), 4),
            "LOOCV_MAE": round(float(mean_absolute_error(loads, loo)), 2),
            "LOOCV_MAE_pct": round(float(mean_absolute_error(loads, loo) / 708.0 * 100.0), 2),
            "Extrap_708_Pred": round(float(pe[-1]), 1),
            "Extrap_MAE": round(float(mean_absolute_error(loads[te_ext], pe[te_ext])), 1),
        })
    df_met = pd.DataFrame(metric_rows)
    df_met.to_csv(os.path.join(RES_DIR, "real_disk_metrics.csv"), index=False, encoding="utf-8-sig")
    print(df_met.to_string(index=False))

    # Cross-device 2-point calibration (Span >= 200 -> 22 pairs)
    zs = df_real["zs_joint_self"].values
    maes_2pt = []
    for i, j in itertools.combinations(range(len(loads)), 2):
        if loads[j] - loads[i] >= 200:
            slope = (loads[j] - loads[i]) / (zs[j] - zs[i])
            preds = loads[i] + slope * (zs - zs[i])
            te_idx = [k for k in range(len(loads)) if k not in (i, j)]
            maes_2pt.append(float(mean_absolute_error(loads[te_idx], preds[te_idx])))
    print(f"  2-Point Calibration (Span>=200, n={len(maes_2pt)} pairs): Mean Blind MAE = {np.mean(maes_2pt):.2f} ({np.mean(maes_2pt)/708*100:.2f}% FS)")

    # Heavy read-noise check (sigma_n = 15)
    rng = np.random.default_rng(42)
    ks_noisy = [extract_real_disk_features(np.clip(im.astype(np.float64) + rng.normal(0, 15.0, im.shape), 0, 255).astype(np.uint8), flank_win=85)[0]["phys_k_rg_flank"] for im in raw_imgs]
    print(f"  Heavy Sensor Noise (sigma_n=15) Flank k_bar r = {np.corrcoef(loads, ks_noisy)[0, 1]:+.4f}")

    # 3-Axis Photometric Stress Test (Train ONLY on Nominal -> Test on Perturbed)
    modes = ["Nominal", "Dim_70pct", "Dim_40pct", "Stray_+15", "Stray_+35", "WB_Warm", "WB_Cool"]
    mode_dfs = {m: pd.DataFrame([extract_real_disk_features(perturb_image(im, m), flank_win=115)[0] for im in raw_imgs]) for m in modes}
    df_nom = mode_dfs["Nominal"]

    stress_rows = []
    # Scalar k_flank (W=115)
    rec_k = {"Model": "Scalar_k_flank (W=115)"}
    kn = df_nom["k_flank_w115"].values
    for mode in modes:
        kt = mode_dfs[mode]["k_flank_w115"].values
        preds = np.array([np.polyval(np.polyfit(kn[np.arange(len(loads)) != i], loads[np.arange(len(loads)) != i], 1), kt[i]) for i in range(len(loads))])
        rec_k[f"{mode}_MAE"] = round(float(mean_absolute_error(loads, preds)), 2)
    stress_rows.append(rec_k)

    # Baseline & GBDT (Note: match W=85 physics features without washout_index for GBDT stress test)
    gb_cols = [c for c in phys_c_real if c not in ("phys_zc_rb", "phys_washout_index")]
    for mname, fn, cols in [
        ("Baseline (Raw RGB/Chroma)", lambda: Pipeline([("s", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(-1, 3, 30)))]), base_c),
        ("GBDT (Physics Features)", lambda: GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=2, random_state=SEED), gb_cols),
    ]:
        rec = {"Model": mname}
        for mode in modes:
            preds = np.zeros(len(loads))
            for i in range(len(loads)):
                tr = np.arange(len(loads)) != i
                est = fn(); est.fit(df_nom.loc[tr, cols].values, loads[tr])
                preds[i] = float(est.predict(mode_dfs[mode].loc[[i], cols].values)[0])
            rec[f"{mode}_MAE"] = round(float(mean_absolute_error(loads, preds)), 1)
        stress_rows.append(rec)

    df_stress = pd.DataFrame(stress_rows)
    df_stress.to_csv(os.path.join(RES_DIR, "real_photometric_stress.csv"), index=False, encoding="utf-8-sig")
    print("\n--- 3-Axis Photometric Stress Test on Real Washed-Out Disk ---")
    print(df_stress.to_string(index=False))


if __name__ == "__main__":
    run_white_light_washout_sim()
    run_exp1_kbar()
    run_loso_and_polarity_kbar()
    run_real_disk_validation()
    print("\nALL PAPER EXPERIMENTS COMPLETED SUCCESSFULLY!")
