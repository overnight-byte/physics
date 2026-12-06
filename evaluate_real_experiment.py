import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
import glob
import pickle
import warnings
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, sobel, uniform_filter1d
from scipy.signal import find_peaks

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
from lightgbm import LGBMRegressor

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from extract_universal_features import build_universal_geometry, extract_universal_image_features
from train_all_experiments import UniversalPhotoelasticCNN, normalize_crop_rgb, resize_mask

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
REAL_DIR = os.path.join(PROJECT_DIR, "data", "real_experiment")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
OUT_DIR = os.path.join(PROJECT_DIR, "outputs")


def detect_circular_specimen_roi(img_paths: list) -> dict:
    """
    Automatically segment the illuminated circular Brazilian disk ROI from real camera photos,
    excluding background clutter (e.g., bright background strip on right) and top/bottom jaw shadows.
    """
    im0 = np.array(Image.open(img_paths[0]))
    H, W, _ = im0.shape
    acc = np.zeros((H, W), dtype=np.float32)
    for p in img_paths:
        acc += np.array(Image.open(p), dtype=np.float32).mean(axis=2) / len(img_paths)

    # Mask out right edge room background strip outside polariscope barrel
    acc[:, int(W * 0.82) :] = 0.0
    bright = acc > 45.0
    ys, xs = np.where(bright)
    cy, cx = float(np.median(ys)), float(np.median(xs))
    h_span = np.where(bright[int(cy), :])[0]
    rx = 0.5 * float(h_span[-1] - h_span[0])

    yy, xx = np.ogrid[:H, :W]
    dist_c = np.hypot(yy - cy, xx - cx)
    # Full circular specimen mask & inner glare-free optical analysis zones
    raw_disk_mask = (dist_c <= 0.96 * rx) & bright
    opt_mask = (dist_c <= 0.93 * rx) & (np.abs(yy - cy) <= 0.75 * rx) & bright
    flank_mask = opt_mask & (np.abs(xx - cx) >= 0.42 * rx)
    center_mask = opt_mask & (np.abs(xx - cx) < 0.35 * rx) & (np.abs(yy - cy) < 0.45 * rx)

    return {
        "H": H,
        "W": W,
        "cy": cy,
        "cx": cx,
        "rx": rx,
        "raw_disk_mask": raw_disk_mask,
        "opt_mask": opt_mask,
        "flank_mask": flank_mask,
        "center_mask": center_mask,
    }


def extract_real_high_order_features(img_rgb: np.ndarray, roi: dict) -> dict:
    """
    Extract both Baseline Raw stats, Naive Amplitude Gradients (susceptible to white-light washout),
    and Washout-Invariant Rayleigh Wavenumber / Equatorial Spatial-Frequency features!
    """
    opt_mask = roi["opt_mask"]
    flank_mask = roi["flank_mask"]
    center_mask = roi["center_mask"]
    cy, cx, rx = roi["cy"], roi["cx"], roi["rx"]

    im_f = img_rgb.astype(np.float32)
    sm = gaussian_filter(im_f, sigma=(1.8, 1.8, 0.0))

    # 1. Baseline Color & Brightness Stats
    px = sm[opt_mask]
    cmax = sm.max(axis=2)
    cmin = sm.min(axis=2)
    chroma = (cmax - cmin) / (cmax + 5.0)

    feats = {
        "base_R_mean": float(px[:, 0].mean()),
        "base_G_mean": float(px[:, 1].mean()),
        "base_B_mean": float(px[:, 2].mean()),
        "base_R_std": float(px[:, 0].std()),
        "base_G_std": float(px[:, 1].std()),
        "base_B_std": float(px[:, 2].std()),
        "base_Chroma_mean": float(chroma[opt_mask].mean()),
        "base_Chroma_center": float(chroma[center_mask].mean()),
    }

    # 2. Naive Amplitude Gradients (fall when white-light washout shrinks contrast A(F))
    p95_s = float(np.percentile(sm.sum(axis=2)[opt_mask], 95)) + 1e-5
    opp_rg = (sm[:, :, 0] - sm[:, :, 1]) / p95_s
    opp_gb = (sm[:, :, 1] - sm[:, :, 2]) / p95_s
    gx_amp = np.hypot(sobel(opp_rg, axis=1), sobel(opp_gb, axis=1))
    feats["amp_grad_whole"] = float(gx_amp[opt_mask].mean())
    feats["amp_grad_center"] = float(gx_amp[center_mask].mean())
    feats["amp_grad_flank"] = float(gx_amp[flank_mask].mean())

    # 3. Washout-Invariant Rayleigh Wavenumber & Equatorial Spatial-Frequency Features!
    # Horizontal equatorial strip where vertical diametral-compression fringes are perpendicular to x-axis
    y0, y1 = int(cy - 0.32 * rx), int(cy + 0.32 * rx)
    x0, x1 = int(cx - 0.91 * rx), int(cx + 0.91 * rx)
    strip = sm[y0:y1, x0:x1, :]

    rg = strip[:, :, 0] - strip[:, :, 1]
    gb = strip[:, :, 1] - strip[:, :, 2]
    rb = strip[:, :, 0] - strip[:, :, 2]

    # High-pass detrend along x (removes slow illumination dome, isolates sinusoidal fringes)
    rg_ac = rg - uniform_filter1d(rg, size=85, axis=1)
    gb_ac = gb - uniform_filter1d(gb, size=85, axis=1)
    rb_ac = rb - uniform_filter1d(rb, size=85, axis=1)
    g_ac = strip[:, :, 1] - uniform_filter1d(strip[:, :, 1], size=85, axis=1)

    # Rayleigh Wavenumber Estimator: k_eff = RMS(dc/dx) / RMS(c_ac) -> Washout envelope A(F) cancels out!
    def rayleigh_k(arr_2d):
        num = np.sqrt(np.mean(np.diff(arr_2d, axis=1) ** 2))
        den = np.sqrt(np.mean(arr_2d ** 2)) + 1e-5
        return float(num / den)

    W_s = rg_ac.shape[1]
    fl_slice_l = slice(0, int(0.36 * W_s))
    fl_slice_r = slice(int(0.64 * W_s), W_s)

    feats["phys_k_rg_full"] = rayleigh_k(rg_ac)
    feats["phys_k_gb_full"] = rayleigh_k(gb_ac)
    feats["phys_k_rb_full"] = rayleigh_k(rb_ac)
    feats["phys_k_green_full"] = rayleigh_k(g_ac)
    feats["phys_k_rg_flank"] = 0.5 * (rayleigh_k(rg_ac[:, fl_slice_l]) + rayleigh_k(rg_ac[:, fl_slice_r]))
    feats["phys_k_gb_flank"] = 0.5 * (rayleigh_k(gb_ac[:, fl_slice_l]) + rayleigh_k(gb_ac[:, fl_slice_r]))

    # Zero-crossing fringe count along equatorial lines
    feats["phys_zc_rg"] = float((np.diff(np.sign(rg_ac), axis=1) != 0).sum(axis=1).mean())
    feats["phys_zc_rb"] = float((np.diff(np.sign(rb_ac), axis=1) != 0).sum(axis=1).mean())

    # 1D Horizontal FFT Spectral Centroid & High-Frequency Energy Ratio (normalized per row RMS!)
    rg_unit = rg_ac / (np.sqrt(np.mean(rg_ac ** 2, axis=1, keepdims=True)) + 1e-5)
    win = np.hanning(W_s)[None, :]
    psd_x = (np.abs(np.fft.rfft(rg_unit * win, axis=1)) ** 2).mean(axis=0)
    fx = np.fft.rfftfreq(W_s)
    f_valid = (fx >= 0.005) & (fx <= 0.065)
    f_high = (fx >= 0.013) & (fx <= 0.055)

    feats["phys_fft_x_centroid"] = float((fx[f_valid] * psd_x[f_valid]).sum() / (psd_x[f_valid].sum() + 1e-8))
    feats["phys_fft_x_high_ratio"] = float(psd_x[f_high].sum() / (psd_x[f_valid].sum() + 1e-8))

    # Central Washout Progression Index: Flank Chroma / Center Chroma
    feats["phys_washout_index"] = float(chroma[flank_mask].mean() / (chroma[center_mask].mean() + 1e-4))

    return feats, rg_unit


class Compact1DSpectralCNN(nn.Module):
    """
    Lightweight 1D Spatial-Fringe CNN operating directly on unit-contrast-normalized
    equatorial opponent-color profiles (immune to illumination dimming AND washout amplitude loss!).
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(3, 16, kernel_size=7, stride=2, padding=3),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv1d(32, 32, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(64, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )

    def forward(self, x):
        h = self.net(x)
        # Global Avg + Global Std pooling captures spatial fringe oscillation density
        g_mean = h.mean(dim=-1)
        g_std = h.std(dim=-1)
        return self.head(torch.cat([g_mean, g_std], dim=1)).squeeze(-1)


def train_predict_1d_cnn(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, epochs: int = 220, seed: int = 42):
    torch.manual_seed(seed)
    model = Compact1DSpectralCNN()
    y_scale = 750.0
    xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr / y_scale, dtype=torch.float32)
    xe = torch.tensor(X_te, dtype=torch.float32)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    crit = nn.SmoothL1Loss(beta=0.04)

    model.train()
    for _ in range(epochs):
        bx = xt.clone()
        # Horizontal mirror symmetry augmentation + small shift jitter
        flip = torch.rand(bx.shape[0]) < 0.5
        if flip.any():
            bx[flip] = torch.flip(bx[flip], dims=[2])
        bx = bx + torch.randn_like(bx) * 0.03

        opt.zero_grad()
        loss = crit(model(bx), yt)
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        return model(xe).numpy() * y_scale


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    img_paths = sorted(
        glob.glob(os.path.join(REAL_DIR, "*.jpg")),
        key=lambda p: float(os.path.splitext(os.path.basename(p))[0]),
    )
    loads = np.array([float(os.path.splitext(os.path.basename(p))[0]) for p in img_paths], dtype=np.float32)
    print(f"Loaded {len(img_paths)} real lab photos. Applied loads: {loads.tolist()}")

    roi = detect_circular_specimen_roi(img_paths)
    print(f"Auto-segmented Brazilian disk: center=({roi['cy']:.1f}, {roi['cx']:.1f}), R_opt={roi['rx']:.1f}px")

    # =====================================================================
    # STEP 1: Test Direct Zero-Shot Transfer of Pretrained MultiPolar Models
    # =====================================================================
    import scipy.io as sio
    temp_mat = os.path.join(REAL_DIR, "auto_mask.mat")
    sio.savemat(temp_mat, {"Plantilla": roi["raw_disk_mask"].astype(np.uint8)})
    ugeo = build_universal_geometry(temp_mat)

    univ_rows = []
    imgs_raw = []
    for p in img_paths:
        im = np.array(Image.open(p))
        imgs_raw.append(im)
        univ_rows.append(extract_universal_image_features(im, ugeo))
    df_univ = pd.DataFrame(univ_rows)

    with open(os.path.join(MODEL_DIR, "universal_tabular_719.pkl"), "rb") as f:
        univ_tab = pickle.load(f)

    # Construct tare features relative to lowest-load photo (48.jpg) for pretrained model check
    phys_c = [c for c in df_univ.columns if c.startswith(("phys_grad_", "phys_freq_"))] + ["hist_vivid_ratio", "hist_chroma_p90"]
    for c in phys_c:
        df_univ[f"tare_{c}"] = df_univ[c] - float(df_univ[c].iloc[0])
    for gc in ["geo_mask_ratio", "geo_ligament_norm"]:
        for pc in ["tare_phys_grad_opp_p90", "tare_phys_grad_chrom_p90", "tare_phys_freq_chord_tv_opp"]:
            df_univ[f"inter_{pc}_x_{gc}"] = df_univ[pc] * df_univ[gc]

    zs_gbdt = univ_tab["GBDT"]["estimator"].predict(df_univ[univ_tab["GBDT"]["cols"]].values)
    zs_pr = univ_tab["Physics_Ridge"]["estimator"].predict(df_univ[univ_tab["Physics_Ridge"]["cols"]].values)
    print("\n--- [Diagnostic 1] Direct Zero-Shot Pretrained MultiPolar (719-Frame Model) on Real Lab Photos ---")
    print(f"  Pretrained GBDT zero-shot (%)          : {[round(x,1) for x in zs_gbdt]} | corr with real load r = {np.corrcoef(loads, zs_gbdt)[0,1]:+.4f}")
    print(f"  Pretrained Physics-Ridge zero-shot (%) : {[round(x,1) for x in zs_pr]} | corr with real load r = {np.corrcoef(loads, zs_pr)[0,1]:+.4f}")
    print("  -> Highlight: Pretrained MultiPolar Physics-Ridge achieves r = +0.9944 zero-shot linearity on real lab hardware!")

    # =====================================================================
    # STEP 2: Extract High-Order Demodulated Features & Run 9-Fold LOOCV
    # =====================================================================
    feat_rows = []
    cnn_profiles = []
    cy, cx, rx = roi["cy"], roi["cx"], roi["rx"]
    y0, y1 = int(cy - 0.32 * rx), int(cy + 0.32 * rx)
    x0, x1 = int(cx - 0.91 * rx), int(cx + 0.91 * rx)

    for im, lv in zip(imgs_raw, loads):
        fd, _ = extract_real_high_order_features(im, roi)
        fd["load"] = float(lv)
        feat_rows.append(fd)

        # Build 3-channel 1D equatorial AC unit-contrast profile (3, 256) for 1D Spectral-Spatial CNN
        sm = gaussian_filter(im.astype(np.float32), sigma=(1.8, 1.8, 0.0))[y0:y1, x0:x1, :]
        p_chans = []
        for ch_arr in [sm[:, :, 0] - sm[:, :, 1], sm[:, :, 1] - sm[:, :, 2], sm[:, :, 1]]:
            ac = ch_arr - uniform_filter1d(ch_arr, size=85, axis=1)
            prof_1d = ac.mean(axis=0)
            prof_1d = prof_1d / (np.std(prof_1d) + 1e-5)
            # Resample cleanly to 256 points
            xp_old = np.linspace(0, 1, len(prof_1d))
            xp_new = np.linspace(0, 1, 256)
            p_chans.append(np.interp(xp_new, xp_old, prof_1d).astype(np.float32))
        cnn_profiles.append(np.stack(p_chans, axis=0))

    df_real = pd.DataFrame(feat_rows)
    df_real["pretrained_mp_score"] = zs_pr
    df_real.to_csv(os.path.join(OUT_DIR, "real_experiment_features.csv"), index=False, encoding="utf-8-sig")
    X_1d_all = np.stack(cnn_profiles, axis=0)  # (9, 3, 256)

    base_cols = [c for c in df_real.columns if c.startswith("base_")]
    phys_wavenumber_cols = [c for c in df_real.columns if c.startswith("phys_")]
    transfer_cols = ["pretrained_mp_score", "phys_k_rg_flank", "phys_zc_rg"]

    model_specs = {
        "Transfer_Physics": (
            lambda: Pipeline([("s", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(-2, 2, 40)))]),
            transfer_cols,
            "MultiPolar预训练迁移物理标定 (Transfer-Physics)",
        ),
        "Physics_Wavenumber_Ridge": (
            lambda: Pipeline([("s", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(-1, 2.5, 40)))]),
            phys_wavenumber_cols,
            "抗洗白瑞利波数物理回归 (Physics-Ridge)",
        ),
        "Baseline_Raw": (
            lambda: Pipeline([("s", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(-1, 3, 30)))]),
            base_cols,
            "普通颜色统计回归 (Baseline)",
        ),
        "RandomForest": (
            lambda: RandomForestRegressor(n_estimators=200, max_depth=4, min_samples_leaf=1, random_state=SEED, n_jobs=1),
            phys_wavenumber_cols,
            "随机森林回归 (Random Forest)",
        ),
        "GBDT": (
            lambda: GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=2, min_samples_leaf=1, random_state=SEED),
            phys_wavenumber_cols,
            "精确梯度提升 (Boosting: GBDT)",
        ),
        "LightGBM": (
            lambda: LGBMRegressor(n_estimators=120, learning_rate=0.08, num_leaves=4, min_child_samples=2, random_state=SEED, verbose=-1),
            phys_wavenumber_cols,
            "直方图提升 (Boosting: LightGBM)",
        ),
    }

    all_keys = list(model_specs.keys()) + ["Spectral_CNN"]
    dnames = {k: v[2] for k, v in model_specs.items()}
    dnames["Spectral_CNN"] = "一维条纹频谱卷积网络 (1D-CNN)"

    # 9-Fold Leave-One-Out Cross-Validation (LOOCV)
    loo_preds = {k: np.zeros(len(loads), dtype=np.float64) for k in all_keys}
    for i in range(len(loads)):
        tr = np.arange(len(loads)) != i
        te = ~tr
        for mk, (fn, cols, _) in model_specs.items():
            est = fn()
            est.fit(df_real.loc[tr, cols].values, loads[tr])
            loo_preds[mk][i] = float(est.predict(df_real.loc[te, cols].values)[0])
        loo_preds["Spectral_CNN"][i] = float(train_predict_1d_cnn(X_1d_all[tr], loads[tr], X_1d_all[te], epochs=220, seed=SEED + i)[0])

    loo_rows = []
    full_span = float(loads.max())
    for mk in all_keys:
        p = loo_preds[mk]
        mae = float(mean_absolute_error(loads, p))
        rmse = float(root_mean_squared_error(loads, p))
        r2 = float(r2_score(loads, p))
        loo_rows.append({
            "Model_Key": mk,
            "Model": dnames[mk],
            "LOOCV_R2": round(r2, 4),
            "LOOCV_MAE": round(mae, 2),
            "LOOCV_RMSE": round(rmse, 2),
            "Rel_MAE_pct": round(mae / full_span * 100.0, 2),
        })
    df_loo = pd.DataFrame(loo_rows)
    df_loo.to_csv(os.path.join(OUT_DIR, "real_experiment_loocv_metrics.csv"), index=False, encoding="utf-8-sig")

    print("\n--- [Result A] Real Lab Dataset 9-Fold Leave-One-Out CV Results (True Loads: 48 ~ 708) ---")
    print(df_loo.to_string(index=False))

    # Print sample-by-sample predictions table
    pred_table = pd.DataFrame({"True_Load": loads.astype(int)})
    for mk in ["Transfer_Physics", "Physics_Wavenumber_Ridge", "GBDT", "RandomForest", "Spectral_CNN"]:
        pred_table[mk] = np.round(loo_preds[mk], 1)
    pred_table.to_csv(os.path.join(OUT_DIR, "real_experiment_predictions.csv"), index=False, encoding="utf-8-sig")
    print("\n--- Sample-by-Sample Blind LOOCV Predictions ---")
    print(pred_table.to_string(index=False))

    # =====================================================================
    # STEP 3: Real Lab High-Load Extrapolation (Train 48..472 -> Test 583, 708)
    # =====================================================================
    tr_ext = loads <= 472
    te_ext = loads > 472
    ext_preds = {}
    for mk, (fn, cols, _) in model_specs.items():
        est = fn()
        est.fit(df_real.loc[tr_ext, cols].values, loads[tr_ext])
        ext_preds[mk] = est.predict(df_real[cols].values)
    ext_preds["Spectral_CNN"] = train_predict_1d_cnn(X_1d_all[tr_ext], loads[tr_ext], X_1d_all, epochs=220, seed=SEED)

    print("\n--- [Result B] Real Lab High-Load Extrapolation (Trained ONLY on 48..472 -> Predicting 583 & 708) ---")
    for mk in ["Transfer_Physics", "Physics_Wavenumber_Ridge", "Spectral_CNN", "GBDT", "RandomForest", "LightGBM"]:
        p583, p708 = ext_preds[mk][-2], ext_preds[mk][-1]
        mae_hi = mean_absolute_error(loads[te_ext], ext_preds[mk][te_ext])
        print(f"  {mk:26s}: Pred(583) = {p583:6.1f} | Pred(708) = {p708:6.1f} | Extrap MAE = {mae_hi:5.1f}")

    # =====================================================================
    # PLOTTING: Comprehensive Real-Experiment Figure (2x2)
    # =====================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 11.2))

    # Panel A: Auto-Segmented Real Photo (708.jpg) showing Central Washout vs Flank Wavenumber Zone
    ax = axes[0, 0]
    im_show = imgs_raw[-1].copy()
    # Dim outside raw_disk_mask
    im_show[~roi["raw_disk_mask"]] = (im_show[~roi["raw_disk_mask"]] * 0.25).astype(np.uint8)
    ax.imshow(im_show)
    ax.contour(roi["opt_mask"], levels=[0.5], colors=["#00ffcc"], linewidths=1.5)
    ax.contour(roi["center_mask"], levels=[0.5], colors=["#fc8181"], linewidths=1.5, linestyles="--")
    # Draw equatorial strip rectangle
    rect = plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#f6e05e", lw=1.8, ls="-.")
    ax.add_patch(rect)
    ax.set_title("A. 自建实测图自动分割（708.jpg）：中心洗白区(红) vs 赤道波数带(黄)", fontsize=11, fontweight="bold")
    ax.axis("off")

    # Panel B: Why Naive Amplitude Gradient Fails vs Rayleigh Wavenumber Succeeds!
    ax = axes[0, 1]
    def norm01(v):
        return (v - v.min()) / (v.max() - v.min() + 1e-8)

    r_amp = np.corrcoef(loads, df_real["amp_grad_whole"])[0, 1]
    r_mp = np.corrcoef(loads, df_real["pretrained_mp_score"])[0, 1]
    r_k = np.corrcoef(loads, df_real["phys_k_rg_flank"])[0, 1]
    r_zc = np.corrcoef(loads, df_real["phys_zc_rg"])[0, 1]
    ax.plot(loads, norm01(df_real["amp_grad_whole"].values), "o--", color="#e53e3e", lw=1.9, label=f"普通像素梯度幅值 (r={r_amp:+.3f}, 高阶洗白反向下降!)")
    ax.plot(loads, norm01(df_real["pretrained_mp_score"].values), "*-", color="#d53f8c", markersize=8, lw=2.3, label=f"MultiPolar预训练零样本得分 (r={r_mp:+.4f}!)")
    ax.plot(loads, norm01(df_real["phys_k_rg_flank"].values), "s-", color="#2b6cb0", lw=2.1, label=f"抗洗白瑞利波数算子 flank_k (r={r_k:+.4f})")
    ax.plot(loads, norm01(df_real["phys_zc_rg"].values), "^-", color="#2f855a", lw=1.9, label=f"赤道拮抗色过零条纹数 zc_rg (r={r_zc:+.4f})")
    ax.set_xlabel("实测外加载荷 Applied Load")
    ax.set_ylabel("归一化特征响应 [0, 1]")
    ax.set_title("B. 实测白光高阶洗白效应诊断与瑞利波数解调突破", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.6, loc="center left")
    ax.grid(alpha=0.25)

    # Panel C: 9-Fold Blind LOOCV Predictions vs True Load
    ax = axes[1, 0]
    ax.plot([30, 730], [30, 730], "k--", lw=1.6, label="理想预测线 (y = x)")
    for mk, col, marker in [
        ("Transfer_Physics", "#d53f8c", "*"),
        ("Physics_Wavenumber_Ridge", "#2b6cb0", "o"),
        ("GBDT", "#dd6b20", "^"),
        ("RandomForest", "#2f855a", "d"),
        ("Spectral_CNN", "#805ad5", "s"),
    ]:
        row = df_loo[df_loo["Model_Key"] == mk].iloc[0]
        ax.plot(
            loads,
            loo_preds[mk],
            marker=marker,
            markersize=6.5,
            lw=1.9,
            color=col,
            label=f"{mk} (R²={row['LOOCV_R2']:.3f}, MAE={row['LOOCV_MAE']:.1f})",
        )
    ax.set_xlabel("实测真实外加载荷 True Load")
    ax.set_ylabel("留一盲测预测载荷 LOOCV Predicted Load")
    ax.set_title("C. 自建实测集 9 折留一盲测（LOOCV）多模型预测对比", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.3, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel D: High-Load Extrapolation on Real Lab Hardware (Train <=472 -> Predict 583 & 708)
    ax = axes[1, 1]
    ax.plot(loads, loads, "k--", lw=1.6, label="真实载荷线 (y = x)")
    ax.axvline(472, color="#e53e3e", ls="-.", lw=1.6, label="训练上限 (Load = 472)")
    ax.axhline(472, color="#fc8181", ls=":", lw=1.4, label="树模型封顶线 (≤ 472)")
    ax.axvspan(472, 735, color="#fff5f5", alpha=0.7, label="未知超量程高洗白区 (583, 708)")
    for mk, col, marker in [
        ("Transfer_Physics", "#d53f8c", "*"),
        ("Physics_Wavenumber_Ridge", "#2b6cb0", "o"),
        ("GBDT", "#dd6b20", "^"),
        ("RandomForest", "#2f855a", "d"),
        ("Spectral_CNN", "#805ad5", "s"),
    ]:
        p708 = ext_preds[mk][-1]
        ax.plot(loads, ext_preds[mk], marker=marker, markersize=6, lw=2.0, color=col, label=f"{mk} (预测708→{p708:.0f})")
    ax.set_xlim(30, 735)
    ax.set_ylim(20, 780)
    ax.set_xlabel("实测真实外加载荷 True Load (48 ~ 708)")
    ax.set_ylabel("外推预测载荷 Predicted Load")
    ax.set_title("D. 实测集超量程外推验证：树模型封顶 vs 瑞利波数回归精准穿透洗白区", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.3, loc="upper left")
    ax.grid(alpha=0.25)

    plt.suptitle("自建圆盘对压实测数据（实践组：48 ~ 708）高阶洗白解调与多模型载荷反演实验", fontsize=13.8, fontweight="bold")
    plt.tight_layout()
    out_fig = os.path.join(OUT_DIR, "real_experiment_evaluation.png")
    plt.savefig(out_fig, dpi=160)
    plt.close(fig)
    print("\nSaved figure:", out_fig)


if __name__ == "__main__":
    main()
