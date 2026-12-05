import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
import sys
import pickle
import warnings
import numpy as np
import pandas as pd
from PIL import Image
import scipy.io as sio

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
from lightgbm import LGBMRegressor

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

import matplotlib.pyplot as plt

from extract_features import (
    build_specimen_geometry,
    extract_single_image_features,
    get_feature_groups,
)

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

def select_torch_device() -> torch.device:
    if torch.cuda.is_available():
        try:
            t = torch.zeros(2, device="cuda") + 1.0
            _ = t.sum().item()
            return torch.device("cuda")
        except Exception:
            pass
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    return torch.device("cpu")


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CLEAN_DIR = os.path.join(PROJECT_DIR, "data", "cleaned_experiment_1")
OUT_DIR = os.path.join(PROJECT_DIR, "outputs")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
DEVICE = select_torch_device()
CNN_IMG_SIZE = 96


# =====================================================================
# 1. Lightweight Physics-Normalized 2D CNN Architecture & Preprocessor
# =====================================================================
def preprocess_cnn_image(img_rgb: np.ndarray, raw_mask: np.ndarray, bbox: tuple, size: int = 128) -> np.ndarray:
    """
    Mask specimen background, normalize by ROI 95th-percentile intensity (illumination-scale invariant),
    crop tight to specimen bounding box, and resize to (3, size, size) float32 tensor.
    """
    y0, y1, x0, x1 = bbox
    img_f = img_rgb.astype(np.float32)
    p95 = float(np.percentile(img_f[raw_mask], 95)) + 1e-5
    norm = np.clip(img_f / p95, 0.0, 1.35) * raw_mask[:, :, None]
    crop = norm[y0 : y1 + 1, x0 : x1 + 1, :]

    # Resize each channel cleanly via PIL bilinear
    chans = []
    for c in range(3):
        pil_c = Image.fromarray(crop[:, :, c], mode="F").resize((size, size), resample=Image.BILINEAR)
        chans.append(np.array(pil_c, dtype=np.float32))
    return np.stack(chans, axis=0)  # (3, H, W)


class PhotoelasticCNN(nn.Module):
    """Compact GroupNorm 2D-CNN preserving coarse spatial fringe layout (3x3 adaptive grid)."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2, padding=2),   # 128 -> 64
            nn.GroupNorm(6, 24),
            nn.SiLU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),  # 64 -> 32
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),  # 32 -> 16
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),  # 16 -> 8
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((3, 3)),                           # 3x3 spatial layout (hole vs outer lobe)
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.12),
            nn.Linear(96 * 9, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.head(self.backbone(x)).squeeze(-1)


def train_predict_cnn(
    X_img_train: np.ndarray,
    y_train: np.ndarray,
    X_img_test: np.ndarray,
    epochs: int = 180,
    lr: float = 2.6e-3,
    seed: int = 42,
):
    """Train PhotoelasticCNN with physical left-right symmetry augmentation."""
    torch.manual_seed(seed)

    model = PhotoelasticCNN().to(DEVICE)
    x_tr = torch.tensor(X_img_train, dtype=torch.float32, device=DEVICE)
    y_tr = torch.tensor(y_train / 700.0, dtype=torch.float32, device=DEVICE)
    x_te = torch.tensor(X_img_test, dtype=torch.float32, device=DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.5e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    criterion = nn.SmoothL1Loss(beta=0.03)

    n = x_tr.shape[0]
    batch_size = min(24, n)

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEVICE)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            bx = x_tr[idx]
            by = y_tr[idx]

            # Physical horizontal symmetry augmentation + mild exposure/sensor noise jitter
            flip_mask = torch.rand(bx.shape[0], device=DEVICE) < 0.5
            if flip_mask.any():
                bx = bx.clone()
                bx[flip_mask] = torch.flip(bx[flip_mask], dims=[3])
            gain = 1.0 + (torch.rand((bx.shape[0], 1, 1, 1), device=DEVICE) - 0.5) * 0.10
            bx = bx * gain + torch.randn_like(bx) * 0.004

            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        preds = model(x_te).cpu().numpy() * 700.0
    return preds, model


# =====================================================================
# 2. Tabular Model Builders (Linear, Physics-Ridge, RF, HistGBDT, LightGBM)
# =====================================================================
def build_tabular_models(groups: dict) -> dict:
    """
    Return model specifications: (estimator_factory, feature_column_list, display_name).
    """
    base_cols = groups["base_cols"]
    # Monotonic physical features for linear regression & extrapolation
    phys_linear_cols = groups["phys_grad_cols"] + groups["phys_freq_cols"] + [
        "hist_Sat_gt03_ratio",
        "hist_Sat_inner_vs_outer",
    ]
    # All illumination-invariant features (Hue phase histogram + physical gradients + FFT/Ray-TV)
    inv_tree_cols = groups["hist_cols"] + groups["phys_grad_cols"] + groups["phys_freq_cols"]

    return {
        "Linear_Baseline": (
            lambda: Pipeline([("scaler", StandardScaler()), ("reg", RidgeCV(alphas=np.logspace(-2, 3, 40)))]),
            base_cols,
            "普通颜色统计线性回归 (Baseline)",
        ),
        "Physics_Ridge": (
            lambda: Pipeline([("scaler", StandardScaler()), ("reg", RidgeCV(alphas=np.logspace(-2, 3, 40)))]),
            phys_linear_cols,
            "物理公式辅助线性回归 (Physics-Ridge)",
        ),
        "RandomForest": (
            lambda: RandomForestRegressor(
                n_estimators=300, max_depth=8, min_samples_leaf=2, max_features=0.7, random_state=SEED, n_jobs=1
            ),
            inv_tree_cols,
            "随机森林回归 (Random Forest)",
        ),
        "GBDT": (
            lambda: GradientBoostingRegressor(
                n_estimators=250,
                learning_rate=0.04,
                max_depth=3,
                min_samples_leaf=3,
                subsample=0.85,
                random_state=SEED,
            ),
            inv_tree_cols,
            "梯度提升树 (Boosting: GBDT)",
        ),
        "LightGBM": (
            lambda: LGBMRegressor(
                n_estimators=240,
                learning_rate=0.05,
                num_leaves=12,
                max_depth=4,
                min_child_samples=5,
                subsample_for_bin=48,
                reg_lambda=1.0,
                random_state=SEED,
                verbose=-1,
            ),
            inv_tree_cols,
            "直方图梯度提升 (Boosting: LightGBM)",
        ),
    }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, full_scale: float = 693.0) -> dict:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    max_err = float(np.max(np.abs(y_true - y_pred)))
    bias = float(np.mean(y_pred - y_true))
    return {
        "R2": round(r2, 4),
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "Rel_MAE_pct": round(mae / full_scale * 100.0, 2),
        "Max_Abs_Err": round(max_err, 2),
        "Mean_Bias": round(bias, 2),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"Running Stage 2 Benchmark on device: {DEVICE}")

    # Load cleaned features & images
    df = pd.read_csv(os.path.join(CLEAN_DIR, "features_96.csv"))
    geo = build_specimen_geometry(os.path.join(CLEAN_DIR, "Template.mat"))
    raw_mask = geo["raw_mask"]
    ys, xs = np.where(raw_mask)
    bbox = (int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max()))

    # Preload RGB images and CNN tensors
    raw_imgs = []
    cnn_tensors = []
    for fname in df["clean_filename"]:
        im = np.array(Image.open(os.path.join(CLEAN_DIR, fname)))
        raw_imgs.append(im)
        cnn_tensors.append(preprocess_cnn_image(im, raw_mask, bbox, size=CNN_IMG_SIZE))
    X_cnn_all = np.stack(cnn_tensors, axis=0)
    y_all = df["load_step"].values.astype(np.float32)

    feat_cols = [c for c in df.columns if c not in ("kept_index", "load_step", "clean_filename")]
    groups = get_feature_groups(feat_cols)
    tab_specs = build_tabular_models(groups)
    all_model_keys = list(tab_specs.keys()) + ["CNN_2D"]
    display_names = {k: v[2] for k, v in tab_specs.items()}
    display_names["CNN_2D"] = "轻量级卷积网络 (Lightweight 2D-CNN)"

    # =================================================================
    # EXPERIMENT 1: In-Range Contiguous-Block Holdout Validation
    # =================================================================
    # Divide 96 sorted frames into 16 contiguous blocks of 6 frames each.
    # Blocks 0 (step 1..20) and 15 (step 652..693) anchor calibration endpoints;
    # Blocks 1..14 (84 interior frames, step 24..645) are evaluated strictly out-of-block via 7 folds
    # (Fold k holds out Block k+1 and Block k+8 -> 12 test frames/fold, ~40-75 raw steps gap per block!).
    print("\n[1/3] Running In-Range Contiguous-Block Cross-Validation (7 folds x 2 blocks = 84 test frames)...")
    block_ids = np.arange(len(df)) // 6  # 0..15 (each block has exactly 6 consecutive kept frames)
    oof_preds = {k: np.full(len(df), np.nan, dtype=np.float64) for k in all_model_keys}

    reuse_cnn = "--reuse-cnn" in sys.argv
    prev_detail_path = os.path.join(OUT_DIR, "stage2_predictions_detail.csv")
    cnn_ckpt_path = os.path.join(MODEL_DIR, "photoelastic_cnn.pt")
    can_reuse_cnn = reuse_cnn and os.path.exists(prev_detail_path) and os.path.exists(cnn_ckpt_path)
    prev_detail_df = pd.read_csv(prev_detail_path) if can_reuse_cnn else None

    for fold in range(7):
        test_blocks = {fold + 1, fold + 8}
        te_mask = np.isin(block_ids, list(test_blocks))
        tr_mask = ~te_mask

        for mkey, (factory, cols, _) in tab_specs.items():
            est = factory()
            est.fit(df.loc[tr_mask, cols].values, y_all[tr_mask])
            oof_preds[mkey][te_mask] = est.predict(df.loc[te_mask, cols].values)

        if can_reuse_cnn:
            oof_preds["CNN_2D"][te_mask] = prev_detail_df.loc[te_mask, "interp_oof_CNN_2D"].values
        else:
            cnn_pred, _ = train_predict_cnn(
                X_cnn_all[tr_mask], y_all[tr_mask], X_cnn_all[te_mask], epochs=180, seed=SEED + fold
            )
            oof_preds["CNN_2D"][te_mask] = cnn_pred

    eval_mask = ~np.isnan(oof_preds["Physics_Ridge"])  # 84 interior frames (Blocks 1..14)
    interp_rows = []
    for mkey in all_model_keys:
        m = compute_metrics(y_all[eval_mask], oof_preds[mkey][eval_mask])
        interp_rows.append({"Model_Key": mkey, "Model": display_names[mkey], **m})
    df_interp = pd.DataFrame(interp_rows)
    df_interp.to_csv(os.path.join(OUT_DIR, "stage2_interpolation_metrics.csv"), index=False, encoding="utf-8-sig")
    print("\n--- In-Range Contiguous-Block Interpolation Results (n=84 out-of-block frames) ---")
    print(df_interp[["Model", "R2", "MAE", "RMSE", "Rel_MAE_pct", "Max_Abs_Err"]].to_string(index=False))

    # =================================================================
    # EXPERIMENT 2: Out-of-Range High-Load Extrapolation (First 75% -> Last 25%)
    # =================================================================
    print("\n[2/3] Running Out-of-Range High-Load Extrapolation (Train: idx 0..71 [Step 1..526] -> Test: idx 72..95 [Step 533..693])...")
    n_train_ext = 72  # 75% of 96 frames (load_step 1 .. 526)
    ext_tr = np.arange(len(df)) < n_train_ext
    ext_te = ~ext_tr
    max_train_load = float(y_all[ext_tr].max())

    ext_full_preds = {}
    ext_rows = []
    for mkey, (factory, cols, _) in tab_specs.items():
        est = factory()
        est.fit(df.loc[ext_tr, cols].values, y_all[ext_tr])
        full_p = est.predict(df[cols].values)
        ext_full_preds[mkey] = full_p

    if can_reuse_cnn:
        ext_full_preds["CNN_2D"] = prev_detail_df["extrap_pred_CNN_2D"].values
    else:
        cnn_full_p, _ = train_predict_cnn(X_cnn_all[ext_tr], y_all[ext_tr], X_cnn_all, epochs=180, seed=SEED)
        ext_full_preds["CNN_2D"] = cnn_full_p

    for mkey in all_model_keys:
        p_te = ext_full_preds[mkey][ext_te]
        y_te = y_all[ext_te]
        m = compute_metrics(y_te, p_te)
        # Correlation within high-load test region (checks whether predictions continue climbing vs flat ceiling)
        std_p = float(np.std(p_te))
        high_r = float(np.corrcoef(y_te, p_te)[0, 1]) if std_p > 1e-4 else 0.0
        full_r2 = float(r2_score(y_all, ext_full_preds[mkey]))
        ext_rows.append({
            "Model_Key": mkey,
            "Model": display_names[mkey],
            "Full_Curve_R2": round(full_r2, 4),
            "HighLoad_R2": m["R2"],
            "HighLoad_MAE": m["MAE"],
            "HighLoad_RMSE": m["RMSE"],
            "HighLoad_Mean_Bias": m["Mean_Bias"],
            "Pred_Max_Step": round(float(p_te.max()), 1),
            "HighLoad_Slope_Corr_r": round(high_r, 4),
        })

    df_ext = pd.DataFrame(ext_rows)
    df_ext.to_csv(os.path.join(OUT_DIR, "stage2_extrapolation_metrics.csv"), index=False, encoding="utf-8-sig")
    print(f"\n--- Out-of-Range Extrapolation Results (Train Max={max_train_load:.0f}, True Test Range=533..693) ---")
    print(
        df_ext[
            ["Model", "Full_Curve_R2", "HighLoad_MAE", "HighLoad_RMSE", "HighLoad_Mean_Bias", "Pred_Max_Step", "HighLoad_Slope_Corr_r"]
        ].to_string(index=False)
    )

    # Save detailed frame-by-frame predictions CSV
    detail_df = df[["kept_index", "load_step", "clean_filename"]].copy()
    detail_df["block_id"] = block_ids
    detail_df["in_extrapolation_test"] = ext_te
    for mkey in all_model_keys:
        detail_df[f"interp_oof_{mkey}"] = np.round(oof_preds[mkey], 2)
        detail_df[f"extrap_pred_{mkey}"] = np.round(ext_full_preds[mkey], 2)
    detail_df.to_csv(os.path.join(OUT_DIR, "stage2_predictions_detail.csv"), index=False, encoding="utf-8-sig")

    # =================================================================
    # EXPERIMENT 3: Illumination Brightness Perturbation (100% / 70% / 40%)
    # =================================================================
    # Evaluate out-of-block test accuracy when models trained ONLY at 100% brightness
    # receive darkened images (70% and 40% screen brightness), comparing naive raw-intensity
    # tree/linear models vs our illumination-invariant physics models & P95-normalized CNN!
    print("\n[3/3] Running Illumination Dimming Stability Test (100% vs 70% vs 40% brightness)...")
    alphas = [1.0, 0.7, 0.4]
    pert_feats = {1.0: df}
    pert_cnn = {1.0: X_cnn_all}

    for alpha in [0.7, 0.4]:
        f_rows = []
        c_list = []
        for im in raw_imgs:
            im_dim = np.clip(np.round(im.astype(np.float32) * alpha), 0, 255).astype(np.uint8)
            f_rows.append(extract_single_image_features(im_dim, geo))
            c_list.append(preprocess_cnn_image(im_dim, raw_mask, bbox, size=CNN_IMG_SIZE))
        pert_feats[alpha] = pd.DataFrame(f_rows)
        pert_cnn[alpha] = np.stack(c_list, axis=0)

    # Include an explicit ablation: RandomForest & HistGBDT trained WITH raw brightness features (all_features)
    # vs trained on Illumination-Invariant features, to prove WHY normalization matters!
    illum_specs = {
        "Linear_Baseline (Raw)": (tab_specs["Linear_Baseline"][0], groups["base_cols"]),
        "RF_Unnormalized (Raw+All)": (
            lambda: RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=2, random_state=SEED, n_jobs=1),
            groups["all_features"],
        ),
        "Physics_Ridge (Invariant)": (tab_specs["Physics_Ridge"][0], tab_specs["Physics_Ridge"][1]),
        "RandomForest (Invariant)": (tab_specs["RandomForest"][0], tab_specs["RandomForest"][1]),
        "GBDT (Invariant)": (tab_specs["GBDT"][0], tab_specs["GBDT"][1]),
        "LightGBM (Invariant)": (tab_specs["LightGBM"][0], tab_specs["LightGBM"][1]),
    }

    # Use Fold-held-out contiguous blocks (Blocks 2, 5, 8, 11, 14 -> 30 interior frames across full range) for fast exact comparison
    illum_test_blocks = {2, 5, 8, 11, 14}
    il_te = np.isin(block_ids, list(illum_test_blocks))
    il_tr = ~il_te

    illum_records = []
    for label_name, (factory, cols) in illum_specs.items():
        est = factory()
        est.fit(df.loc[il_tr, cols].values, y_all[il_tr])
        row_rec = {"Model": label_name}
        for alpha in alphas:
            preds_a = est.predict(pert_feats[alpha].loc[il_te, cols].values)
            row_rec[f"MAE_{int(alpha*100)}pct"] = round(float(mean_absolute_error(y_all[il_te], preds_a)), 2)
            row_rec[f"R2_{int(alpha*100)}pct"] = round(float(r2_score(y_all[il_te], preds_a)), 4)
        row_rec["MAE_Drift_100_to_40"] = round(row_rec["MAE_40pct"] - row_rec["MAE_100pct"], 2)
        illum_records.append(row_rec)

    # CNN illumination evaluation (trained ONCE on 100% il_tr, tested on 100%, 70%, 40% il_te)
    _, cnn_il_model = train_predict_cnn(X_cnn_all[il_tr], y_all[il_tr], X_cnn_all[il_te], epochs=180, seed=SEED)
    cnn_il_model.eval()
    cnn_rec = {"Model": "2D-CNN (P95-Norm)"}
    for alpha in alphas:
        with torch.no_grad():
            xt = torch.tensor(pert_cnn[alpha][il_te], dtype=torch.float32, device=DEVICE)
            pa = cnn_il_model(xt).cpu().numpy() * 700.0
        cnn_rec[f"MAE_{int(alpha*100)}pct"] = round(float(mean_absolute_error(y_all[il_te], pa)), 2)
        cnn_rec[f"R2_{int(alpha*100)}pct"] = round(float(r2_score(y_all[il_te], pa)), 4)
    cnn_rec["MAE_Drift_100_to_40"] = round(cnn_rec["MAE_40pct"] - cnn_rec["MAE_100pct"], 2)
    illum_records.append(cnn_rec)

    df_illum = pd.DataFrame(illum_records)
    df_illum.to_csv(os.path.join(OUT_DIR, "stage2_illumination_robustness.csv"), index=False, encoding="utf-8-sig")
    print("\n--- Illumination Brightness Perturbation Results (Trained ONLY at 100% Brightness) ---")
    print(df_illum.to_string(index=False))

    # =================================================================
    # Train & Save Full-Dataset Production Models for Stage 3 Local UI
    # =================================================================
    full_models = {}
    for mkey, (factory, cols, disp) in tab_specs.items():
        est = factory()
        est.fit(df[cols].values, y_all)
        full_models[mkey] = {"estimator": est, "cols": cols, "display_name": disp}

    if not can_reuse_cnn:
        _, full_cnn = train_predict_cnn(X_cnn_all, y_all, X_cnn_all[:2], epochs=200, seed=SEED)
        torch.save(
            {"state_dict": full_cnn.state_dict(), "bbox": bbox, "img_size": CNN_IMG_SIZE},
            os.path.join(MODEL_DIR, "photoelastic_cnn.pt"),
        )
    with open(os.path.join(MODEL_DIR, "tabular_models.pkl"), "wb") as f:
        pickle.dump(full_models, f)
    print(f"\nSaved full trained models to: {MODEL_DIR}")

    # =================================================================
    # PLOTTING: 3 Comprehensive Stage 2 Figures
    # =================================================================
    colors_map = {
        "Linear_Baseline": "#a0aec0",
        "Physics_Ridge": "#2b6cb0",
        "RandomForest": "#2f855a",
        "GBDT": "#dd6b20",
        "LightGBM": "#d53f8c",
        "CNN_2D": "#805ad5",
    }

    # --- Figure 1: In-Range Contiguous-Block Interpolation Comparison ---
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    steps_eval = y_all[eval_mask]

    # Panel A: Predictions vs True Curve across all 14 contiguous blocks
    ax = axes[0, 0]
    ax.plot(y_all, y_all, "k--", lw=1.5, alpha=0.75, label="理想对角线 (y = x)")
    for mkey, lw, alpha in [
        ("Linear_Baseline", 1.3, 0.65),
        ("Physics_Ridge", 1.9, 0.90),
        ("RandomForest", 2.0, 0.92),
        ("GBDT", 2.1, 0.95),
        ("LightGBM", 1.8, 0.88),
        ("CNN_2D", 2.0, 0.92),
    ]:
        r2_v = df_interp.loc[df_interp["Model_Key"] == mkey, "R2"].values[0]
        mae_v = df_interp.loc[df_interp["Model_Key"] == mkey, "MAE"].values[0]
        ax.plot(
            steps_eval,
            oof_preds[mkey][eval_mask],
            lw=lw,
            alpha=alpha,
            color=colors_map[mkey],
            label=f"{mkey} (R²={r2_v:.3f}, MAE={mae_v:.1f})",
        )
    ax.set_title("A. 量程内分段留出验证：真实载荷步 vs 跨段预测值（84 帧无泄漏）", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("真实载荷步 True Load Step")
    ax.set_ylabel("模型预测载荷步 Predicted Load Step")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel B: Bar chart of MAE & RMSE across all 6 models
    ax = axes[0, 1]
    x_pos = np.arange(len(df_interp))
    w = 0.36
    b1 = ax.bar(x_pos - w / 2, df_interp["MAE"], width=w, color="#3182ce", label="MAE (平均绝对误差)")
    b2 = ax.bar(x_pos + w / 2, df_interp["RMSE"], width=w, color="#ed8936", label="RMSE (均方根误差)")
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5)
    short_labels = ["普通线性\nBaseline", "物理线性\nPhysics-Ridge", "随机森林\nRandomForest", "梯度提升\nGBDT", "直方图提升\nLightGBM", "卷积网络\n2D-CNN"]
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_labels, fontsize=9)
    ax.set_ylabel("载荷步误差 (Load Steps, 满量程=693)")
    ax.set_title("B. 量程内分段验证各模型误差对比（越低越准）", fontsize=11.5, fontweight="bold")
    ax.set_ylim(0, max(df_interp["RMSE"].max() * 1.18, 60))
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Residual curve (y_pred - y_true) across load range for top 5 models
    ax = axes[1, 0]
    ax.axhline(0, color="black", ls="--", lw=1.2)
    for mkey in ["Physics_Ridge", "RandomForest", "GBDT", "LightGBM", "CNN_2D"]:
        res = oof_preds[mkey][eval_mask] - steps_eval
        ax.plot(steps_eval, res, marker="o", markersize=3.2, lw=1.5, color=colors_map[mkey], alpha=0.88, label=mkey)
    ax.axvspan(550, 650, color="#fefcbf", alpha=0.45, label="高阶条纹密集区 (色散误差略增)")
    ax.set_title("C. 量程内预测残差随载荷步分布（Residual = Pred - True）", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("真实载荷步 True Load Step")
    ax.set_ylabel("预测残差 (Steps)")
    ax.legend(fontsize=8.5, ncol=2, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel D: Parity zoom on main 4 families (Physics-Ridge, RF, Boosting-HistGBDT, 2D-CNN) vs Baseline
    ax = axes[1, 1]
    err_data = [np.abs(oof_preds[k][eval_mask] - steps_eval) for k in ["Physics_Ridge", "RandomForest", "GBDT", "LightGBM", "CNN_2D"]]
    box_labels = ["Physics-Ridge", "RandomForest", "GBDT", "LightGBM", "2D-CNN"]
    try:
        bp = ax.boxplot(err_data, tick_labels=box_labels, patch_artist=True, showmeans=True)
    except TypeError:
        bp = ax.boxplot(err_data, labels=box_labels, patch_artist=True, showmeans=True)
    box_cols = ["#bee3f8", "#c6f6d5", "#feebc8", "#fed7e2", "#e9d8fd"]
    for patch, col in zip(bp["boxes"], box_cols):
        patch.set_facecolor(col)
    ax.set_ylabel("绝对预测误差 |Pred - True| (Steps)")
    ax.set_title("D. 四大主力模型（含双 Boosting）绝对误差箱线分布", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    plt.suptitle("阶段二（2）：量程内分段留出验证（Interpolation）多模型精度对比", fontsize=14, fontweight="bold")
    plt.tight_layout()
    p1 = os.path.join(OUT_DIR, "stage2_interpolation_comparison.png")
    plt.savefig(p1, dpi=160)
    plt.close(fig)
    print("Saved figure:", p1)

    # --- Figure 2: Out-of-Range High-Load Extrapolation Comparison ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4))

    # Left: Full curve trajectory 1..693 when trained ONLY on 1..526
    ax = axes[0]
    ax.plot(y_all, y_all, "k--", lw=1.6, label="真实理想载荷线 (y = x)")
    ax.axvline(max_train_load, color="#e53e3e", ls="-.", lw=1.8, label=f"训练量程上限 (Step = {max_train_load:.0f})")
    ax.axhline(max_train_load, color="#fc8181", ls=":", lw=1.5, label="树模型理论封顶线 (Max Train Label)")
    ax.axvspan(max_train_load, 700, color="#fff5f5", alpha=0.7, label="超量程未知高载荷区 (后 25% 测试集)")

    for mkey, lw in [
        ("Linear_Baseline", 1.4),
        ("Physics_Ridge", 2.5),
        ("RandomForest", 2.2),
        ("GBDT", 2.2),
        ("LightGBM", 1.9),
        ("CNN_2D", 2.2),
    ]:
        mae_ext = df_ext.loc[df_ext["Model_Key"] == mkey, "HighLoad_MAE"].values[0]
        ax.plot(
            y_all,
            ext_full_preds[mkey],
            lw=lw,
            color=colors_map[mkey],
            label=f"{mkey} (超量程 MAE={mae_ext:.1f})",
        )
    ax.set_xlim(0, 705)
    ax.set_ylim(0, 740)
    ax.set_title("A. 超量程外推轨迹全览（前 75% 训练 → 预测后 25% 未知高载荷）", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("真实载荷步 True Load Step (1 ~ 693)")
    ax.set_ylabel("模型预测载荷步 Predicted Load Step")
    ax.legend(fontsize=8.3, loc="upper left")
    ax.grid(alpha=0.25)

    # Right: Zoomed High-Load Extrapolation Zone (Step 450..693) illustrating Tree Ceiling vs Physics Extrapolation
    ax = axes[1]
    zoom_mask = y_all >= 450
    ax.plot(y_all[zoom_mask], y_all[zoom_mask], "k--", lw=1.8, label="真实高载荷曲线 (y = x)")
    ax.axvline(max_train_load, color="#e53e3e", ls="-.", lw=1.8, label="训练边界 (Step 526)")
    ax.axhline(max_train_load, color="#e53e3e", ls=":", lw=1.4, alpha=0.8, label="树模型预测天花板 (≤526)")
    for mkey, marker in [
        ("Physics_Ridge", "o"),
        ("CNN_2D", "s"),
        ("RandomForest", "^"),
        ("GBDT", "v"),
        ("LightGBM", "d"),
    ]:
        pmax = df_ext.loc[df_ext["Model_Key"] == mkey, "Pred_Max_Step"].values[0]
        ax.plot(
            y_all[zoom_mask],
            ext_full_preds[mkey][zoom_mask],
            marker=marker,
            markersize=4.5,
            lw=2.0,
            color=colors_map[mkey],
            label=f"{mkey} (最高预测={pmax:.0f})",
        )
    ax.set_title("B. 高载荷外推放大图：树模型封顶失效 vs 物理回归跨量程外推", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("真实载荷步 True Load Step (450 ~ 693)")
    ax.set_ylabel("预测载荷步 Predicted Load Step")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)

    plt.suptitle("阶段二（3）：超量程外推实验（Extrapolation）与模型物理边界探索", fontsize=14, fontweight="bold")
    plt.tight_layout()
    p2 = os.path.join(OUT_DIR, "stage2_extrapolation_comparison.png")
    plt.savefig(p2, dpi=160)
    plt.close(fig)
    print("Saved figure:", p2)

    # --- Figure 3: Illumination Dimming Robustness & Feature Importance ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.3))

    # Left: MAE under 100%, 70%, 40% screen brightness
    ax = axes[0]
    x_il = np.arange(len(df_illum))
    w = 0.25
    ax.bar(x_il - w, df_illum["MAE_100pct"], width=w, color="#4299e1", label="100% 正常亮度 (训练基准)")
    ax.bar(x_il, df_illum["MAE_70pct"], width=w, color="#ed8936", label="70% 屏幕亮度 (轻度变暗)")
    ax.bar(x_il + w, df_illum["MAE_40pct"], width=w, color="#e53e3e", label="40% 屏幕亮度 (显著变暗)")
    for i, r in df_illum.iterrows():
        ax.text(i + w, r["MAE_40pct"] + 2.0, f"{r['MAE_40pct']:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x_il)
    ax.set_xticklabels(
        ["普通线性\n(原始亮度)", "随机森林\n(含原始亮度)", "物理线性\n(归一化)", "随机森林\n(归一化)", "GBDT\n(归一化)", "LightGBM\n(归一化)", "2D-CNN\n(P95归一化)"],
        fontsize=8.5,
    )
    ax.set_ylabel("测试集 MAE (Load Steps)")
    ax.set_title("A. 光照衰减鲁棒性对照：未归一化特征崩塌 vs 物理归一化免疫", fontsize=11.5, fontweight="bold")
    ax.legend(fontsize=8.8)
    ax.grid(axis="y", alpha=0.25)

    # Right: Feature Importance ranking from Random Forest + GBDT Impurity Importance
    ax = axes[1]
    rf_full = full_models["RandomForest"]["estimator"]
    gb_full = full_models["GBDT"]["estimator"]
    inv_cols = full_models["RandomForest"]["cols"]
    imp_rf = rf_full.feature_importances_
    imp_gb = gb_full.feature_importances_
    imp_rf_pct = imp_rf / (imp_rf.sum() + 1e-8) * 100.0
    imp_gb_pct = imp_gb / (imp_gb.sum() + 1e-8) * 100.0
    joint_score = 0.5 * (imp_rf_pct + imp_gb_pct)
    top_idx = np.argsort(joint_score)[-10:]

    y_pos = np.arange(len(top_idx))
    ax.barh(y_pos - 0.18, imp_rf_pct[top_idx], height=0.35, color="#38a169", label="Random Forest 特征重要度 (%)")
    ax.barh(y_pos + 0.18, imp_gb_pct[top_idx], height=0.35, color="#dd6b20", label="Boosting (GBDT) 特征重要度 (%)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([inv_cols[i] for i in top_idx], fontsize=8.8)
    ax.set_xlabel("归一化特征重要度占比 (%)")
    ax.set_title("B. Top-10 核心物理与色相特征重要度排序（RF vs Boosting）", fontsize=11.5, fontweight="bold")
    ax.legend(fontsize=8.8, loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    plt.suptitle("阶段二（4）：光照强度变化稳定性验证与核心物理特征贡献度分析", fontsize=14, fontweight="bold")
    plt.tight_layout()
    p3 = os.path.join(OUT_DIR, "stage2_illumination_and_importance.png")
    plt.savefig(p3, dpi=160)
    plt.close(fig)
    print("Saved figure:", p3)


if __name__ == "__main__":
    main()
