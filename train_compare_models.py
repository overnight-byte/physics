"""
Single-Specimen Benchmark (MultiPolar Exp 1, 96 frames) — Aligned with Paper Section 3.1:
  Compares the 3+1 ML paradigms (Baseline, Physics-Ridge, GBDT, 2D-CNN) on:
    1. 7-Fold Contiguous-Block In-Range Interpolation (84 interior test frames)
    2. Out-of-Range High-Load Extrapolation (Train Step 1..526 -> Test Step 533..693)

Outputs CSV metrics into outputs/ and trained 2D-CNN weights into models/photoelastic_cnn.pt.
Note: For the +k_bar Physics-Ridge enhancement (Table 1 & Fig 2), run run_paper_experiments.py.
"""
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
import sys
import warnings
import numpy as np
import pandas as pd
from PIL import Image

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

import torch
import torch.nn as nn

from extract_features import build_specimen_geometry, extract_single_image_features, get_feature_groups

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CLEAN_DIR = os.path.join(PROJECT_DIR, "data", "cleaned_experiment_1")
OUT_DIR = os.path.join(PROJECT_DIR, "outputs")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
CNN_IMG_SIZE = 96


def root_mean_squared_error(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def select_torch_device() -> torch.device:
    if torch.cuda.is_available():
        try:
            _ = (torch.zeros(2, device="cuda") + 1.0).sum().item()
            return torch.device("cuda")
        except Exception:
            pass
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    return torch.device("cpu")


DEVICE = select_torch_device()


# =====================================================================
# 1. P95-Normalized Lightweight 2D-CNN
# =====================================================================
def preprocess_cnn_image(img_rgb: np.ndarray, raw_mask: np.ndarray, bbox: tuple, size: int = CNN_IMG_SIZE) -> np.ndarray:
    y0, y1, x0, x1 = bbox
    img_f = img_rgb.astype(np.float32)
    p95 = float(np.percentile(img_f[raw_mask], 95)) + 1e-5
    norm = np.clip(img_f / p95, 0.0, 1.35) * raw_mask[:, :, None]
    crop = norm[y0 : y1 + 1, x0 : x1 + 1, :]
    chans = [
        np.array(Image.fromarray(crop[:, :, c], mode="F").resize((size, size), resample=Image.BILINEAR), dtype=np.float32)
        for c in range(3)
    ]
    return np.stack(chans, axis=0)


class PhotoelasticCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(6, 24),
            nn.SiLU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((3, 3)),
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


def train_predict_cnn(X_img_train: np.ndarray, y_train: np.ndarray, X_img_test: np.ndarray, epochs: int = 180, lr: float = 2.6e-3, seed: int = 42):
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
    for _ in range(epochs):
        perm = torch.randperm(n, device=DEVICE)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            bx, by = x_tr[idx], y_tr[idx]
            flip_mask = torch.rand(bx.shape[0], device=DEVICE) < 0.5
            if flip_mask.any():
                bx = bx.clone()
                bx[flip_mask] = torch.flip(bx[flip_mask], dims=[3])
            gain = 1.0 + (torch.rand((bx.shape[0], 1, 1, 1), device=DEVICE) - 0.5) * 0.10
            bx = bx * gain + torch.randn_like(bx) * 0.004
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        preds = model(x_te).cpu().numpy() * 700.0
    return preds, model


# =====================================================================
# 2. Tabular Model Builders (Strict 3+1 Paper Paradigms: Baseline, Physics-Ridge, GBDT)
# =====================================================================
def build_tabular_models(groups: dict) -> dict:
    base_cols = groups["base_cols"]
    phys_linear_cols = groups["phys_grad_cols"] + groups["phys_freq_cols"] + [
        "hist_Sat_gt03_ratio",
        "hist_Sat_inner_vs_outer",
    ]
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
        "GBDT": (
            lambda: GradientBoostingRegressor(
                n_estimators=250, learning_rate=0.04, max_depth=3, min_samples_leaf=3, subsample=0.85, random_state=SEED
            ),
            inv_tree_cols,
            "梯度提升树 (Boosting: GBDT)",
        ),
    }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, full_scale: float = 693.0) -> dict:
    mae = float(mean_absolute_error(y_true, y_pred))
    return {
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "MAE": round(mae, 2),
        "RMSE": round(root_mean_squared_error(y_true, y_pred), 2),
        "Rel_MAE_pct": round(mae / full_scale * 100.0, 2),
        "Max_Abs_Err": round(float(np.max(np.abs(y_true - y_pred))), 2),
        "Mean_Bias": round(float(np.mean(y_pred - y_true)), 2),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"Running Exp 1 Single-Specimen 3+1 Benchmark on device: {DEVICE}")

    man = pd.read_csv(os.path.join(CLEAN_DIR, "cleaned_manifest.csv"))
    geo = build_specimen_geometry(os.path.join(CLEAN_DIR, "Template.mat"))
    raw_mask = geo["raw_mask"]
    ys, xs = np.where(raw_mask)
    bbox = (int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max()))

    feat_rows, cnn_tensors = [], []
    for _, row in man.iterrows():
        fname = row["clean_filename"]
        im = np.array(Image.open(os.path.join(CLEAN_DIR, fname)))
        fd = extract_single_image_features(im, geo)
        fd["kept_index"] = int(row["kept_index"])
        fd["load_step"] = int(row["load_step"])
        fd["clean_filename"] = fname
        feat_rows.append(fd)
        cnn_tensors.append(preprocess_cnn_image(im, raw_mask, bbox, size=CNN_IMG_SIZE))

    df = pd.DataFrame(feat_rows)
    df.to_csv(os.path.join(CLEAN_DIR, "features_96.csv"), index=False, encoding="utf-8-sig")
    X_cnn_all = np.stack(cnn_tensors, axis=0)
    y_all = df["load_step"].values.astype(np.float32)

    feat_cols = [c for c in df.columns if c not in ("kept_index", "load_step", "clean_filename")]
    tab_specs = build_tabular_models(get_feature_groups(feat_cols))
    all_model_keys = list(tab_specs.keys()) + ["CNN_2D"]
    display_names = {k: v[2] for k, v in tab_specs.items()}
    display_names["CNN_2D"] = "轻量级卷积网络 (Lightweight 2D-CNN)"

    # 1. 7-Fold Contiguous-Block In-Range Interpolation (84 interior frames)
    block_ids = np.arange(len(df)) // 6
    oof_preds = {k: np.full(len(df), np.nan, dtype=np.float64) for k in all_model_keys}
    reuse_cnn = "--reuse-cnn" in sys.argv
    prev_detail_path = os.path.join(OUT_DIR, "stage2_predictions_detail.csv")
    can_reuse_cnn = reuse_cnn and os.path.exists(prev_detail_path)
    prev_detail_df = pd.read_csv(prev_detail_path) if can_reuse_cnn else None

    for fold in range(7):
        te_mask = np.isin(block_ids, [fold + 1, fold + 8])
        tr_mask = ~te_mask
        for mkey, (factory, cols, _) in tab_specs.items():
            est = factory()
            est.fit(df.loc[tr_mask, cols].values, y_all[tr_mask])
            oof_preds[mkey][te_mask] = est.predict(df.loc[te_mask, cols].values)
        if can_reuse_cnn:
            oof_preds["CNN_2D"][te_mask] = prev_detail_df.loc[te_mask, "interp_oof_CNN_2D"].values
        else:
            oof_preds["CNN_2D"][te_mask], _ = train_predict_cnn(X_cnn_all[tr_mask], y_all[tr_mask], X_cnn_all[te_mask], epochs=180, seed=SEED + fold)

    eval_mask = ~np.isnan(oof_preds["Physics_Ridge"])
    df_interp = pd.DataFrame([{"Model_Key": k, "Model": display_names[k], **compute_metrics(y_all[eval_mask], oof_preds[k][eval_mask])} for k in all_model_keys])
    df_interp.to_csv(os.path.join(OUT_DIR, "stage2_interpolation_metrics.csv"), index=False, encoding="utf-8-sig")
    print("\n--- Exp 1 In-Range Interpolation (n=84) ---")
    print(df_interp[["Model_Key", "R2", "MAE", "Rel_MAE_pct"]].to_string(index=False))

    # 2. Out-of-Range High-Load Extrapolation (First 75% -> Last 25%)
    ext_tr = np.arange(len(df)) < 72
    ext_te = ~ext_tr
    ext_full_preds = {}
    for mkey, (factory, cols, _) in tab_specs.items():
        est = factory()
        est.fit(df.loc[ext_tr, cols].values, y_all[ext_tr])
        ext_full_preds[mkey] = est.predict(df[cols].values)
    if can_reuse_cnn:
        ext_full_preds["CNN_2D"] = prev_detail_df["extrap_pred_CNN_2D"].values
    else:
        ext_full_preds["CNN_2D"], _ = train_predict_cnn(X_cnn_all[ext_tr], y_all[ext_tr], X_cnn_all, epochs=180, seed=SEED)

    ext_rows = []
    for mkey in all_model_keys:
        p_te, y_te = ext_full_preds[mkey][ext_te], y_all[ext_te]
        m = compute_metrics(y_te, p_te)
        high_r = float(np.corrcoef(y_te, p_te)[0, 1]) if float(np.std(p_te)) > 1e-4 else 0.0
        ext_rows.append({
            "Model_Key": mkey, "Model": display_names[mkey],
            "Full_Curve_R2": round(float(r2_score(y_all, ext_full_preds[mkey])), 4),
            "HighLoad_R2": m["R2"], "HighLoad_MAE": m["MAE"], "HighLoad_RMSE": m["RMSE"],
            "HighLoad_Mean_Bias": m["Mean_Bias"], "Pred_Max_Step": round(float(p_te.max()), 1),
            "HighLoad_Slope_Corr_r": round(high_r, 4),
        })
    df_ext = pd.DataFrame(ext_rows)
    df_ext.to_csv(os.path.join(OUT_DIR, "stage2_extrapolation_metrics.csv"), index=False, encoding="utf-8-sig")
    print("\n--- Exp 1 High-Load Extrapolation (533..693) ---")
    print(df_ext[["Model_Key", "HighLoad_MAE", "Pred_Max_Step", "HighLoad_Slope_Corr_r"]].to_string(index=False))

    detail_df = df[["kept_index", "load_step", "clean_filename"]].copy()
    detail_df["block_id"] = block_ids
    detail_df["in_extrapolation_test"] = ext_te
    for mkey in all_model_keys:
        detail_df[f"interp_oof_{mkey}"] = np.round(oof_preds[mkey], 2)
        detail_df[f"extrap_pred_{mkey}"] = np.round(ext_full_preds[mkey], 2)
    detail_df.to_csv(os.path.join(OUT_DIR, "stage2_predictions_detail.csv"), index=False, encoding="utf-8-sig")

    if not can_reuse_cnn:
        _, full_cnn = train_predict_cnn(X_cnn_all, y_all, X_cnn_all[:2], epochs=200, seed=SEED)
        torch.save({"state_dict": full_cnn.state_dict(), "bbox": bbox, "img_size": CNN_IMG_SIZE},
                   os.path.join(MODEL_DIR, "photoelastic_cnn.pt"))


if __name__ == "__main__":
    main()
