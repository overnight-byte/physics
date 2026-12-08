"""
All-9 MultiPolar Heterogeneous Specimen Benchmark (719 frames) — Aligned with Paper Section 3.2:
  Compares the 3+1 ML paradigms (Baseline, Physics-Ridge, GBDT, Universal 2D-CNN) on:
    1. 4-Fold Contiguous-Segment Joint Training across all 9 specimens (574 test frames)
    2. 5-Fold Leave-One-Porous-Specimen-Out (LOSO, Exp 5..9): No Tare vs Single-Frame F=0 Tare

Outputs CSV metrics into outputs/ and trained Universal 2D-CNN weights into models/universal_cnn_719.pt.
Note: For the +k_bar LOSO enhancement (9.07% MAE, R^2=0.811), run run_paper_experiments.py.
"""
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image
import scipy.io as sio

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

import torch
import torch.nn as nn

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
OUT_DIR = os.path.join(PROJECT_DIR, "outputs")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
CNN_SIZE = 80


def root_mean_squared_error(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def select_device() -> torch.device:
    if torch.cuda.is_available():
        try:
            _ = (torch.zeros(2, device="cuda") + 1.0).sum().item()
            return torch.device("cuda")
        except Exception:
            pass
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    return torch.device("cpu")


DEVICE = select_device()


# =====================================================================
# 1. Tare-Referenced 7-Channel Universal 2D-CNN
# =====================================================================
def normalize_crop_rgb(img_rgb: np.ndarray, raw_mask: np.ndarray, bbox: tuple, size: int = CNN_SIZE) -> np.ndarray:
    y0, y1, x0, x1 = bbox
    img_f = img_rgb.astype(np.float32)
    p95 = float(np.percentile(img_f[raw_mask], 95)) + 1e-5
    norm = np.clip(img_f / p95, 0.0, 1.35) * raw_mask[:, :, None]
    crop = norm[y0 : y1 + 1, x0 : x1 + 1, :]
    return np.stack([
        np.array(Image.fromarray(crop[:, :, c], mode="F").resize((size, size), resample=Image.BILINEAR), dtype=np.float32)
        for c in range(3)
    ], axis=0)


def resize_mask(raw_mask: np.ndarray, bbox: tuple, size: int = CNN_SIZE) -> np.ndarray:
    y0, y1, x0, x1 = bbox
    mc = raw_mask[y0 : y1 + 1, x0 : x1 + 1].astype(np.float32)
    return np.array(Image.fromarray(mc, mode="F").resize((size, size), resample=Image.BILINEAR), dtype=np.float32)[None, :, :]


class UniversalPhotoelasticCNN(nn.Module):
    def __init__(self, in_ch: int = 7):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 24, kernel_size=3, stride=2, padding=1),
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
        )
        self.pool_2x2 = nn.AdaptiveAvgPool2d((2, 2))
        self.head = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(96 + 96 + 96 * 4, 96),
            nn.SiLU(),
            nn.Linear(96, 1),
        )

    def forward(self, x):
        feat = self.conv(x)
        cat = torch.cat([feat.mean(dim=(2, 3)), feat.amax(dim=(2, 3)), self.pool_2x2(feat).flatten(1)], dim=1)
        return self.head(cat).squeeze(-1)


def train_predict_universal_cnn(X_tr: np.ndarray, y_tr_pct: np.ndarray, X_te: np.ndarray, epochs: int = 135, batch_size: int = 32, lr: float = 2.4e-3, seed: int = 42):
    torch.manual_seed(seed)
    model = UniversalPhotoelasticCNN(in_ch=X_tr.shape[1]).to(DEVICE)
    xt = torch.tensor(X_tr, dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(y_tr_pct / 100.0, dtype=torch.float32, device=DEVICE)
    xe = torch.tensor(X_te, dtype=torch.float32, device=DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    crit = nn.SmoothL1Loss(beta=0.04)

    n = xt.shape[0]
    bs = min(batch_size, n)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=DEVICE)
        for s in range(0, n, bs):
            idx = perm[s : s + bs]
            bx, by = xt[idx], yt[idx]
            fh = torch.rand(bx.shape[0], device=DEVICE) < 0.5
            fv = torch.rand(bx.shape[0], device=DEVICE) < 0.5
            if fh.any() or fv.any():
                bx = bx.clone()
                if fh.any():
                    bx[fh] = torch.flip(bx[fh], dims=[3])
                if fv.any():
                    bx[fv] = torch.flip(bx[fv], dims=[2])
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        preds = model(xe).cpu().numpy() * 100.0
    return preds, model


# =====================================================================
# 2. Tabular Feature Matrix with Single-Frame F=0 Tare Calibration
# =====================================================================
def build_tare_augmented_dataframe(df: pd.DataFrame):
    df_aug = df.copy()
    phys_cols = [c for c in df.columns if c.startswith(("phys_grad_", "phys_freq_"))] + ["hist_vivid_ratio", "hist_chroma_p90"]
    geo_cols = [c for c in df.columns if c.startswith("geo_")]
    hist_cols = [c for c in df.columns if c.startswith("hist_")]
    base_cols = [c for c in df.columns if c.startswith("base_")]

    tare_cols = [f"tare_{c}" for c in phys_cols]
    for tc in tare_cols:
        df_aug[tc] = 0.0
    for exp_id in sorted(df["experiment_id"].unique()):
        m = df_aug["experiment_id"] == exp_id
        f0 = df_aug.loc[m, phys_cols].iloc[0]
        for c in phys_cols:
            df_aug.loc[m, f"tare_{c}"] = df_aug.loc[m, c] - float(f0[c])

    inter_cols = []
    for gc in ["geo_mask_ratio", "geo_ligament_norm"]:
        for pc in ["tare_phys_grad_opp_p90", "tare_phys_grad_chrom_p90", "tare_phys_freq_chord_tv_opp"]:
            ic = f"inter_{pc}_x_{gc}"
            df_aug[ic] = df_aug[pc] * df_aug[gc]
            inter_cols.append(ic)

    return df_aug, {
        "base_cols": base_cols,
        "phys_notare_cols": phys_cols,
        "phys_tare_loso_cols": tare_cols,
        "phys_tare_joint_cols": phys_cols + tare_cols + geo_cols + inter_cols,
        "tree_notare_cols": hist_cols + phys_cols + geo_cols,
        "tree_tare_cols": hist_cols + phys_cols + tare_cols + geo_cols,
    }


def eval_metrics_pct(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "MAE_pct": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "RMSE_pct": round(root_mean_squared_error(y_true, y_pred), 2),
        "P90_Err_pct": round(float(np.percentile(np.abs(y_true - y_pred), 90)), 2),
    }


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"Starting All-9 MultiPolar 3+1 Benchmark (N=719) on device={DEVICE}", flush=True)

    df_raw = pd.read_csv(os.path.join(DATA_DIR, "features_all_719.csv"))
    df, csets = build_tare_augmented_dataframe(df_raw)
    y_pct = df["normalized_load"].values.astype(np.float32) * 100.0
    exp_ids = df["experiment_id"].values

    masks_info = {}
    for e in range(1, 10):
        rm = sio.loadmat(os.path.join(DATA_DIR, f"cleaned_experiment_{e}", "Template.mat"))["Plantilla"].astype(bool)
        ys, xs = np.where(rm)
        bbox = (int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max()))
        masks_info[e] = (rm, bbox, resize_mask(rm, bbox, CNN_SIZE))

    def load_rgb3(row_tuple):
        _, r = row_tuple
        e = int(r["experiment_id"])
        rm, bbox, _ = masks_info[e]
        im = np.array(Image.open(os.path.join(DATA_DIR, f"cleaned_experiment_{e}", r["clean_filename"])))
        return normalize_crop_rgb(im, rm, bbox, CNN_SIZE)

    with ThreadPoolExecutor(max_workers=8) as pool:
        rgb3_all = np.stack(list(pool.map(load_rgb3, df.iterrows())), axis=0)

    X_cnn_tare = np.zeros((len(df), 7, CNN_SIZE, CNN_SIZE), dtype=np.float32)
    X_cnn_notare = np.zeros((len(df), 4, CNN_SIZE, CNN_SIZE), dtype=np.float32)
    for e in range(1, 10):
        idxs = np.where(exp_ids == e)[0]
        tare_rgb, m_ch = rgb3_all[idxs[0]], masks_info[e][2]
        for idx in idxs:
            X_cnn_tare[idx, 0:3] = rgb3_all[idx]
            X_cnn_tare[idx, 3:6] = np.abs(rgb3_all[idx] - tare_rgb)
            X_cnn_tare[idx, 6:7] = m_ch
            X_cnn_notare[idx, 0:3] = rgb3_all[idx]
            X_cnn_notare[idx, 3:4] = m_ch

    # 1. All-9 Joint Training (4-Fold Contiguous-Segment Holdout, 574 test frames)
    seg_id = np.zeros(len(df), dtype=int)
    for e in range(1, 10):
        m = exp_ids == e
        seg_id[m] = np.minimum(9, (np.arange(m.sum()) * 10) // m.sum())

    joint_models = {
        "Linear_Baseline": (
            lambda: Pipeline([("s", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(-1, 4, 40)))]),
            csets["base_cols"], "普通颜色线性基线 (Baseline)",
        ),
        "Physics_Ridge": (
            lambda: Pipeline([("s", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(0, 4, 40)))]),
            csets["phys_tare_joint_cols"], "通用物理特征回归 (Physics-Ridge)",
        ),
        "GBDT": (
            lambda: GradientBoostingRegressor(n_estimators=280, learning_rate=0.045, max_depth=4, min_samples_leaf=3, subsample=0.85, random_state=SEED),
            csets["tree_tare_cols"], "精确梯度提升树 (Boosting: GBDT)",
        ),
    }
    model_order = list(joint_models.keys()) + ["CNN_2D"]
    disp_map = {k: v[2] for k, v in joint_models.items()}
    disp_map["CNN_2D"] = "通用多通道卷积网络 (Universal 2D-CNN)"

    oof_joint = {k: np.full(len(df), np.nan, dtype=np.float64) for k in model_order}
    for fold in range(4):
        te = np.isin(seg_id, [fold + 1, fold + 5])
        tr = ~te
        for mkey, (fn, cols, _) in joint_models.items():
            est = fn(); est.fit(df.loc[tr, cols].values, y_pct[tr])
            oof_joint[mkey][te] = np.clip(est.predict(df.loc[te, cols].values), 0.0, 105.0)
        p_cnn, _ = train_predict_universal_cnn(X_cnn_tare[tr], y_pct[tr], X_cnn_tare[te], epochs=135, seed=SEED + fold)
        oof_joint["CNN_2D"][te] = np.clip(p_cnn, 0.0, 105.0)
        print(f"  Completed Joint-9 Fold {fold+1}/4", flush=True)

    ev_mask = ~np.isnan(oof_joint["Physics_Ridge"])
    df_joint = pd.DataFrame([{"Model_Key": k, "Model": disp_map[k], **eval_metrics_pct(y_pct[ev_mask], oof_joint[k][ev_mask])} for k in model_order])
    df_per_exp = pd.DataFrame([
        {"Model_Key": k, "Model": disp_map[k], **{f"Exp{e}_MAE": round(float(mean_absolute_error(y_pct[ev_mask & (exp_ids == e)], oof_joint[k][ev_mask & (exp_ids == e)])), 2) for e in range(1, 10)}}
        for k in model_order
    ])
    df_joint.to_csv(os.path.join(OUT_DIR, "all9_joint_interpolation_metrics.csv"), index=False, encoding="utf-8-sig")
    df_per_exp.to_csv(os.path.join(OUT_DIR, "all9_per_specimen_mae.csv"), index=False, encoding="utf-8-sig")
    print("\n--- All-9 Joint Results (n=574) ---")
    print(df_joint.to_string(index=False))

    # 2. 5-Fold Leave-One-Porous-Specimen-Out (LOSO: Exp 5..9)
    loso_configs = [
        ("Physics_Ridge (No Tare)", joint_models["Physics_Ridge"][0], csets["phys_notare_cols"], "tabular"),
        ("GBDT (No Tare)", joint_models["GBDT"][0], csets["tree_notare_cols"], "tabular"),
        ("CNN_2D (No Tare)", None, None, "cnn_notare"),
        ("Physics_Ridge (With F=0 Tare)", joint_models["Physics_Ridge"][0], csets["phys_tare_loso_cols"], "tabular"),
        ("GBDT (With F=0 Tare)", joint_models["GBDT"][0], csets["tree_tare_cols"], "tabular"),
        ("CNN_2D (With F=0 Tare)", None, None, "cnn_tare"),
    ]
    loso_preds = {cfg[0]: {} for cfg in loso_configs}
    for e_te in range(5, 10):
        te = exp_ids == e_te
        tr = (exp_ids >= 5) & (~te)
        for cname, fn, cols, kind in loso_configs:
            if kind == "tabular":
                est = fn(); est.fit(df.loc[tr, cols].values, y_pct[tr])
                p = np.clip(est.predict(df.loc[te, cols].values), 0.0, 105.0)
            elif kind == "cnn_notare":
                p, _ = train_predict_universal_cnn(X_cnn_notare[tr], y_pct[tr], X_cnn_notare[te], epochs=120, batch_size=24, seed=SEED + e_te)
                p = np.clip(p, 0.0, 105.0)
            else:
                p, _ = train_predict_universal_cnn(X_cnn_tare[tr], y_pct[tr], X_cnn_tare[te], epochs=120, batch_size=24, seed=SEED + e_te)
                p = np.clip(p, 0.0, 105.0)
            loso_preds[cname][e_te] = p
        print(f"  Completed LOSO on unseen Exp {e_te}", flush=True)

    loso_rows = []
    for cname, _, _, _ in loso_configs:
        maes, rmses, r2s = [], [], []
        rec = {"Model_Config": cname}
        for e_te in range(5, 10):
            yt_e, yp_e = y_pct[exp_ids == e_te], loso_preds[cname][e_te]
            m_e, rm_e, r_e = float(mean_absolute_error(yt_e, yp_e)), root_mean_squared_error(yt_e, yp_e), float(r2_score(yt_e, yp_e))
            maes.append(m_e); rmses.append(rm_e); r2s.append(r_e)
            rec[f"Exp{e_te}_MAE"] = round(m_e, 2)
        rec["Mean_LOSO_MAE_pct"] = round(float(np.mean(maes)), 2)
        rec["Mean_LOSO_RMSE_pct"] = round(float(np.mean(rmses)), 2)
        rec["Mean_LOSO_R2"] = round(float(np.mean(r2s)), 4)
        loso_rows.append(rec)
    df_loso = pd.DataFrame(loso_rows)
    df_loso.to_csv(os.path.join(OUT_DIR, "all9_loso_generalization_metrics.csv"), index=False, encoding="utf-8-sig")
    print("\n--- 5-Fold Unseen Porous LOSO Results ---")
    print(df_loso[["Model_Config", "Mean_LOSO_R2", "Mean_LOSO_MAE_pct"]].to_string(index=False))

    _, full_univ_cnn = train_predict_universal_cnn(X_cnn_tare, y_pct, X_cnn_tare[:2], epochs=140, seed=SEED)
    torch.save({"state_dict": full_univ_cnn.state_dict(), "cnn_size": CNN_SIZE, "in_ch": 7},
               os.path.join(MODEL_DIR, "universal_cnn_719.pt"))
    print(f"\nFinished All-9 benchmark in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
