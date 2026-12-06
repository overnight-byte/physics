import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
import time
import pickle
import warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image
import scipy.io as sio

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
from lightgbm import LGBMRegressor

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
OUT_DIR = os.path.join(PROJECT_DIR, "outputs")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
CNN_SIZE = 80

SPEC_SHORT = {
    1: "Exp1 方板圆孔(暗)",
    2: "Exp2 圆盘孔(暗)",
    3: "Exp3 圆盘孔(明)",
    4: "Exp4 实心圆盘(明)",
    5: "Exp5 多孔盘I",
    6: "Exp6 多孔盘II",
    7: "Exp7 多孔盘III",
    8: "Exp8 多孔盘IV",
    9: "Exp9 密排多孔V",
}


def select_device() -> torch.device:
    if torch.cuda.is_available():
        try:
            t = torch.zeros(2, device="cuda") + 1.0
            _ = t.sum().item()
            return torch.device("cuda")
        except Exception:
            pass
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    return torch.device("cpu")


DEVICE = select_device()


# =====================================================================
# 1. Tare-Referenced 7-Channel Universal 2D-CNN Preprocessor & Model
# =====================================================================
def normalize_crop_rgb(img_rgb: np.ndarray, raw_mask: np.ndarray, bbox: tuple, size: int = CNN_SIZE) -> np.ndarray:
    """Crop tight to specimen bbox, P95-normalize inside mask, and resize to (3, size, size)."""
    y0, y1, x0, x1 = bbox
    img_f = img_rgb.astype(np.float32)
    p95 = float(np.percentile(img_f[raw_mask], 95)) + 1e-5
    norm = np.clip(img_f / p95, 0.0, 1.35) * raw_mask[:, :, None]
    crop = norm[y0 : y1 + 1, x0 : x1 + 1, :]
    chans = []
    for c in range(3):
        pil_c = Image.fromarray(crop[:, :, c], mode="F").resize((size, size), resample=Image.BILINEAR)
        chans.append(np.array(pil_c, dtype=np.float32))
    return np.stack(chans, axis=0)


def resize_mask(raw_mask: np.ndarray, bbox: tuple, size: int = CNN_SIZE) -> np.ndarray:
    y0, y1, x0, x1 = bbox
    mc = raw_mask[y0 : y1 + 1, x0 : x1 + 1].astype(np.float32)
    pil_m = Image.fromarray(mc, mode="F").resize((size, size), resample=Image.BILINEAR)
    return np.array(pil_m, dtype=np.float32)[None, :, :]  # (1, H, W)


class UniversalPhotoelasticCNN(nn.Module):
    """
    Geometry-agnostic 2D-CNN accepting 7 channels: [R_norm, G_norm, B_norm, dR_tare, dG_tare, dB_tare, Mask].
    Uses Global Avg + Global Max pooling (translation-invariant force-chain aggregation for unseen pore layouts)
    concatenated with 2x2 coarse spatial pooling.
    """

    def __init__(self, in_ch: int = 7):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 24, kernel_size=3, stride=2, padding=1),   # 80 -> 40
            nn.GroupNorm(6, 24),
            nn.SiLU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),      # 40 -> 20
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),      # 20 -> 10
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),      # 10 -> 5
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
        feat = self.conv(x)                     # (B, 96, 5, 5)
        g_avg = feat.mean(dim=(2, 3))           # (B, 96)
        g_max = feat.amax(dim=(2, 3))           # (B, 96)
        p_2x2 = self.pool_2x2(feat).flatten(1)  # (B, 384)
        cat = torch.cat([g_avg, g_max, p_2x2], dim=1)
        return self.head(cat).squeeze(-1)


def train_predict_universal_cnn(
    X_tr: np.ndarray,
    y_tr_pct: np.ndarray,
    X_te: np.ndarray,
    epochs: int = 135,
    batch_size: int = 32,
    lr: float = 2.4e-3,
    seed: int = 42,
):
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
            bx = xt[idx]
            by = yt[idx]

            # Symmetry augmentations (both horizontal & vertical flip preserve vertical diametral load magnitude!)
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
# 2. Tabular Feature Matrix Builders (With Zero-Load F=0 Tare Calibration)
# =====================================================================
def build_tare_augmented_dataframe(df: pd.DataFrame):
    """
    Add Zero-Load Tare-calibrated delta features: tare_<col> = f(t) - f(t_0) per specimen.
    Requires ONLY the single unloaded F=0 frame of a specimen (standard load-cell zeroing!).
    """
    df_aug = df.copy()
    phys_cols = [c for c in df.columns if c.startswith(("phys_grad_", "phys_freq_"))] + [
        "hist_vivid_ratio",
        "hist_chroma_p90",
    ]
    geo_cols = [c for c in df.columns if c.startswith("geo_")]
    hist_cols = [c for c in df.columns if c.startswith("hist_")]
    base_cols = [c for c in df.columns if c.startswith("base_")]

    tare_cols = []
    for c in phys_cols:
        tc = f"tare_{c}"
        tare_cols.append(tc)
        df_aug[tc] = 0.0

    for exp_id in sorted(df["experiment_id"].unique()):
        m = df_aug["experiment_id"] == exp_id
        f0 = df_aug.loc[m, phys_cols].iloc[0]
        for c in phys_cols:
            df_aug.loc[m, f"tare_{c}"] = df_aug.loc[m, c] - float(f0[c])

    # Also build linear geometry-interaction columns for Joint-9 Physics-Ridge
    inter_cols = []
    for gc in ["geo_mask_ratio", "geo_ligament_norm"]:
        for pc in ["tare_phys_grad_opp_p90", "tare_phys_grad_chrom_p90", "tare_phys_freq_chord_tv_opp"]:
            ic = f"inter_{pc}_x_{gc}"
            df_aug[ic] = df_aug[pc] * df_aug[gc]
            inter_cols.append(ic)

    col_sets = {
        "base_cols": base_cols,
        "phys_notare_cols": phys_cols,
        "phys_tare_loso_cols": tare_cols,
        "phys_tare_joint_cols": phys_cols + tare_cols + geo_cols + inter_cols,
        "tree_notare_cols": hist_cols + phys_cols + geo_cols,
        "tree_tare_cols": hist_cols + phys_cols + tare_cols + geo_cols,
    }
    return df_aug, col_sets


def eval_metrics_pct(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    p90 = float(np.percentile(np.abs(y_true - y_pred), 90))
    return {"R2": round(r2, 4), "MAE_pct": round(mae, 2), "RMSE_pct": round(rmse, 2), "P90_Err_pct": round(p90, 2)}


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"Starting Full 9-Experiment (N=719) Benchmark on device={DEVICE}", flush=True)

    df_raw = pd.read_csv(os.path.join(DATA_DIR, "features_all_719.csv"))
    df, csets = build_tare_augmented_dataframe(df_raw)
    y_pct = df["normalized_load"].values.astype(np.float32) * 100.0
    exp_ids = df["experiment_id"].values

    # Preload masks & build 7-channel Tare-Referenced CNN tensors [R,G,B, dR,dG,dB, Mask]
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
        rgb3_list = list(pool.map(load_rgb3, df.iterrows()))
    rgb3_all = np.stack(rgb3_list, axis=0)  # (719, 3, 80, 80)

    # Construct 7-channel [RGB_norm, RGB_norm - RGB_tare0, Mask] AND 4-channel No-Tare [RGB_norm, Mask]
    X_cnn_tare = np.zeros((len(df), 7, CNN_SIZE, CNN_SIZE), dtype=np.float32)
    X_cnn_notare = np.zeros((len(df), 4, CNN_SIZE, CNN_SIZE), dtype=np.float32)
    for e in range(1, 10):
        idxs = np.where(exp_ids == e)[0]
        tare_rgb = rgb3_all[idxs[0]]  # First frame (0% load) of specimen e
        m_ch = masks_info[e][2]
        for idx in idxs:
            X_cnn_tare[idx, 0:3] = rgb3_all[idx]
            X_cnn_tare[idx, 3:6] = np.abs(rgb3_all[idx] - tare_rgb)
            X_cnn_tare[idx, 6:7] = m_ch
            X_cnn_notare[idx, 0:3] = rgb3_all[idx]
            X_cnn_notare[idx, 3:4] = m_ch
    print(f"Preloaded 719 CNN tensors in {time.time()-t0:.1f}s", flush=True)

    # =====================================================================
    # BENCHMARK 1: All-9 Joint Training with 4-Fold Contiguous-Segment Holdout
    # =====================================================================
    # Partition each experiment into 10 contiguous load segments (0..9).
    # Segments 0 and 9 anchor endpoints; Segments 1..8 (574 frames across all 9 specimens)
    # are evaluated out-of-segment via 4 folds (Fold f holds out Seg f+1 and Seg f+5).
    print("\n[Benchmark 1/2] Running Joint 9-Experiment Contiguous-Segment CV (4 folds, n=574 test frames)...", flush=True)
    seg_id = np.zeros(len(df), dtype=int)
    for e in range(1, 10):
        m = exp_ids == e
        n_e = m.sum()
        seg_id[m] = np.minimum(9, (np.arange(n_e) * 10) // n_e)

    joint_models = {
        "Linear_Baseline": (
            lambda: Pipeline([("s", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(-1, 4, 40)))]),
            csets["base_cols"],
            "普通颜色线性基线 (Baseline)",
        ),
        "Physics_Ridge": (
            lambda: Pipeline([("s", StandardScaler()), ("r", RidgeCV(alphas=np.logspace(0, 4, 40)))]),
            csets["phys_tare_joint_cols"],
            "通用物理特征回归 (Physics-Ridge)",
        ),
        "RandomForest": (
            lambda: RandomForestRegressor(
                n_estimators=320, max_depth=12, min_samples_leaf=2, max_features=0.65, random_state=SEED, n_jobs=1
            ),
            csets["tree_tare_cols"],
            "随机森林回归 (Random Forest)",
        ),
        "GBDT": (
            lambda: GradientBoostingRegressor(
                n_estimators=280, learning_rate=0.045, max_depth=4, min_samples_leaf=3, subsample=0.85, random_state=SEED
            ),
            csets["tree_tare_cols"],
            "精确梯度提升树 (Boosting: GBDT)",
        ),
        "LightGBM": (
            lambda: LGBMRegressor(
                n_estimators=300,
                learning_rate=0.045,
                num_leaves=23,
                max_depth=6,
                min_child_samples=8,
                reg_lambda=1.0,
                random_state=SEED,
                verbose=-1,
            ),
            csets["tree_tare_cols"],
            "直方图梯度提升 (Boosting: LightGBM)",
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
            est = fn()
            est.fit(df.loc[tr, cols].values, y_pct[tr])
            oof_joint[mkey][te] = np.clip(est.predict(df.loc[te, cols].values), 0.0, 105.0)

        p_cnn, _ = train_predict_universal_cnn(X_cnn_tare[tr], y_pct[tr], X_cnn_tare[te], epochs=135, seed=SEED + fold)
        oof_joint["CNN_2D"][te] = np.clip(p_cnn, 0.0, 105.0)
        print(f"  Completed Joint-9 Fold {fold+1}/4", flush=True)

    ev_mask = ~np.isnan(oof_joint["Physics_Ridge"])
    joint_rows = []
    per_exp_rows = []
    for mkey in model_order:
        gm = eval_metrics_pct(y_pct[ev_mask], oof_joint[mkey][ev_mask])
        joint_rows.append({"Model_Key": mkey, "Model": disp_map[mkey], **gm})

        exp_rec = {"Model_Key": mkey, "Model": disp_map[mkey]}
        for e in range(1, 10):
            em = ev_mask & (exp_ids == e)
            exp_rec[f"Exp{e}_MAE"] = round(float(mean_absolute_error(y_pct[em], oof_joint[mkey][em])), 2)
        per_exp_rows.append(exp_rec)

    df_joint = pd.DataFrame(joint_rows)
    df_per_exp = pd.DataFrame(per_exp_rows)
    df_joint.to_csv(os.path.join(OUT_DIR, "all9_joint_interpolation_metrics.csv"), index=False, encoding="utf-8-sig")
    df_per_exp.to_csv(os.path.join(OUT_DIR, "all9_per_specimen_mae.csv"), index=False, encoding="utf-8-sig")

    print("\n--- [Result 1] All-9 Joint Training Contiguous-Segment Results (n=574 test frames across 9 specimens) ---")
    print(df_joint.to_string(index=False), flush=True)
    print("\n--- Per-Specimen MAE (% Full-Scale Load) Breakdown ---")
    print(df_per_exp.drop(columns=["Model"]).to_string(index=False), flush=True)

    # =====================================================================
    # BENCHMARK 2: Cross-Specimen Leave-One-Porous-Specimen-Out (LOSO: Exp 5..9)
    # =====================================================================
    # Evaluate ZERO-SHOT prediction on a brand-new porous specimen geometry (Exp 5..9 rotated),
    # comparing WITHOUT Zero-Load Tare vs WITH Zero-Load Tare (single F=0 frame baseline)!
    print("\n[Benchmark 2/2] Running 5-Fold Leave-One-Porous-Specimen-Out (LOSO across Exp 5..9)...", flush=True)
    loso_configs = [
        ("Physics_Ridge (No Tare)", joint_models["Physics_Ridge"][0], csets["phys_notare_cols"], "tabular"),
        ("GBDT (No Tare)", joint_models["GBDT"][0], csets["tree_notare_cols"], "tabular"),
        ("CNN_2D (No Tare)", None, None, "cnn_notare"),
        ("Physics_Ridge (With F=0 Tare)", joint_models["Physics_Ridge"][0], csets["phys_tare_loso_cols"], "tabular"),
        ("RandomForest (With F=0 Tare)", joint_models["RandomForest"][0], csets["tree_tare_cols"], "tabular"),
        ("GBDT (With F=0 Tare)", joint_models["GBDT"][0], csets["tree_tare_cols"], "tabular"),
        ("LightGBM (With F=0 Tare)", joint_models["LightGBM"][0], csets["tree_tare_cols"], "tabular"),
        ("CNN_2D (With F=0 Tare)", None, None, "cnn_tare"),
    ]

    loso_preds = {cfg[0]: {} for cfg in loso_configs}
    for e_te in range(5, 10):
        te = exp_ids == e_te
        tr = (exp_ids >= 5) & (~te)  # Train strictly on the OTHER 4 porous disks!
        for cname, fn, cols, kind in loso_configs:
            if kind == "tabular":
                est = fn()
                est.fit(df.loc[tr, cols].values, y_pct[tr])
                p = np.clip(est.predict(df.loc[te, cols].values), 0.0, 105.0)
            elif kind == "cnn_notare":
                p, _ = train_predict_universal_cnn(X_cnn_notare[tr], y_pct[tr], X_cnn_notare[te], epochs=120, batch_size=24, seed=SEED + e_te)
                p = np.clip(p, 0.0, 105.0)
            else:
                p, _ = train_predict_universal_cnn(X_cnn_tare[tr], y_pct[tr], X_cnn_tare[te], epochs=120, batch_size=24, seed=SEED + e_te)
                p = np.clip(p, 0.0, 105.0)
            loso_preds[cname][e_te] = p
        print(f"  Completed Zero-Shot LOSO on unseen Specimen Exp {e_te}", flush=True)

    loso_rows = []
    for cname, _, _, _ in loso_configs:
        maes, rmses, r2s = [], [], []
        rec = {"Model_Config": cname}
        for e_te in range(5, 10):
            yt_e = y_pct[exp_ids == e_te]
            yp_e = loso_preds[cname][e_te]
            m_e = float(mean_absolute_error(yt_e, yp_e))
            r_e = float(r2_score(yt_e, yp_e))
            rm_e = float(root_mean_squared_error(yt_e, yp_e))
            maes.append(m_e)
            rmses.append(rm_e)
            r2s.append(r_e)
            rec[f"Exp{e_te}_MAE"] = round(m_e, 2)
        rec["Mean_LOSO_MAE_pct"] = round(float(np.mean(maes)), 2)
        rec["Mean_LOSO_RMSE_pct"] = round(float(np.mean(rmses)), 2)
        rec["Mean_LOSO_R2"] = round(float(np.mean(r2s)), 4)
        loso_rows.append(rec)

    df_loso = pd.DataFrame(loso_rows)
    df_loso.to_csv(os.path.join(OUT_DIR, "all9_loso_generalization_metrics.csv"), index=False, encoding="utf-8-sig")
    print("\n--- [Result 2] 5-Fold Leave-One-Porous-Specimen-Out (Zero-Shot Cross-Geometry) Results ---")
    print(df_loso[["Model_Config", "Mean_LOSO_R2", "Mean_LOSO_MAE_pct", "Exp5_MAE", "Exp6_MAE", "Exp7_MAE", "Exp8_MAE", "Exp9_MAE"]].to_string(index=False), flush=True)

    # Save full-dataset universal production models (trained on all 719 frames)
    univ_tab = {}
    for mkey, (fn, cols, dname) in joint_models.items():
        est = fn()
        est.fit(df[cols].values, y_pct)
        univ_tab[mkey] = {"estimator": est, "cols": cols, "display_name": dname}
    with open(os.path.join(MODEL_DIR, "universal_tabular_719.pkl"), "wb") as f:
        pickle.dump(univ_tab, f)

    _, full_univ_cnn = train_predict_universal_cnn(X_cnn_tare, y_pct, X_cnn_tare[:2], epochs=140, seed=SEED)
    torch.save({"state_dict": full_univ_cnn.state_dict(), "cnn_size": CNN_SIZE, "in_ch": 7}, os.path.join(MODEL_DIR, "universal_cnn_719.pt"))

    # =====================================================================
    # PLOTTING: 3 Rich Multi-Specimen Analysis Figures
    # =====================================================================
    cmap_models = {
        "Linear_Baseline": "#a0aec0",
        "Physics_Ridge": "#2b6cb0",
        "RandomForest": "#2f855a",
        "GBDT": "#dd6b20",
        "LightGBM": "#d53f8c",
        "CNN_2D": "#805ad5",
    }

    # --- Figure 1: Joint 9-Experiment Overall & Per-Specimen Accuracy ---
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.5))

    # Panel A: Bar comparison of MAE & RMSE (% Full-Scale) across 6 models on 574 test frames
    ax = axes[0, 0]
    xp = np.arange(len(df_joint))
    w = 0.36
    b1 = ax.bar(xp - w / 2, df_joint["MAE_pct"], width=w, color="#3182ce", label="全局 MAE (% 满量程)")
    b2 = ax.bar(xp + w / 2, df_joint["RMSE_pct"], width=w, color="#ed8936", label="全局 RMSE (% 满量程)")
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels(["普通线性\nBaseline", "通用物理回归\nPhysics-Ridge", "随机森林\nRandomForest", "精确提升树\nGBDT", "直方图提升\nLightGBM", "多通道网络\nUniversal CNN"], fontsize=8.8)
    ax.set_ylabel("归一化载荷误差 (% Full-Scale)")
    ax.set_title("A. 全数据集 9 组联合训练：整段留出验证误差对比（n=574 测试帧）", fontsize=11.5, fontweight="bold")
    ax.set_ylim(0, df_joint["RMSE_pct"].max() * 1.18)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Parity scatter of top 2 diverse models (Universal CNN & GBDT) vs Baseline failure
    ax = axes[0, 1]
    ax.plot([0, 100], [0, 100], "k--", lw=1.5, label="理想对角线 (y = x)")
    ax.scatter(
        y_pct[ev_mask],
        oof_joint["Linear_Baseline"][ev_mask],
        s=14,
        alpha=0.28,
        color="#a0aec0",
        label=f"Linear-Baseline (R²={df_joint.loc[0,'R2']:.3f}, 明暗场冲突崩塌)",
    )
    ax.scatter(
        y_pct[ev_mask],
        oof_joint["GBDT"][ev_mask],
        s=18,
        alpha=0.65,
        color="#dd6b20",
        label=f"Boosting: GBDT (R²={df_joint.loc[3,'R2']:.4f}, MAE={df_joint.loc[3,'MAE_pct']:.2f}%)",
    )
    ax.scatter(
        y_pct[ev_mask],
        oof_joint["CNN_2D"][ev_mask],
        s=18,
        alpha=0.75,
        color="#805ad5",
        label=f"Universal 2D-CNN (R²={df_joint.loc[5,'R2']:.4f}, MAE={df_joint.loc[5,'MAE_pct']:.2f}%)",
    )
    ax.set_xlabel("真实无量纲有效载荷 True Normalized Load (%)")
    ax.set_ylabel("跨段预测有效载荷 Predicted Load (%)")
    ax.set_title("B. 九类异构试样联合预测散点图（明场+暗场+单孔+实心+多孔）", fontsize=11.5, fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel C: Per-Specimen MAE Heatmap across Exp 1..9 for the 5 main models
    ax = axes[1, 0]
    show_keys = ["Physics_Ridge", "RandomForest", "GBDT", "LightGBM", "CNN_2D"]
    mat = df_per_exp.set_index("Model_Key").loc[show_keys, [f"Exp{e}_MAE" for e in range(1, 10)]].values
    im_h = ax.imshow(mat, cmap="YlGnBu_r", aspect="auto", vmin=0.5, vmax=9.0)
    for r_i in range(mat.shape[0]):
        for c_i in range(mat.shape[1]):
            val = mat[r_i, c_i]
            txt_col = "white" if val < 3.5 else "#1a202c"
            ax.text(c_i, r_i, f"{val:.1f}%", ha="center", va="center", fontsize=8.5, color=txt_col, fontweight="bold")
    ax.set_yticks(np.arange(len(show_keys)))
    ax.set_yticklabels(["Physics-Ridge", "RandomForest", "GBDT", "LightGBM", "Universal CNN"], fontsize=9)
    ax.set_xticks(np.arange(9))
    ax.set_xticklabels([f"Exp{e}" for e in range(1, 10)], fontsize=9)
    plt.colorbar(im_h, ax=ax, fraction=0.046, pad=0.04, label="MAE (% Full-Scale)")
    ax.set_title("C. 各试样组（Exp 1 ~ Exp 9）分项预测 MAE 热力矩阵（越浅/蓝越准）", fontsize=11.5, fontweight="bold")

    # Panel D: Data Scale Effect - LightGBM vs RF relative gap & Exp4 Solid Disk spotlight
    ax = axes[1, 1]
    e_x = np.arange(1, 10)
    for mkey, mk in [("Physics_Ridge", "o"), ("GBDT", "^"), ("LightGBM", "d"), ("CNN_2D", "s")]:
        vals = [df_per_exp.loc[df_per_exp["Model_Key"] == mkey, f"Exp{e}_MAE"].values[0] for e in range(1, 10)]
        ax.plot(e_x, vals, marker=mk, lw=1.9, color=cmap_models[mkey], label=mkey)
    ax.axvspan(0.6, 4.4, color="#ebf8ff", alpha=0.45, label="连续介质试样 (Exp 1~4)")
    ax.axvspan(4.6, 9.4, color="#fefcbf", alpha=0.38, label="复杂多孔圆盘试样 (Exp 5~9)")
    ax.set_xticks(e_x)
    ax.set_xticklabels([SPEC_SHORT[e].split()[0] + "\n" + SPEC_SHORT[e].split()[1] for e in range(1, 10)], fontsize=7.8)
    ax.set_ylabel("分试样 MAE (% Full-Scale)")
    ax.set_title("D. 连续经典试样（Exp 1~4）与复杂多孔试样（Exp 5~9）精度对比", fontsize=11.5, fontweight="bold")
    ax.legend(fontsize=8.2, ncol=2)
    ax.grid(alpha=0.25)

    plt.suptitle("全数据集扩展实验（一）：MultiPolar 9 组试样（719 帧）联合建模与分段留出验证", fontsize=14, fontweight="bold")
    plt.tight_layout()
    f1 = os.path.join(OUT_DIR, "all9_joint_interpolation.png")
    plt.savefig(f1, dpi=155)
    plt.close(fig)
    print("Saved:", f1, flush=True)

    # --- Figure 2: 3x3 Grid of Out-of-Segment Prediction Curves across ALL 9 Specimens ---
    fig, axes = plt.subplots(3, 3, figsize=(16, 11.5), sharey=True)
    for idx, e in enumerate(range(1, 10)):
        ax = axes[idx // 3, idx % 3]
        me = exp_ids == e
        me_ev = me & ev_mask
        ki = df.loc[me, "load_step"].values
        ki_ev = df.loc[me_ev, "load_step"].values

        ax.plot(ki, y_pct[me], "k--", lw=1.5, label="真实有效载荷 (%)")
        for mkey in ["Physics_Ridge", "GBDT", "LightGBM", "CNN_2D"]:
            mae_e = df_per_exp.loc[df_per_exp["Model_Key"] == mkey, f"Exp{e}_MAE"].values[0]
            ax.plot(ki_ev, oof_joint[mkey][me_ev], lw=1.7, color=cmap_models[mkey], alpha=0.9, label=f"{mkey} ({mae_e:.1f}%)")
        ax.set_title(SPEC_SHORT[e], fontsize=10.5, fontweight="bold")
        if idx // 3 == 2:
            ax.set_xlabel("有效段帧编号 Load Step")
        if idx % 3 == 0:
            ax.set_ylabel("归一化有效载荷 (%)")
        ax.legend(fontsize=7.6, loc="upper left")
        ax.grid(alpha=0.25)

    plt.suptitle("全数据集 9 类不同试样联合模型跨段预测曲线全览（单一套模型同时适配 9 种试样）", fontsize=13.8, fontweight="bold")
    plt.tight_layout()
    f2 = os.path.join(OUT_DIR, "all9_specimen_curves.png")
    plt.savefig(f2, dpi=150)
    plt.close(fig)
    print("Saved:", f2, flush=True)

    # --- Figure 3: Cross-Specimen Zero-Shot Generalization (LOSO across Porous Disks Exp 5..9) ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.8))

    # Panel A: Critical Ablation - No Tare vs With F=0 Tare on Mean 5-Porous LOSO MAE
    ax = axes[0]
    compare_pairs = [
        ("Physics-Ridge", "Physics_Ridge (No Tare)", "Physics_Ridge (With F=0 Tare)"),
        ("Boosting: GBDT", "GBDT (No Tare)", "GBDT (With F=0 Tare)"),
        ("Universal CNN", "CNN_2D (No Tare)", "CNN_2D (With F=0 Tare)"),
    ]
    xp = np.arange(len(compare_pairs))
    no_t = [df_loso.loc[df_loso["Model_Config"] == a, "Mean_LOSO_MAE_pct"].values[0] for _, a, _ in compare_pairs]
    wi_t = [df_loso.loc[df_loso["Model_Config"] == b, "Mean_LOSO_MAE_pct"].values[0] for _, _, b in compare_pairs]
    b1 = ax.bar(xp - 0.18, no_t, width=0.34, color="#fc8181", label="无清零基准 (受制孔残余应力干扰)")
    b2 = ax.bar(xp + 0.18, wi_t, width=0.34, color="#38a169", label="单帧空载清零 (With F=0 Tare)")
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4, f"{bar.get_height():.1f}%", ha="center", fontsize=8.5)
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4, f"{bar.get_height():.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels([c[0] for c in compare_pairs], fontsize=9.5)
    ax.set_ylabel("5 折跨试样零样本平均 MAE (%)")
    ax.set_title("A. 跨试样泛化关键机理：空载残余双折射清零消融", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(no_t) * 1.18)
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: All 5 Tare-Calibrated Models across the 5 Unseen Porous Specimens
    ax = axes[1]
    tare_models = [
        ("Physics_Ridge (With F=0 Tare)", "Physics-Ridge", "#2b6cb0"),
        ("RandomForest (With F=0 Tare)", "RandomForest", "#2f855a"),
        ("GBDT (With F=0 Tare)", "GBDT", "#dd6b20"),
        ("LightGBM (With F=0 Tare)", "LightGBM", "#d53f8c"),
        ("CNN_2D (With F=0 Tare)", "Universal CNN", "#805ad5"),
    ]
    ex_x = np.arange(5, 10)
    for cfg_name, lbl, col in tare_models:
        row = df_loso[df_loso["Model_Config"] == cfg_name].iloc[0]
        ys_m = [row[f"Exp{e}_MAE"] for e in range(5, 10)]
        ax.plot(ex_x, ys_m, marker="o", lw=1.9, color=col, label=f"{lbl} (均值={row['Mean_LOSO_MAE_pct']:.1f}%)")
    ax.set_xticks(ex_x)
    ax.set_xticklabels([f"未知试样\nExp {e}" for e in range(5, 10)], fontsize=8.8)
    ax.set_ylabel("零样本预测 MAE (% Full-Scale)")
    ax.set_title("B. 五组多孔圆盘轮流整盘留出（LOSO）各模型误差", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.2)
    ax.grid(alpha=0.25)

    # Panel C: Zero-Shot Prediction Trajectory on Completely Unseen Exp 9 (Trained ONLY on Exp 5~8)
    ax = axes[2]
    m9 = exp_ids == 9
    s9 = df.loc[m9, "load_step"].values
    ax.plot(s9, y_pct[m9], "k--", lw=2.0, label="Exp 9 真实有效载荷 (0~100%)")
    ax.plot(s9, loso_preds["Physics_Ridge (No Tare)"][9], color="#fc8181", ls=":", lw=1.8, label="Physics-Ridge 无清零 (残余应力误判)")
    for cfg_name, lbl, col in [
        ("Physics_Ridge (With F=0 Tare)", "Physics-Ridge (清零)", "#2b6cb0"),
        ("GBDT (With F=0 Tare)", "GBDT (清零)", "#dd6b20"),
        ("CNN_2D (With F=0 Tare)", "Universal CNN (清零)", "#805ad5"),
    ]:
        mae9 = df_loso.loc[df_loso["Model_Config"] == cfg_name, "Exp9_MAE"].values[0]
        ax.plot(s9, loso_preds[cfg_name][9], lw=2.0, color=col, label=f"{lbl} (MAE={mae9:.1f}%)")
    ax.set_xlabel("Exp 9 帧编号 Load Step (全新 19 孔环状圆盘，零标定样本)")
    ax.set_ylabel("预测有效载荷 (%)")
    ax.set_title("C. 零样本跨试样实战：用 Exp 5~8 预测全新试样 Exp 9", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.0, loc="lower right")
    ax.grid(alpha=0.25)

    plt.suptitle("全数据集扩展实验（二）：跨试样几何零样本泛化（Leave-One-Specimen-Out）与残余应力清零机理", fontsize=13.8, fontweight="bold")
    plt.tight_layout()
    f3 = os.path.join(OUT_DIR, "all9_cross_specimen_loso.png")
    plt.savefig(f3, dpi=155)
    plt.close(fig)
    print("Saved:", f3, flush=True)
    print(f"\nAll benchmarks and figures finished in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
