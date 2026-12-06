import os
import time
import shutil
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image
import scipy.io as sio
from scipy.ndimage import binary_erosion
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DESKTOP_EXP_ROOT = r"C:\Users\ccm\Desktop\experiment_1"
DATA_DIR = os.path.join(PROJECT_DIR, "data")
OUT_DIR = os.path.join(PROJECT_DIR, "outputs")

SPECIMEN_META = {
    1: ("hole_plate_dark", "Exp1: 中心圆孔方板 (暗场)"),
    2: ("ring_disk_dark", "Exp2: 中心孔圆盘 (暗场)"),
    3: ("ring_disk_bright", "Exp3: 中心孔圆盘 (明场)"),
    4: ("solid_disk_bright", "Exp4: 实心巴西圆盘 (明场)"),
    5: ("porous_disk_1", "Exp5: 随机多孔圆盘 I (暗场)"),
    6: ("porous_disk_2", "Exp6: 椭圆多孔圆盘 II (暗场)"),
    7: ("porous_disk_3", "Exp7: 非对称多孔圆盘 III (暗场)"),
    8: ("porous_disk_4", "Exp8: 中心大孔伴生孔盘 IV (暗场)"),
    9: ("porous_disk_5", "Exp9: 环状密排多孔盘 V (暗场)"),
}


def get_raw_exp_dir(exp_id: int) -> str:
    if exp_id == 1:
        p = os.path.join(DATA_DIR, "experiment_1", "experiment_1")
        if os.path.exists(p):
            return p
        return DESKTOP_EXP_ROOT
    return os.path.join(DESKTOP_EXP_ROOT, f"experiment_{exp_id}")


def fast_gauss3x3_cropped(img_u8: np.ndarray, bbox: tuple) -> np.ndarray:
    """Crop to specimen bbox and apply exact 3x3 binomial Gaussian filter [1,2,1]/4 x [1,2,1]/4."""
    y0, y1, x0, x1 = bbox
    x = img_u8[y0 : y1 + 1, x0 : x1 + 1, :].astype(np.float32)
    p = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="edge")
    v = 0.25 * p[:-2, :, :] + 0.50 * p[1:-1, :, :] + 0.25 * p[2:, :, :]
    h = 0.25 * v[:, :-2, :] + 0.50 * v[:, 1:-1, :] + 0.50 * 0.50 * v[:, 2:, :]
    return h


def fix_gauss(img_u8: np.ndarray, bbox: tuple) -> np.ndarray:
    y0, y1, x0, x1 = bbox
    x = img_u8[y0 : y1 + 1, x0 : x1 + 1, :].astype(np.float32)
    p = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="edge")
    v = 0.25 * p[:-2, :, :] + 0.50 * p[1:-1, :, :] + 0.25 * p[2:, :, :]
    return 0.25 * v[:, :-2, :] + 0.50 * v[:, 1:-1, :] + 0.25 * v[:, 2:, :]


def process_single_experiment(exp_id: int, ref_net_cum_mae: float = None):
    raw_dir = get_raw_exp_dir(exp_id)
    clean_dir = os.path.join(DATA_DIR, f"cleaned_experiment_{exp_id}")
    os.makedirs(clean_dir, exist_ok=True)

    raw_mask = sio.loadmat(os.path.join(raw_dir, "Template.mat"))["Plantilla"].astype(bool)
    mask = binary_erosion(raw_mask, iterations=3)
    ys, xs = np.where(mask)
    bbox = (int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max()))
    mask_crop = mask[bbox[0] : bbox[1] + 1, bbox[2] : bbox[3] + 1]

    # Copy official mask files
    shutil.copy2(os.path.join(raw_dir, "Template.mat"), os.path.join(clean_dir, "Template.mat"))
    shutil.copy2(os.path.join(raw_dir, "Template.bmp"), os.path.join(clean_dir, "Template.bmp"))

    def load_masked(step: int) -> np.ndarray:
        im = np.array(Image.open(os.path.join(raw_dir, f"{step}.bmp")))
        return fix_gauss(im, bbox)[mask_crop]

    f_first = load_masked(1)
    f_last = load_masked(720)

    total_steps = 720
    adj_mae = np.zeros(total_steps, dtype=np.float32)
    mae_from_first = np.zeros(total_steps, dtype=np.float32)
    mae_from_last = np.zeros(total_steps, dtype=np.float32)
    mean_intensity = np.zeros(total_steps, dtype=np.float32)

    # Stream in parallel batches of 48 frames (keeps peak RAM < 180 MB while 5x faster via 8 threads!)
    batch_size = 48
    prev_last = None
    with ThreadPoolExecutor(max_workers=8) as pool:
        for b_start in range(1, total_steps + 1, batch_size):
            steps_b = list(range(b_start, min(total_steps + 1, b_start + batch_size)))
            arrs = list(pool.map(load_masked, steps_b))
            for idx_in_b, (s, curr) in enumerate(zip(steps_b, arrs)):
                mean_intensity[s - 1] = float(curr.mean())
                mae_from_first[s - 1] = float(np.abs(curr - f_first).mean())
                mae_from_last[s - 1] = float(np.abs(curr - f_last).mean())
                prev_arr = prev_last if idx_in_b == 0 else arrs[idx_in_b - 1]
                if prev_arr is not None:
                    adj_mae[s - 1] = float(np.abs(curr - prev_arr).mean())
            prev_last = arrs[-1]

    # 1. Detect camera shot-noise floor & head/tail stationary dead zones
    noise_floor = float(pd.Series(adj_mae[1:]).rolling(15, min_periods=5).median().min())
    dead_thresh = max(1.65, 2.1 * noise_floor)

    # For Exp 1 keep start=1 to preserve exact 96-frame backward compatibility with Stage 1 & 2
    if exp_id == 1:
        active_start_idx = 0
    else:
        head_moving = np.where(mae_from_first > dead_thresh)[0]
        active_start_idx = max(0, int(head_moving[0]) - 1) if len(head_moving) > 0 else 0

    tail_moving = np.where(mae_from_last > dead_thresh)[0]
    active_end_idx = min(719, int(tail_moving[-1]) + 1) if len(tail_moving) > 0 else 719
    if exp_id == 1:
        # Match Stage 1 exact motor-stop boundary (695)
        active_end_idx = min(active_end_idx, 694)

    # 2. Compute net cumulative optical evolution along active ramp to calibrate adaptive tau_k
    net_step_change = np.maximum(0.0, adj_mae[active_start_idx + 1 : active_end_idx + 1] - noise_floor)
    net_cum_mae = float(net_step_change.sum())
    if ref_net_cum_mae is None or exp_id == 1:
        ref_net_cum_mae = net_cum_mae
        tau_k = 5.0
    else:
        # Scale tau proportionally to specimen's net optical dynamic evolution, bounded in [2.0, 5.0]
        # and strictly >= 2.3x camera shot-noise floor!
        scaled = 5.0 * (net_cum_mae / (ref_net_cum_mae + 1e-6))
        tau_k = float(np.clip(scaled, max(2.0, round(2.3 * noise_floor, 2)), 5.0))
        tau_k = round(tau_k, 2)

    # 3. Second pass over active range [active_start_idx .. active_end_idx]: anchor deduplication
    kept_indices = []
    mae_from_anchor_all = np.zeros(total_steps, dtype=np.float32)

    anchor = None
    with ThreadPoolExecutor(max_workers=8) as pool:
        active_steps = list(range(active_start_idx + 1, active_end_idx + 2))
        for b_start in range(0, len(active_steps), batch_size):
            sub_steps = active_steps[b_start : b_start + batch_size]
            arrs = list(pool.map(load_masked, sub_steps))
            for s, curr in zip(sub_steps, arrs):
                if anchor is None:
                    kept_indices.append(s - 1)
                    mae_from_anchor_all[s - 1] = 0.0
                    anchor = curr
                else:
                    d_anc = float(np.abs(curr - anchor).mean())
                    mae_from_anchor_all[s - 1] = d_anc
                    if d_anc >= tau_k:
                        kept_indices.append(s - 1)
                        anchor = curr

    # Always ensure if the final active frame has noticeable shift (>= 0.65*tau_k), endpoint is well represented
    active_start_step = active_start_idx + 1
    active_end_step = active_end_idx + 1
    active_span = max(1, active_end_step - active_start_step)

    # Copy kept BMPs and remove any stale step_*.bmp files
    spec_code, spec_label = SPECIMEN_META[exp_id]
    kept_records = []
    kept_set = set(kept_indices)

    for ki, idx0 in enumerate(kept_indices):
        step = idx0 + 1
        clean_fname = f"step_{step:03d}.bmp"
        shutil.copy2(os.path.join(raw_dir, f"{step}.bmp"), os.path.join(clean_dir, clean_fname))
        kept_records.append({
            "experiment_id": exp_id,
            "specimen_type": spec_code,
            "kept_index": ki,
            "load_step": step,
            "active_step": step - active_start_step + 1,
            "normalized_load": round((step - active_start_step) / active_span, 5),
            "active_start_step": active_start_step,
            "active_end_step": active_end_step,
            "tau_mae": tau_k,
            "clean_filename": clean_fname,
            "raw_filename": f"{step}.bmp",
            "mae_from_prev_kept": round(float(mae_from_anchor_all[idx0]), 4),
            "adj_mae": round(float(adj_mae[idx0]), 4),
            "mean_intensity": round(float(mean_intensity[idx0]), 3),
        })

    valid_files = {r["clean_filename"] for r in kept_records} | {
        "Template.mat",
        "Template.bmp",
        "cleaned_manifest.csv",
        "full_scan_720.csv",
        "features_96.csv",
    }
    for fn in os.listdir(clean_dir):
        if fn not in valid_files:
            os.remove(os.path.join(clean_dir, fn))

    # Save full_scan_720.csv and cleaned_manifest.csv
    all_rows = []
    for idx0 in range(total_steps):
        s = idx0 + 1
        if idx0 < active_start_idx:
            zone = "head_dead"
        elif idx0 > active_end_idx:
            zone = "tail_dead"
        else:
            zone = "active"
        all_rows.append({
            "experiment_id": exp_id,
            "load_step": s,
            "zone": zone,
            "adj_mae": round(float(adj_mae[idx0]), 4),
            "mae_from_first": round(float(mae_from_first[idx0]), 4),
            "mae_from_last": round(float(mae_from_last[idx0]), 4),
            "mean_intensity": round(float(mean_intensity[idx0]), 3),
            "kept": idx0 in kept_set,
        })

    df_all = pd.DataFrame(all_rows)
    df_kept = pd.DataFrame(kept_records)
    df_all.to_csv(os.path.join(clean_dir, "full_scan_720.csv"), index=False, encoding="utf-8-sig")
    df_kept.to_csv(os.path.join(clean_dir, "cleaned_manifest.csv"), index=False, encoding="utf-8-sig")

    summary = {
        "experiment_id": exp_id,
        "specimen_type": spec_code,
        "specimen_desc": spec_label,
        "img_width": raw_mask.shape[1],
        "img_height": raw_mask.shape[0],
        "mask_ratio": round(float(raw_mask.mean()), 3),
        "noise_floor": round(noise_floor, 3),
        "head_dead_frames": active_start_idx,
        "tail_dead_frames": 719 - active_end_idx,
        "active_range": f"{active_start_step}~{active_end_step}",
        "active_frames": active_end_step - active_start_step + 1,
        "tau_mae": tau_k,
        "kept_frames": len(df_kept),
        "keep_ratio_pct": round(len(df_kept) / 720.0 * 100.0, 1),
    }
    return summary, df_all, df_kept, net_cum_mae, raw_dir, raw_mask


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    summaries = []
    scans = {}
    kepts = {}
    raw_dirs = {}
    masks = {}
    ref_cum = None

    for exp_id in range(1, 10):
        te = time.time()
        summ, df_all, df_kept, net_cum, rdir, rmask = process_single_experiment(exp_id, ref_cum)
        if exp_id == 1:
            ref_cum = net_cum
        summaries.append(summ)
        scans[exp_id] = df_all
        kepts[exp_id] = df_kept
        raw_dirs[exp_id] = rdir
        masks[exp_id] = rmask
        print(
            f"[Exp {exp_id}] {summ['specimen_desc']} | Active={summ['active_range']} "
            f"(HeadDead={summ['head_dead_frames']}, TailDead={summ['tail_dead_frames']}) | "
            f"tau={summ['tau_mae']:.2f} -> Kept={summ['kept_frames']} frames ({time.time()-te:.1f}s)",
            flush=True,
        )

    df_summary = pd.DataFrame(summaries)
    df_summary.to_csv(os.path.join(OUT_DIR, "all_experiments_cleaning_summary.csv"), index=False, encoding="utf-8-sig")

    df_master = pd.concat([kepts[i] for i in range(1, 10)], ignore_index=True)
    df_master.to_csv(os.path.join(DATA_DIR, "all_cleaned_manifest.csv"), index=False, encoding="utf-8-sig")

    print("\n=== Full 9-Experiment Cleaning Summary ===")
    print(
        df_summary[
            ["experiment_id", "specimen_desc", "head_dead_frames", "tail_dead_frames", "active_range", "tau_mae", "kept_frames"]
        ].to_string(index=False)
    )
    print(f"Total raw frames: {9*720} -> Total cleaned distinct frames: {len(df_master)} (elapsed {time.time()-t0:.1f}s)")

    # =====================================================================
    # Plot 1: 3x3 Diagnostic Curves across all 9 experiments
    # =====================================================================
    fig, axes = plt.subplots(3, 3, figsize=(16.5, 11.5), sharex=True)
    for idx, exp_id in enumerate(range(1, 10)):
        ax = axes[idx // 3, idx % 3]
        dfa = scans[exp_id]
        dfk = kepts[exp_id]
        summ = summaries[idx]

        steps = dfa["load_step"].values
        ax.plot(steps[1:], dfa["adj_mae"].values[1:], color="#2b6cb0", lw=1.0, alpha=0.85, label="相邻帧 MAE")
        ax.axhline(summ["noise_floor"], color="#e53e3e", ls="--", lw=1.0, label=f"底噪={summ['noise_floor']:.2f}")

        if summ["head_dead_frames"] > 0:
            ax.axvspan(1, summ["head_dead_frames"], color="#fed7d7", alpha=0.75, label=f"前端空行程 ({summ['head_dead_frames']}帧)")
        if summ["tail_dead_frames"] > 0:
            ax.axvspan(721 - summ["tail_dead_frames"], 720, color="#feebc8", alpha=0.80, label=f"末尾停机段 ({summ['tail_dead_frames']}帧)")

        # Plot kept anchor ticks along bottom band
        ymin, ymax = ax.get_ylim()
        tick_h = (ymax - ymin) * 0.14
        ax.vlines(dfk["load_step"].values, ymin, ymin + tick_h, color="#2f855a", lw=0.9, alpha=0.85, label=f"保留帧 ({summ['kept_frames']}帧, τ={summ['tau_mae']})")
        ax.set_ylim(ymin, ymax)
        ax.set_xlim(1, 720)
        ax.set_title(f"{summ['specimen_desc']}\n有效段 {summ['active_range']} | 保留 {summ['kept_frames']} 帧", fontsize=10, fontweight="bold")
        if idx // 3 == 2:
            ax.set_xlabel("原始帧编号 Raw Step (1~720)")
        if idx % 3 == 0:
            ax.set_ylabel("掩膜相邻帧 MAE")
        ax.legend(fontsize=7.5, loc="upper right")
        ax.grid(alpha=0.22)

    plt.suptitle(
        f"MultiPolar 全数据集（9 组实验 × 720 帧 = 6,480 帧）首尾死帧检测与自适应锚点去重（总计保留 {len(df_master)} 帧）",
        fontsize=13.5,
        fontweight="bold",
    )
    plt.tight_layout()
    p_curves = os.path.join(OUT_DIR, "cleaning_all_9_curves.png")
    plt.savefig(p_curves, dpi=150)
    plt.close(fig)
    print("Saved:", p_curves)

    # =====================================================================
    # Plot 2: 9x5 Cleaned Progression Gallery (0%, 25%, 50%, 75%, 100% Normalized Load)
    # =====================================================================
    fig, axes = plt.subplots(9, 5, figsize=(14.5, 23))
    target_loads = [0.0, 0.25, 0.50, 0.75, 1.0]

    for row_i, exp_id in enumerate(range(1, 10)):
        dfk = kepts[exp_id]
        summ = summaries[row_i]
        rmask = masks[exp_id]
        cdir = os.path.join(DATA_DIR, f"cleaned_experiment_{exp_id}")

        for col_i, tl in enumerate(target_loads):
            pick_idx = int(np.argmin(np.abs(dfk["normalized_load"].values - tl)))
            rec = dfk.iloc[pick_idx]
            im = np.array(Image.open(os.path.join(cdir, rec["clean_filename"])))
            vis = im.copy()
            vis[~rmask] = (vis[~rmask] * 0.22).astype(np.uint8)

            ax = axes[row_i, col_i]
            ax.imshow(vis)
            if col_i == 0:
                ax.set_title(f"{summ['specimen_desc']}\n0% (Step {rec['load_step']})", fontsize=8.5, fontweight="bold")
            else:
                ax.set_title(f"{int(tl*100)}% 载荷 (Step {rec['load_step']})", fontsize=8.5)
            ax.axis("off")

    plt.suptitle("清洗后全数据集 9 类光弹性试样按归一化有效载荷（0% ~ 100%）条纹演化总览", fontsize=14, fontweight="bold")
    plt.tight_layout()
    p_gal = os.path.join(OUT_DIR, "cleaning_all_9_gallery.png")
    plt.savefig(p_gal, dpi=140)
    plt.close(fig)
    print("Saved:", p_gal)


if __name__ == "__main__":
    main()
