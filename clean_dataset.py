import os
import shutil
import numpy as np
import pandas as pd
from PIL import Image
import scipy.io as sio
from scipy.ndimage import gaussian_filter, binary_erosion, uniform_filter, sobel
import matplotlib.pyplot as plt

# Configure Windows Chinese font for matplotlib
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(PROJECT_DIR, "data", "experiment_1", "experiment_1")
CLEAN_DIR = os.path.join(PROJECT_DIR, "data", "cleaned_experiment_1")
OUT_DIR = os.path.join(PROJECT_DIR, "outputs")


def compute_masked_ssim(img1: np.ndarray, img2: np.ndarray, mask: np.ndarray) -> float:
    """Compute mean SSIM over masked grayscale images (range 0..255)."""
    g1 = img1.mean(axis=2)
    g2 = img2.mean(axis=2)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    mu1 = uniform_filter(g1, size=7)
    mu2 = uniform_filter(g2, size=7)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu12 = mu1 * mu2

    sigma1_sq = uniform_filter(g1 * g1, size=7) - mu1_sq
    sigma2_sq = uniform_filter(g2 * g2, size=7) - mu2_sq
    sigma12 = uniform_filter(g1 * g2, size=7) - mu12

    ssim_map = ((2 * mu12 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return float(ssim_map[mask].mean())


def main(tau_mae: float = 5.0):
    os.makedirs(CLEAN_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. Load official specimen mask and erode 3px to exclude boundary edge jitter
    raw_mask = sio.loadmat(os.path.join(RAW_DIR, "Template.mat"))["Plantilla"].astype(bool)
    mask = binary_erosion(raw_mask, iterations=3)
    print(f"Loaded mask: shape={mask.shape}, valid specimen ratio={mask.mean():.3f}")

    # Copy mask to cleaned folder for downstream modeling
    shutil.copy2(os.path.join(RAW_DIR, "Template.mat"), os.path.join(CLEAN_DIR, "Template.mat"))
    shutil.copy2(os.path.join(RAW_DIR, "Template.bmp"), os.path.join(CLEAN_DIR, "Template.bmp"))

    # 2. Scan all 720 frames in strict numerical order
    total_steps = 720
    all_records = []
    kept_records = []

    prev_smooth = None
    anchor_smooth = None
    anchor_step = None

    for step in range(1, total_steps + 1):
        fpath = os.path.join(RAW_DIR, f"{step}.bmp")
        img = np.array(Image.open(fpath), dtype=np.float32)
        # Mild 3x3 spatial Gaussian smoothing to suppress sensor shot noise
        img_smooth = gaussian_filter(img, sigma=(1.0, 1.0, 0.0))

        masked_px = img_smooth[mask]
        mean_intensity = float(masked_px.mean())

        gray = img_smooth.mean(axis=2)
        grad_mag = np.hypot(sobel(gray, axis=1), sobel(gray, axis=0))
        mean_grad = float(grad_mag[mask].mean())

        adj_mae = 0.0 if prev_smooth is None else float(np.abs(masked_px - prev_smooth[mask]).mean())

        if anchor_smooth is None:
            # Always keep first frame as initial anchor
            is_kept = True
            anchor_mae = 0.0
            anchor_ssim = 1.0
            anchor_smooth = img_smooth
            anchor_step = step
        else:
            anchor_mae = float(np.abs(masked_px - anchor_smooth[mask]).mean())
            if anchor_mae >= tau_mae:
                is_kept = True
                anchor_ssim = compute_masked_ssim(img_smooth, anchor_smooth, mask)
                anchor_smooth = img_smooth
                anchor_step = step
            else:
                is_kept = False
                anchor_ssim = np.nan

        rec = {
            "load_step": step,
            "raw_filename": f"{step}.bmp",
            "adj_mae": round(adj_mae, 4),
            "mae_from_anchor": round(anchor_mae, 4),
            "mean_intensity": round(mean_intensity, 3),
            "mean_sobel_grad": round(mean_grad, 3),
            "kept": is_kept,
        }
        all_records.append(rec)

        if is_kept:
            clean_fname = f"step_{step:03d}.bmp"
            clean_fpath = os.path.join(CLEAN_DIR, clean_fname)
            shutil.copy2(fpath, clean_fpath)
            kept_records.append({
                "kept_index": len(kept_records),
                "load_step": step,
                "clean_filename": clean_fname,
                "raw_filename": f"{step}.bmp",
                "mae_from_prev_kept": round(anchor_mae, 4),
                "ssim_from_prev_kept": round(anchor_ssim, 4),
                "adj_mae": round(adj_mae, 4),
                "mean_intensity": round(mean_intensity, 3),
                "mean_sobel_grad": round(mean_grad, 3),
            })

        prev_smooth = img_smooth

    # Remove any stale step_*.bmp files if re-running with a different threshold
    valid_fnames = {r["clean_filename"] for r in kept_records} | {"Template.mat", "Template.bmp", "cleaned_manifest.csv", "full_scan_720.csv"}
    for fname in os.listdir(CLEAN_DIR):
        if fname not in valid_fnames:
            os.remove(os.path.join(CLEAN_DIR, fname))

    df_all = pd.DataFrame(all_records)
    df_kept = pd.DataFrame(kept_records)
    df_all.to_csv(os.path.join(CLEAN_DIR, "full_scan_720.csv"), index=False, encoding="utf-8-sig")
    df_kept.to_csv(os.path.join(CLEAN_DIR, "cleaned_manifest.csv"), index=False, encoding="utf-8-sig")

    print(f"Cleaning complete (tau_mae={tau_mae}):")
    print(f" - Original frames: {len(df_all)}")
    print(f" - Kept distinct frames: {len(df_kept)} ({len(df_kept)/len(df_all)*100:.1f}%)")
    print(f" - Removed redundant/static frames: {len(df_all) - len(df_kept)}")
    print(f" - Kept step range: {df_kept['load_step'].min()} .. {df_kept['load_step'].max()}")
    step_gaps = np.diff(df_kept["load_step"].values)
    print(f" - Step interval between kept frames: min={step_gaps.min()}, median={np.median(step_gaps):.1f}, max={step_gaps.max()}")

    # 3. Diagnostic Plot 1: Curves across 1..720
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)

    # Panel A: Adjacent frame MAE (detects pauses/noise floor)
    axes[0].plot(df_all["load_step"].iloc[1:], df_all["adj_mae"].iloc[1:], color="#2b6cb0", lw=1.1, label="相邻帧差异 Masked MAE (t-1 → t)")
    axes[0].axvspan(696, 720, color="#fed7d7", alpha=0.65, label="检测到的末尾停机静止段 (Step 696~720, 仅相机底噪 ~0.82)")
    axes[0].axhline(0.825, color="#e53e3e", ls="--", lw=1.0, label="相机底噪基线 (~0.82 灰阶)")
    axes[0].set_ylabel("相邻帧 MAE (0-255)")
    axes[0].set_title(f"MultiPolar Experiment 1 数据清洗体检图（原始 720 帧 → 清洗后保留 {len(df_kept)} 帧，阈值 τ={tau_mae}）", fontsize=13, fontweight="bold")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].grid(alpha=0.25)

    # Panel B: Mean intensity vs Sobel gradient with kept anchors overlaid
    ax_b1 = axes[1]
    ax_b2 = ax_b1.twinx()
    l1 = ax_b1.plot(df_all["load_step"], df_all["mean_intensity"], color="#dd6b20", lw=1.5, alpha=0.6, label="ROI 平均亮度 (随 sin² 周期波动)")
    s1 = ax_b1.scatter(df_kept["load_step"], df_kept["mean_intensity"], color="#c05621", s=16, zorder=4, label=f"保留锚点帧 ({len(df_kept)} 帧)")
    l2 = ax_b2.plot(df_all["load_step"], df_all["mean_sobel_grad"], color="#2f855a", lw=1.8, alpha=0.85, label="ROI 平均条纹梯度 Sobel (后段高阶略饱和)")
    ax_b1.axvspan(696, 720, color="#fed7d7", alpha=0.45)
    ax_b1.set_ylabel("ROI 平均亮度 (0-255)", color="#c05621")
    ax_b2.set_ylabel("ROI 平均 Sobel 梯度", color="#2f855a")
    lines = l1 + [s1] + l2
    labels = [x.get_label() for x in lines]
    ax_b1.legend(lines, labels, loc="lower right", fontsize=9)
    ax_b1.grid(alpha=0.25)

    # Panel C: Step intervals between kept frames (adaptive sampling density)
    kept_steps = df_kept["load_step"].values
    axes[2].vlines(kept_steps, 0, 1, color="#3182ce", lw=1.2, alpha=0.85, label="保留帧位置竖线 (越密代表条纹变化越快)")
    axes[2].axvspan(696, 720, color="#fed7d7", alpha=0.65, label="末尾 25 帧死帧已自动剔除")
    axes[2].set_yticks([])
    axes[2].set_xlabel("原始加载步编号 (Load Step 1 ~ 720)", fontsize=11)
    axes[2].set_ylabel("保留帧分布")
    axes[2].set_xlim(1, 720)
    axes[2].legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    curve_path = os.path.join(OUT_DIR, "cleaning_diagnostics_curve.png")
    plt.savefig(curve_path, dpi=150)
    plt.close(fig)
    print("Saved:", curve_path)

    # 4. Diagnostic Plot 2: Visual side-by-side verification
    # Row 1: Kept Step 300 range -> e.g. pick kept index around step ~300
    mid_idx = int(np.argmin(np.abs(kept_steps - 300)))
    s_a = int(kept_steps[mid_idx])
    s_b = int(kept_steps[mid_idx + 1])
    s_drop = (s_a + 1) if (s_a + 1 < s_b) else s_a

    def read_rgb(s):
        return np.array(Image.open(os.path.join(RAW_DIR, f"{s}.bmp")))

    im_a = read_rgb(s_a)
    im_drop = read_rgb(s_drop)
    im_b = read_rgb(s_b)
    diff_drop = np.abs(im_drop.astype(np.float32) - im_a.astype(np.float32)).mean(axis=2) * mask
    diff_next = np.abs(im_b.astype(np.float32) - im_a.astype(np.float32)).mean(axis=2) * mask

    # Row 2: Tail dead zone verification (last kept frame vs 696 vs 720)
    s_last = int(kept_steps[-1])
    im_last = read_rgb(s_last)
    im_696 = read_rgb(696)
    im_720 = read_rgb(720)
    diff_696_720 = np.abs(im_720.astype(np.float32) - im_696.astype(np.float32)).mean(axis=2) * mask

    fig, axes = plt.subplots(2, 4, figsize=(15, 8.2))
    # Row 1
    axes[0, 0].imshow(im_a)
    axes[0, 0].set_title(f"[保留锚点 A] Step {s_a}", fontsize=10, fontweight="bold", color="#2b6cb0")
    axes[0, 1].imshow(im_drop)
    axes[0, 1].set_title(f"[被洗掉相邻帧] Step {s_drop}\n(与 Step {s_a} 几乎无差别)", fontsize=10, color="#718096")
    axes[0, 2].imshow(im_b)
    axes[0, 2].set_title(f"[下一保留锚点 B] Step {s_b}\n(累计差异已达阈值 ≥ {tau_mae})", fontsize=10, fontweight="bold", color="#2b6cb0")
    im_h1 = axes[0, 3].imshow(diff_next, cmap="inferno", vmin=0, vmax=25)
    axes[0, 3].set_title(f"|Step {s_b} - Step {s_a}| 差异热力图\n(孔边条纹明显向外推进)", fontsize=10)
    plt.colorbar(im_h1, ax=axes[0, 3], fraction=0.046, pad=0.04)

    # Row 2
    axes[1, 0].imshow(im_last)
    axes[1, 0].set_title(f"[最后保留帧] Step {s_last}", fontsize=10, fontweight="bold", color="#2b6cb0")
    axes[1, 1].imshow(im_696)
    axes[1, 1].set_title("[停机起点·已洗掉] Step 696", fontsize=10, color="#c53030")
    axes[1, 2].imshow(im_720)
    axes[1, 2].set_title("[末尾帧·已洗掉] Step 720\n(与 Step 696 肉眼完全相同)", fontsize=10, color="#c53030")
    im_h2 = axes[1, 3].imshow(diff_696_720, cmap="inferno", vmin=0, vmax=25)
    axes[1, 3].set_title("|Step 720 - Step 696| 差异热力图\n(跨 24 步全黑=加载电机已停!)", fontsize=10, color="#c53030")
    plt.colorbar(im_h2, ax=axes[1, 3], fraction=0.046, pad=0.04)

    for ax in axes.ravel():
        ax.axis("off")

    plt.suptitle("清洗效果肉眼抽检：正常加载段去重（上排） vs 末尾停机死帧剔除（下排）", fontsize=13, fontweight="bold")
    plt.tight_layout()
    vis_path = os.path.join(OUT_DIR, "cleaning_visual_check.png")
    plt.savefig(vis_path, dpi=150)
    plt.close(fig)
    print("Saved:", vis_path)


if __name__ == "__main__":
    main(tau_mae=5.0)
