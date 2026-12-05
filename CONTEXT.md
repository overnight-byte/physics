# 基于机器学习的低成本光弹性载荷识别系统 — 项目上下文与进度交接

## 1. 课题目标与真实技术路线
- **核心任务**：输入光弹性应力条纹图像，预测外加载荷大小（对比 **物理公式辅助线性回归、随机森林、Boosting (GBDT / LightGBM)、轻量级 2D-CNN** 四大类模型及普通颜色基线），评估光照变化稳定性与误差来源，并搭建本地可视化识别界面（Streamlit/Gradio）。
- **双模式验证 + 光照鲁棒性设计**：
  1. **量程内测试（内插 Interpolation，主任务）**：将 96 帧序列切分为 16 个连续载荷段（每段 6 帧，跨度约 40~75 原始步），保留首尾量程锚点段后，对中间 14 个连续段（84 帧）执行 **7 折整段留出交叉验证**（彻底消除相邻帧泄漏），评估标定量程内精度（$R^2$, MAE, RMSE）。
  2. **超量程外推测试（Extrapolation，适用边界探索）**：用前 75% 载荷步（`Step 1 ~ 526`，72 帧）训练，预测后 25% 未知高载荷步（`Step 533 ~ 693`，24 帧）。对比树模型/Boosting 的预测封顶失效、CNN 的分布外（OOD）退化，以及物理梯度特征线性回归的外推突破与白光高阶色散（Washout）物理上限。
  3. **光照变化稳定性测试（Illumination Perturbation）**：仅用 `100%` 正常亮度训练模型，直接在 `70%` 与 `40%` 屏幕亮度衰减图像上测试，对比未归一化原始亮度特征与 P95/色度归一化物理特征的抗光强波动能力。

## 2. 已完成进度

### 阶段一：MultiPolar 数据集清洗（已完成）
- **脚本与产物**：`clean_dataset.py` → `data/cleaned_experiment_1/`（原始 `720` 帧精简为 **`96` 帧可辨保留帧** `step_001.bmp` ~ `step_693.bmp`，自动剔除末尾 `Step 696 ~ 720` 共 25 帧电机停机死帧；清单见 `cleaned_manifest.csv`）。

### 阶段二：多物理域特征提取与四模型（含双 Boosting）对比实验（已完成）
- **特征工程脚本**：`extract_features.py` → 输出 `data/cleaned_experiment_1/features_96.csv`（96 样本 × 42 维特征，分 4 组）：
  1. `base_*`（14 维）：原始 RGB/HSV/灰度均值与标准差（普通统计基线，存在 $\sin^2$ 周期折叠且受光强绝对值影响）；
  2. `hist_*`（10 维）：相对色度加权 8-bin 色相直方图与高饱和度条纹占比（刻画白光干涉色序演化与高阶色散）；
  3. `phys_grad_*`（10 维）：基于 Brewster 应力-光学定律与孔周应力集中分区（内环 $4\sim 90\text{ px}$、中环 $90\sim 200\text{ px}$、外场 $>200\text{ px}$）提取的 `P95` 归一化拮抗色条纹梯度、正则化色度空间梯度与准单色绿光局部对比度归一化梯度（最高单特征相关性 `phys_grad_opp_p90_inner` 达 **$r = +0.9859$**）；
  4. `phys_freq_*`（8 维）：左右蝶形瓣窗口 2D-FFT 中高频条纹能量/质心，以及 8 条对称应力截线的全变分（Ray-TV $\propto$ 条纹阶数差，$r = +0.9658$）与条纹极值数。
- **对比实验脚本与模型权重**：`train_compare_models.py` → 已保存全量训练权重至 `models/tabular_models.pkl` 与 `models/photoelastic_cnn.pt`（可直接供阶段三界面调用）。
- **核心实验结论汇总**：
  1. **量程内分段留出验证（Interpolation, 84 帧无泄漏）**：
     - `Lightweight 2D-CNN (P95归一化)` 精度最高（**$R^2 = 0.9997$, MAE = $2.16$ 步，满量程相对误差仅 $0.31\%$**）；
     - `Physics-Ridge`（$R^2 = 0.9949$, MAE = $10.27$）与精确分裂 `Boosting: GBDT`（**$R^2 = 0.9945$, MAE = $10.53$**）紧随其后；
     - 在小样本标定集（$N<100$）上，精确连续阈值分裂的 `GBDT`（MAE = $10.53$）显著优于随机森林 `RandomForest`（MAE = $17.97$，误差降低 **41%**）及直方图分箱 `LightGBM`（MAE = $20.13$）。
  2. **超量程高载荷外推（Extrapolation, 训练 $\le 526$ → 预测 $533\sim 693$）**：
     - 所有树与 Boosting 模型均出现严格**叶子均值封顶失效**（最高预测卡死在 `495.2 ~ 520.8 ≤ 526`）；
     - `2D-CNN` 在未见过的高阶密集条纹空间构型下发生**分布外（OOD）退化**；
     - 在光照不变模型中，唯有 `Physics-Ridge` 成功突破训练上限外推至 `571.9`（正斜率 $r = +0.66$），后段趋缓直观印证了白光高阶色散（Washout）与孔边条纹拥挤物理上限；普通 `Linear-Baseline` 虽在恒定曝光下外推误差低，但遇光照变化即彻底失效。
  3. **光照衰减稳定性（100% 训练 → 70% / 40% 亮度测试）**：
     - 未归一化的 `Linear-Baseline` 在 40% 亮度下完全崩塌（MAE 从 `5.76` 暴增 **37 倍**至 `216.57`, $R^2 = -0.60$），含原始亮度特征的随机森林误差也劣化 3.1 倍（`10.97 → 33.99`）；
     - 物理归一化方案表现极其稳健：`2D-CNN (P95-Norm)` 保持 **MAE = `4.64`（零漂移）**，`GBDT (Invariant)` 保持 **MAE = `9.39 → 9.87`（漂移仅 `+0.48` 步，$R^2 = 0.9960$）**，`RandomForest (Invariant)` 保持 `12.16`，$R^2 = 0.9932$，`Physics-Ridge` 保持 `13.86`，$R^2 = 0.9900$。
- **阶段二输出图表与数据表**（位于 `outputs/`）：
  - 图表：`stage2_feature_physics.png`、`stage2_interpolation_comparison.png`、`stage2_extrapolation_comparison.png`、`stage2_illumination_and_importance.png`；
  - 指标表：`stage2_interpolation_metrics.csv`、`stage2_extrapolation_metrics.csv`、`stage2_illumination_robustness.csv`、`stage2_predictions_detail.csv`。

## 3. 下一步待执行任务（阶段三：本地可视化交互识别界面）
1. 基于已保存的 `models/tabular_models.pkl`、`models/photoelastic_cnn.pt` 与 `extract_features.py` 开发本地 Web 交互界面（Gradio / Streamlit）：
   - 支持上传任意光弹性试样图片（及可选屏幕亮度模拟滑块 `40%~120%`）；
   - 实时展示 ROI 掩膜分割、孔周条纹梯度热力图、蝶形瓣截线波形，以及 **Physics-Ridge / Random Forest / Boosting (GBDT) / 2D-CNN** 多模型同步载荷预测对比与超量程预警提示。
