# 基于机器学习的低成本光弹性载荷识别系统
**Photoelastic Load Prediction Using Physics-Guided Machine Learning & Lightweight 2D-CNN**

本项目围绕光弹性应力条纹图像开展外加载荷定量反演研究，系统对比了 **普通颜色统计线性回归、物理公式辅助线性回归（Physics-Ridge）、随机森林（Random Forest）、梯度提升树（Boosting: GBDT & LightGBM）以及轻量级卷积神经网络（Lightweight 2D-CNN）** 在**量程内内插标定**、**超量程高载荷外推**及**屏幕背光衰减扰动**三大场景下的精度、鲁棒性与物理适用边界。

---

## 目录结构

```text
├── clean_dataset.py             # 阶段一：光弹性序列掩膜去背景、抑噪与自适应锚点去重清洗脚本
├── extract_features.py          # 阶段二：42 维多物理域特征工程（RGB/HSV、色相直方图、孔周条纹梯度、2D-FFT 与截线全变分）
├── train_compare_models.py      # 阶段二：四大家族模型（含双 Boosting）分段交叉验证、超量程外推与光照衰减对比实验
├── extract_data.py              # 原始压缩包解压辅助脚本（可选）
├── CONTEXT.md                   # 项目阶段进度与技术路线交接文档
├── requirements.txt             # Python 依赖清单
├── docs/
│   └── STAGE2_REPORT.md         # 阶段二详细实验报告与误差机理分析
├── data/
│   └── cleaned_experiment_1/    # 清洗后保留的 96 帧可辨光弹性图像、官方掩膜 Template.mat 及特征表 features_96.csv
├── models/
│   ├── tabular_models.pkl       # 预训练表格特征模型集合（Baseline / Physics-Ridge / RF / GBDT / LightGBM）
│   └── photoelastic_cnn.pt      # 预训练 P95 光强归一化轻量级 2D-CNN 权重
└── outputs/                     # 数据清洗体检图、特征物理机理图、多模型对比图与 CSV 评估指标表
```

> 说明：原始未清洗的 720 帧序列目录 `data/experiment_1/`（约 872 MB）已在 `.gitignore` 中忽略；仓库内已完整附带清洗去重后的 96 帧核心数据集 `data/cleaned_experiment_1/`，克隆后可直接运行全部特征提取与建模实验。

---

## 快速复现指南

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 运行多物理域特征提取（生成 `features_96.csv` 与特征机理图）
```bash
python extract_features.py
```

### 3. 运行四类模型 + 双 Boosting 全套对比实验
```bash
# 完整从头训练所有模型（含 7 折分段留出 CNN 训练）
python train_compare_models.py

# 快速复现表格特征模型与图表（直接复用已保存的 CNN 预测与权重）
python train_compare_models.py --reuse-cnn
```

---

## 核心实验进展与结论速览

### 阶段一：MultiPolar 数据集体检与去重清洗
- 采用试样掩膜内缩 `3 px` 去除边界伪影、`3×3` 高斯平滑抑制传感器散粒底噪，并以累积掩膜差异阈值 `τ_MAE = 5.0` 自适应抽取显著变化锚点帧；
- 将原始 `720` 帧冗余序列精简为 **`96` 帧高辨识度保留帧**（`step_001.bmp` ~ `step_693.bmp`），并自动检出、剔除了原始实验末尾 `Step 696 ~ 720` 共 **25 帧加载电机停机静止死帧**。

![数据清洗体检图](outputs/cleaning_diagnostics_curve.png)

### 阶段二：多物理域特征提取与多模型对比（详见 [docs/STAGE2_REPORT.md](docs/STAGE2_REPORT.md)）

1. **物理启发特征消除正弦多值歧义**：原始灰度/RGB 均值受 $I \propto I_0 \sin^2(\Delta/2)$ 周期折叠影响，与载荷相关性极弱（$r = +0.07$）；而基于 Brewster 应力-光学定律提取的孔周内环拮抗色归一化条纹梯度（`phys_grad_opp_p90_inner`）与载荷步线性相关系数达 **$r = +0.9859$**，蝶形瓣截线全变分（`phys_freq_ray_tv_opp`）达 **$r = +0.9658$**。
2. **量程内整段留出交叉验证（Interpolation，84 帧零相邻泄漏）**：
   - **Lightweight 2D-CNN（P95 归一化）**：$R^2 = \mathbf{0.9997}$，$\text{MAE} = \mathbf{2.16}$ 步（满量程误差仅 **0.31%**）；
   - **Physics-Ridge（物理特征线性回归）**：$R^2 = \mathbf{0.9949}$，$\text{MAE} = \mathbf{10.27}$ 步；
   - **Boosting: GBDT（精确连续分裂）**：$R^2 = \mathbf{0.9945}$，$\text{MAE} = \mathbf{10.53}$ 步，在小样本光学标定集上较随机森林（$\text{MAE} = 17.97$）误差降低 **41.4%**，且优于直方图分箱 `LightGBM`（$\text{MAE} = 20.13$）。
3. **超量程高载荷外推（Extrapolation，前 75% 训练 → 预测后 25% 高载荷）**：
   - 随机森林与双 Boosting 树模型均出现严格**叶节点极值封顶失效**（最高预测止步于 $\le 521 \le 526$）；端到端 `2D-CNN` 在未见过的高阶条纹环下发生 **OOD 退化**；
   - 光照不变模型中唯有 **Physics-Ridge** 成功跨过训练上限外推至 `571.9`，后段斜率放缓定量揭示了**白光高阶色散（Washout）物理上限**。
4. **屏幕亮度衰减鲁棒性（100% 亮度训练 → 40% 暗屏直接测试）**：
   - 未归一化 `Linear-Baseline` 误差暴增 **37 倍**（$\text{MAE}: 5.76 \to 216.57, R^2 = -0.60$）；
   - 归一化方案高度稳健：**2D-CNN** 保持 $\text{MAE} = 4.64$（**0.00 漂移**），**GBDT** 保持 $\text{MAE} = 9.87$（漂移仅 $+0.48$ 步，$R^2 = 0.9960$），**Random Forest** 与 **Physics-Ridge** 均保持 $R^2 \ge 0.990$。

![量程内分段验证对比](outputs/stage2_interpolation_comparison.png)

![超量程外推边界对比](outputs/stage2_extrapolation_comparison.png)

![光照衰减鲁棒性与特征重要度](outputs/stage2_illumination_and_importance.png)
