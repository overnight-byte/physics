# 基于物理引导机器学习的白光光弹性载荷反演与适用边界探究

本仓库为按《大学物理》排版规范编排的探究实验论文《白光光弹性载荷反演的物理引导机器学习探究》的配套代码与实验数据。

## 1. 研究概述

利用机器学习方法由常规白光光弹性图像反演外加载荷时，面临两类主要物理限制：
1. **光度扰动敏感性**：依赖原始像素亮度与颜色统计的回归模型受背光亮度及环境杂散光影响显著；
2. **白光高阶洗白与分布外退化**：当等差条纹级数达到 4 级以上时，宽谱白光干涉对比度衰减（洗白效应）使传统像素梯度法出现非单调反转；同时决策树集成模型受叶节点上限约束难以超量程外推，二维卷积网络在跨越训练分布或面对未知试样几何时误差明显增大。

本文构造了振幅归一化条纹频率：

$$\bar{k} = \frac{\mathrm{RMS}(\nabla c_{\mathrm{AC}})}{\mathrm{RMS}(c_{\mathrm{AC}})} \propto F$$

在形式上消去了光源亮度 $I_0$ 与高阶对比度衰减振幅 $A(N)$ 的影响，并在 MultiPolar 公开多试样数据集（9 类试样，719 帧）与实验室高阶洗白对压圆盘实测数据集（$48\text{–}708\ \mathrm{N}$）上，系统比较了原始颜色线性回归（Baseline）、物理引导岭回归（Physics-Ridge）、梯度提升决策树（GBDT）与端到端二维卷积神经网络（2D-CNN）的性能与适用范围。

---

## 2. 主要实验结果（与论文表 1 及第 2.2 节一致）

| 实验场景 | Baseline | Physics-Ridge (+$\bar{k}$) | GBDT | 2D-CNN |
| :--- | :---: | :---: | :---: | :---: |
| Exp 1 量程内插（84 帧） | 1.27% FS | 0.69% FS | 1.52% FS | **0.31% FS** |
| Exp 1 超量程外推（533–693 步） | 25.30* | **23.89 ($r=0.980$)** | 224.87 (≤504) | 343.23 |
| 9 类联合反演（574 测试帧） | 11.33% FS | 4.72% FS | 3.71% FS | **1.08% FS** |
| 未知多孔盘零样本 LOSO（$F=0$ 清零） | — | **9.07% ($R^2=0.811$)** | 11.04% ($R^2=0.724$) | 16.02% ($R^2=0.467$) |
| 实验室洗白圆盘 9 折留一 | 14.17 N* | **15.10 N (2.13% FS)** | 47.20 N (6.67% FS) | — |
| 实验室圆盘高载外推（583 / 708 N） | 29.0 N* | **21.1 N** (Transfer) / **40.8 N** ($\bar{k}$) | 173.7 N (≤471.8 N) | — |
| 三轴模拟光度扰动（亮度 40% / +35 杂散光） | 960.5 / 703.4 N | **14.82 / 15.10 N** | 51.4 / 49.4 N | 4.64 (Exp 1 降亮) |

> 注：标 * 者仅在恒定光照条件下成立；公开集 719 帧预训练物理模型在实验室实测圆盘上的严格单图零样本相关系数为 $r = 0.9982$，结合跨度 $\ge 30\%$ 量程的两点线性标定（22 组组合），其余 7 帧平均盲测 MAE 为 2.24% FS。

---

## 3. 目录结构

```text
physics/
├── README.md                        # 项目说明
├── requirements.txt                 # 依赖清单
├── clean_all_experiments.py         # MultiPolar 9 组原始序列首尾冗余帧清洗（6,480 → 719 帧）
├── extract_features.py              # Exp 1 单试样物理特征提取
├── extract_universal_features.py    # 全 9 类试样几何无关物理特征提取
├── train_compare_models.py          # 论文 2.1：Exp 1 单试样四类模型基准（含 2D-CNN）
├── train_all_experiments.py         # 论文 2.1：9 类联合反演与 5 折未知多孔 LOSO 基准
├── run_paper_experiments.py         # 论文 1.1 与 2.1–2.2：洗白仿真、k̄ 增益、实验室圆盘与光度扰动
├── paper/
│   ├── generate_figures.py          # 生成论文全部 4 幅高清配图（600-DPI PNG + 矢量 PDF）→ paper/figures/
│   ├── build_paper_docx.py          # 按《大学物理》模板编译双栏 Word 论文（输出至上级目录）
│   ├── export_hq_pdf.py             # 导出矢量图高清 PDF（替换 Word 压缩位图为原生矢量 PDF）
│   ├── figures/                     # 论文 4 幅最终配图（fig1 ~ fig4）
│   └── results/                     # 核心实验结果 CSV
├── data/                            # 清洗后 MultiPolar 9 组 (719 帧) + 实验室洗白圆盘 (9 帧)
├── models/                          # 预训练 2D-CNN 权重（photoelastic_cnn.pt, universal_cnn_719.pt）
└── outputs/                         # MultiPolar 基准结果 CSV
```

---

## 4. 复现方式

```bash
pip install -r requirements.txt

# 1. 运行核心物理仿真、+k̄ 验证、实验室圆盘实测与三轴光度扰动测试
python run_paper_experiments.py

# 2. 生成论文 4 幅矢量配图、双栏 Word 文档与高清矢量 PDF
python paper/generate_figures.py
python paper/build_paper_docx.py
python paper/export_hq_pdf.py

# （可选）重新训练 Exp 1 与 9 类 2D-CNN（需 PyTorch）：
# python train_compare_models.py
# python train_all_experiments.py
```
