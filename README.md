# 基于物理引导机器学习的白光光弹性载荷反演与适用边界探究

本仓库为 4 页双栏探究实验论文《**基于物理引导机器学习的白光光弹性载荷反演与适用边界探究**》的配套完整复现代码与数据。

## 1. 核心主线

直接用黑盒机器学习从低成本白光光弹图像反演外加载荷，存在两大物理痛点：
1. **光照与杂散光漂移**：依赖原始像素亮度/颜色的模型在恒定光照下看似准确，背光变暗或渗入环境杂散光时误差即暴涨 50–68 倍；
2. **白光高阶“洗白”与分布外失效**：条纹超过 4 级后，白光 RGB 三波长错位叠加导致对比度衰减（洗白），使传统强度梯度法（$G^2$）随外载反向下降；同时决策树集成（GBDT）受叶节点上限约束无法超量程外推，深度学习（2D-CNN）在跨出训练量程或更换全新试样形状时显著退化。

针对上述问题，本项目构造了**振幅归一化条纹频率**：

$$\bar{k} = \frac{\mathrm{RMS}(\nabla c_{\mathrm{AC}})}{\mathrm{RMS}(c_{\mathrm{AC}})} \propto F$$

在分子分母中同时约去光源亮度 $I_0$ 与高阶白光洗白衰减振幅 $A(N)$，并在 **MultiPolar 公开 9 类多试样集**（6,480 帧经首尾死帧清洗精炼为 719 帧）与**自建高阶洗白对压圆盘实拍集**（增量读数 $48\text{–}708$）上，系统对比 **Baseline（原始颜色对照）、Physics-Ridge (+$\bar{k}$)、GBDT、2D-CNN** 四大范式的适用边界。

---

## 2. 核心实验结果（与论文表 1–3 一致）

| 考场 / 任务 | Baseline (原始颜色) | Physics-Ridge (+$\bar{k}$) | Boosting: GBDT | 端到端 2D-CNN | 核心结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Exp 1 量程内插** (84 帧) | 1.27% FS | 0.69% FS | 1.52% FS | **0.31% FS** | 题库内插 CNN 最优 |
| **Exp 1 超量程外推** (533–693 步) | 25.3* (变光崩) | **23.89 ($r=0.980$)** | 224.87 (封顶 ≤504) | 343.23 (OOD 退化) | 物理模型稳健穿透，降误差 64.9% |
| **9 类联合反演** (574 测试帧) | 11.33% FS | 4.72% FS | 3.71% FS | **1.08% FS** | 已知几何联合反演 CNN 最优 |
| **未知多孔盘零样本 LOSO** ($F=0$ 清零) | — | **9.07% ($R^2=0.811$)** | 11.04% ($R^2=0.724$) | 16.02% ($R^2=0.467$) | 跨新几何零样本物理模型反超 |
| **自建洗白圆盘 9 折留一** | 14.17* | **15.10 (2.13% FS)** | 47.20 (6.67% FS) | — (仅 9 帧) | 单标量 $\bar{k}_{\mathrm{flank}}$ 逆转洗白反转 ($-0.941 \to +0.9971$) |
| **自建圆盘高载洗白外推** (583/708) | 29.0* | **21.1** (Transfer) / **40.8** ($\bar{k}$) | 173.7 (封顶 471.8) | — | 跨设备物理迁移精准预测 708 → 712.8 |
| **三轴光度压测** (40% 降亮 / +35 杂散) | 崩塌至 960.5 / 703.4 | **14.82 / 15.10 (0 漂移)** | 51.4 / 49.4 | 4.64 (Exp 1 降亮) | 拆穿 Baseline 恒定光照虚高假象 |

> 跨设备免重训部署：直接调用 MultiPolar 719 帧预训练物理模型（在自建圆盘上严格单图零样本相关 **$r = 0.9982$**），任取跨度 $\ge 30\%$ 量程的两个已知载荷点做直线定标（22 组达标组合），其余 7 帧平均盲测精度稳定达 **2.24% FS**。

---

## 3. 仓库结构

```text
physics/
├── README.md                        # 项目说明（与 4 页论文完全一致）
├── requirements.txt                 # 精简依赖清单
├── clean_all_experiments.py         # MultiPolar 9 组原始序列首尾死帧清洗（6,480 → 719 帧）
├── extract_features.py              # Exp 1 单试样物理特征提取
├── extract_universal_features.py    # 全 9 类试样几何无关物理特征提取
├── train_compare_models.py          # 论文 3.1：Exp 1 单试样 3+1 模型基准（含 2D-CNN）
├── train_all_experiments.py         # 论文 3.2：9 类联合与 5 折未知多孔 LOSO 基准（含 Universal CNN）
├── run_paper_experiments.py         # 论文 2.1 + 3.1–3.3：白光洗白仿真、k̄ 增益、实测圆盘与三轴光度压测
├── paper/
│   ├── generate_figures.py          # 生成论文全部 4 幅 300-DPI 核心图 → paper/figures/
│   ├── build_paper_docx.py          # 生成 4 页双栏 Word 论文（输出至上级目录）
│   ├── figures/                     # 论文最终 4 幅图（fig1 ~ fig4）
│   └── results/                     # 核心实验结果 CSV
├── data/                            # 清洗后的 MultiPolar 9 组 (719 帧) + 自建洗白圆盘 (9 帧)
├── models/                          # 预训练 2D-CNN 权重（photoelastic_cnn.pt, universal_cnn_719.pt）
└── outputs/                         # MultiPolar 3+1 基准结果 CSV（供图表直接调用）
```

---

## 4. 一键复现

```bash
pip install -r requirements.txt

# 1. 运行核心物理仿真、+k̄ 增益、自建洗白圆盘与三轴光度压力测试（仅需 CPU，约 10 秒）
python run_paper_experiments.py

# 2. 重新生成论文全部 4 幅 300-DPI 图表与 4 页双栏 Word 论文
python paper/generate_figures.py
python paper/build_paper_docx.py

# （可选）如需从头重新训练 Exp 1 与 9 类 2D-CNN（需 PyTorch）：
# python train_compare_models.py
# python train_all_experiments.py
```
