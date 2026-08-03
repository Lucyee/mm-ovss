# Think Before Fusion：基于 CAT-Seg 的通用 RGB+X 开放词汇分割基线说明

> 文档用途：作为论文方法设计与 Codex 代码实现说明，完整描述模型架构、离线策略生成、监督逻辑、训练流程与推理方式。

---

## 1. 研究目标

本项目希望构建一个通用的 RGB+X 开放词汇语义分割模型。其中，X 表示与 RGB 配对的任意一种辅助模态，例如：

- depth；
- thermal；
- event；
- surface normal；
- SAR；
- LiDAR projection。

“通用 RGB+X”并不是要求一次输入所有模态，而是指模型框架能够适用于“RGB + 任意一种 X”的组合。每次训练和推理只使用 RGB 与一种指定的 X。

模型基于 CAT-Seg 修改，并保留其开放词汇能力。测试时仍然输入任意类别文本集合，而不是使用固定分类头。

核心思想是：

> 在融合之前，先判断辅助模态 X 在哪些区域可靠、对哪些语义类别具有补充价值，再选择性地将 X 的证据注入 RGB 主干。

即：

```text
Evidence → Think → Selective Fusion → Open-Vocabulary Segmentation
```

---

## 2. 为什么不能直接融合

常见 RGB-X 方法往往默认辅助模态始终有益，因此直接进行特征拼接、特征相加或跨模态注意力。但 X 的作用具有明显的空间差异和类别差异。

### 2.1 空间差异

同一幅 X 图像中，不同区域的质量可能不同：

- depth 在墙体区域稳定，但在玻璃、反光表面和远距离区域可能存在空洞；
- thermal 在人体区域清晰，但在高温背景或过曝区域可能失去区分度；
- SAR 在部分建筑区域结构明显，但在植被区域可能受到斑点噪声影响；
- event 对运动边缘有效，对静止区域信息有限。

因此，不能只预测一个整图模态权重。

### 2.2 类别差异

即使 X 在某个区域清晰可靠，也不代表它对所有类别都有帮助：

- depth 可能有利于 floor、wall、road 等几何类别；
- thermal 可能有利于 person、vehicle、animal；
- poster、traffic sign、screen 等类别更依赖 RGB 的纹理和语义信息。

因此，不能只判断 X “是否清晰”，还要判断它“是否对当前候选类别有用”。

### 2.3 开放词汇约束

CAT-Seg 的开放词汇能力主要来自 RGB 视觉特征与 CLIP 文本空间之间的对齐。如果 X 特征无条件覆盖或强烈扰动 RGB cost volume，可能破坏这种对齐。

因此，本方案始终将 RGB 作为语义锚点，X 只提供受控的残差修正。

---

## 3. 整体监督逻辑

模型使用三类监督信号，分别约束区域可靠性、类别效用和最终融合决策：

| 监督对象 | 教师信号 | 回答的问题 |
|---|---|---|
| 区域可靠性 \(q_p\) | Qwen 区域质量分数 \(Q_p^*\) | 当前位置的 X 本身是否清晰、完整、可信？ |
| 类别效用 \(u_{c,p}\) | Qwen 类别补充效用 \(U_{c,p}^*\) | X 是否为类别 \(c\) 提供了 RGB 缺少的语义证据？ |
| 最终门控 \(g_{c,p}\) | 反事实收益 \(T_p^{cf}\) | 实际加入 X 后，当前位置的分割误差是否下降？ |

整体监督原则是：

> Qwen 监督“如何判断”；反事实教师监督“这个判断是否真的带来性能收益”；分割标签监督最终任务结果。

反事实收益同时受到区域质量、类别效用和融合残差的影响，并不等同于类别无关可靠性。因此，反事实教师监督最终门控 \(g\)，Qwen 区域质量分数监督区域可靠性 \(q\)。

---

## 4. CAT-Seg 基线保留与修改范围

### 4.1 保留的 CAT-Seg 组件

保留以下主体：

- CLIP text encoder；
- 类别 prompt 与文本原型；
- RGB visual encoder；
- RGB dense image-text cost volume；
- CAT-Seg spatial aggregation；
- CAT-Seg class aggregation；
- 原始 segmentation decoder；
- 测试时输入任意类别文本集合的开放词汇推理方式。

### 4.2 新增的组件

在 CAT-Seg cost volume 进入 decoder 之前增加：

1. X 模态适配分支；
2. X dense image-text cost volume；
3. Region Reliability Head；
4. Category Utility Head；
5. Fusion Residual Head；
6. Selective Fusion；
7. 仅训练期使用的 Counterfactual Teacher；
8. 训练前离线生成的 Qwen Region Policy Cache。

完整模型主线为：

```text
RGB ─→ RGB cost volume ─────────────────────────────┐
                                                    ├→ Think → selective fusion → CAT-Seg decoder
X ───→ X adapter → X cost volume ──────────────────┘
```

---

## 5. 模型总体架构

输入为：

\[
I^{rgb},\quad I^x,\quad \mathcal T=\{t_1,\ldots,t_C\}
\]

其中：

- \(I^{rgb}\) 为 RGB 图像；
- \(I^x\) 为与其对齐的辅助模态；
- \(\mathcal T\) 为当前数据集或测试任务给出的开放词汇类别集合；
- \(C\) 为当前查询类别数。

文本编码器生成类别文本原型：

\[
E=\{e_1,\ldots,e_C\},\qquad e_c=\operatorname{TextEncoder}(t_c)
\]

RGB 与 X 分支分别生成类别相关的 dense cost volume：

\[
S^{rgb},S^x\in\mathbb R^{B\times C\times H'\times W'}
\]

例如 CAT-Seg 的特征网格为 \(24\times24\)，则每个位置 \(p\) 对应原图中的一个局部区域，而不是一个原始像素。

Think 模块输出：

\[
q\in[0,1]^{B\times1\times H'\times W'}
\]

\[
u\in[0,1]^{B\times C\times H'\times W'}
\]

\[
g_{c,p}=q_pu_{c,p}
\]

随后进行残差式选择性融合：

\[
S^{fuse}_{c,p}
=
S^{rgb}_{c,p}
+
g_{c,p}\Delta S_{c,p}
\]

最终：

\[
\hat Y=\operatorname{CATSegDecoder}(S^{fuse})
\]

---

## 6. RGB-X 证据构造

### 6.1 RGB 证据

RGB 分支完全沿用 CAT-Seg：

```text
RGB image
  → RGB visual encoder
  → dense RGB tokens
  → similarity with text prototypes
  → S_rgb
```

\(S^{rgb}_{c,p}\) 表示 RGB 在位置 \(p\) 对类别 \(c\) 的匹配证据。

### 6.2 X 证据

X 分支使用轻量适配器，不引入复杂的跨模态 Transformer。建议结构为：

```text
X input
  → modality-specific normalization
  → small convolutional stem / adapter
  → visual projection
  → similarity with the same text prototypes
  → S_x
```

不同 X 可使用不同输入标准化：

- depth：有效值归一化，并保留 invalid mask；
- thermal：按传感器范围或分位数归一化；
- event：使用固定时间窗内的 event frame；
- SAR：使用 log scaling 和稳定的动态范围；
- normal：保持方向通道定义一致。

X 分支必须与 RGB 分支使用同一组文本原型 \(E\)。这样两种模态都被投影为“类别相关证据”，Think 模块才能直接判断 X 对某个类别是否具有补充价值。

---

## 7. Think 模块

Think 模块不直接预测最终分割，而是预测融合决策。它由区域可靠性和类别效用两个轻量分支组成。

### 7.1 区域可靠性：Where is X trustworthy?

区域可靠性模块输出：

\[
q_p\in[0,1]
\]

其含义是：

> 不考虑当前位置属于哪个类别，X 在这个局部区域本身是否清晰、完整、稳定并与 RGB 基本对齐。

它是类别无关、token 级的空间图：

\[
q\in\mathbb R^{B\times1\times H'\times W'}
\]

建议输入包括：

- X 局部视觉特征；
- X validity mask；
- RGB 与 X 的局部特征差异；
- RGB/X cost 的类别无关统计量；
- X 分支预测熵。

类别无关统计量指对类别维度进行汇总，而不保留具体类别身份，例如：

\[
\max_c S^x_{c,p},\quad
\operatorname{mean}_c|S^x_{c,p}-S^{rgb}_{c,p}|,\quad
H_x(p)
\]

其中预测熵为：

\[
P_x(c|p)=\operatorname{softmax}_c(S^x_{c,p})
\]

\[
H_x(p)=-\sum_c P_x(c|p)\log P_x(c|p)
\]

熵大表示 X 分支在该位置对多个类别都没有明确判断，通常意味着不确定性较高；熵小表示类别分布更集中。但熵不能单独等同于可靠性，只作为一个输入统计量。

最小实现：

```text
local X feature
+ validity
+ entropy
+ RGB-X discrepancy statistics
→ 2-layer conv head
→ sigmoid
→ q
```

### 7.2 类别效用：For which class is X useful?

类别效用模块输出：

\[
u_{c,p}\in[0,1]
\]

其含义是：

> 在当前位置 \(p\)，对于候选类别 \(c\)，X 是否提供了 RGB 中缺少的互补判别证据。

输出维度为：

\[
u\in\mathbb R^{B\times C\times H'\times W'}
\]

建议输入：

- \(S^{rgb}_{c,p}\)；
- \(S^x_{c,p}\)；
- \(S^x_{c,p}-S^{rgb}_{c,p}\)；
- 类别文本嵌入 \(e_c\)；
- 模态文本嵌入或可学习 modality token \(e_m\)；
- 当前 RGB/X 局部视觉特征。

一个轻量实现可写为：

\[
z_c=W_te_c+W_me_m
\]

\[
u_{c,p}
=
\sigma\left(
\operatorname{MLP}
\left[
S^{rgb}_{c,p},
S^x_{c,p},
S^x_{c,p}-S^{rgb}_{c,p},
z_c,
F^{rgb}_p,
F^x_p
\right]
\right)
\]

类别效用模块必须使用文本嵌入，而不能使用固定类别 ID。这样在推理阶段输入未见类别时，模块仍然能够根据新类别的语义嵌入预测效用。

### 7.3 最终融合门控

最终门控为：

\[
g_{c,p}=q_pu_{c,p}
\]

这一乘法具有清晰解释：

- X 不可靠时，\(q_p\) 较低，无论类别效用如何都应抑制融合；
- X 可靠但对类别无帮助时，\(u_{c,p}\) 较低；
- 只有 X 在该区域可靠且对类别有补充价值时，\(g_{c,p}\) 才高。

---

## 8. Selective Fusion

融合发生在 CAT-Seg decoder 之前的 dense image-text cost space。

不建议让 X 直接覆盖 RGB。推荐使用 RGB 锚定的残差融合：

\[
\Delta S
=
\psi\left(
[S^{rgb},S^x,S^x-S^{rgb}]
\right)
\]

\[
S^{fuse}
=
S^{rgb}+g\odot\Delta S
\]

其中：

- \(\psi\) 为小型 `1×1 Conv / MLP`；
- \(\Delta S\) 表示 X 建议注入的类别证据修正；
- \(g\) 决定是否接受这一修正；
- \(\odot\) 表示逐元素乘法。

建议将 Fusion Residual Head 最后一层零初始化，使训练开始时：

\[
S^{fuse}\approx S^{rgb}
\]

这样模型从已有 CAT-Seg RGB 基线平稳开始，不会在训练初期被尚未对齐的 X 分支破坏。

---

## 9. 第一步：离线生成 Qwen Region Policy Cache

### 9.1 Qwen 是否看图片

Qwen-VL 在当前方案中必须看图片。它同时观察：

- 完整 RGB 图像；
- 对齐的 X 图像；
- RGB/X 上一致的编号区域；
- 每个区域对应的训练类别名称；
- 当前 X 模态的含义和可视化说明。

Qwen 的任务不是重新做精细分割，而是对已有训练区域判断：

1. X 在该区域是否可靠；
2. X 是否比 RGB 提供了额外的类别判别信息；
3. 判断置信度是多少。

### 9.2 区域如何构造

训练集已有语义分割标注，因此第一版不需要引入 SAM、检测器或额外区域生成方法。

推荐流程：

1. 将 GT mask 下采样到 CAT-Seg token 网格，例如 \(24\times24\)；
2. 将相邻且类别相同的 token 合并为语义区域；
3. 过滤极小区域；
4. 为每个区域分配编号；
5. 在 RGB 和 X 可视化图上绘制相同编号与轮廓；
6. 一张图一次性提交给 Qwen，要求其返回所有区域的结构化结果。

GT 只用于训练前构造区域，不进入推理过程，因此不会改变测试阶段设定。

如果不希望进行连通域合并，也可以直接采用较粗的固定网格块，但 GT 区域通常更容易让 Qwen理解“当前类别区域”。

### 9.3 X 模态如何展示给 Qwen

Qwen 对普通 RGB 图像的理解能力较强，但对 depth、thermal、event、SAR 等非自然图像的认知可能不稳定，因此必须固定可视化方式并给出解释。

例如：

- depth：固定色图，并注明颜色与远近的关系；
- thermal：固定灰度或色图，并注明亮度与温度的关系；
- SAR：固定 log scaling，并说明亮度代表后向散射强度；
- event：说明正负事件的颜色和时间窗口。

同一种模态在整个数据集内必须采用统一显示规则，不能每张图自动改变颜色含义。

### 9.4 Qwen 输出

推荐输出：

```json
{
  "image_id": "000123",
  "modality": "thermal",
  "regions": [
    {
      "region_id": 3,
      "class_name": "person",
      "x_reliability": 0.92,
      "x_utility": 0.87,
      "confidence": 0.91,
      "reason": "The thermal response is clear and provides stronger foreground evidence than RGB."
    },
    {
      "region_id": 5,
      "class_name": "road",
      "x_reliability": 0.78,
      "x_utility": 0.21,
      "confidence": 0.84,
      "reason": "The signal is valid, but it adds little class-discriminative evidence for road."
    }
  ]
}
```

真正进入训练的是：

\[
q_k^*,\quad u_k^*,\quad w_k
\]

分别表示区域可靠性、类别效用和 Qwen 置信度。`reason` 只用于人工检查和论文案例展示，不直接进入损失函数。

### 9.5 保存格式

离线结果保存为：

```text
qwen_region_policy/
├── train_image_000001.json
├── train_image_000002.json
└── ...
```

每条记录至少包含：

```text
image_id
modality
region_id
class_name / dataset_class_id
token indices or region mask
x_reliability
x_utility
confidence
```

该缓存只针对训练集生成。验证集和测试集不生成、不读取 Qwen 策略。

---

## 10. Qwen 区域策略如何监督学生模型

将区域 \(R_k\) 的 Qwen 分数映射到 CAT-Seg token：

\[
Q_p^*=q_k^*,\qquad p\in R_k
\]

\[
U_{y_p,p}^*=u_k^*,\qquad p\in R_k
\]

其中 \(y_p\) 是 token \(p\) 对应的 GT 类别。

### 10.1 区域可靠性损失

\[
\mathcal L_{rel}
=
\frac{
\sum_p w_p\operatorname{BCE}(q_p,Q_p^*)
}{
\sum_p w_p+\epsilon
}
\]

它监督类别无关的区域可靠性分支。

### 10.2 类别效用损失

Qwen 只需要监督当前区域真实类别对应的效用通道：

\[
\mathcal L_{util}
=
\frac{
\sum_p w_p
\operatorname{BCE}
(u_{y_p,p},U_{y_p,p}^*)
}{
\sum_p w_p+\epsilon
}
\]

不要求 Qwen 为每个区域对所有候选类别逐一评分，这会显著增加调用成本，也会引入大量无意义负类别。

虽然训练时主要监督 GT 类别通道，但 Category Utility Head 使用类别文本嵌入并在不同类别、不同数据集上共享参数，因此可以学习“类别语义—局部跨模态证据—模态效用”之间的关系，并泛化到未见类别。

---

## 11. 训练期反事实策略教师

### 11.1 角色

Qwen 给出的判断属于视觉语义策略，但不保证与真实分割性能完全一致。反事实教师使用 GT 直接检验：

> 如果在当前位置引入 X 候选残差，分割损失相比 RGB-only 是下降还是上升？

它不是额外的大模型，而是一条训练期比较旁路。

### 11.2 构造 RGB-only 与 trial-fusion 预测

RGB-only 预测：

\[
\hat Y^{rgb}=D(S^{rgb})
\]

构造不经过最终门控的候选 X 注入：

\[
S^{trial}=S^{rgb}+\Delta S
\]

\[
\hat Y^{trial}=D(S^{trial})
\]

其中 \(D\) 是同一个 CAT-Seg decoder。`trial` 的作用不是作为最终输出，而是估计“如果充分采用当前 X 候选修正，会发生什么”。

计算每个输出像素的监督损失：

\[
\ell^{rgb}_i=\operatorname{CE}(\hat Y^{rgb}_i,Y_i)
\]

\[
\ell^{trial}_i=\operatorname{CE}(\hat Y^{trial}_i,Y_i)
\]

再将像素损失按 CAT-Seg token 对应区域聚合，得到 token 级损失：

\[
\bar\ell^{rgb}_p,\qquad \bar\ell^{trial}_p
\]

反事实收益为：

\[
d_p=\bar\ell^{rgb}_p-\bar\ell^{trial}_p
\]

- \(d_p>0\)：加入 X 后损失下降，X 有正收益；
- \(d_p<0\)：加入 X 后损失上升，X 有负作用；
- \(d_p\approx0\)：X 在该区域作用有限。

转换为 soft target：

\[
T_p^{cf}
=
\sigma\left(\frac{d_p}{\tau}\right)
\]

其中 \(\tau\) 控制 target 的软硬程度。

### 11.3 反事实损失监督谁

反事实收益是“可靠性 × 类别效用 × 融合残差”的综合结果，因此监督 GT 类别对应的最终门控：

\[
\mathcal L_{cf}
=
\frac{1}{|\Omega|}
\sum_p
\operatorname{BCE}
\left(
g_{y_p,p},
\operatorname{stopgrad}(T_p^{cf})
\right)
\]

不要用它直接监督 \(q_p\)，否则区域可靠性会混入类别和分割性能信息，失去类别无关含义。

### 11.4 稳定训练

训练初期 X adapter 和 Fusion Residual Head 尚未对齐，此时 `trial` 结果不稳定。因此仍保持一次端到端训练，但对反事实损失做权重渐增：

\[
\lambda_{cf}(t)
=
\lambda_{cf}^{max}
\cdot
\min\left(1,\frac{t}{T_{warm}}\right)
\]

前若干 epoch 主要依靠分割损失和 Qwen 区域策略建立基本门控；随后逐渐增强反事实监督。该设置只是同一次训练中的 loss warm-up，不是新增训练阶段。

---

## 12. 完整训练目标

主分割损失为：

\[
\mathcal L_{seg}
=
\operatorname{SegLoss}(\hat Y,Y)
\]

其中：

\[
\hat Y=D(S^{fuse})
\]

完整目标：

\[
\boxed{
\mathcal L
=
\mathcal L_{seg}
+
\lambda_{rel}\mathcal L_{rel}
+
\lambda_{util}\mathcal L_{util}
+
\lambda_{cf}(t)\mathcal L_{cf}
}
\]

各损失的梯度关系如下：

| 损失 | 更新的主要模块 | 不更新的对象 |
|---|---|---|
| \(\mathcal L_{seg}\) | X adapter、Think heads、Fusion Residual Head、可训练 decoder | 冻结的 text/RGB encoder |
| \(\mathcal L_{rel}\) | Region Reliability Head | Qwen cache |
| \(\mathcal L_{util}\) | Category Utility Head | Qwen cache |
| \(\mathcal L_{cf}\) | 最终 gate 对应的 \(q/u\) 参数 | `stopgrad` 后的反事实 target |

第一版不强制加入额外 sparsity、smoothness、boundary、contrastive 或跨模态重建损失。这样可以保证核心贡献集中在：

```text
区域策略推理 → 双因素门控 → 选择性融合
```

如果后续实验发现 gate 全开或空间噪声明显，再单独进行针对性消融，而不应在 baseline 初始版本中堆叠大量正则项。

---

## 13. 两步工作流

整个工程工作流仍然只分两步。

### Step 1：离线生成 Qwen Region Policy Cache

输入：

- 训练集 RGB-X 配对图像；
- 训练集 GT segmentation；
- 模态名称及固定可视化说明。

处理：

1. GT 下采样并构造编号区域；
2. 生成 RGB/X 对照可视化；
3. Qwen-VL 一次分析一张图中的全部区域；
4. 解析并校验结构化输出；
5. 保存区域可靠性、类别效用和置信度。

输出：

```text
qwen_region_policy/*.json
```

此步骤结束后，Qwen 不再参与训练和推理。

### Step 2：修改 CAT-Seg 并开始一次端到端训练

代码中：

1. 加载 CAT-Seg RGB checkpoint；
2. 添加 X adapter 与 X cost volume；
3. 添加 Region Reliability Head；
4. 添加 Category Utility Head；
5. 添加 Fusion Residual Head；
6. 在 decoder 前加入 selective fusion；
7. dataset loader 读取对应的 Qwen region policy；
8. 计算四项损失；
9. 在同一次训练中逐渐提高 \(\lambda_{cf}\)；
10. 保存常规模型 checkpoint。

这不是“先训练 Qwen、再训练学生、再微调”的多阶段流程。Qwen只是训练数据的离线策略标注器，学生模型只进行一次正式训练。

---

## 14. 推荐训练设置

### 14.1 初始化与冻结

- 加载 CAT-Seg 官方或已有 RGB checkpoint；
- 默认冻结 CLIP text encoder；
- 默认冻结 RGB visual encoder；
- X adapter、Region Reliability Head、Category Utility Head、Fusion Residual Head 使用较大学习率；
- CAT-Seg decoder 使用较小学习率，或在训练初期冻结；
- Fusion Residual Head 最后一层零初始化。

### 14.2 推荐的单次训练时序

训练工作流仍为一次训练，但损失权重随 epoch 平滑变化：

```text
early epochs:
    L_seg + L_rel + L_util
    λ_cf 从 0 开始增加

later epochs:
    L_seg + L_rel + L_util + L_cf
```

不需要为不同模块分别训练独立 checkpoint。

### 14.3 Qwen 监督缺失或低置信度

- 若某个区域没有合法 Qwen 输出，则该区域不计算 \(\mathcal L_{rel}\) 和 \(\mathcal L_{util}\)；
- 若 Qwen confidence 较低，可直接降低 \(w_p\)；
- \(\mathcal L_{seg}\) 和 \(\mathcal L_{cf}\) 仍可正常计算；
- 不应使用默认高分或低分强行填补缺失策略。

---

## 15. 推理流程

推理时只保留学生主路径：

```text
RGB + X + arbitrary text classes
        ↓
RGB cost and X cost
        ↓
q: region reliability
u: class-region utility
        ↓
g = q × u
        ↓
RGB-anchored selective residual fusion
        ↓
CAT-Seg decoder
        ↓
open-vocabulary segmentation
```

推理时不需要：

- Qwen；
- Qwen region policy cache；
- GT 区域；
- 反事实比较旁路；
- RGB-only/trial 双预测。

因此，额外推理开销主要来自 X adapter、两个轻量 Think head 和 Fusion Residual Head。

---

## 16. 开放词汇能力如何保留

开放词汇能力不能依赖固定类别表。当前方案通过以下设计保持开放词汇泛化：

1. RGB 分支和 CAT-Seg decoder 保留原有 CLIP 对齐；
2. X 以残差形式注入，不替代 RGB 主证据；
3. Category Utility Head 接收类别文本 embedding，而不是固定类别 ID；
4. Qwen 只为训练区域提供监督，不在推理时查表；
5. 推理时对每个新文本类别动态计算 \(u_{c,p}\)；
6. 最终输出类别集合仍由测试时文本 prompts 决定。

因此，训练中即使 Qwen 只标注了训练类别，学生学习的也是共享的文本条件效用函数：

\[
u_{c,p}
=
f(F^{rgb}_p,F^x_p,e_c,e_m)
\]

而不是类别对应的固定可学习标量。

---

## 17. 最小代码改动清单

在未检查具体 CAT-Seg 仓库结构前，建议按功能而不是硬编码文件名实现。

### 17.1 Dataset

每个训练样本额外返回：

```python
{
    "image": rgb,
    "x_image": x,
    "sem_seg": gt,
    "qwen_reliability": q_target,   # [1, H', W']
    "qwen_utility": u_target_gt,    # [1, H', W']
    "qwen_confidence": weight,      # [1, H', W']
    "qwen_valid": valid_mask        # [1, H', W']
}
```

其中 utility target 只对应 GT 类别，不需要存储完整 \(C\times H'\times W'\)。

### 17.2 Model

新增：

```python
XAdapter
RegionReliabilityHead
CategoryUtilityHead
FusionResidualHead
```

模型输出：

```python
{
    "pred": pred_fuse,
    "pred_rgb": pred_rgb,       # training only
    "pred_trial": pred_trial,   # training only
    "q": q,
    "u": u,
    "g": g,
    "s_rgb": s_rgb,
    "s_x": s_x
}
```

### 17.3 Loss

新增：

```python
qwen_reliability_loss
qwen_utility_loss
counterfactual_gate_loss
```

### 17.4 Config

至少增加：

```yaml
MODEL:
  X_MODALITY: depth
  X_ADAPTER_DIM: 128
  THINK_HIDDEN_DIM: 128
  FUSION_ZERO_INIT: true

LOSS:
  LAMBDA_REL: 1.0
  LAMBDA_UTIL: 1.0
  LAMBDA_CF_MAX: 0.5
  CF_WARMUP_EPOCHS: 5
  CF_TEMPERATURE: 0.5

DATASETS:
  QWEN_POLICY_ROOT: path/to/qwen_region_policy
```

以上权重仅作为初始配置，最终值需要通过消融实验确定。

---

