# 创新点2：RoMaV2式粗匹配概率监督与不确定性建模

## 1. 背景与动机

CRFT在粗匹配阶段通过全局相关性计算得到匹配概率分布，并使用softmax后的概率分布对目标坐标进行加权求和，从而生成一个连续的粗流场：

```text
P(p, q) = softmax(Corr(p, q))
p' = sum_q P(p, q) * q
T_c(p) = p' - p
```

这种设计简洁高效，并且可以直接为后续细匹配阶段提供一个单一粗流场初始化。但在跨模态图像匹配中，尤其是光-SAR图像场景，粗匹配分布容易出现多峰现象。例如重复纹理、道路、农田边界、建筑阵列、SAR强散射区域和弱结构区域中，一个源点可能在目标图中对应多个相似候选。

如果直接对softmax概率分布做坐标期望，可能会出现两个问题：

- 多峰分布被压缩成单一平均坐标，平均坐标可能不对应任何真实匹配位置。
- 粗匹配概率分布本身没有被显式监督，模型可能得到错误但高置信的匹配分布。

RoMaV2提供了一个值得借鉴的方向：在粗匹配阶段对patch级相似度矩阵进行概率式监督，通过负对数似然损失使正确匹配patch获得更高概率。同时，RoMaV2还预测warp confidence和pixel-wise covariance，用于表示匹配不确定性。

因此，当前确定的第二个创新路线是：在CRFT当前粗匹配流程的基础上，引入RoMaV2式的粗匹配概率监督和不确定性建模，使粗阶段生成的流场更加可靠，并为后续局部几何约束和递归细化提供更有效的初始化。

## 2. 核心思想

不直接推翻CRFT当前的粗流场生成方式，而是在其基础上增加两个能力：

```text
1. 对粗尺度匹配概率分布进行显式监督
2. 对粗匹配结果的不确定性进行建模
```

具体而言，CRFT仍然可以保留原始的粗流场输出：

```text
T_c: [B, 2, H_c, W_c]
```

但同时额外输出或保存：

```text
P_c: [B, H_c*W_c, H_c*W_c]
U_c: [B, 1, H_c, W_c]
C_c: [B, 1, H_c, W_c]
```

其中：

- `P_c` 是粗尺度匹配概率分布。
- `U_c` 是粗匹配不确定性。
- `C_c` 是粗匹配置信度。

这样CRFT粗阶段不再只是输出一个流场，而是输出一个带概率解释和可靠性估计的粗匹配结果。

## 3. RoMaV2式粗匹配概率监督

RoMaV2对粗匹配相似度矩阵使用负对数似然监督。借鉴该思想，可以对CRFT中的粗相关矩阵加入类似损失。

设CRFT粗尺度相关矩阵为：

```text
S(p, q) = Corr(F_0(p), F_1(q))
```

对目标维度做softmax：

```text
P(p, q) = softmax_q(S(p, q))
```

根据ground-truth flow，将源点 `p` 对应到目标图粗尺度坐标 `q_gt`，然后使用NLL损失：

```text
L_nll = - log P(p, q_gt)
```

该损失直接监督粗匹配概率分布，使正确目标位置获得更高概率。

相比只对最终粗流场使用L1损失，NLL监督的优势是：

- 直接约束匹配概率分布，而不是只约束期望坐标。
- 可以减少多峰分布被平均后仍然获得较小回归误差的情况。
- 可以提升粗匹配top1位置的可靠性。
- 可以为后续不确定性判断提供更可信的概率基础。

## 4. 粗匹配不确定性建模

在跨模态图像中，粗匹配错误不一定表现为低置信。有些区域可能出现错误但高置信的匹配。因此，仅依赖最大概率并不充分，需要额外建模不确定性。

可使用以下指标构造粗匹配不确定性：

### 4.1 概率熵

```text
H(p) = - sum_q P(p, q) log P(p, q)
```

熵越高，说明匹配分布越分散，区域越不确定。

### 4.2 Top1-Top2 Margin

```text
M(p) = P_top1(p) - P_top2(p)
```

margin越小，说明最优候选和次优候选接近，区域更可能存在多峰歧义。

### 4.3 坐标方差

基于概率分布计算目标坐标方差：

```text
Var(p) = sum_q P(p, q) ||q - E[q]||^2
```

方差越大，说明可能匹配位置分布越不集中。

### 4.4 可学习不确定性

借鉴RoMaV2预测pixel-wise covariance的思想，可以增加一个轻量不确定性分支，预测每个粗尺度位置的误差尺度：

```text
sigma_c(p) = Head(F_c(p))
```

训练时可以采用高斯负对数似然形式：

```text
L_unc = ||T_c(p) - T_gt(p)||^2 / sigma_c(p)^2 + log sigma_c(p)^2
```

这样模型可以学习哪些区域本身更难匹配，同时避免对高误差区域给予过强梯度。

## 5. 与CRFT当前代码的兼容性

当前CRFT代码中，`coarse_matching.py` 的流程是：

```text
correlation -> softmax -> coordinate expectation -> flow_c
```

后续 `fine_matching.py` 直接读取：

```text
data['flow_c']
```

并假设其形状为：

```text
[B, 2, H_c, W_c]
```

因此，第二个创新点应尽量保持 `flow_c` 的接口不变。推荐做法是：

```text
保留 data['flow_c']
新增 data['prob_c']
新增 data['uncertainty_c']
新增 data['confidence_c']
```

这样可以在不大规模改动 `fine_process` 和 `fine_matching` 的情况下，提升粗匹配质量。

后续如果要使用多候选点策略，也可以基于 `prob_c` 和 `uncertainty_c` 再扩展，而不必一开始就改动fine阶段的张量结构。

## 6. 损失函数设计

最终训练损失可以写为：

```text
L_total = L_coarse_flow + lambda_nll * L_coarse_nll
        + lambda_unc * L_unc
        + L_fine
```

其中：

- `L_coarse_flow` 是原始CRFT粗流场回归损失。
- `L_coarse_nll` 是RoMaV2式粗匹配概率监督。
- `L_unc` 是粗匹配不确定性建模损失。
- `L_fine` 是原始CRFT细流场递归监督损失。

推荐初始设置：

```text
lambda_nll = 0.1 ~ 1.0
lambda_unc = 0.01 ~ 0.1
```

实际权重应通过消融实验确定。

## 7. 与创新点1的关系

创新点1解决的是细匹配阶段问题：

```text
高自由度稠密流场缺少局部几何约束
```

创新点2解决的是粗匹配阶段问题：

```text
粗匹配概率分布缺少显式监督和不确定性建模
```

二者可以形成互补：

```text
RoMaV2式概率监督与不确定性建模
-> 生成更可靠的粗流场和粗置信度
-> 为局部仿射几何约束提供更可信的初始化和权重
-> 递归细化得到更稳定的最终稠密流场
```

其中，粗匹配不确定性可以用于创新点1中的局部仿射估计权重：

```text
w_geo(p) = confidence_c(p) * confidence_f(p)
```

这样低置信、强歧义区域不会过度影响局部仿射先验。

## 8. 可行性与计算量分析

该方案计算量较低，因为CRFT本身已经计算了粗尺度相关矩阵。新增的NLL损失只是在已有相关矩阵上计算ground-truth目标位置的负对数似然，不需要额外构建大规模模块。

不确定性建模的计算量也较小：

- 基于概率熵、margin和方差的不确定性几乎不增加模型参数。
- 可学习不确定性分支只需要一个轻量卷积或MLP head。

相比直接引入全量Top-K多候选细化，该路线更加轻量，也更适合当前CRFT代码结构。

## 9. 预期优势

该创新点预期带来以下提升：

- 提升粗匹配概率分布的可监督性和可解释性。
- 减少跨模态多峰匹配下的错误粗初始化。
- 降低错误但高置信匹配对后续细化阶段的影响。
- 为后续多候选点策略提供概率基础。
- 为局部几何约束提供置信度权重。
- 基本保持当前CRFT fine阶段接口不变，工程实现风险较低。

## 10. 风险与应对

风险1：NLL监督过强，可能使模型过度关注单一ground-truth bin，削弱多峰表达。

应对：可以采用soft label，将ground-truth附近若干粗网格赋予高斯权重，而不是只监督一个hard bin。

风险2：粗尺度ground-truth离散化误差较大。

应对：结合anchor offset或局部soft label，减小离散化误差。

风险3：不确定性分支可能退化为预测大sigma以降低损失。

应对：加入合理的sigma范围约束，或使用detach residual、clamp log variance等稳定策略。

风险4：概率熵高并不一定代表错误，概率熵低也不一定代表正确。

应对：联合使用entropy、margin、feature discrepancy、forward-backward consistency和局部几何误差。

## 11. 实验验证建议

建议进行以下消融实验：

1. CRFT baseline。
2. CRFT + coarse NLL概率监督。
3. CRFT + coarse NLL概率监督 + soft label。
4. CRFT + coarse NLL概率监督 + 不确定性建模。
5. CRFT + coarse NLL概率监督 + 不确定性建模 + 局部几何约束。

建议评估：

- OSdataset光-SAR。
- RoadScene可见光-红外。
- 大旋转、大尺度缩放、大平移组合变换。
- 重复纹理区域。
- 弱结构区域。
- SAR斑点噪声明显区域。

除了AEPE和CMR，还可以增加：

- coarse top1 accuracy。
- coarse top-k recall。
- probability entropy分布。
- uncertainty-error calibration曲线。
- 不同不确定性区域上的fine refinement提升幅度。

## 12. 可作为论文贡献点的表述

可以将该创新点表述为：

```text
提出一种面向跨模态稠密配准的粗匹配概率监督与不确定性建模机制。借鉴RoMaV2的概率式匹配思想，我们在CRFT粗尺度相关矩阵上引入负对数似然监督，使正确匹配位置在概率分布中获得显式约束；同时构建粗匹配不确定性估计，用于刻画跨模态多峰歧义和错误高置信区域。该设计在保持原有粗流场接口不变的同时，提高了粗初始化的可靠性，并为后续局部几何约束和递归细化提供可信权重。
```

## 13. 暂定名称

可选名称：

- 概率监督粗匹配，Probability-Supervised Coarse Matching，PSCM。
- 不确定性感知粗匹配，Uncertainty-Aware Coarse Matching，UACM。
- RoMaV2式概率粗匹配，RoMaV2-inspired Probabilistic Coarse Matching，RPCM。
- 概率与不确定性感知粗匹配，Probability and Uncertainty-Aware Coarse Matching，PUCM。

当前推荐名称：

```text
概率与不确定性感知粗匹配，PUCM
```

