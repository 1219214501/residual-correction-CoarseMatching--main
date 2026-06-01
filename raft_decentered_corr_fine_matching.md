# 基于 RAFT 式去中心化相关性体的 CRFT 细匹配改进思路

## 1. 背景与动机

当前 CRFT 的整体匹配流程可以分为粗匹配与细匹配两个阶段。粗匹配阶段负责在较低分辨率上估计全局或大范围位移，细匹配阶段则在粗匹配结果附近进一步修正局部残差。

在原始 CRFT 细匹配模块中，位移修正主要依赖特征残差：

```python
warped_feat1 = warp(feat1, flow)
feat_diff = feat0 - warped_feat1
delta_flow = refine_net(feat_diff, flow)
```

这种方式隐含了一个假设：当两幅图像几何对齐时，跨图像特征也应足够接近，因此 `feat_diff` 应趋近于零。然而在 optical-SAR、visible-infrared 等跨模态匹配任务中，即使几何位置正确，两种模态的外观响应仍可能存在显著差异。此时，特征差不一定是稳定的位移信号。

因此，细匹配阶段可以借鉴 RAFT 的思想，不再直接依赖特征差，而是使用局部相关性体描述当前位置附近的匹配结构。相关性体反映的是不同候选偏移下的匹配强度，更适合表达“哪个局部方向更可能对齐”。

## 2. 核心思想

细匹配模块以粗匹配输出 `flow_c` 作为初始位移，只在其附近预测细粒度残差：

```text
flow_f = flow_c + residual
```

其中 `flow_c` 负责大范围位移，细匹配模块只学习局部修正。这种设计可以降低细匹配的搜索难度，并避免在高分辨率上重新估计完整 flow。

对于每个 coarse 网格点，首先根据 `flow_c` 在第二幅图像的 fine feature map 上定位一个局部搜索区域，然后计算第一幅图像对应特征与该局部区域内所有候选位置的相关性：

```text
corr(dx, dy) = < f0(x, y), f1(x + flow_c_x + dx, y + flow_c_y + dy) >
```

这里 `(dx, dy)` 是局部搜索窗口内的候选残差。

## 3. 去中心化相关性体

为了让相关性体更直接地表达“相对于当前 flow 的修正方向”，可以引入去中心化相关性体：

```text
corr_dec(dx, dy) = corr(dx, dy) - corr(0, 0)
```

其中 `corr(0, 0)` 表示当前 coarse flow 指向位置的相关性。

这种表示有两个目的：

1. 让网络关注候选位置相对于当前中心位置是否更优。
2. 当 coarse flow 已经足够准确时，中心相关性应较高，去中心化后的相关性体会倾向于表达“无需大幅修正”。

但实际设计中不应只保留 `corr_dec`。更稳妥的输入形式是同时保留：

```text
raw correlation
de-centered correlation
current residual flow
confidence 或 entropy
context feature
```

其中 raw correlation 保留绝对匹配强度，de-centered correlation 提供相对中心的方向信息，confidence/entropy 则反映当前匹配分布是否可靠。

## 4. RAFT 式迭代更新框架

借鉴 RAFT，细匹配可以设计为一个迭代 residual update 模块。每次迭代都基于当前 residual 在相关性体中查找局部匹配信息，并预测一个增量：

```text
flow_base = flow_c
residual = 0

for t in range(T):
    corr_local = lookup_corr(feat0, feat1, flow_base + residual)
    corr_dec = corr_local - corr_center
    motion_feat = CorrEncoder(corr_local, corr_dec, residual)
    hidden = ConvGRU(hidden, motion_feat, context_feat0)
    delta = FlowHead(hidden)
    residual = residual + delta

flow_f = flow_base + residual
```

这里的几个模块职责如下：

```text
lookup_corr:
    在当前 flow 位置附近提取局部相关性体。

CorrEncoder:
    将 raw corr、de-centered corr 和 residual flow 编码成 motion feature。

ConvGRU:
    维护跨迭代隐藏状态，逐步积累匹配证据。

FlowHead:
    根据隐藏状态预测当前迭代的 residual increment。
```

这种形式比每次独立预测 flow delta 更适合迭代细化，因为隐藏状态可以保存历史更新信息，网络能够学习何时继续修正、何时停止更新。

## 5. 与原始 CRFT 细匹配的区别

原始 CRFT 细匹配的核心信号是：

```text
feat0 - warp(feat1, flow)
```

改进后的核心信号变为：

```text
local correlation around flow_c + residual
```

两者的区别在于：

```text
特征差方法:
    直接比较两个模态的特征值是否接近。
    对跨模态外观差异敏感。
    每次迭代更多依赖当前 warped feature residual。

相关性体方法:
    比较局部候选位置之间的相对匹配强度。
    更关注结构对齐而非特征值完全一致。
    可以通过迭代方式逐步修正 residual。
```

## 6. 输出与尺度关系

推荐将细匹配残差定义在 fine feature 坐标系中，再转换回 coarse flow 所使用的尺度：

```text
residual_fine: fine feature coordinate residual
stride_f = H_fine / H_coarse

flow_f = flow_c + residual_fine / stride_f
```

最后再将 `flow_f` 上采样到图像分辨率：

```text
flow_full = upsample(flow_f) * coarse_stride
```

这样可以明确区分：

```text
coarse flow 的坐标单位
fine residual 的坐标单位
image-level flow 的坐标单位
```

尺度关系必须保持一致，否则相关性体即使给出正确方向，也会在 loss 中表现为错误位移。

## 7. 训练监督

对于迭代式细匹配，建议对每次迭代输出都施加监督：

```text
loss_f = sum_t gamma^(T - 1 - t) * SmoothL1(flow_t_full, flow_gt)
```

后期迭代权重更高，早期迭代提供辅助约束。

同时建议记录以下诊断指标：

```text
AEPE_coarse:
    只使用 coarse flow 的误差。

AEPE_fine:
    使用 fine refined flow 的误差。

fine_gain:
    AEPE_coarse - AEPE_fine。

residual_in_window_rate:
    GT residual 是否落在当前局部搜索窗口内。

confidence/error correlation:
    高置信度区域是否对应低误差。
```

这些指标可以判断细匹配模块是否真正改善了粗匹配结果。

## 8. 实验路线

建议按复杂度逐步推进：

```text
1. coarse-only baseline
2. 原始 CRFT fine refinement
3. local correlation residual estimation
4. de-centered correlation residual estimation
5. iterative residual update without GRU
6. RAFT-style ConvGRU update
7. correlation pyramid 或更大搜索窗口
```

每一步都应比较：

```text
val_AEPE
val_MAE
SR@1px / SR@2px / SR@3px
AEPE_coarse 与 AEPE_fine 的差值
训练速度
显存占用
可视化误差图
```

如果大量 GT residual 超出局部窗口范围，则需要扩大搜索窗口或引入 correlation pyramid，否则局部相关性体无法覆盖真实匹配位置。

## 9. 预期优势

该思路的主要优势在于：

```text
1. 降低跨模态特征差异对细匹配的影响。
2. 将细匹配问题转化为局部相关峰搜索和 residual 更新。
3. 利用 coarse flow 提供强先验，减少 fine 阶段搜索范围。
4. 使用迭代隐藏状态积累匹配证据。
5. 通过去中心化相关性体突出相对于当前 flow 的修正方向。
```

最终目标是构建一个更适合跨模态场景的 CRFT 细匹配模块，使其在粗匹配已经给出合理初值时，能够稳定地估计局部残差，并在不依赖模态外观一致性的情况下提升配准精度。
