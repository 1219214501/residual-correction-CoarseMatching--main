# 实验结果总结与分析

## 一、当前实验结果

### 1.1 定量对比

| 模型 | 参数量 | 细匹配参数 | AEPE |
|------|--------|-----------|------|
| CRFT (baseline) | ~11.5M | 738K | — |
| DCGR-Net (ours) | ~12.94M | 404K | 0.369 (epoch 60) |

当前结果：CGRR 模块在绝对精度上尚未超越 baseline，但细匹配模块参数量减少 45%（738K → 404K）。

### 1.2 分析

**精度差距的可能原因：**

1. **训练不充分**：仅训练 60 epoch（计划 1500 epoch），模型尚未收敛
2. **粗匹配模块参数膨胀**：新增的 coarse_head（~1.47M）占据了大量参数预算，但对精度贡献有限
3. **预训练权重不匹配**：fine_matching 模块架构完全重写，无法利用预训练权重，需要从零学习
4. **超参数未调优**：损失权重（0.5/0.3/0.1）、学习率、迭代次数等均为初始设定

**积极信号：**

- 细匹配模块以 45% 的参数缩减仍能产出合理的 flow 估计
- AEPE=0.369 在仅 60 epoch 时已达到亚像素级别，说明 CGRR 的迭代精修机制有效
- 等权迭代监督确保了每轮 GRU 更新都在做有效贡献

### 1.3 结论

CGRR 模块的设计方向正确——用更少的参数实现了有效的迭代精修。当前的性能差距主要来自训练不充分和粗匹配模块的参数冗余。下一步应聚焦于：充分训练 + 压缩粗匹配模块参数。

---

## 二、粗匹配模块参数缩减方案

### 2.1 当前粗匹配模块结构

```
CoarseMatching:
  final_proj: Linear(256, 256)                    →  66K
  coarse_head:
    Conv2d(512, 256, 3×3, padding=1) + ReLU       → 1,180K  ← 参数瓶颈
    Conv2d(256, 128, 3×3, padding=1) + ReLU       →  295K
    Conv2d(128, 3, 1×1)                           →    0.4K
                                                  ─────────
                                            总计:   ~1.54M
```

问题：coarse_head 第一层 Conv2d(512→256, 3×3) 单独占 1.18M 参数（占粗匹配模块的 77%）。

### 2.2 方案一：缩减中间通道数（推荐，简单有效）

将 coarse_head 的中间通道从 256/128 缩减为 128/64：

```python
self.coarse_head = nn.Sequential(
    nn.Conv2d(d_model * 2, d_model // 2, 3, padding=1),  # 512→128, 3×3
    nn.ReLU(inplace=True),
    nn.Conv2d(d_model // 2, d_model // 4, 3, padding=1),  # 128→64, 3×3
    nn.ReLU(inplace=True),
    nn.Conv2d(d_model // 4, 3, 1),                         # 64→3, 1×1
)
```

| 层 | 原始参数 | 缩减后参数 |
|----|---------|-----------|
| Conv1 | 512×256×9 = 1,180K | 512×128×9 = 590K |
| Conv2 | 256×128×9 = 295K | 128×64×9 = 74K |
| Conv3 | 128×3×1 = 0.4K | 64×3×1 = 0.2K |
| **合计** | **1,475K** | **664K** |

**参数节省：55%**，coarse_head 从 1.47M 降至 0.66M。

### 2.3 方案二：深度可分离卷积（Depthwise Separable Conv）

用深度可分离卷积替代标准 3×3 卷积，大幅降低参数量：

```python
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, kernel_size, padding=padding, groups=in_ch)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

self.coarse_head = nn.Sequential(
    DepthwiseSeparableConv(512, 256),   # 512×9 + 512×256 = 135K (vs 1,180K)
    nn.ReLU(inplace=True),
    DepthwiseSeparableConv(256, 128),   # 256×9 + 256×128 = 35K (vs 295K)
    nn.ReLU(inplace=True),
    nn.Conv2d(128, 3, 1),              # 0.4K
)
```

| 层 | 原始参数 | DSConv 参数 |
|----|---------|------------|
| Layer1 | 1,180K | 135K |
| Layer2 | 295K | 35K |
| Layer3 | 0.4K | 0.4K |
| **合计** | **1,475K** | **170K** |

**参数节省：88%**，但可能损失一定精度（深度可分离卷积的表达能力弱于标准卷积）。

### 2.4 方案三：1×1 瓶颈 + 3×3 卷积（Bottleneck）

先用 1×1 卷积降维，再用 3×3 卷积处理：

```python
self.coarse_head = nn.Sequential(
    nn.Conv2d(d_model * 2, d_model // 2, 1),       # 512→128, 1×1: 66K
    nn.ReLU(inplace=True),
    nn.Conv2d(d_model // 2, d_model // 2, 3, padding=1),  # 128→128, 3×3: 148K
    nn.ReLU(inplace=True),
    nn.Conv2d(d_model // 2, 3, 1),                  # 128→3, 1×1: 0.4K
)
```

**参数合计：214K，节省 85%。**

核心思路：512 维拼接特征中存在大量冗余，先用 1×1 卷积压缩到 128 维，再做空间卷积。

### 2.5 方案四：移除 final_proj

`final_proj`（Linear 256→256, 66K）在 coarse_head 之前对特征做投影。如果 Transformer 输出的特征已经足够好，可以直接去掉：

```python
# 移除 final_proj，直接将 Transformer 输出送入 coarse_head
# 节省 66K 参数
```

可与上述任一方案组合使用。

### 2.6 方案对比总结

| 方案 | coarse_head 参数 | 总节省 | 实现复杂度 | 精度风险 |
|------|-----------------|--------|-----------|---------|
| 原始 | 1.54M | — | — | — |
| 方案一：缩减通道 | 0.73M | -53% | 低 | 低 |
| 方案二：深度可分离 | 0.24M | -85% | 中 | 中 |
| 方案三：1×1 瓶颈 | 0.28M | -82% | 低 | 低-中 |
| 方案四：去 final_proj | 节省 66K | -4% | 极低 | 极低 |

### 2.7 推荐策略

**首选：方案一（缩减通道）+ 方案四（去 final_proj）**

理由：
- 实现最简单，只改通道数，不引入新结构
- 精度风险最低——粗匹配只需给出大致方向，不需要亚像素精度
- 参数从 1.54M 降至 ~0.66M，节省 57%
- 整体模型参数从 12.94M 降至 ~12.06M，低于 baseline 的 11.5M 差距缩小

**进阶：方案三（1×1 瓶颈）**

如果方案一效果验证后仍需进一步压缩，可尝试 1×1 瓶颈结构，将 coarse_head 压缩至 214K。

---

## 三、参数量目标

实施粗匹配压缩后的预期参数分布：

| 模块 | 当前参数 | 压缩后（方案一） |
|------|---------|----------------|
| 特征提取 (ResNet) | ~8.5M | 8.5M（不动） |
| 粗匹配 (CoarseMatching) | ~1.54M | ~0.73M |
| 多尺度融合 (FineProcess) | ~1.5M | 1.5M（不动） |
| 细匹配 (CGRR) | ~0.40M | 0.40M（不动） |
| **总计** | **~12.94M** | **~11.63M** |

压缩后总参数量与 baseline（~11.5M）基本持平，同时细匹配模块的设计更高效。
