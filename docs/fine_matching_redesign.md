# Fine Matching 模块重设计：去中心化相关性体 + ConvGRU 迭代精修

## 1. 动机

CRFT 原始的 Fine Matching 模块存在以下局限：

- 采用简单的特征差值作为匹配信号，缺乏对局部匹配模式的显式建模能力
- 细匹配模块参数冗余，计算开销大，但对精度提升有限
- 对跨模态场景缺乏针对性设计，特征分布差异导致匹配信号信噪比低

## 2. 核心改进

### 2.1 去中心化局部相关性体（Decentralized Local Correlation Volume）

**替代对象**：原始的 `feat0 - warped_feat1` 特征残差

**方法**：
- 对 feat0 和 feat1 分别减去各自的通道均值（去中心化），消除模态间的均值偏移
- 对 feat1 做零填充（padding=R），然后用 F.unfold 提取每个位置的 (2R+1)x(2R+1) 邻域
- 计算 feat0 与邻域特征的逐位置内积，得到局部相关性体 [B*L, (2R+1)^2, W_w, W_w]
- 除以 sqrt(C) 进行缩放，防止数值过大

**去中心化的意义**：
- 跨模态图像（光学 vs SAR）的特征均值差异大
- 减去均值后，内积度量的是特征方向的相似性而非幅值
- 等价于计算 Pearson 相关系数的分子部分

**零填充处理边界**：
- 窗口大小 W_w=5，搜索半径 R=2 时，边缘像素的搜索邻域会越界
- 对 feat1 做 padding=R 的零填充，越界位置相关性为 0
- 去中心化后特征均值为 0，零填充与"无相关性"语义一致

### 2.2 ConvGRU 迭代更新

**替代对象**：原始的单次 flow_refine 网络

**结构**：
```
输入: feat0 [B*L, C, 5, 5], feat1 [B*L, C, 5, 5], flow_init [B*L, 2, 5, 5]
隐藏状态初始化: h = context_encoder(feat0)  [B*L, hidden_dim, 5, 5]

循环 num_iterations 次:
    1. warp feat1 by current flow (双线性插值)
    2. 计算去中心化局部相关性体 corr [B*L, 25, 5, 5]
    3. soft-argmax 提取亚像素位移提示 flow_hint [B*L, 2, 5, 5]
    4. 编码 GRU 输入: input_encoder([corr, flow, flow_hint]) -> [B*L, hidden_dim, 5, 5]
    5. GRU 更新: h = GRU(h, gru_input)
    6. 预测残差: delta_flow = flow_head(h)
    7. 更新: flow = flow + delta_flow

输出: 最终 flow 的中心像素值 -> [B, L, 2] -> [B, 2, H_f, W_f]
```

**ConvGRU 的优势**：
- 门控机制（更新门 z、重置门 r）让网络自适应决定保留多少历史信息
- 隐藏状态跨迭代积累上下文，后续迭代可以利用前几轮的匹配经验
- 3x3 卷积核在空间上传播信息，相邻像素的 flow 估计相互约束

### 2.3 Soft-Argmax 亚像素增强

**问题**：相关性体在离散格点上计算，当真实位移为非整数时，峰值落在格点之间

**方法**：
- 对相关性体做 softmax 归一化得到概率分布
- 用预定义的位移坐标 [-R, ..., 0, ..., R] 做加权期望
- 得到连续值的期望位移 [B*L, 2, W_w, W_w]

**作用**：
- 为 GRU 提供显式的亚像素方向信号
- GRU 不需要从离散相关性模式中隐式学习亚像素偏移
- 加速收敛，尤其在残差小于 1 像素的精修阶段

## 3. 批处理策略

沿用 CRFT 原有的 B*L 窗口并行模式：

```
FineProcess 输出: [B, L, WW, C]  (L=H_c*W_c 个窗口, WW=W_f^2=25)
展平: [B*L, C, W_w, W_w]  (所有窗口作为一个大 batch)
CorrelationGRURefinement 在 [B*L, ...] 上并行处理
checkpoint() 包裹整个迭代过程，节省显存
还原: [B*L, 2] -> [B, L, 2] -> [B, 2, H_f, W_f]
```

## 4. 损失函数设计

### 4.1 最终 flow 监督
- Charbonnier L1 (MAE) loss on `flow_f_full`
- 上采样到原图分辨率后与 GT flow 比较

### 4.2 迭代辅助监督（指数衰减加权）

对每轮迭代的 flow 输出计算 MAE loss，权重为 γ^(N-1-i)：

```
loss_iter = Σ γ^(N-1-i) * MAE(flow_i, flow_gt)
```

其中 γ=0.8, N=8（迭代次数）。

**为什么使用指数衰减**：
- 早期迭代（i=0,1,2）的 flow 估计粗糙，给予较低权重（0.8^7≈0.21, 0.8^6≈0.26, ...）
- 后期迭代（i=6,7）接近最终输出，给予较高权重（0.8^1=0.8, 0.8^0=1.0）
- 如果对所有迭代等权监督，会过度约束 GRU 早期隐藏状态，迫使网络"一步到位"
- 指数衰减引导网络学会"先粗后精"的渐进策略：前几轮做大步修正，后几轮做亚像素精修
- 这是 RAFT (Teed & Deng, ECCV 2020) 中验证过的有效做法

### 4.3 总损失

```
loss = coarse_weight * loss_c + fine_weight * loss_f + iter_weight * loss_iter
```

默认权重：coarse_weight=0.5, fine_weight=0.3, iter_weight=0.1

## 5. 配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| FINE.NUM_ITERATIONS | 8 | GRU 迭代次数 |
| FINE.GRU_HIDDEN_DIM | 64 | GRU 隐藏状态通道数 |
| FINE.CORR_RADIUS | 2 | 局部相关性搜索半径 |
| LOSS.ITER_WEIGHT | 0.1 | 迭代辅助损失权重 |
| LOSS.ITER_GAMMA | 0.8 | 迭代损失指数衰减系数 |

## 6. 计算图与梯度传播

整条路径完全可微：
- F.grid_sample: 对 input 和 grid 都有梯度
- F.unfold: 线性操作
- soft-argmax: softmax 加权求和
- ConvGRU: 标准卷积 + sigmoid/tanh
- flow_head: 卷积层

使用 `torch.utils.checkpoint` 包裹整个迭代过程：
- 前向时不保存中间激活
- 反向时重计算，显存开销约等于单次迭代
- 时间开销约为不使用 checkpoint 的 1.5-2 倍

## 7. 文件变更

- `src/crft/crft_module/fine_matching.py`: 完全重写
- `src/losses/crft_loss.py`: 新增迭代辅助监督
- `src/config/default.py`: 新增 FINE.NUM_ITERATIONS, GRU_HIDDEN_DIM, CORR_RADIUS 和 LOSS.ITER_WEIGHT, ITER_GAMMA
