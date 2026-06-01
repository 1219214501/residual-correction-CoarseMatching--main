# 第三章 基于去中心化相关性体与循环精修的跨模态图像配准方法

## 3.1 方法概述

本章提出一种面向光学-SAR跨模态图像配准的精细匹配方法。针对现有方法在细匹配阶段采用简单特征残差难以有效建模跨模态匹配关系的问题，本文设计了基于去中心化局部相关性体的特征匹配模块，并引入卷积门控循环单元（ConvGRU）实现迭代式光流精修，结合soft-argmax机制实现亚像素级配准精度。

整体框架如图X所示，本文方法主要包含以下核心模块：（1）去中心化局部相关性体构建；（2）基于ConvGRU的迭代光流精修；（3）soft-argmax亚像素位移估计。在粗匹配阶段获得初始光流场后，细匹配模块在每个局部窗口内通过多轮迭代逐步优化光流估计，最终输出稠密的亚像素级位移场。

## 3.2 去中心化局部相关性体

### 3.2.1 动机

在跨模态图像配准任务中，光学图像与SAR图像由于成像机理不同，其特征分布存在显著的均值偏移。传统方法直接计算特征差值作为匹配信号，容易受到模态间均值差异的干扰，导致匹配信号的信噪比降低。为此，本文提出去中心化局部相关性体，通过消除特征的均值偏移来增强跨模态匹配的鲁棒性。

### 3.2.2 去中心化操作

给定源特征图 $\mathbf{F}_0 \in \mathbb{R}^{C \times H \times W}$ 和目标特征图 $\mathbf{F}_1 \in \mathbb{R}^{C \times H \times W}$，首先对每个空间位置的特征向量进行去中心化处理：

$$\hat{\mathbf{F}}_0(x,y) = \mathbf{F}_0(x,y) - \frac{1}{C}\sum_{c=1}^{C} F_0^c(x,y)$$

$$\hat{\mathbf{F}}_1(x,y) = \mathbf{F}_1(x,y) - \frac{1}{C}\sum_{c=1}^{C} F_1^c(x,y)$$

其中 $C$ 为特征通道数。去中心化操作消除了各空间位置特征向量的直流分量，使后续相关性计算仅关注特征方向的相似性，而非幅值差异。

### 3.2.3 局部相关性体构建

为控制计算复杂度，本文采用局部搜索策略。对于源特征图中的每个位置 $(x,y)$，仅在目标特征图上以对应位置为中心、半径为 $R$ 的 $(2R+1) \times (2R+1)$ 邻域内计算相关性：

$$\mathbf{C}(x,y,\Delta x,\Delta y) = \frac{1}{\sqrt{C}} \langle \hat{\mathbf{F}}_0(x,y), \hat{\mathbf{F}}_1(x+\Delta x, y+\Delta y) \rangle$$

其中 $\Delta x, \Delta y \in [-R, R]$，$\langle \cdot, \cdot \rangle$ 表示内积运算，$\frac{1}{\sqrt{C}}$ 为缩放因子以保持数值稳定性。最终得到局部相关性体 $\mathbf{C} \in \mathbb{R}^{(2R+1)^2 \times H \times W}$。

对于边界位置搜索邻域超出特征图范围的情况，采用零填充策略处理。由于去中心化后特征均值为零，填充零值对应"无相关性"的语义，不会引入虚假匹配信号。

## 3.3 基于ConvGRU的迭代光流精修

### 3.3.1 迭代精修框架

受RAFT等光流估计方法的启发，本文采用迭代式更新策略逐步优化光流估计。与单次前馈预测不同，迭代方法允许网络在每轮更新中利用当前光流估计重新计算匹配代价，逐步逼近真实位移。

设初始光流为 $\mathbf{f}^{(0)}$（由粗匹配阶段提供），第 $k$ 轮迭代的更新过程为：

$$\mathbf{f}^{(k)} = \mathbf{f}^{(k-1)} + \Delta\mathbf{f}^{(k)}$$

其中 $\Delta\mathbf{f}^{(k)}$ 为第 $k$ 轮预测的光流残差。

### 3.3.2 Warp-Correlate-Update 循环

每轮迭代包含三个步骤：

**（1）特征变形（Warp）**：利用当前光流估计 $\mathbf{f}^{(k-1)}$ 对目标特征图进行双线性插值采样，将其变形至源特征图的坐标系下：

$$\tilde{\mathbf{F}}_1^{(k)}(x,y) = \text{Warp}(\hat{\mathbf{F}}_1, \mathbf{f}^{(k-1)})$$

**（2）相关性体计算（Correlate）**：在变形后的特征图上重新计算去中心化局部相关性体：

$$\mathbf{C}^{(k)} = \text{LocalCorr}(\hat{\mathbf{F}}_0, \tilde{\mathbf{F}}_1^{(k)})$$

随着迭代进行，光流估计逐步接近真值，变形后的特征图与源特征图的对齐程度提高，相关性体的信噪比逐轮提升。

**（3）GRU更新（Update）**：将相关性体、当前光流及亚像素位移提示编码后输入ConvGRU单元更新隐藏状态，再由光流预测头输出残差。

### 3.3.3 卷积门控循环单元

本文采用卷积GRU作为迭代更新的核心单元，其更新规则为：

$$\mathbf{z}^{(k)} = \sigma(\text{Conv}([\mathbf{h}^{(k-1)}, \mathbf{x}^{(k)}]))$$
$$\mathbf{r}^{(k)} = \sigma(\text{Conv}([\mathbf{h}^{(k-1)}, \mathbf{x}^{(k)}]))$$
$$\tilde{\mathbf{h}}^{(k)} = \tanh(\text{Conv}([\mathbf{r}^{(k)} \odot \mathbf{h}^{(k-1)}, \mathbf{x}^{(k)}]))$$
$$\mathbf{h}^{(k)} = (1 - \mathbf{z}^{(k)}) \odot \mathbf{h}^{(k-1)} + \mathbf{z}^{(k)} \odot \tilde{\mathbf{h}}^{(k)}$$

其中 $\mathbf{z}^{(k)}$ 为更新门，$\mathbf{r}^{(k)}$ 为重置门，$\sigma$ 为sigmoid函数，$\odot$ 为逐元素乘法，$[\cdot,\cdot]$ 表示通道维度拼接。

隐藏状态 $\mathbf{h}^{(0)}$ 由源特征图经上下文编码器初始化：

$$\mathbf{h}^{(0)} = \text{ContextEncoder}(\mathbf{F}_0)$$

GRU输入 $\mathbf{x}^{(k)}$ 由输入编码器将相关性体、当前光流和soft-argmax位移提示编码得到：

$$\mathbf{x}^{(k)} = \text{InputEncoder}([\mathbf{C}^{(k)}, \mathbf{f}^{(k-1)}, \mathbf{d}^{(k)}])$$

光流残差由隐藏状态经光流预测头输出：

$$\Delta\mathbf{f}^{(k)} = \text{FlowHead}(\mathbf{h}^{(k)})$$

ConvGRU的门控机制使网络能够自适应地决定保留多少历史信息：在早期迭代中，更新门倾向于较大值以快速修正大误差；在后期迭代中，更新门减小以保持已有的精确估计，实现"先粗后精"的渐进式优化。

## 3.4 Soft-Argmax亚像素位移估计

### 3.4.1 动机

局部相关性体在离散整数格点上计算，当真实位移为非整数值时，相关性峰值落在格点之间。为向GRU提供显式的亚像素方向信号，本文引入soft-argmax机制从相关性体中提取连续值的期望位移。

### 3.4.2 计算方法

对相关性体沿搜索维度进行softmax归一化得到概率分布，再与预定义的位移坐标做加权求和：

$$p(\Delta x, \Delta y) = \frac{\exp(\mathbf{C}(x,y,\Delta x,\Delta y))}{\sum_{\Delta x',\Delta y'} \exp(\mathbf{C}(x,y,\Delta x',\Delta y'))}$$

$$d_x = \sum_{\Delta x=-R}^{R} \sum_{\Delta y=-R}^{R} p(\Delta x, \Delta y) \cdot \Delta x$$

$$d_y = \sum_{\Delta x=-R}^{R} \sum_{\Delta y=-R}^{R} p(\Delta x, \Delta y) \cdot \Delta y$$

得到亚像素位移提示 $\mathbf{d} = (d_x, d_y)$，作为GRU输入的一部分。soft-argmax操作完全可微，梯度可通过softmax概率传播至特征提取网络，实现端到端训练。

## 3.5 损失函数

### 3.5.1 多级监督

本文采用多级损失函数对模型进行端到端训练：

$$\mathcal{L} = \lambda_c \mathcal{L}_c + \lambda_f \mathcal{L}_f + \lambda_{iter} \mathcal{L}_{iter}$$

其中 $\mathcal{L}_c$ 为粗匹配损失，$\mathcal{L}_f$ 为最终细匹配损失，$\mathcal{L}_{iter}$ 为迭代辅助损失。

### 3.5.2 迭代辅助损失

为充分利用迭代过程中的中间输出，对每轮迭代的光流估计施加监督：

$$\mathcal{L}_{iter} = \frac{1}{N} \sum_{k=1}^{N} \| \mathbf{f}^{(k)} - \mathbf{f}_{gt} \|_1$$

其中 $N$ 为迭代次数，$\mathbf{f}_{gt}$ 为真值光流。各轮迭代采用等权监督，使每轮更新都受到充分约束，避免前期迭代"浪费"更新步数。

### 3.5.3 损失度量

粗匹配和细匹配损失均采用L1损失（平均绝对误差）：

$$\mathcal{L}_c = \frac{1}{HW} \sum_{x,y} \| \mathbf{f}_c(x,y) - \mathbf{f}_{gt}^{c}(x,y) \|_1$$

$$\mathcal{L}_f = \frac{1}{HW} \sum_{x,y} \| \mathbf{f}_f(x,y) - \mathbf{f}_{gt}(x,y) \|_1$$

## 3.6 实现细节

本文方法的关键超参数设置如表X所示。局部相关性体的搜索半径 $R=2$，对应 $5 \times 5$ 的搜索窗口。ConvGRU迭代次数 $N=8$，隐藏状态维度为64。特征维度 $C=128$。

在计算效率方面，采用窗口并行策略：将所有空间窗口沿批次维度展平为 $B \times L$ 的大批次统一处理，充分利用GPU并行计算能力。同时使用梯度检查点（gradient checkpointing）技术，以时间换空间降低迭代展开带来的显存开销。
