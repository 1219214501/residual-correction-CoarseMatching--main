# 实验流程

## 一、数据准备

### 1.1 数据集

使用 WHU-SEN-City 光学-SAR 配对数据集，图像 resize 至 64×64。

数据集结构：
```
Dataset/WHUdataset/
  train/
    image_pair/        # 光学-SAR 图像对
    truth_flow/        # 稠密位移场 (.flo)
  val/
  test/
  train_list.txt
  val_list.txt
  test_list.txt
```

### 1.2 合成 Warped 数据生成

对无标注的原始光学-SAR 图像对，使用 `build_osdataset_warped.py` 生成训练数据：

```bash
python build_osdataset_warped.py \
  --raw_root /path/to/raw_images \
  --output_root Datasets/OSdataset \
  --image_size 512 \
  --max_translation 8.0 \
  --max_rotation 2.0 \
  --scale_jitter 0.02 \
  --seed 66
```

生成逻辑：
- 光学图像保持不动（参考图像）
- 对 SAR 图像施加随机仿射扰动（平移 ≤8px、旋转 ≤2°、缩放 ±2%）
- 根据仿射矩阵计算逐像素稠密位移场，保存为 .flo 格式

### 1.3 课程学习数据（后续阶段）

按形变量级别构建三阶段数据集：
| 阶段 | 平移 | 旋转 | 缩放 |
|------|------|------|------|
| Stage 1 | ≤8px | ≤2° | ±2% |
| Stage 2 | ≤20px | ≤5° | ±5% |
| Stage 3 | ≤50px | ≤15° | ±10% |

## 二、训练配置

### 2.1 基本参数

| 参数 | 值 |
|------|-----|
| Batch size | 12 |
| 最大 Epochs | 1500 |
| 基准学习率 | 6×10⁻⁵（按 batch size 线性缩放） |
| 学习率预热 | 4800 步（线性预热） |
| 梯度裁剪 | 1.0 |
| 精度 | FP32 |
| 随机种子 | 66 |
| GPU | 1 × RTX 4090（AutoDL） |

### 2.2 损失函数

总损失 = 粗匹配损失 + 细匹配损失 + 迭代辅助损失

| 损失项 | 权重 | 说明 |
|--------|------|------|
| loss_c (粗匹配) | 0.5 | 粗分辨率 flow 与 GT 的 MAE |
| loss_f (细匹配) | 0.3 | 最终输出 flow 与 GT 的 MAE |
| loss_iter (迭代辅助) | 0.1 | 8 轮迭代中间输出的等权 MAE (γ=1.0) |

迭代辅助损失对每轮 GRU 迭代的输出计算 MAE，等权监督（γ=1.0），确保每轮迭代都产生有效更新。

### 2.3 预训练权重

加载 XoFTR 640 的预训练 checkpoint，对架构不匹配的键（如 fine_matching 模块）跳过加载（strict=False）。

### 2.4 模型参数量

| 组件 | 参数量 |
|------|--------|
| 总参数量 | ~12.94M |
| 细匹配（CGRR） | ~404K |
| baseline 细匹配 | ~738K |
| CGRR 参数节省 | -45% |

## 三、训练命令

```bash
python train.py \
  --exp_name cgrr-whu-stage1 \
  --batch_size 12 \
  --epochs 1500 \
  --gpus 1 \
  --num_workers 16 \
  --pretrained_ckpt weights/weights_xoftr_640.ckpt
```

训练日志和 checkpoint 保存在 `logs/tb_logs/<exp_name>/` 下，按 val_AEPE 选择最优模型。

## 四、评估

### 4.1 评估命令

```bash
python test.py \
  --ckpt_path logs/tb_logs/cgrr-whu-stage1/version_0/checkpoints/best.ckpt \
  --batch_size 1 \
  --dump_dir results
```

### 4.2 评估指标

| 指标 | 说明 |
|------|------|
| MAE | 平均绝对误差（L1距离，x+y 分量之和） |
| AEPE | 平均端点误差（欧氏距离） |
| RMSE | 均方根误差（仅在 SR 阈值内计算） |
| SR@N px | 成功率：端点误差 < N 像素的比例 |
| CMR@N px | 正确匹配率：累积分布函数在 N 像素处的值 |

主评估指标为 AEPE（用于模型选择）和 CMR@1px / CMR@3px / CMR@5px（用于论文报告）。

### 4.3 当前实验结果（WHU-SEN-City, 小位移）

初步训练 60 epoch 后的测试指标：
- AEPE: 0.369
- 表明 CGRR 模块在小位移场景下已具备有效的亚像素精修能力

## 五、消融实验计划

| 实验 | 改动 | 目的 |
|------|------|------|
| 去掉特征去中心化 | 移除 feat - mean 操作 | 验证跨模态归一化的必要性 |
| 去掉相关性体去中心化 | 移除 corr - corr[center] | 验证方向信号增强的作用 |
| 去掉 Soft-Argmax | 不输入 flow_hint，只用 corr+flow | 验证显式亚像素提示的贡献 |
| 减少迭代次数 | N=4 vs N=8 | 精度与效率的权衡 |
| 指数衰减损失 | γ=0.8 | 对比等权 vs 后期加权的训练效果 |
| 与 baseline 对比 | 使用原始 CRFT 细匹配模块 | 整体性能提升验证 |

## 六、课程学习训练流程（后续）

```
Stage 1: WHU-SEN-City (小位移 ≤8px)
  → 训练至收敛，获得 best_stage1.ckpt

Stage 2: 合成中等位移数据 (≤20px, ≤5°, ±5%)
  → 从 best_stage1.ckpt 继续训练
  → 学习率降为 Stage 1 的 1/2

Stage 3: 合成大位移数据 (≤50px, ≤15°, ±10%)
  → 从 best_stage2.ckpt 继续训练
  → 学习率降为 Stage 2 的 1/2
```

每阶段使用 `build_osdataset_warped.py` 生成对应位移量级的训练数据。
