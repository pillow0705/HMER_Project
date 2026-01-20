# DenseNet层可视化工具使用说明

## 功能
随机抽取CROHME数据集中的一张图片，通过DenseNet的每一层，保存并可视化所有中间层的特征图。

## 文件说明
- `visualize_densenet_layers.py`: 主脚本
- `visualize_densenet.bat`: Windows快捷启动脚本

## 快速使用

### 方式1：双击运行（最简单）
```
直接双击 visualize_densenet.bat
```

### 方式2：命令行运行
```bash
cd C:\Users\21060\Desktop\深度学习大作业\HMER_Project\utils
python visualize_densenet_layers.py
```

## 输出结果

运行后会在 `HMER_Project/results/densenet_visualization/` 目录下生成：

### 1. 原始图片
- `original_image.png`: 随机选择的CROHME图片

### 2. 各层详细特征图
- `conv1_before_relu.png`: Conv1层输出（激活前）
- `after_conv1_relu.png`: Conv1 + ReLU后
- `after_maxpool.png`: MaxPool后
- `dense1.png`: DenseBlock1输出（16个通道采样）
- `trans1.png`: Transition1输出
- `dense2.png`: DenseBlock2输出（16个通道采样）
- `trans2.png`: Transition2输出
- `dense3.png`: DenseBlock3最终输出（24个通道采样）

### 3. 汇总图
- `summary.png`: 所有层的特征演化汇总图（每层一个代表性通道）

## 可视化层说明

| 层名称 | 输出形状 | 说明 |
|--------|---------|------|
| conv1_before_relu | [1, 48, H/2, W/2] | 初始7×7卷积 |
| after_conv1_relu | [1, 48, H/2, W/2] | ReLU激活后 |
| after_maxpool | [1, 48, H/4, W/4] | 2×2最大池化后 |
| dense1 | [1, 432, H/4, W/4] | DenseBlock1 (16层) |
| trans1 | [1, 216, H/8, W/8] | Transition1 压缩+池化 |
| dense2 | [1, 600, H/8, W/8] | DenseBlock2 (16层) |
| trans2 | [1, 300, H/16, W/16] | Transition2 压缩+池化 |
| dense3 | [1, 684, H/16, W/16] | DenseBlock3 最终输出 |

## 代码特点

### 不修改原有架构
- 导入现有的 `models.densenet` 模块
- 使用Hook机制提取特征，不改变模型定义
- 独立脚本，放在utils目录

### 核心实现
```python
# 1. 加载随机图片
original_img, img_tensor, img_key = load_random_image(pkl_path)

# 2. 构建模型
model = build_densenet(config)

# 3. 提取特征（使用自定义forward）
extractor = FeatureExtractor(model)
features = extractor.extract_features(img_tensor)

# 4. 可视化
visualize_feature_maps(features, original_img, output_dir, img_key)
```

## 自定义修改

### 更改图片数量
修改 `main()` 函数中的代码，添加循环：
```python
# 可视化5张图片
for i in range(5):
    original_img, img_tensor, img_key = load_random_image(pkl_path)
    # ... 后续处理
```

### 更改输出目录
修改 `main()` 函数中的：
```python
output_dir = r'你的输出目录'
```

### 更改显示通道数
修改 `visualize_feature_maps()` 中的 `layers_to_vis`：
```python
('dense1', 32, 'DenseBlock 1'),  # 从16改成32
```

## 依赖包
```
torch
numpy
matplotlib
PyYAML
```

## 常见问题

**Q: 找不到模块？**
A: 确保在 `HMER_Project/utils` 目录下运行，脚本会自动添加路径

**Q: 内存不足？**
A: 减少可视化的通道数，修改 `layers_to_vis` 中的数字

**Q: 想可视化特定图片？**
A: 修改 `load_random_image()` 函数，指定 `random_key` 而不是随机选择

## 示例输出

每层会生成一个PNG文件，包含：
- 多个通道的特征图（jet colormap）
- 每个通道的值域范围（colorbar）
- 层名称和形状信息

汇总图展示整个网络的特征演化过程，方便理解DenseNet如何逐步提取高级特征。
