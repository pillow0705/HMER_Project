"""
DenseNet层特征可视化工具
用于随机抽取CROHME图片，可视化DenseNet各层输出
"""
import os
import sys
import random
import pickle
import yaml
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '..', 'CAN_with_mamba'))


def load_config(config_path):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    return config


def load_image_from_png(png_path):
    """从PNG文件加载图片"""
    from PIL import Image

    print(f"Loading image from {png_path}...")

    # 读取PNG图片
    img_pil = Image.open(png_path).convert('L')  # 转换为灰度图
    img = np.array(img_pil)

    print(f"Loaded image shape: {img.shape}")

    # 归一化处理
    if img.max() > 1:
        img = img / 255.0

    # 转换为tensor [1, 1, H, W]
    img_tensor = torch.FloatTensor(img).unsqueeze(0).unsqueeze(0)

    # 提取文件名作为key
    img_key = os.path.basename(png_path)

    return img, img_tensor, img_key


def load_random_image(pkl_path):
    """从pkl文件中随机加载一张图片"""
    print(f"Loading images from {pkl_path}...")
    with open(pkl_path, 'rb') as f:
        images = pickle.load(f)

    # 随机选择一张图片
    keys = list(images.keys())
    random_key = random.choice(keys)
    img = images[random_key]

    print(f"Selected image key: {random_key}, shape: {img.shape}")

    # 归一化处理
    if img.max() > 1:
        img = (255 - img) / 255.0

    # 转换为tensor [1, 1, H, W]
    img_tensor = torch.FloatTensor(img).unsqueeze(0).unsqueeze(0)

    return img, img_tensor, random_key


def build_densenet(params, checkpoint_path=None):
    """构建DenseNet模型，可选加载checkpoint"""
    from models.densenet import DenseNet

    if checkpoint_path and os.path.exists(checkpoint_path):
        # 加载完整checkpoint
        print(f"  - Loading checkpoint from: {checkpoint_path}")
        try:
            # 尝试标准加载
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        except Exception as e1:
            print(f"  - Standard loading failed: {e1}")
            try:
                # 尝试使用pickle加载
                import pickle
                with open(checkpoint_path, 'rb') as f:
                    checkpoint = pickle.load(f)
                print(f"  - Loaded using pickle")
            except Exception as e2:
                print(f"  - Pickle loading also failed: {e2}")
                print(f"  - Checkpoint appears corrupted, using random initialization instead")
                model = DenseNet(params)
                model.eval()
                return model

        # 构建完整CAN模型（包含encoder+decoder）
        from counting_utils import gen_counting_label
        from models.can_mamba import CAN

        # 构建完整模型
        full_model = CAN(params)

        # 加载权重
        full_model.load_state_dict(checkpoint['model'])
        print(f"  - Loaded model from epoch {checkpoint.get('epoch', 'unknown')}")

        # 提取DenseNet encoder
        model = full_model.encoder
        model.eval()
        print(f"  - Extracted DenseNet encoder with trained weights")
    else:
        # 随机初始化
        print(f"  - Building DenseNet with random initialization")
        model = DenseNet(params)
        model.eval()

    return model


class FeatureExtractor:
    """特征提取器，使用hook获取中间层输出"""
    def __init__(self, model):
        self.model = model
        self.features = {}
        self.hooks = []

    def register_hooks(self):
        """注册所有关键层的hook"""
        layers_to_hook = {
            'conv1': self.model.conv1,
            'after_conv1_relu': None,  # 需要特殊处理
            'after_maxpool': None,      # 需要特殊处理
            'dense1': self.model.dense1,
            'trans1': self.model.trans1,
            'dense2': self.model.dense2,
            'trans2': self.model.trans2,
            'dense3': self.model.dense3,
        }

        # 为每个层注册hook
        for name, layer in layers_to_hook.items():
            if layer is not None:
                hook = layer.register_forward_hook(self._get_hook(name))
                self.hooks.append(hook)

    def _get_hook(self, name):
        """生成hook函数"""
        def hook(module, input, output):
            self.features[name] = output.detach()
        return hook

    def extract_features(self, x):
        """提取特征，包括中间激活"""
        self.features = {}

        # Conv1
        out = self.model.conv1(x)
        self.features['conv1_before_relu'] = out.detach()

        # ReLU + MaxPool
        out = torch.relu(out)
        self.features['after_conv1_relu'] = out.detach()

        out = torch.nn.functional.max_pool2d(out, 2, ceil_mode=True)
        self.features['after_maxpool'] = out.detach()

        # Dense1
        out = self.model.dense1(out)
        self.features['dense1'] = out.detach()

        # Trans1
        out = self.model.trans1(out)
        self.features['trans1'] = out.detach()

        # Dense2
        out = self.model.dense2(out)
        self.features['dense2'] = out.detach()

        # Trans2
        out = self.model.trans2(out)
        self.features['trans2'] = out.detach()

        # Dense3
        out = self.model.dense3(out)
        self.features['dense3'] = out.detach()

        return self.features

    def remove_hooks(self):
        """移除所有hook"""
        for hook in self.hooks:
            hook.remove()


def visualize_feature_maps(features, original_img, save_dir, img_key):
    """可视化特征图"""
    os.makedirs(save_dir, exist_ok=True)

    # 定义可视化的层及其显示参数
    layers_to_vis = [
        ('conv1_before_relu', 8, 'Conv1 (Before ReLU)'),
        ('after_conv1_relu', 8, 'After Conv1 + ReLU'),
        ('after_maxpool', 8, 'After MaxPool'),
        ('dense1', 16, 'DenseBlock 1'),
        ('trans1', 16, 'Transition 1'),
        ('dense2', 16, 'DenseBlock 2'),
        ('trans2', 16, 'Transition 2'),
        ('dense3', 24, 'DenseBlock 3 (Final)'),
    ]

    for layer_name, n_channels, title in layers_to_vis:
        if layer_name not in features:
            continue

        feat = features[layer_name][0]  # [C, H, W]
        C, H, W = feat.shape

        # 选择要显示的通道（均匀采样）
        channel_indices = np.linspace(0, C-1, min(n_channels, C), dtype=int)

        # 创建子图
        n_cols = 4
        n_rows = (len(channel_indices) + n_cols - 1) // n_cols

        fig = plt.figure(figsize=(16, 4 * n_rows))
        gs = GridSpec(n_rows + 1, n_cols, height_ratios=[0.3] + [1] * n_rows)

        # 标题
        ax_title = fig.add_subplot(gs[0, :])
        ax_title.text(0.5, 0.5, f'{title}\nShape: {feat.shape} | Channels shown: {len(channel_indices)}/{C}',
                     ha='center', va='center', fontsize=16, fontweight='bold')
        ax_title.axis('off')

        # 绘制特征图
        for i, ch_idx in enumerate(channel_indices):
            row = i // n_cols + 1
            col = i % n_cols
            ax = fig.add_subplot(gs[row, col])

            # 获取特征图并归一化
            feat_map = feat[ch_idx].cpu().numpy()

            # 使用jet colormap
            im = ax.imshow(feat_map, cmap='jet', aspect='auto')
            ax.set_title(f'Ch {ch_idx}', fontsize=10)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        plt.tight_layout()
        save_path = os.path.join(save_dir, f'{layer_name}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {save_path}")

    # 保存原始图片
    plt.figure(figsize=(8, 6))
    plt.imshow(original_img, cmap='gray')
    plt.title(f'Original Image (Key: {img_key})', fontsize=14, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    original_path = os.path.join(save_dir, 'original_image.png')
    plt.savefig(original_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {original_path}")

    # 创建汇总图（每层取一个代表性通道）
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()

    for idx, (layer_name, _, title) in enumerate(layers_to_vis):
        if idx >= len(axes):
            break

        if layer_name not in features:
            continue

        feat = features[layer_name][0]  # [C, H, W]
        # 取中间通道
        mid_channel = feat.shape[0] // 2
        feat_map = feat[mid_channel].cpu().numpy()

        axes[idx].imshow(feat_map, cmap='viridis', aspect='auto')
        axes[idx].set_title(f'{title}\n{feat.shape}', fontsize=12, fontweight='bold')
        axes[idx].axis('off')

    plt.suptitle(f'DenseNet Feature Evolution (Image: {img_key})',
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    summary_path = os.path.join(save_dir, 'summary.png')
    plt.savefig(summary_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved summary: {summary_path}")


def main():
    """主函数"""
    # 配置路径
    config_path = r'C:\Users\21060\Desktop\深度学习大作业\CAN_with_mamba\config.yaml'

    # 加载配置
    config = load_config(config_path)

    # 指定PNG图片路径
    png_path = r'C:\Users\21060\Desktop\深度学习大作业\HMER_Project\results\crohme_samples\sample_5.png'

    # Checkpoint路径 (使用ExpRate最高的模型)
    checkpoint_path = r'C:\Users\21060\Desktop\深度学习大作业\CAN_with_mamba\checkpoints copy\CAN_2026-01-13-23-37_decoder-MambaDecoder\CAN_2026-01-13-23-37_decoder-MambaDecoder_WordRate-0.8384_ExpRate-0.3438_172.pth'

    # 输出目录
    output_dir = r'C:\Users\21060\Desktop\深度学习大作业\HMER_Project\results\densenet_visualization'

    print("=" * 60)
    print("DenseNet Layer Visualization (Trained Model)")
    print("=" * 60)

    # 1. 加载指定图片
    original_img, img_tensor, img_key = load_image_from_png(png_path)
    print(f"\n[Step 1] Loaded image: {img_key}")
    print(f"  - Original shape: {original_img.shape}")
    print(f"  - Tensor shape: {img_tensor.shape}")

    # 2. 构建模型并加载训练权重
    print(f"\n[Step 2] Building DenseNet model with trained weights...")
    model = build_densenet(config, checkpoint_path)
    print(f"  - Model built successfully")

    # 3. 提取特征
    print(f"\n[Step 3] Extracting features from all layers...")
    extractor = FeatureExtractor(model)

    with torch.no_grad():
        features = extractor.extract_features(img_tensor)

    print(f"  - Extracted {len(features)} layer outputs:")
    for name, feat in features.items():
        print(f"    {name}: {feat.shape}")

    # 4. 可视化
    print(f"\n[Step 4] Visualizing feature maps...")
    visualize_feature_maps(features, original_img, output_dir, img_key)

    print("\n" + "=" * 60)
    print(f"Visualization completed!")
    print(f"Results saved to: {output_dir}")
    print("=" * 60)


if __name__ == '__main__':
    # 设置随机种子
    random.seed(42)
    torch.manual_seed(42)
    np.random.seed(42)

    main()
