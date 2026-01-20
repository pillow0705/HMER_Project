"""
提取CROHME数据集样本图片用于PPT展示
"""
import os
import pickle
import numpy as np
from PIL import Image

def extract_samples(pkl_path, label_path, output_dir, num_samples=6):
    """
    从CROHME数据集中提取样本图片

    Args:
        pkl_path: images.pkl文件路径
        label_path: labels.txt文件路径
        output_dir: 输出目录
        num_samples: 提取样本数量
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 加载图片数据
    print(f"Loading images from {pkl_path}...")
    with open(pkl_path, 'rb') as f:
        images = pickle.load(f)

    # 加载标签数据
    print(f"Loading labels from {label_path}...")
    with open(label_path, 'r', encoding='utf-8') as f:
        labels = f.readlines()

    print(f"Total samples: {len(images)}")

    # 获取图片的键（可能是字符串或整数）
    img_keys = list(images.keys())

    # 选择不同长度的样本（简单、中等、复杂）
    key_label_pairs = []

    # 简单样本（标签长度<20）
    simple = [(img_keys[i], labels[i]) for i in range(min(len(img_keys), len(labels)))
              if len(labels[i].strip().split()) < 20]
    if simple:
        key_label_pairs.extend(simple[:2])

    # 中等样本（20<=长度<40）
    medium = [(img_keys[i], labels[i]) for i in range(min(len(img_keys), len(labels)))
              if 20 <= len(labels[i].strip().split()) < 40]
    if medium:
        key_label_pairs.extend(medium[:2])

    # 复杂样本（长度>=40）
    complex_samples = [(img_keys[i], labels[i]) for i in range(min(len(img_keys), len(labels)))
                       if len(labels[i].strip().split()) >= 40]
    if complex_samples:
        key_label_pairs.extend(complex_samples[:2])

    # 如果不够，随机选择
    if len(key_label_pairs) < num_samples:
        remaining = [(img_keys[i], labels[i]) for i in range(min(len(img_keys), len(labels)))
                     if (img_keys[i], labels[i]) not in key_label_pairs]
        key_label_pairs.extend(remaining[:num_samples - len(key_label_pairs)])

    key_label_pairs = key_label_pairs[:num_samples]

    # 保存样本图片和标签
    for idx, (key, label_text) in enumerate(key_label_pairs):
        img_array = images[key]
        label = label_text.strip()

        # 归一化处理（如果需要）
        if img_array.max() > 1:
            img_array = (255 - img_array) / 255.0

        # 转换为PIL图像
        img_pil = Image.fromarray((img_array * 255).astype(np.uint8))

        # 保存图片
        img_path = os.path.join(output_dir, f'sample_{idx+1}.png')
        img_pil.save(img_path)
        print(f"Saved: {img_path} (shape={img_array.shape}, label_len={len(label.split())})")

        # 保存对应的LaTeX标签
        label_path_out = os.path.join(output_dir, f'sample_{idx+1}_label.txt')
        with open(label_path_out, 'w', encoding='utf-8') as f:
            f.write(label)

if __name__ == '__main__':
    # 数据集路径
    base_path = r'C:\Users\21060\Desktop\深度学习大作业\CAN\datasets\CROHME'

    # 使用训练集提取样本
    pkl_path = os.path.join(base_path, 'train_images.pkl')
    label_path = os.path.join(base_path, 'train_labels.txt')

    # 输出目录
    output_dir = r'C:\Users\21060\Desktop\深度学习大作业\HMER_Project\results\crohme_samples'

    # 提取样本
    extract_samples(pkl_path, label_path, output_dir, num_samples=6)

    print(f"\nSamples saved to: {output_dir}")
