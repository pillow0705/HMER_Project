"""
提取训练log中的关键指标数据
"""
import re
import json

def extract_vit_metrics(log_file):
    """从VIT training.log提取训练指标"""
    epochs = []
    losses = []
    word_scores = []
    exp_rates = []

    with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            # 匹配 "Epoch: 1 loss: 10.1234 word score: 0.5123 ExpRate: 0.0123"
            match = re.search(r'Epoch:\s*(\d+)\s+loss:\s*([\d.]+)\s+word score:\s*([\d.]+)\s+ExpRate:\s*([\d.]+)', line)
            if match:
                epoch = int(match.group(1))
                loss = float(match.group(2))
                word_score = float(match.group(3))
                exp_rate = float(match.group(4))

                epochs.append(epoch)
                losses.append(loss)
                word_scores.append(word_score)
                exp_rates.append(exp_rate)

    return {
        'epochs': epochs,
        'loss': losses,
        'word_score': word_scores,
        'exp_rate': exp_rates
    }

def extract_mamba_metrics_from_models(model_dir):
    """从Mamba模型文件名提取指标"""
    import os
    from pathlib import Path

    epochs = []
    word_rates = []
    exp_rates = []

    # 遍历模型文件
    for filename in os.listdir(model_dir):
        if filename.endswith('.pth'):
            # 匹配 "CAN_*_WordRate-0.8384_ExpRate-0.3438_172.pth"
            match = re.search(r'WordRate-([\d.]+)_ExpRate-([\d.]+)_(\d+)\.pth', filename)
            if match:
                word_rate = float(match.group(1))
                exp_rate = float(match.group(2))
                epoch = int(match.group(3))

                epochs.append(epoch)
                word_rates.append(word_rate)
                exp_rates.append(exp_rate)

    # 按epoch排序
    sorted_data = sorted(zip(epochs, word_rates, exp_rates))
    epochs, word_rates, exp_rates = zip(*sorted_data) if sorted_data else ([], [], [])

    return {
        'epochs': list(epochs),
        'word_rate': list(word_rates),
        'exp_rate': list(exp_rates)
    }

if __name__ == '__main__':
    import sys

    print("提取VIT训练数据...")
    vit_log = r"C:\Users\21060\Desktop\深度学习大作业\CAN_with_VIT\training.log"
    vit_data = extract_vit_metrics(vit_log)
    print(f"VIT: 提取了 {len(vit_data['epochs'])} 个epoch的数据")

    # 保存VIT数据
    with open('vit_training_metrics.json', 'w') as f:
        json.dump(vit_data, f, indent=2)
    print("VIT数据已保存到 vit_training_metrics.json")

    print("\n提取Mamba训练数据...")
    mamba_model_dir = r"C:\Users\21060\Desktop\深度学习大作业\CAN_with_mamba\log\CAN_2026-01-13-23-37_decoder-MambaDecoder"
    mamba_data = extract_mamba_metrics_from_models(mamba_model_dir)
    print(f"Mamba: 提取了 {len(mamba_data['epochs'])} 个checkpoint的数据")

    # 保存Mamba数据
    with open('mamba_training_metrics.json', 'w') as f:
        json.dump(mamba_data, f, indent=2)
    print("Mamba数据已保存到 mamba_training_metrics.json")

    # 打印关键指标
    print("\n=== VIT最终结果 ===")
    if vit_data['epochs']:
        print(f"Epoch: {vit_data['epochs'][-1]}")
        print(f"Loss: {vit_data['loss'][-1]:.4f}")
        print(f"Word Score: {vit_data['word_score'][-1]:.4f}")
        print(f"ExpRate: {vit_data['exp_rate'][-1]:.4f}")

    print("\n=== Mamba最佳结果 ===")
    if mamba_data['exp_rate']:
        best_idx = mamba_data['exp_rate'].index(max(mamba_data['exp_rate']))
        print(f"Epoch: {mamba_data['epochs'][best_idx]}")
        print(f"Word Rate: {mamba_data['word_rate'][best_idx]:.4f}")
        print(f"ExpRate: {mamba_data['exp_rate'][best_idx]:.4f}")
