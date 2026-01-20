import json
import matplotlib.pyplot as plt
import numpy as np
import os

# 科学绘图样式设置
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 12
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
plt.rcParams['xtick.major.size'] = 5
plt.rcParams['ytick.major.size'] = 5

def plot_mamba_scientific_v5():
    """Final Version: Save directly to docs/Architecture"""
    
    # 路径处理 - 读取
    base_dir = r'C:\Users\21060\Desktop\深度学习大作业\HMER_Project'
    json_path = os.path.join(base_dir, 'utils', 'mamba_training_metrics.json')
    
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    epochs = np.array(data['epochs'])
    word_rate = np.array(data['word_rate'])
    exp_rate = np.array(data['exp_rate'])
    
    fig, ax1 = plt.subplots(figsize=(9, 6))
    
    # 配色方案
    color_wr = '#0055A4' # Royal Blue (WordRate)
    color_er = '#C62828' # Crimson Red (ExpRate)
    
    # === 左轴: Word Rate ===
    ln1 = ax1.plot(epochs, word_rate, color=color_wr, linewidth=2.5, label='Word Accuracy')
    ax1.set_xlabel('Epochs', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Word Accuracy', color=color_wr, fontsize=13, fontweight='bold')
    ax1.tick_params(axis='y', labelcolor=color_wr)
    ax1.set_ylim(0, 1.1) 
    ax1.grid(True, linestyle=':', alpha=0.4, color='gray')

    # === 右轴: Exp Rate ===
    ax2 = ax1.twinx()
    ln2 = ax2.plot(epochs, exp_rate, color=color_er, linewidth=2.5, label='Expression Accuracy')
    ax2.set_ylabel('Expression Accuracy', color=color_er, fontsize=13, fontweight='bold')
    ax2.tick_params(axis='y', labelcolor=color_er)
    ax2.set_ylim(0, 0.6)

    # === 标记点 (Sampling) ===
    marker_space = 20
    ax1.scatter(epochs[::marker_space], word_rate[::marker_space], color=color_wr, marker='o', s=40, edgecolors='white', zorder=4)
    ax2.scatter(epochs[::marker_space], exp_rate[::marker_space], color=color_er, marker='s', s=40, edgecolors='white', zorder=4)

    # === 标注最终值 ===
    ax1.annotate(f'Final: {word_rate[-1]:.2%}', xy=(epochs[-1], word_rate[-1]), xytext=(epochs[-1]-45, word_rate[-1]+0.08),
                 arrowprops=dict(arrowstyle='->', color=color_wr, lw=1.5, connectionstyle="arc3,rad=.2"),
                 fontsize=11, color=color_wr, fontweight='bold', ha='center')
                 
    ax2.annotate(f'Final: {exp_rate[-1]:.2%}', xy=(epochs[-1], exp_rate[-1]), xytext=(epochs[-1]-45, exp_rate[-1]-0.1),
                 arrowprops=dict(arrowstyle='->', color=color_er, lw=1.5, connectionstyle="arc3,rad=-.2"),
                 fontsize=11, color=color_er, fontweight='bold', ha='center')

    # === 图例 ===
    lns = ln1 + ln2
    labs = [l.get_label() for l in lns]
    ax1.legend(lns, labs, loc='center right', frameon=True, fontsize=11, edgecolor='#cccccc')
    
    plt.title('Training Convergence of Hybrid-Mamba', fontsize=16, fontweight='bold', pad=15)
    
    # 保存图像到 docs/Architecture，方便 LaTeX 引用
    output_dir = os.path.join(base_dir, 'docs', 'Architecture')
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, 'mamba_training_scientific.png')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Scientific plot saved to: {save_path}")

if __name__ == '__main__':
    plot_mamba_scientific_v5()