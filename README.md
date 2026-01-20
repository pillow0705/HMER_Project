# HMER-Mamba: 基于混合 ViT 编码器与 Mamba 解码器的公式识别网络

本平衡项目旨在利用 **Hybrid Vision Transformer** 的全局特征建模能力与 **Mamba (SSM)** 的高效序列建模能力，实现高性能的手写数学公式识别 (HMER)。

## 1. 架构概览

本模型采用了 **Encoder-Decoder** 架构，并进行了针对性的模块升级：

- **Encoder (Hybrid ViT)**: 采用 `vit_tiny_r_s16_p8_224` 背景模型。
  - **ResNet Stem**: 提取图像底层笔画特征，保持局部空间敏感性。
  - **ViT Body**: 通过 Transformer Block 建立长距离像素依赖，捕捉复杂的二维结构信息。
- **Decoder (Mamba)**: 
  - **Mamba SSM**: 替代传统的 GRU/RNN，提供线性时间复杂度的序列建模，显著提升长公式解码效率。
  - **Cross-Attention**: 融合编码器特征与 Coverage 机制，精准定位字符位置。
  - **Counting Guide**: 引入独立的符号计数分支，辅助提升复杂公式的识别准确率。

## 2. 快速开始

### 环境准备
```bash
# 安装基础依赖
pip install torch torchvision timm tqdm tensorboardX

# 安装 Mamba 核心 (需 CUDA 环境)
pip install mamba-ssm
```

### 训练步骤
所有的模型行为（包括切换 Encoder/Decoder）均通过 `config.yaml` 进行控制。

1. **配置参数**: 修改根目录下的 `config.yaml`。
   ```yaml
   encoder:
     net: HybridEncoder # 可选: HybridEncoder, DenseNet
   decoder:
     net: MambaDecoder  # 可选: MambaDecoder, AttDecoder
   ```

2. **启动训练**:
   ```bash
   python train/train_mamba.py --dataset CROHME
   ```

3. **模型推理/测试**:
   ```bash
   # 测试并生成注意力图可视化
   python inference.py --config config.yaml --draw_map
   ```

## 3. 项目架构与脚本说明

### 📂 文件目录结构

```text
HMER_Project/
├── config.yaml               # [核心配置] 控制模型结构(ViT/DenseNet, Mamba/GRU)、超参数、数据路径
├── requirements.txt          # 项目依赖列表
├── report_final_refined.pdf  # 项目结题报告
├── README.md                 # 项目说明文档
│
├── model/                    # [模型定义]
│   ├── can.py                # 模型组装工厂：根据config自动拼接Encoder, Decoder和Counting模块
│   ├── hybrid_encoder.py     # 核心改进：基于timm的Hybrid ViT编码器 (ResNet Stem + Transformer)
│   ├── mamba_decoder.py      # 核心改进：基于Mamba SSM的线性复杂度解码器
│   ├── counting.py           # 计数感知模块：预测符号数量，辅助Attention对齐
│   ├── attention.py          # 传统的Coverage Attention机制实现
│   ├── densenet.py           # Baseline：参考CAN原始论文的DenseNet编码器
│   └── decoder.py            # Baseline：传统的GRU解码器
│
├── train/                    # [训练逻辑]
│   ├── train_mamba.py        # 训练启动脚本：解析配置、初始化环境、启动训练循环
│   └── training.py           # 训练核心函数：定义Train/Valid的一个Epoch迭代逻辑
│
├── utils/                    # [工具函数]
│   ├── dataset.py            # 数据加载器：处理CROHME数据，实现动态Padding和Resize
│   ├── utils.py              # 通用工具：计算WER/ExpRate指标、保存Checkpoint、加载字典
│   └── plot_training_curves.py # 可视化：读取日志绘制训练收敛曲线
│
├── data/                     # [数据仓库] (需包含train_images.pkl, words_dict.txt等)
└── results/                  # [输出目录] 存放训练日志、模型权重、可视化结果
```

### 核心脚本功能

1.  **`config.yaml`**:
    *   **作用**: 项目的"控制台"。
    *   **关键参数**:
        *   `encoder/net`: 修改为 `HybridEncoder` 可启用 ViT，修改为 `DenseNet` 可回退到 Baseline。
        *   `decoder/net`: 修改为 `MambaDecoder` 可启用 Mamba，修改为 `AttDecoder` 可回退到 GRU。
        *   `mamba_*`: 控制 Mamba 层的 `d_state`, `d_conv` 等核心超参。

2.  **`model/can.py`**:
    *   **作用**: 定义了 `CAN` 类。它不包含具体的层实现，而是负责像积木一样，根据传入的 `config` 实例化对应的 Encoder (ViT/DenseNet) 和 Decoder (Mamba/GRU)，并将它们连接起来。

3.  **`model/hybrid_encoder.py`**:
    *   **作用**: 实现了改进的编码器。利用 `timm` 库加载 `vit_tiny` 预训练权重，并冻结其 Conv Stem 部分，只训练 Transformer Layers，用于提取图像的全局语义特征。

4.  **`model/mamba_decoder.py`**:
    *   **作用**: 实现了改进的解码器。使用 `mamba_ssm` 库构建序列模型，替代了传统的 `nn.GRU`。它负责接收图像特征和上一个 token，预测下一个 token 的概率分布。

5.  **`train/train_mamba.py`**:
    *   **作用**: 训练的主程序。
    *   **流程**:
        1. 读取 `config.yaml`。
        2. 构建 `HMERDataset` 和 `DataLoader`。
        3. 初始化模型、优化器 (Adadelta) 和 学习率调度器。
        4. 循环调用 `training.py` 中的 `train` 和 `validation` 函数进行迭代。
        5. 定期保存模型权重到 `checkpoints/` 文件夹。
