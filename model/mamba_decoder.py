"""
CAN架构模块：序列解码器（LaTeX生成）
=============================================================
【模块位置】
在主模型CAN中，作为主要解码分支，接收编码器特征和计数信息。
位置：CAN -> Decoder（序列解码器）
数据流：CNN特征 + 计数信息 -> Decoder (GRU/Mamba + Attention) -> LaTeX序列

本模块实现了从CNN特征生成LaTeX序列的序列解码器。提供了两种解码器变体：

1. AttDecoder（原始GRU版本）：
   - 基于GRU的循环解码器，带覆盖率注意力
   - 组合：GRU隐藏状态 + 词嵌入 + 注意力上下文 + 计数信息

2. MambaDecoder（基于Mamba，实验性）：
   - 用Mamba SSM（状态空间模型）替代GRU
   - 更高效的序列建模，线性复杂度
   - 保留对CNN特征的交叉注意力（混合架构）

两种解码器都使用：
- 位置编码（PositionEmbeddingSine）提供空间信息
- 基于覆盖率的注意力机制
- 来自计数解码器的计数感知上下文
"""

import torch
import torch.nn as nn
from models.attention import Attention  #所以这也是一个整合 decoder整合了attention
import math
import numpy as np
from counting_utils import gen_counting_label


class PositionEmbeddingSine(nn.Module):
    """
    This is a more standard version of the position embedding, very similar to the one
    used by the Attention is all you need paper, generalized to work on images.
    """
    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, x, mask):
        y_embed = mask.cumsum(1, dtype=torch.float32)
        x_embed = mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale
        
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos


class AttDecoder(nn.Module):
    def __init__(self, params):
        super(AttDecoder, self).__init__()
        self.params = params
        self.input_size = params['decoder']['input_size']
        self.hidden_size = params['decoder']['hidden_size']
        self.out_channel = params['encoder']['out_channel']
        self.attention_dim = params['attention']['attention_dim']
        self.dropout_prob = params['dropout']
        self.device = params['device']
        self.word_num = params['word_num']
        self.counting_num = params['counting_decoder']['out_channel']

        """经过cnn后 长宽与原始尺寸比缩小的比例"""
        self.ratio = params['densenet']['ratio']

        # init hidden state
        self.init_weight = nn.Linear(self.out_channel, self.hidden_size)
        # word embedding
        self.embedding = nn.Embedding(self.word_num, self.input_size)
        # word gru
        self.word_input_gru = nn.GRUCell(self.input_size, self.hidden_size)
        # attention
        self.word_attention = Attention(params)
        self.encoder_feature_conv = nn.Conv2d(self.out_channel, self.attention_dim,
                                              kernel_size=params['attention']['word_conv_kernel'],
                                              padding=params['attention']['word_conv_kernel']//2)

        self.word_state_weight = nn.Linear(self.hidden_size, self.hidden_size)
        self.word_embedding_weight = nn.Linear(self.input_size, self.hidden_size)
        self.word_context_weight = nn.Linear(self.out_channel, self.hidden_size)
        self.counting_context_weight = nn.Linear(self.counting_num, self.hidden_size)
        self.word_convert = nn.Linear(self.hidden_size, self.word_num)

        if params['dropout']:
            self.dropout = nn.Dropout(params['dropout_ratio'])

    def forward(self, cnn_features, labels, counting_preds, images_mask, labels_mask, is_train=True):
        batch_size, num_steps = labels.shape
        height, width = cnn_features.shape[2:]
        word_probs = torch.zeros((batch_size, num_steps, self.word_num)).to(device=self.device)
        images_mask = images_mask[:, :, ::self.ratio, ::self.ratio]

        word_alpha_sum = torch.zeros((batch_size, 1, height, width)).to(device=self.device)
        word_alphas = torch.zeros((batch_size, num_steps, height, width)).to(device=self.device)
        hidden = self.init_hidden(cnn_features, images_mask)
        counting_context_weighted = self.counting_context_weight(counting_preds)

        cnn_features_trans = self.encoder_feature_conv(cnn_features)
        position_embedding = PositionEmbeddingSine(256, normalize=True)
        pos = position_embedding(cnn_features_trans, images_mask[:,0,:,:])
        cnn_features_trans = cnn_features_trans + pos

        if is_train:
            for i in range(num_steps):
                word_embedding = self.embedding(labels[:, i-1]) if i else self.embedding(torch.ones([batch_size]).long().to(self.device))
                hidden = self.word_input_gru(word_embedding, hidden)
                word_context_vec, word_alpha, word_alpha_sum = self.word_attention(cnn_features, cnn_features_trans, hidden,
                                                                                   word_alpha_sum, images_mask)
                                                                                   
                current_state = self.word_state_weight(hidden)
                word_weighted_embedding = self.word_embedding_weight(word_embedding)
                word_context_weighted = self.word_context_weight(word_context_vec)

                if self.params['dropout']:
                    word_out_state = self.dropout(current_state + word_weighted_embedding + word_context_weighted + counting_context_weighted)
                else:
                    word_out_state = current_state + word_weighted_embedding + word_context_weighted + counting_context_weighted

                word_prob = self.word_convert(word_out_state)
                word_probs[:, i] = word_prob
                word_alphas[:, i] = word_alpha
        else:
            word_embedding = self.embedding(torch.ones([batch_size]).long().to(device=self.device))
            for i in range(num_steps):
                hidden = self.word_input_gru(word_embedding, hidden)
                word_context_vec, word_alpha, word_alpha_sum = self.word_attention(cnn_features, cnn_features_trans, hidden,
                                                                                   word_alpha_sum, images_mask)

                current_state = self.word_state_weight(hidden)
                word_weighted_embedding = self.word_embedding_weight(word_embedding)
                word_context_weighted = self.word_context_weight(word_context_vec)

                if self.params['dropout']:
                    word_out_state = self.dropout(current_state + word_weighted_embedding + word_context_weighted + counting_context_weighted)
                else:
                    word_out_state = current_state + word_weighted_embedding + word_context_weighted + counting_context_weighted

                word_prob = self.word_convert(word_out_state)
                _, word = word_prob.max(1)
                word_embedding = self.embedding(word)
                word_probs[:, i] = word_prob
                word_alphas[:, i] = word_alpha
        return word_probs, word_alphas

    def init_hidden(self, features, feature_mask):
        average = (features * feature_mask).sum(-1).sum(-1) / feature_mask.sum(-1).sum(-1)
        average = self.init_weight(average)
        return torch.tanh(average)


class MambaDecoder(nn.Module):
    """
    Mamba-based Decoder for Handwritten Mathematical Expression Recognition

    Architecture: CNN Features -> Feature Adapter -> Mamba Backbone + Cross-Attention -> LaTeX Sequence

    Key components:
    1. Feature Adapter: Converts [B, C, H, W] -> [B, H*W, D_model]
    2. Prefix Initialization: GAP of CNN features -> first token for Mamba
    3. Mamba Backbone: Replaces GRU with Mamba SSM
    4. Cross-Attention: Preserved from original CAN (Hybrid Architecture)
    5. Output Projection: Mamba output + Context -> Word probabilities
    """
    def __init__(self, params):
        super(MambaDecoder, self).__init__()
        self.params = params
        self.input_size = params['decoder']['input_size']
        self.hidden_size = params['decoder']['hidden_size']
        self.out_channel = params['encoder']['out_channel']
        self.attention_dim = params['attention']['attention_dim']
        self.dropout_prob = params['dropout']
        self.device = params['device']
        self.word_num = params['word_num']
        self.counting_num = params['counting_decoder']['out_channel']
        self.ratio = params['densenet']['ratio']

        # Mamba configuration
        self.d_model = self.hidden_size  # 256
        self.d_state = params['decoder'].get('mamba_d_state', 16)  # SSM state dimension
        self.d_conv = params['decoder'].get('mamba_d_conv', 4)     # Conv kernel size in Mamba
        self.expand = params['decoder'].get('mamba_expand', 2)     # Expansion factor

        # ===== Component 1: Feature Adapter =====
        # Converts CNN features [B, C, H, W] -> [B, H*W, D_model]
        self.feature_adapter = nn.Sequential(
            nn.Linear(self.out_channel, self.d_model),
            nn.LayerNorm(self.d_model)
        )

        # ===== Component 2: Prefix Initialization =====
        # Global Average Pooling -> Linear Projection for prefix token
        self.prefix_projection = nn.Linear(self.out_channel, self.d_model)

        # ===== Component 3: Word Embedding =====
        self.embedding = nn.Embedding(self.word_num, self.input_size)
        self.embedding_projection = nn.Linear(self.input_size, self.d_model)

        # ===== Component 4: Mamba Backbone =====
        # Import Mamba here to allow lazy loading
        try:
            from mamba_ssm import Mamba
            self.mamba = Mamba(
                d_model=self.d_model,      # Model dimension
                d_state=self.d_state,      # SSM state dimension
                d_conv=self.d_conv,        # Conv kernel size
                expand=self.expand,        # Expansion factor
            )
        except ImportError:
            raise ImportError(
                "mamba_ssm not installed. Please install it with:\n"
                "conda activate pg-ve-moe\n"
                "pip install mamba-ssm"
            )

        # ===== Component 5: Cross-Attention (Preserved from CAN) =====
        self.word_attention = Attention(params)
        self.encoder_feature_conv = nn.Conv2d(
            self.out_channel,
            self.attention_dim,
            kernel_size=params['attention']['word_conv_kernel'],
            padding=params['attention']['word_conv_kernel']//2
        )

        # ===== Component 6: Output Projection =====
        # Combine Mamba output + Context vector -> Word probabilities
        self.mamba_state_weight = nn.Linear(self.d_model, self.hidden_size)
        self.word_embedding_weight = nn.Linear(self.d_model, self.hidden_size)
        self.word_context_weight = nn.Linear(self.out_channel, self.hidden_size)
        self.counting_context_weight = nn.Linear(self.counting_num, self.hidden_size)
        self.word_convert = nn.Linear(self.hidden_size, self.word_num)

        if params['dropout']:
            self.dropout = nn.Dropout(params['dropout_ratio'])

    def forward(self, cnn_features, labels, counting_preds, images_mask, labels_mask, is_train=True):
        """
        Forward pass of Mamba Decoder

        Args:
            cnn_features: [B, C, H, W] - CNN features from DenseNet
            labels: [B, L] - Target label sequences
            counting_preds: [B, counting_num] - Symbol counting predictions
            images_mask: [B, 1, orig_H, orig_W] - Image mask
            labels_mask: Label mask
            is_train: Training mode flag

        Returns:
            word_probs: [B, L, word_num] - Word probability distributions
            word_alphas: [B, L, H, W] - Attention maps
        """
        batch_size, num_steps = labels.shape
        B, C, H, W = cnn_features.shape

        # Initialize outputs
        word_probs = torch.zeros((batch_size, num_steps, self.word_num)).to(device=self.device)
        word_alphas = torch.zeros((batch_size, num_steps, H, W)).to(device=self.device)
        word_alpha_sum = torch.zeros((batch_size, 1, H, W)).to(device=self.device)

        # Adjust mask to match CNN feature resolution
        images_mask = images_mask[:, :, ::self.ratio, ::self.ratio]  # [B, 1, H, W]

        # ===== Step 1: Feature Adapter =====
        # Transform: [B, C, H, W] -> [B, H*W, C] -> [B, H*W, D_model]
        cnn_features_flat = cnn_features.flatten(2).permute(0, 2, 1)  # [B, H*W, C]
        image_seq = self.feature_adapter(cnn_features_flat)  # [B, H*W, D_model]

        # ===== Step 2: Prefix Initialization =====
        # Global Average Pooling: [B, C, H, W] -> [B, C]
        global_img_feature = (cnn_features * images_mask).sum(-1).sum(-1) / images_mask.sum(-1).sum(-1)
        # Project to D_model: [B, C] -> [B, D_model]
        prefix_token = self.prefix_projection(global_img_feature).unsqueeze(1)  # [B, 1, D_model]

        # ===== Prepare CNN features for attention =====
        cnn_features_trans = self.encoder_feature_conv(cnn_features)  # [B, attention_dim, H, W]
        position_embedding = PositionEmbeddingSine(256, normalize=True)
        pos = position_embedding(cnn_features_trans, images_mask[:, 0, :, :])
        cnn_features_trans = cnn_features_trans + pos

        # ===== Prepare counting context (used in final prediction) =====
        counting_context_weighted = self.counting_context_weight(counting_preds)  # [B, hidden_size]

        # ===== Training Mode: Teacher Forcing =====
        if is_train:
            # Embed all labels at once
            # labels: [B, L], shift right: prepend <START> token (id=1)
            label_input = torch.cat([
                torch.ones((batch_size, 1), dtype=torch.long, device=self.device),
                labels[:, :-1]
            ], dim=1)  # [B, L]

            # Word embeddings: [B, L, input_size]
            word_embeddings = self.embedding(label_input)
            # Project to D_model: [B, L, D_model]
            word_embeddings_proj = self.embedding_projection(word_embeddings)

            # ===== Step 3: Concat Prefix + Text Embeddings =====
            # input_seq: [B, 1+L, D_model]
            input_seq = torch.cat([prefix_token, word_embeddings_proj], dim=1)

            # ===== Step 4: Mamba Forward Pass =====
            # Mamba processes the entire sequence at once (like Transformer)
            mamba_out = self.mamba(input_seq)  # [B, 1+L, D_model]

            # Extract sequence outputs (skip prefix token)
            mamba_seq_out = mamba_out[:, 1:, :]  # [B, L, D_model]

            # ===== Step 5: Cross-Attention for each time step =====
            for i in range(num_steps):
                # Use Mamba output at step i as query for attention
                mamba_hidden = mamba_seq_out[:, i, :]  # [B, D_model]

                # Compute attention context vector
                word_context_vec, word_alpha, word_alpha_sum = self.word_attention(
                    cnn_features,
                    cnn_features_trans,
                    mamba_hidden,
                    word_alpha_sum,
                    images_mask
                )  # word_context_vec: [B, C], word_alpha: [B, H, W]

                # ===== Step 6: Final Prediction =====
                # Combine: Mamba state + Word embedding + Context + Counting
                current_state = self.mamba_state_weight(mamba_hidden)  # [B, hidden_size]
                word_weighted_embedding = self.word_embedding_weight(word_embeddings_proj[:, i, :])
                word_context_weighted = self.word_context_weight(word_context_vec)

                if self.params['dropout']:
                    word_out_state = self.dropout(
                        current_state + word_weighted_embedding +
                        word_context_weighted + counting_context_weighted
                    )
                else:
                    word_out_state = (
                        current_state + word_weighted_embedding +
                        word_context_weighted + counting_context_weighted
                    )

                word_prob = self.word_convert(word_out_state)  # [B, word_num]
                word_probs[:, i] = word_prob
                word_alphas[:, i] = word_alpha

        # ===== Inference Mode: Autoregressive Decoding =====
        else:
            # Start with <START> token
            word_embedding = self.embedding(torch.ones([batch_size], dtype=torch.long, device=self.device))
            word_embedding_proj = self.embedding_projection(word_embedding).unsqueeze(1)  # [B, 1, D_model]

            # Initialize: input_seq starts with prefix + first embedding
            input_seq = torch.cat([prefix_token, word_embedding_proj], dim=1)  # [B, 2, D_model]

            for i in range(num_steps):
                # ===== Step 4: Mamba Forward (process current sequence) =====
                mamba_out = self.mamba(input_seq)  # [B, seq_len, D_model]

                # Get the last output (current time step)
                mamba_hidden = mamba_out[:, -1, :]  # [B, D_model]

                # ===== Step 5: Cross-Attention =====
                word_context_vec, word_alpha, word_alpha_sum = self.word_attention(
                    cnn_features,
                    cnn_features_trans,
                    mamba_hidden,
                    word_alpha_sum,
                    images_mask
                )

                # ===== Step 6: Final Prediction =====
                current_state = self.mamba_state_weight(mamba_hidden)
                word_weighted_embedding = self.word_embedding_weight(input_seq[:, -1, :])
                word_context_weighted = self.word_context_weight(word_context_vec)

                if self.params['dropout']:
                    word_out_state = self.dropout(
                        current_state + word_weighted_embedding +
                        word_context_weighted + counting_context_weighted
                    )
                else:
                    word_out_state = (
                        current_state + word_weighted_embedding +
                        word_context_weighted + counting_context_weighted
                    )

                word_prob = self.word_convert(word_out_state)  # [B, word_num]
                _, word = word_prob.max(1)  # [B]

                # Update for next step
                word_embedding = self.embedding(word)
                word_embedding_proj = self.embedding_projection(word_embedding).unsqueeze(1)  # [B, 1, D_model]

                # Append to sequence for next iteration
                input_seq = torch.cat([input_seq, word_embedding_proj], dim=1)  # [B, seq_len+1, D_model]

                word_probs[:, i] = word_prob
                word_alphas[:, i] = word_alpha

        return word_probs, word_alphas
