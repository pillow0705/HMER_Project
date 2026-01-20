"""
CAN 主模型 - 使用 Hybrid Encoder (ResNet Stem + ViT Body)
Based on CAN Hybrid Upgrade Guide
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import models
from models.hybrid_encoder import HybridEncoder
from models.counting import CountingDecoder as counting_decoder
from counting_utils import gen_counting_label


class CAN(nn.Module):
    def __init__(self, params=None):
        super(CAN, self).__init__()
        self.params = params
        self.use_label_mask = params['use_label_mask']

        # ===== Encoder Selection =====
        encoder_net = params['encoder'].get('net', 'DenseNet')
        print(f"Using Encoder: {encoder_net}")

        if encoder_net == 'DenseNet':
            from models.densenet import DenseNet
            self.encoder = DenseNet(params=self.params)
            self.ratio = self.encoder.ratio if hasattr(self.encoder, 'ratio') else params['densenet']['ratio']
        elif encoder_net == 'HybridEncoder':
            from models.hybrid_encoder import HybridEncoder
            self.encoder = HybridEncoder(params=self.params)
            # Hybrid model backbone (vit_tiny_r_s16_p8_224) stride=16
            self.ratio = params.get('ratio', 16)
        else:
            raise ValueError(f"Unknown encoder net: {encoder_net}")

        # Update params for decoder use if needed
        if 'ratio' not in params:
            params['ratio'] = self.ratio

        # ===== Counting Decoder =====
        self.in_channel = params['counting_decoder']['in_channel']
        self.out_channel = params['counting_decoder']['out_channel']
        self.counting_decoder1 = counting_decoder(self.in_channel, self.out_channel, 3)
        self.counting_decoder2 = counting_decoder(self.in_channel, self.out_channel, 5)

        # ===== Sequence Decoder =====
        self.decoder = getattr(models, params['decoder']['net'])(params=self.params)

        # ===== Loss Functions =====
        self.cross = nn.CrossEntropyLoss(reduction='none') if self.use_label_mask else nn.CrossEntropyLoss()
        self.counting_loss = nn.SmoothL1Loss(reduction='mean')

        print(f"编码器下采样比例: {self.ratio}")

    def forward(self, images, images_mask, labels, labels_mask, is_train=True):
        # Encoder
        cnn_features = self.encoder(images)

        # Mask 下采样 (使用插值以保证尺寸严格匹配)
        # counting_mask = images_mask[:, :, ::self.ratio, ::self.ratio] # 旧的切片方式容易由 floor/ceil 误差导致不匹配
        counting_mask = F.interpolate(images_mask, size=cnn_features.shape[2:], mode='nearest')
        
        counting_labels = gen_counting_label(labels, self.out_channel, True)

        # Counting Decoder
        counting_preds1, _ = self.counting_decoder1(cnn_features, counting_mask)
        counting_preds2, _ = self.counting_decoder2(cnn_features, counting_mask)
        counting_preds = (counting_preds1 + counting_preds2) / 2
        counting_loss = self.counting_loss(counting_preds1, counting_labels) + \
                        self.counting_loss(counting_preds2, counting_labels) + \
                        self.counting_loss(counting_preds, counting_labels)

        # Sequence Decoder
        # 注意: Decoder 内部可能也会对 images_mask 进行处理，最好传入已经对齐的 mask 或者让 Decoder 也使用插值
        # 这里为了兼容性，我们暂时传入原始 mask，去修改 Decoder 内部逻辑
        word_probs, word_alphas = self.decoder(cnn_features, labels, counting_preds,
                                                images_mask, labels_mask, is_train=is_train)

        # Loss
        word_loss = self.cross(word_probs.contiguous().view(-1, word_probs.shape[-1]), labels.view(-1))
        word_average_loss = (word_loss * labels_mask.view(-1)).sum() / (labels_mask.sum() + 1e-10) \
            if self.use_label_mask else word_loss

        return word_probs, counting_preds, word_average_loss, counting_loss
