import torch
import torch.nn as nn
import timm
import math

class HybridEncoder(nn.Module):
    """
    Hybrid Encoder (CNN Stem + ViT Body)
    Implementation based on 'CAN Hybrid Upgrade Guide'.
    
    Backbone: vit_tiny_r_s16_p8_224
    - Stem: ResNet-like (Stride 16)
    - Body: ViT-Tiny (Patch 8 on feature map)
    """
    def __init__(self, params):
        super(HybridEncoder, self).__init__()
        
        # Config extraction
        encoder_params = params.get('encoder', {})
        out_channels = encoder_params.get('out_channel', 512)
        
        # 1. Load Backbone (timm)
        # pretrained=True is critical for convergence
        print("Initializing Hybrid Encoder: vit_tiny_r_s16_p8_224")

        # 获取drop_path_rate参数（Stochastic Depth）
        drop_path_rate = params.get('drop_path_rate', 0.3)
        print(f"Drop Path Rate (Stochastic Depth): {drop_path_rate}")

        self.backbone = timm.create_model(
            'vit_tiny_r_s16_p8_224',
            pretrained=True,
            in_chans=1,
            drop_path_rate=drop_path_rate  # 随机深度
        )

        # 冻结ResNet Stem（只训练ViT和Neck）
        if hasattr(self.backbone.patch_embed, 'backbone'):
            print("冻结ResNet Stem参数...")
            for param in self.backbone.patch_embed.backbone.parameters():
                param.requires_grad = False

        # Determine internal dimension from model attributes
        # 避免使用dummy forward提升初始化速度
        if hasattr(self.backbone, 'embed_dim'):
            dim_in = self.backbone.embed_dim
        elif hasattr(self.backbone, 'num_features'):
            dim_in = self.backbone.num_features
        else:
            # Fallback: vit_tiny的embed_dim通常是192
            dim_in = 192
            print("警告: 无法从模型获取embed_dim，使用默认值192")

        print(f"Hybrid Backbone Internal Dim: {dim_in}")

        # 2. Projection Neck
        # Projects backbone dim (e.g., 192) to CAN decoder dim (e.g., 512/768)
        self.neck = nn.Sequential(
            nn.Conv2d(dim_in, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # Normalization constants (ImageNet approx for grayscale)
        self.register_buffer('mean', torch.tensor([0.5]).view(1, 1, 1, 1))
        self.register_buffer('std', torch.tensor([0.5]).view(1, 1, 1, 1))

    def forward(self, x):
        """
        Input: [B, 1, H, W]
        Output: [B, Out_Channels, H_out, W_out]
        """
        # Input Normalization
        x = (x - self.mean) / self.std

        B, C, H, W = x.shape
        
        # 1. Patch Embedding (Hybrid: CNN Stem + Patch Conv)
        # We assume self.backbone.patch_embed is a HybridEmbed
        # We execute it step-by-step to get the grid size
        
        # a. CNN Stem
        # timm's HybridEmbed stores the CNN in .backbone
        x_stem = self.backbone.patch_embed.backbone(x)
        # Check if stem output is a list/tuple (features) or tensor
        if isinstance(x_stem, (list, tuple)):
            x_stem = x_stem[-1]
            
        # b. Patch Projection
        # timm's HybridEmbed stores the projection in .proj
        x_grid = self.backbone.patch_embed.proj(x_stem)
        
        # Now we have the exact grid size!
        B_grid, C_grid, H_grid, W_grid = x_grid.shape
        
        # Flatten for Transformer: [B, C, H, W] -> [B, H*W, C] -> [B, N, C]
        x = x_grid.flatten(2).transpose(1, 2)
        
        # 2. Add CLS token
        cls_token = self.backbone.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_token, x), dim=1)

        # 3. Positional Embedding - DISABLED
        # 位置编码已禁用，直接跳过
        # if self.backbone.pos_embed is not None:
        #     x = x + pos_embed

        # 4. Transformer Blocks
        x = self.backbone.pos_drop(x)
        x = self.backbone.norm_pre(x)
        x = self.backbone.blocks(x)
        x = self.backbone.norm(x)

        # 5. Reshape to Feature Map
        x_seq = x[:, 1:, :] # Remove CLS
        
        # Use the exact H_grid, W_grid we found earlier
        x_map = x_seq.reshape(B, H_grid, W_grid, -1).permute(0, 3, 1, 2).contiguous()
        
        # 6. Neck Projection
        out = self.neck(x_map)
        
        return out
