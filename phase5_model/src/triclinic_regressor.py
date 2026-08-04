"""
三斜晶系专属回归器 - Phase 5

无对称性硬约束：
- 三斜晶系优化全部6个参数 a, b, c, α, β, γ（6维）
- 回归头输出维度 = 6
- 训练/验证/测试全程使用6维输出
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNBlock(nn.Module):
    """1D-CNN局部特征提取块"""
    
    def __init__(self, in_channels, out_channels, kernel_size, dropout=0.1):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2)
        self.bn = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()
    
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.activation(x)
        x = self.dropout(x)
        return x


class CNNBackbone(nn.Module):
    """1D-CNN骨干网络"""
    
    def __init__(self, d_model=256, channels=[64, 128, 256], kernel_sizes=[7, 5, 3], dropout=0.2):
        super().__init__()
        layers = []
        in_channels = d_model
        
        for out_channels, kernel_size in zip(channels, kernel_sizes):
            layers.append(CNNBlock(in_channels, out_channels, kernel_size, dropout))
            in_channels = out_channels
        
        self.layers = nn.Sequential(*layers)
        self.out_channels = in_channels
    
    def forward(self, x):
        x = x.transpose(1, 2)  # (B, d_model, 20)
        x = self.layers(x)
        x = x.transpose(1, 2)  # (B, 20, out_channels)
        return x


class TransformerEncoder(nn.Module):
    """Transformer编码器"""
    
    def __init__(self, d_model=256, n_heads=4, d_ff=512, n_layers=2, dropout=0.2):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
    
    def forward(self, x, mask=None):
        if mask is not None:
            attention_mask = (mask == 0)
            output = self.encoder(x, src_key_padding_mask=attention_mask)
        else:
            output = self.encoder(x)
        return output


class TriclinicRegressor(nn.Module):
    """
    三斜晶系专属回归器
    
    无对称性硬约束：
    - 优化全部6个参数 a, b, c, α, β, γ（6维）
    - 回归头输出维度 = 6
    """
    
    def __init__(self, d_model=256, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.crystal_system = 'triclinic'
        
        # 无硬约束：三斜晶系优化全部6个参数 (a, b, c, α, β, γ)
        self.num_optimizable = 6  # a, b, c, α, β, γ
        
        # 1D-CNN骨干网络
        self.cnn = CNNBackbone(
            d_model=d_model,
            channels=[64, 128, 256],
            kernel_sizes=[7, 5, 3],
            dropout=dropout
        )
        
        # Transformer编码器
        self.transformer = TransformerEncoder(
            d_model=256,
            n_heads=4,
            d_ff=512,
            n_layers=2,
            dropout=dropout
        )
        
        # 回归头（物理约束 + 防止猜均值版）：
        # 共享主干: 256 → 128 → 64 → 32
        # length_head: 32 → 3  (a, b, c)  — softplus 保证 > 0
        # angle_head:  32 → 3  (α, β, γ) — 10 + softplus 保证 ≥ 10°
        #   注: 不使用 sigmoid×180 (因 sigmoid(0)×180=90° 接近数据中位数,
        #       模型只需输出0即可"猜中"均值). 改用 10+softplus, 下界10°, 上界不限.
        #   改进1: angle_head.bias 初始化为 -2, 使初始输出 ≈ 10.13°
        #         (远离数据中位数 90°, 强制模型学习)
        #   改进2: 角度用 softplus 包裹, 不强制 ∈(0,180), 让模型自由学习
        self.reg_trunk = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.length_head = nn.Linear(32, 3)   # a, b, c
        self.angle_head  = nn.Linear(32, 3)   # α, β, γ
        nn.init.constant_(self.angle_head.bias, -2.0)  # 改进1: bias=-2
    
    def forward(self, x, mask=None, freeze_angle=False):
        """
        Args:
            x: (B, 20, d_model) - 嵌入后的特征
            mask: (B, 20) - padding mask
            freeze_angle: bool - 若为True, 角度输出做detach, 阻止角度loss梯度
                           流回trunk (用于两阶段训练阶段1: 冻结角度头)

        Returns:
            output: (B, 6) - 预测参数 [a, b, c, α, β, γ]
        """
        # CNN特征提取
        x = self.cnn(x)  # (B, 20, 256)
        
        # Transformer编码
        x = self.transformer(x, mask)  # (B, 20, 256)
        
        # 全局平均池化
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1)
            sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-6)
            global_feature = (x * mask_expanded).sum(dim=1) / sum_mask  # (B, 256)
        else:
            global_feature = x.mean(dim=1)  # (B, 256)
        
        # 回归预测：输出全部参数 [a, b, c, α, β, γ] (B, 6)
        trunk = self.reg_trunk(global_feature)          # (B, 32)

        # 物理约束
        #   a, b, c  — softplus 保证 > 0
        #   α, β, γ  — 10 + softplus 保证 ≥ 10° (上界不限, 让模型自由学习)
        length = F.softplus(self.length_head(trunk))            # (B, 3)
        angle  = 10.0 + F.softplus(self.angle_head(trunk))      # (B, 3), 初始≈10.13°

        # 两阶段训练: 阶段1冻结角度时, detach阻止角度loss梯度流回trunk
        if freeze_angle:
            angle = angle.detach()

        output = torch.cat([length, angle], dim=1)               # (B, 6)
        
        return output


def count_parameters(model):
    """计算模型参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    print("=== Triclinic Regressor Test ===")
    
    regressor = TriclinicRegressor(d_model=256)
    print(f"Optimizable parameters: {regressor.num_optimizable}")
    print(f"Model parameters: {count_parameters(regressor):,}")
    
    # 测试前向传播
    batch_size = 4
    x = torch.randn(batch_size, 20, 256)
    mask = torch.ones(batch_size, 20)
    output = regressor(x, mask)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")  # 应该是 (B, 6)
    assert output.shape == (batch_size, 6), f"Expected (B, 6), got {output.shape}"
    
    # 物理约束验证
    length, angle = output[:, 0:3], output[:, 3:6]
    assert (length > 0).all(), "a, b, c 应全部 > 0"
    assert (angle >= 10.0).all(), "α, β, γ 应 ≥ 10° (10 + softplus)"
    print(f"length range: [{length.min().item():.2f}, {length.max().item():.2f}]  (softplus > 0)")
    print(f"angle  range: [{angle.min().item():.2f}, {angle.max().item():.2f}]  (10 + softplus, 初始≈10.13°)")
    print(f"angle  mean : {angle.mean().item():.2f}  (远离数据中位数90°, 强制学习)")
    print("✓ Output shape is (B, 6) - all 6 parameters optimized")
    print("✓ Physical constraints satisfied (a,b,c>0; α,β,γ≥10°)")
    print("✓ Angle init avoids 90° plateau (bias=-2)")
    print("✓ Triclinic regressor test passed!")
