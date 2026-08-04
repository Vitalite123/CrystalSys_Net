"""
三方晶系专属回归器 - Phase 5

对称性硬约束在模型建立时固化：
- 三方晶系（六方坐标系）只优化参数 a 和 c（2维）
- 回归头输出维度 = 2
- 数据在任何时候都不展开为6维
- 训练/验证/测试全程使用2维输出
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


class TrigonalRegressor(nn.Module):
    """
    三方晶系专属回归器（六方坐标系）
    
    对称性硬约束在模型建立时固化：
    - 只优化参数 a 和 c（2维）
    - 回归头输出维度 = 2
    - 数据在任何时候都不展开为6维
    """
    
    def __init__(self, d_model=256, dropout=0.3):
        super().__init__()
        self.d_model = d_model
        self.crystal_system = 'trigonal'
        
        # 硬约束：三方晶系（六方坐标系）只优化2个参数 (a, c)
        self.num_optimizable = 2  # a 和 c
        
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
        
        # 回归头：输出维度 = 2 (a, c)
        # 架构：256 → 128 → 64 → 32 → 2
        self.reg_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, self.num_optimizable)  # 输出2维
        )
    
    def forward(self, x, mask=None):
        """
        Args:
            x: (B, 20, d_model) - 嵌入后的特征
            mask: (B, 20) - padding mask
        
        Returns:
            output: (B, 2) - 预测参数 [a, c]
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
        
        # 回归预测：只输出参数 [a, c] (B, 2)
        # 使用 softplus 确保输出 > 0（物理约束：晶胞参数必须为正数）
        output = F.softplus(self.reg_head(global_feature))  # (B, 2)
        
        return output


def count_parameters(model):
    """计算模型参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    print("=== Trigonal Regressor Test ===")
    
    regressor = TrigonalRegressor(d_model=256)
    print(f"Optimizable parameters: {regressor.num_optimizable}")
    print(f"Model parameters: {count_parameters(regressor):,}")
    
    # 测试前向传播
    batch_size = 4
    x = torch.randn(batch_size, 20, 256)
    mask = torch.ones(batch_size, 20)
    output = regressor(x, mask)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")  # 应该是 (B, 2)
    assert output.shape == (batch_size, 2), f"Expected (B, 2), got {output.shape}"
    print("✓ Output shape is (B, 2) - never expanded to 6D")
    print("✓ Trigonal regressor test passed!")
