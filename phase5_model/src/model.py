"""
XRD指标化分类模型：1D-CNN + Transformer混合架构

Phase 1重构：仅保留分类器部分，删除所有回归相关代码

输入：20个峰位的多特征（2θ, I, FWHM, d²）
输出：消光群分类(101类)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiFeatureEmbedding(nn.Module):
    """多特征嵌入模块"""
    
    def __init__(self, d_model=256, max_peaks=20, dropout=0.1):
        super().__init__()
        # 独立线性嵌入层
        self.theta_emb = nn.Linear(1, d_model)
        self.intensity_emb = nn.Linear(1, d_model)
        self.fwhm_emb = nn.Linear(1, d_model)
        self.d_squared_emb = nn.Linear(1, d_model)
        
        # 特征融合层（4个特征）
        self.fusion = nn.Linear(4 * d_model, d_model)
        
        # 可学习位置编码
        self.pos_emb = nn.Parameter(torch.randn(max_peaks, d_model))
        
        # 激活函数和Dropout
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, theta, intensity, fwhm, d_squared, mask=None):
        """
        Args:
            theta: (B, 20) - 峰位角度
            intensity: (B, 20) - 峰强度
            fwhm: (B, 20) - 半峰宽
            d_squared: (B, 20) - d-spacing 的平方
            mask: (B, 20) - 填充标记
        
        Returns:
            output: (B, 20, d_model) - 融合后的特征嵌入
        """
        # 独立嵌入
        theta_emb = self.activation(self.theta_emb(theta.unsqueeze(-1)))  # (B, 20, d_model)
        I_emb = self.activation(self.intensity_emb(intensity.unsqueeze(-1)))  # (B, 20, d_model)
        fwhm_emb = self.activation(self.fwhm_emb(fwhm.unsqueeze(-1)))  # (B, 20, d_model)
        d2_emb = self.activation(self.d_squared_emb(d_squared.unsqueeze(-1)))  # (B, 20, d_model)
        
        # 拼接融合（4个特征）
        combined = torch.cat([theta_emb, I_emb, fwhm_emb, d2_emb], dim=-1)  # (B, 20, 4*d_model)
        fused = self.activation(self.fusion(combined))  # (B, 20, d_model)
        
        # 添加Dropout
        fused = self.dropout(fused)
        
        # 添加位置编码
        output = fused + self.pos_emb  # (B, 20, d_model)
        
        # 应用 mask（如果有）
        if mask is not None:
            output = output * mask.unsqueeze(-1)
        
        return output

class CNNBlock(nn.Module):
    """1D-CNN局部特征提取块"""
    
    def __init__(self, in_channels, out_channels, kernel_size, dropout=0.1):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2)
        self.bn = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()
    
    def forward(self, x):
        """
        Args:
            x: (B, d_model, 20)
        
        Returns:
            output: (B, out_channels, 20)
        """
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
        """
        Args:
            x: (B, 20, d_model) → 需要转置为 (B, d_model, 20)
        
        Returns:
            output: (B, 20, out_channels)
        """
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
        """
        Args:
            x: (B, 20, d_model)
            mask: (B, 20) - padding mask
        
        Returns:
            output: (B, 20, d_model)
        """
        # 创建 attention mask
        if mask is not None:
            # mask: 1=真实峰, 0=填充峰
            # attention_mask: True=需要mask, False=正常处理
            attention_mask = (mask == 0)
            output = self.encoder(x, src_key_padding_mask=attention_mask)
        else:
            output = self.encoder(x)
        
        return output

class ClassificationHead(nn.Module):
    """消光群分类头"""
    
    def __init__(self, d_model=256, num_classes=101, dropout=0.3):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, num_classes)
    
    def forward(self, x, mask=None):
        """
        Args:
            x: (B, 20, d_model)
            mask: (B, 20) - padding mask
        
        Returns:
            logits: (B, num_classes)
        """
        # 全局平均池化
        if mask is not None:
            # 加权平均
            mask_expanded = mask.unsqueeze(-1)  # (B, 20, 1)
            sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-6)  # (B, 1)
            x = (x * mask_expanded).sum(dim=1) / sum_mask  # (B, d_model)
        else:
            x = x.mean(dim=1)  # (B, d_model)
        
        x = self.dropout(x)
        logits = self.fc(x)  # (B, num_classes)
        
        return logits

class ClassificationModel(nn.Module):
    """XRD指标化分类模型（Phase 1重构：仅分类器）"""
    
    def __init__(self, d_model=256, num_eg=101):
        super().__init__()
        self.d_model = d_model
        self.num_eg = num_eg
        
        # 多特征嵌入模块
        self.embedding = MultiFeatureEmbedding(d_model=d_model)
        
        # 1D-CNN骨干网络
        self.cnn = CNNBackbone(
            d_model=d_model,
            channels=[64, 128, 256],
            kernel_sizes=[7, 5, 3]
        )
        
        # Transformer编码器
        self.transformer = TransformerEncoder(
            d_model=256,  # CNN输出通道数
            n_heads=4,
            d_ff=512,
            n_layers=2
        )
        
        # 分类头
        self.classifier = ClassificationHead(
            d_model=256,
            num_classes=num_eg
        )
    
    def forward(self, theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask=None):
        """
        Args:
            theta_norm: (B, 20) - 标准化后的峰位角度
            intensity_norm: (B, 20) - 标准化后的峰强度
            fwhm_norm: (B, 20) - 标准化后的半峰宽
            d_squared_norm: (B, 20) - 标准化后的d²
            mask: (B, 20) - 填充标记
        
        Returns:
            pred_eg: (B, num_eg) - EG分类logits
        """
        # 多特征嵌入
        x = self.embedding(theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask)  # (B, 20, d_model)
        
        # CNN特征提取
        x = self.cnn(x)  # (B, 20, 256)
        
        # Transformer编码
        x = self.transformer(x, mask)  # (B, 20, 256)
        
        # 分类预测
        pred_eg = self.classifier(x, mask)  # (B, num_eg)
        
        return pred_eg


def count_parameters(model):
    """计算模型参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    # 测试分类模型
    print("=== Phase 1: 分类模型重构测试 ===")
    model = ClassificationModel(d_model=256, num_eg=101)
    
    print(f"模型参数数量: {count_parameters(model):,}")
    
    # 生成随机输入
    batch_size = 4
    theta_norm = torch.randn(batch_size, 20)
    intensity_norm = torch.randn(batch_size, 20)
    fwhm_norm = torch.randn(batch_size, 20)
    d_squared_norm = torch.randn(batch_size, 20)
    mask = torch.ones(batch_size, 20)
    
    # 前向传播测试
    pred_eg = model(
        theta_norm,
        intensity_norm,
        fwhm_norm,
        d_squared_norm,
        mask
    )
    
    print(f"\n输入形状:")
    print(f"  theta_norm: {theta_norm.shape}")
    print(f"  intensity_norm: {intensity_norm.shape}")
    print(f"  fwhm_norm: {fwhm_norm.shape}")
    print(f"  d_squared_norm: {d_squared_norm.shape}")
    print(f"  mask: {mask.shape}")
    
    print(f"\n输出形状:")
    print(f"  pred_eg (EG分类): {pred_eg.shape}")
    
    # 验证分类logits的softmax和为1
    probs = F.softmax(pred_eg, dim=1)
    print(f"\n分类概率验证:")
    print(f"  第一个样本概率和: {probs[0].sum().item():.4f} (应接近1.0)")
    print(f"  预测的EG类别: {pred_eg.argmax(dim=1).tolist()}")
    
    print("\n=== Phase 1 分类模型重构测试通过！===")