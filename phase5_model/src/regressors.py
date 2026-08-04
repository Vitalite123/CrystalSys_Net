"""
回归器模块：7个晶系回归模型

Phase 5实现：
1. CNNTransformerIndividualRegressor - 单个晶系回归器，CNN+Transformer架构
2. CrystalSystemRegressors - 7个晶系回归器集合

每个回归器接受与分类器相同的Embedded输入，进行晶胞参数预测
晶系硬约束在初始化阶段固化，根据晶系类型只训练独立参数

与Phase 3的区别：
- Phase 3: 101个EG回归器
- Phase 5: 7个晶系回归器（架构相同，数量减少）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .crystal_system_constraint import (
    CRYSTAL_SYSTEM_OPTIMIZABLE,
    CRYSTAL_SYSTEM_NAMES,
    CRYSTAL_SYSTEM_TO_INDEX,
    EG_TO_CRYSTAL_SYSTEM,
)


class CNNBlock(nn.Module):
    """1D-CNN局部特征提取块（与分类器保持一致）"""
    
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
    """1D-CNN骨干网络（与分类器保持一致）"""
    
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
    """Transformer编码器（与分类器保持一致）"""
    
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


class CNNTransformerIndividualRegressor(nn.Module):
    """
    单个晶系的CNN+Transformer回归器
    
    每个回归器在初始化时根据晶系类型确定：
    1. 要优化的参数索引列表
    2. 固定参数的值/规则
    3. 回归头的输出维度
    
    输出始终是完整的6维晶胞参数 [a, b, c, alpha, beta, gamma]
    """
    
    def __init__(self, d_model=256, crystal_system='orthorhombic', dropout=0.2):
        super().__init__()
        self.d_model = d_model
        self.crystal_system = crystal_system
        
        # 【关键修改】初始化时确定参数优化决策（硬约束前置）
        self.optimizable_indices = CRYSTAL_SYSTEM_OPTIMIZABLE.get(crystal_system, [0, 1, 2])
        self.num_optimizable = len(self.optimizable_indices)
        
        # 1D-CNN骨干网络（与分类器相同）
        self.cnn = CNNBackbone(
            d_model=d_model,
            channels=[64, 128, 256],
            kernel_sizes=[7, 5, 3],
            dropout=dropout
        )
        
        # Transformer编码器（与分类器相同）
        self.transformer = TransformerEncoder(
            d_model=256,
            n_heads=4,
            d_ff=512,
            n_layers=2,
            dropout=dropout
        )
        
        # 【关键修改】回归头输出维度 = 可优化参数数量
        # 架构：256 → 128 → 64 → 32 → num_optimizable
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
            nn.Linear(32, self.num_optimizable)
        )
    
    def _apply_constraint_expansion(self, raw_output):
        """
        应用固化的约束规则，将可优化参数展开为完整6维晶胞参数
        
        Args:
            raw_output: (B, num_optimizable) - 回归头输出的独立参数
        
        Returns:
            output: (B, 6) - 完整的晶胞参数 [a, b, c, alpha, beta, gamma]
        """
        batch_size = raw_output.size(0)
        device = raw_output.device
        
        # 初始化完整的6维输出
        output = torch.zeros(batch_size, 6, device=device)
        
        # 填充可优化参数
        for i, idx in enumerate(self.optimizable_indices):
            output[:, idx] = raw_output[:, i]
        
        # 根据晶系类型应用固定约束
        if self.crystal_system == 'cubic':
            # 只优化a: a=b=c, alpha=beta=gamma=90
            a = output[:, 0]
            output[:, 1] = a  # b = a
            output[:, 2] = a  # c = a
            output[:, 3] = 90.0  # alpha
            output[:, 4] = 90.0  # beta
            output[:, 5] = 90.0  # gamma
        
        elif self.crystal_system == 'tetragonal':
            # 只优化a, c: a=b, alpha=beta=gamma=90
            a = output[:, 0]
            output[:, 1] = a  # b = a
            output[:, 3] = 90.0  # alpha
            output[:, 4] = 90.0  # beta
            output[:, 5] = 90.0  # gamma
        
        elif self.crystal_system == 'hexagonal':
            # 只优化a, c: a=b, alpha=beta=90, gamma=120
            a = output[:, 0]
            output[:, 1] = a  # b = a
            output[:, 3] = 90.0  # alpha
            output[:, 4] = 90.0  # beta
            output[:, 5] = 120.0  # gamma
        
        elif self.crystal_system == 'trigonal':
            # 只优化a, c: a=b, alpha=beta=90, gamma=120（与六方相同约束）
            a = output[:, 0]
            output[:, 1] = a  # b = a
            output[:, 3] = 90.0  # alpha
            output[:, 4] = 90.0  # beta
            output[:, 5] = 120.0  # gamma
        
        elif self.crystal_system == 'orthorhombic':
            # 只优化a, b, c: alpha=beta=gamma=90
            output[:, 3] = 90.0  # alpha
            output[:, 4] = 90.0  # beta
            output[:, 5] = 90.0  # gamma
        
        elif self.crystal_system == 'monoclinic':
            # 只优化a, b, c, beta: alpha=gamma=90
            output[:, 3] = 90.0  # alpha
            output[:, 5] = 90.0  # gamma
        
        # triclinic: 所有6个参数都可优化，无需额外约束
        
        return output
    
    def forward(self, x, mask=None):
        """
        Args:
            x: (B, 20, d_model) - 嵌入后的特征
            mask: (B, 20) - padding mask
        
        Returns:
            output: (B, 6) - 完整的晶胞参数（已应用晶系约束）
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
        
        # 回归预测（只输出可优化参数）
        raw_output = self.reg_head(global_feature)  # (B, num_optimizable)
        
        # 【关键步骤】应用固化约束规则展开为6维
        output = self._apply_constraint_expansion(raw_output)  # (B, 6)
        
        return output


class CrystalSystemRegressors(nn.Module):
    """
    7个晶系回归器集合
    
    每个晶系固定对应一个回归器，在初始化时确定晶系约束
    """
    
    def __init__(self, d_model=256, dropout=0.2):
        super().__init__()
        self.d_model = d_model
        self.num_crystal_systems = len(CRYSTAL_SYSTEM_NAMES)  # 7
        
        # 创建每个晶系对应的回归器
        self.regressors = nn.ModuleDict()
        for cs_name in CRYSTAL_SYSTEM_NAMES:
            self.regressors[cs_name] = CNNTransformerIndividualRegressor(
                d_model=d_model,
                crystal_system=cs_name,
                dropout=dropout
            )
    
    def forward(self, x_embed, crystal_system_indices, mask=None):
        """
        根据晶系索引选择性激活对应的回归器
        
        Args:
            x_embed: (B, 20, d_model) - 嵌入后的特征
            crystal_system_indices: (B,) - 晶系索引 (0-6)
            mask: (B, 20) - padding mask
        
        Returns:
            pred_cell: (B, 6) - 晶胞参数预测
        """
        batch_size = x_embed.shape[0]
        device = x_embed.device
        pred_cell = torch.zeros(batch_size, 6, device=device)
        
        for cs_idx, cs_name in enumerate(CRYSTAL_SYSTEM_NAMES):
            mask_cs = (crystal_system_indices == cs_idx)
            if torch.any(mask_cs):
                pred_cell[mask_cs] = self.regressors[cs_name](
                    x_embed[mask_cs],
                    mask[mask_cs] if mask is not None else None
                )
        
        return pred_cell
    
    def forward_top5(self, x_embed, top5_crystal_indices, mask=None):
        """
        Top5评估模式：分别激活每个Top5对应的晶系回归器
        
        Args:
            x_embed: (B, 20, d_model) - 嵌入后的特征
            top5_crystal_indices: (B, 5) - Top5晶系索引
            mask: (B, 20) - padding mask
        
        Returns:
            top5_cell_pred: (B, 5, 6) - Top5晶胞参数预测
        """
        batch_size = x_embed.shape[0]
        device = x_embed.device
        top5_cell_pred = torch.zeros(batch_size, 5, 6, device=device)
        
        for i in range(5):
            cs_indices = top5_crystal_indices[:, i]  # (B,)
            for cs_idx, cs_name in enumerate(CRYSTAL_SYSTEM_NAMES):
                mask_cs = (cs_indices == cs_idx)
                if torch.any(mask_cs):
                    top5_cell_pred[mask_cs, i] = self.regressors[cs_name](
                        x_embed[mask_cs],
                        mask[mask_cs] if mask is not None else None
                    )
        
        return top5_cell_pred
    
    def get_regressor_by_name(self, crystal_system_name):
        """
        根据晶系名称获取对应的回归器
        
        Args:
            crystal_system_name: str - 晶系名称
        
        Returns:
            regressor: CNNTransformerIndividualRegressor - 对应的回归器
        """
        return self.regressors[crystal_system_name]
    
    def get_crystal_system_name(self, crystal_system_index):
        """
        根据晶系索引获取晶系名称
        
        Args:
            crystal_system_index: int - 晶系索引 (0-6)
        
        Returns:
            crystal_system_name: str - 晶系名称
        """
        return CRYSTAL_SYSTEM_NAMES[crystal_system_index]


def count_parameters(model):
    """计算模型参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    # 测试单个回归器
    print("=== Phase 5: 单个晶系回归器测试 ===")
    
    # 测试不同晶系的回归器
    test_cases = [
        ('cubic', 1),
        ('tetragonal', 2),
        ('hexagonal', 2),
        ('trigonal', 2),
        ('orthorhombic', 3),
        ('monoclinic', 4),
        ('triclinic', 6),
    ]
    
    for crystal_system, expected_params in test_cases:
        regressor = CNNTransformerIndividualRegressor(d_model=256, crystal_system=crystal_system)
        print(f"\n晶系: {crystal_system}")
        print(f"  可优化参数数量: {regressor.num_optimizable} (预期: {expected_params})")
        print(f"  回归器参数: {count_parameters(regressor):,}")
        
        # 测试前向传播
        batch_size = 2
        x = torch.randn(batch_size, 20, 256)
        mask = torch.ones(batch_size, 20)
        output = regressor(x, mask)
        
        print(f"  输入形状: {x.shape}")
        print(f"  输出形状: {output.shape}")
        
        # 验证约束是否正确应用
        if crystal_system == 'cubic':
            assert torch.allclose(output[0, 0], output[0, 1]), "b != a"
            assert torch.allclose(output[0, 0], output[0, 2]), "c != a"
            assert torch.allclose(output[0, 3], torch.tensor(90.0)), "alpha != 90"
            assert torch.allclose(output[0, 4], torch.tensor(90.0)), "beta != 90"
            assert torch.allclose(output[0, 5], torch.tensor(90.0)), "gamma != 90"
            print("  ✓ 立方晶系约束验证通过")
        
        elif crystal_system == 'hexagonal' or crystal_system == 'trigonal':
            assert torch.allclose(output[0, 0], output[0, 1]), "b != a"
            assert torch.allclose(output[0, 3], torch.tensor(90.0)), "alpha != 90"
            assert torch.allclose(output[0, 4], torch.tensor(90.0)), "beta != 90"
            assert torch.allclose(output[0, 5], torch.tensor(120.0)), "gamma != 120"
            print(f"  ✓ {crystal_system}晶系约束验证通过")
    
    # 测试7个晶系回归器集合
    print("\n=== 7个晶系回归器集合测试 ===")
    regressors = CrystalSystemRegressors(d_model=256)
    print(f"晶系数: {regressors.num_crystal_systems}")
    print(f"晶系名称: {CRYSTAL_SYSTEM_NAMES}")
    print(f"总参数数量: {count_parameters(regressors):,}")
    
    # 测试单个晶系索引预测
    x = torch.randn(4, 20, 256)
    mask = torch.ones(4, 20)
    cs_indices = torch.tensor([0, 2, 4, 6])  # triclinic, orthorhombic, hexagonal, cubic
    output = regressors(x, cs_indices, mask)
    print(f"\n单个晶系索引预测测试:")
    print(f"  输入形状: {x.shape}")
    print(f"  晶系索引: {cs_indices.tolist()}")
    print(f"  输出形状: {output.shape}")
    
    # 测试Top5预测
    top5_cs_indices = torch.tensor([
        [0, 1, 2, 3, 4],
        [6, 6, 6, 6, 6],
        [3, 4, 5, 3, 4],
        [2, 2, 2, 2, 2]
    ])
    output_top5 = regressors.forward_top5(x, top5_cs_indices, mask)
    print(f"\nTop5预测测试:")
    print(f"  晶系索引形状: {top5_cs_indices.shape}")
    print(f"  输出形状: {output_top5.shape}")
    
    print("\n=== Phase 5 回归器实现测试通过！===")
