import torch
import torch.nn as nn
import torch.nn.functional as F

# EG 编号（1-101）到晶系的映射
# Phase 5: trigonal 晶系独立（与 hexagonal 分开）
# 参考 Reference/晶系-EG-SG分组表.csv:
#   三方晶系: EG72-77 (6个EG)
#   六方晶系: EG78-84 (7个EG)
EG_TO_CRYSTAL_SYSTEM = {
    1: 'triclinic',
    2: 'monoclinic',
    3: 'monoclinic',
    4: 'monoclinic',
    5: 'monoclinic',
    6: 'monoclinic',
    7: 'monoclinic',
    8: 'orthorhombic',
    9: 'orthorhombic',
    10: 'orthorhombic',
    11: 'orthorhombic',
    12: 'orthorhombic',
    13: 'orthorhombic',
    14: 'orthorhombic',
    15: 'orthorhombic',
    16: 'orthorhombic',
    17: 'orthorhombic',
    18: 'orthorhombic',
    19: 'orthorhombic',
    20: 'orthorhombic',
    21: 'orthorhombic',
    22: 'orthorhombic',
    23: 'orthorhombic',
    24: 'orthorhombic',
    25: 'orthorhombic',
    26: 'orthorhombic',
    27: 'orthorhombic',
    28: 'orthorhombic',
    29: 'orthorhombic',
    30: 'orthorhombic',
    31: 'orthorhombic',
    32: 'orthorhombic',
    33: 'orthorhombic',
    34: 'orthorhombic',
    35: 'orthorhombic',
    36: 'orthorhombic',
    37: 'orthorhombic',
    38: 'orthorhombic',
    39: 'orthorhombic',
    40: 'orthorhombic',
    41: 'tetragonal',
    42: 'tetragonal',
    43: 'tetragonal',
    44: 'tetragonal',
    45: 'tetragonal',
    46: 'tetragonal',
    47: 'tetragonal',
    48: 'tetragonal',
    49: 'tetragonal',
    50: 'tetragonal',
    51: 'tetragonal',
    52: 'tetragonal',
    53: 'tetragonal',
    54: 'tetragonal',
    55: 'tetragonal',
    56: 'tetragonal',
    57: 'tetragonal',
    58: 'tetragonal',
    59: 'tetragonal',
    60: 'tetragonal',
    61: 'tetragonal',
    62: 'tetragonal',
    63: 'tetragonal',
    64: 'tetragonal',
    65: 'tetragonal',
    66: 'tetragonal',
    67: 'tetragonal',
    68: 'tetragonal',
    69: 'tetragonal',
    70: 'tetragonal',
    71: 'tetragonal',
    # 三方晶系: EG72-77
    72: 'trigonal',
    73: 'trigonal',
    74: 'trigonal',
    75: 'trigonal',
    76: 'trigonal',
    77: 'trigonal',
    # 六方晶系: EG78-84
    78: 'hexagonal',
    79: 'hexagonal',
    80: 'hexagonal',
    81: 'hexagonal',
    82: 'hexagonal',
    83: 'hexagonal',
    84: 'hexagonal',
    85: 'cubic',
    86: 'cubic',
    87: 'cubic',
    88: 'cubic',
    89: 'cubic',
    90: 'cubic',
    91: 'cubic',
    92: 'cubic',
    93: 'cubic',
    94: 'cubic',
    95: 'cubic',
    96: 'cubic',
    97: 'cubic',
    98: 'cubic',
    99: 'cubic',
    100: 'cubic',
    101: 'cubic',
}

# 晶系名称到索引的映射（7个晶系）
CRYSTAL_SYSTEM_TO_INDEX = {
    'triclinic': 0,
    'monoclinic': 1,
    'orthorhombic': 2,
    'tetragonal': 3,
    'hexagonal': 4,
    'trigonal': 5,
    'cubic': 6,
}

# 晶系索引到名称的映射
CRYSTAL_SYSTEM_NAMES = [
    'triclinic',
    'monoclinic',
    'orthorhombic',
    'tetragonal',
    'hexagonal',
    'trigonal',
    'cubic',
]

# 晶系到可优化参数索引的映射
CRYSTAL_SYSTEM_OPTIMIZABLE = {
    'triclinic':    [0, 1, 2, 3, 4, 5],  # a, b, c, α, β, γ
    'monoclinic':   [0, 1, 2, 4],         # a, b, c, β
    'orthorhombic': [0, 1, 2],            # a, b, c
    'tetragonal':   [0, 2],               # a, c
    'hexagonal':    [0, 2],               # a, c
    'trigonal':     [0, 2],               # a, c
    'cubic':        [0],                  # a
}


class CrystalSystemConstraint(nn.Module):
    def __init__(self):
        super().__init__()
        # 预计算 EG 到晶系的映射张量
        self._create_crystal_system_mapping()
    
    def _create_crystal_system_mapping(self):
        """创建 EG 到晶系的向量化映射"""
        # 创建 101 个 EG 对应的晶系统计特征
        # 0: triclinic, 1: monoclinic, 2: orthorhombic, 3: tetragonal, 4: hexagonal, 5: trigonal, 6: cubic
        crystal_type = torch.zeros(101, dtype=torch.int64)
        self._crystal_masks = {}
        
        for eg_num in range(1, 102):  # EG 编号 1-101
            cs = EG_TO_CRYSTAL_SYSTEM.get(eg_num, 'orthorhombic')
            crystal_type[eg_num - 1] = CRYSTAL_SYSTEM_TO_INDEX[cs]
        
        self.register_buffer('crystal_type', crystal_type)
    
    def _apply_constraint_vectorized(self, cell_params, eg_indices):
        """向量化的约束应用"""
        batch_size = cell_params.shape[0]
        
        # 获取每个样本对应的晶系类型（确保在正确的设备上）
        # eg_indices: (B,), 值范围 1-101
        crystal_type_device = self.crystal_type.to(cell_params.device)
        crystal_idx = crystal_type_device[eg_indices - 1]  # (B,)
        
        a, b, c, alpha, beta, gamma = torch.split(cell_params, 1, dim=-1)
        
        # 初始化约束后的参数
        a_out, b_out, c_out = a.clone(), b.clone(), c.clone()
        alpha_out, beta_out, gamma_out = alpha.clone(), beta.clone(), gamma.clone()
        
        # 立方晶系: a=b=c, alpha=beta=gamma=90
        mask_cubic = (crystal_idx == 6)
        if torch.any(mask_cubic):
            mean_a = (a[mask_cubic] + b[mask_cubic] + c[mask_cubic]) / 3
            a_out[mask_cubic] = mean_a
            b_out[mask_cubic] = mean_a
            c_out[mask_cubic] = mean_a
            alpha_out[mask_cubic] = 90.0
            beta_out[mask_cubic] = 90.0
            gamma_out[mask_cubic] = 90.0
        
        # 四方晶系: a=b, alpha=beta=gamma=90
        mask_tetragonal = (crystal_idx == 3)
        if torch.any(mask_tetragonal):
            mean_a = (a[mask_tetragonal] + b[mask_tetragonal]) / 2
            a_out[mask_tetragonal] = mean_a
            b_out[mask_tetragonal] = mean_a
            alpha_out[mask_tetragonal] = 90.0
            beta_out[mask_tetragonal] = 90.0
            gamma_out[mask_tetragonal] = 90.0
        
        # 六方晶系: a=b, alpha=beta=90, gamma=120
        mask_hexagonal = (crystal_idx == 4)
        if torch.any(mask_hexagonal):
            mean_a = (a[mask_hexagonal] + b[mask_hexagonal]) / 2
            a_out[mask_hexagonal] = mean_a
            b_out[mask_hexagonal] = mean_a
            alpha_out[mask_hexagonal] = 90.0
            beta_out[mask_hexagonal] = 90.0
            gamma_out[mask_hexagonal] = 120.0
        
        # 三方晶系: a=b, alpha=beta=90, gamma=120（与六方相同约束）
        mask_trigonal = (crystal_idx == 5)
        if torch.any(mask_trigonal):
            mean_a = (a[mask_trigonal] + b[mask_trigonal]) / 2
            a_out[mask_trigonal] = mean_a
            b_out[mask_trigonal] = mean_a
            alpha_out[mask_trigonal] = 90.0
            beta_out[mask_trigonal] = 90.0
            gamma_out[mask_trigonal] = 120.0
        
        # 正交晶系: alpha=beta=gamma=90
        mask_ortho = (crystal_idx == 2)
        if torch.any(mask_ortho):
            alpha_out[mask_ortho] = 90.0
            beta_out[mask_ortho] = 90.0
            gamma_out[mask_ortho] = 90.0
        
        # 单斜晶系: alpha=gamma=90
        mask_monoclinic = (crystal_idx == 1)
        if torch.any(mask_monoclinic):
            alpha_out[mask_monoclinic] = 90.0
            gamma_out[mask_monoclinic] = 90.0
        
        # 三斜晶系: 无约束
        # mask_triclinic = (crystal_idx == 0)
        
        return torch.cat([a_out, b_out, c_out, alpha_out, beta_out, gamma_out], dim=-1)
    
    def forward(self, cell_params, eg_pred=None, eg_target=None, use_argmax=True):
        if eg_target is not None:
            eg_indices = eg_target
        elif eg_pred is not None:
            if use_argmax:
                eg_indices = torch.argmax(eg_pred, dim=-1) + 1
            else:
                probs = F.softmax(eg_pred, dim=-1)
                eg_indices = torch.arange(1, 102, device=cell_params.device).unsqueeze(0)
                return self._apply_constraint_soft(cell_params, probs, eg_indices)
        else:
            return cell_params
        
        # 使用向量化操作
        return self._apply_constraint_vectorized(cell_params, eg_indices)
    
    def _apply_constraint_soft(self, cell_params, probs, eg_indices):
        """软约束（加权平均）"""
        constrained_sum = torch.zeros_like(cell_params)
        prob_sum = torch.sum(probs, dim=-1, keepdim=True) + 1e-8
        
        for eg_num in eg_indices[0]:  # eg_num: 1-101
            crystal_system = EG_TO_CRYSTAL_SYSTEM.get(int(eg_num), 'orthorhombic')
            constrained = self._apply_constraint_single(cell_params, crystal_system)
            prob = probs[:, int(eg_num) - 1].unsqueeze(-1)
            constrained_sum += constrained * prob
        
        return constrained_sum / prob_sum
    
    def _apply_constraint_single(self, cell_params, crystal_system):
        """对单个晶系应用约束"""
        a, b, c, alpha, beta, gamma = torch.split(cell_params, 1, dim=-1)
        a_out, b_out = a.clone(), b.clone()
        c_out = c.clone()
        alpha_out, beta_out, gamma_out = alpha.clone(), beta.clone(), gamma.clone()
        
        if crystal_system == 'cubic':
            mean_a = (a + b + c) / 3
            a_out = b_out = c_out = mean_a
            alpha_out = beta_out = gamma_out = 90.0
        elif crystal_system == 'tetragonal':
            mean_a = (a + b) / 2
            a_out = b_out = mean_a
            alpha_out = beta_out = gamma_out = 90.0
        elif crystal_system == 'hexagonal' or crystal_system == 'trigonal':
            mean_a = (a + b) / 2
            a_out = b_out = mean_a
            alpha_out = beta_out = 90.0
            gamma_out = 120.0
        elif crystal_system == 'orthorhombic':
            alpha_out = beta_out = gamma_out = 90.0
        elif crystal_system == 'monoclinic':
            alpha_out = gamma_out = 90.0
        # triclinic: no constraint
        
        return torch.cat([a_out, b_out, c_out, alpha_out, beta_out, gamma_out], dim=-1)


class CrystalSystemConstraintLoss(nn.Module):
    def __init__(self):
        super().__init__()
        # 预计算 EG 到晶系的映射
        self._create_crystal_system_mapping()
        
        # 归一化尺度（与 CombinedLoss 保持一致）
        self.register_buffer('length_scale', torch.tensor(15.0))  # a,b,c 典型范围 5-30 A
        self.register_buffer('angle_scale', torch.tensor(30.0))   # 角度典型范围 60-120 度
    
    def _create_crystal_system_mapping(self):
        """创建 EG 到晶系的向量化映射"""
        crystal_type = torch.zeros(101, dtype=torch.int64)
        
        for eg_num in range(1, 102):  # EG 编号 1-101
            cs = EG_TO_CRYSTAL_SYSTEM.get(eg_num, 'orthorhombic')
            crystal_type[eg_num - 1] = CRYSTAL_SYSTEM_TO_INDEX[cs]
        
        self.register_buffer('crystal_type', crystal_type)
    
    def forward(self, cell_params, eg_indices):
        """向量化的晶系约束损失计算"""
        a, b, c, alpha, beta, gamma = torch.split(cell_params, 1, dim=-1)
        device = cell_params.device
        
        # 获取每个样本对应的晶系类型（确保在正确的设备上）
        crystal_type_device = self.crystal_type.to(device)
        crystal_idx = crystal_type_device[eg_indices - 1]  # (B,) 输入应为 1-101
        
        # 归一化参数（与 CombinedLoss 保持一致）
        length_scale = self.length_scale.to(device)
        angle_scale = self.angle_scale.to(device)
        
        a_norm = a / length_scale
        b_norm = b / length_scale
        c_norm = c / length_scale
        alpha_norm = alpha / angle_scale
        beta_norm = beta / angle_scale
        gamma_norm = gamma / angle_scale
        
        total_loss = torch.tensor(0.0, device=device)
        
        # 立方晶系: a=b=c, alpha=beta=gamma=90
        mask = (crystal_idx == 6)
        if torch.any(mask):
            loss = (F.mse_loss(a_norm[mask], b_norm[mask], reduction='mean') +
                    F.mse_loss(a_norm[mask], c_norm[mask], reduction='mean') +
                    F.mse_loss(b_norm[mask], c_norm[mask], reduction='mean') +
                    F.mse_loss(alpha_norm[mask], torch.full_like(a_norm[mask], 90.0/angle_scale), reduction='mean') +
                    F.mse_loss(beta_norm[mask], torch.full_like(a_norm[mask], 90.0/angle_scale), reduction='mean') +
                    F.mse_loss(gamma_norm[mask], torch.full_like(a_norm[mask], 90.0/angle_scale), reduction='mean'))
            total_loss += loss * torch.sum(mask)
        
        # 四方晶系: a=b, alpha=beta=gamma=90
        mask = (crystal_idx == 3)
        if torch.any(mask):
            loss = (F.mse_loss(a_norm[mask], b_norm[mask], reduction='mean') +
                    F.mse_loss(alpha_norm[mask], torch.full_like(a_norm[mask], 90.0/angle_scale), reduction='mean') +
                    F.mse_loss(beta_norm[mask], torch.full_like(a_norm[mask], 90.0/angle_scale), reduction='mean') +
                    F.mse_loss(gamma_norm[mask], torch.full_like(a_norm[mask], 90.0/angle_scale), reduction='mean'))
            total_loss += loss * torch.sum(mask)
        
        # 六方晶系: a=b, alpha=beta=90, gamma=120
        mask = (crystal_idx == 4)
        if torch.any(mask):
            loss = (F.mse_loss(a_norm[mask], b_norm[mask], reduction='mean') +
                    F.mse_loss(alpha_norm[mask], torch.full_like(a_norm[mask], 90.0/angle_scale), reduction='mean') +
                    F.mse_loss(beta_norm[mask], torch.full_like(a_norm[mask], 90.0/angle_scale), reduction='mean') +
                    F.mse_loss(gamma_norm[mask], torch.full_like(a_norm[mask], 120.0/angle_scale), reduction='mean'))
            total_loss += loss * torch.sum(mask)
        
        # 三方晶系: a=b, alpha=beta=90, gamma=120（与六方相同约束）
        mask = (crystal_idx == 5)
        if torch.any(mask):
            loss = (F.mse_loss(a_norm[mask], b_norm[mask], reduction='mean') +
                    F.mse_loss(alpha_norm[mask], torch.full_like(a_norm[mask], 90.0/angle_scale), reduction='mean') +
                    F.mse_loss(beta_norm[mask], torch.full_like(a_norm[mask], 90.0/angle_scale), reduction='mean') +
                    F.mse_loss(gamma_norm[mask], torch.full_like(a_norm[mask], 120.0/angle_scale), reduction='mean'))
            total_loss += loss * torch.sum(mask)
        
        # 正交晶系: alpha=beta=gamma=90
        mask = (crystal_idx == 2)
        if torch.any(mask):
            loss = (F.mse_loss(alpha_norm[mask], torch.full_like(alpha_norm[mask], 90.0/angle_scale), reduction='mean') +
                    F.mse_loss(beta_norm[mask], torch.full_like(alpha_norm[mask], 90.0/angle_scale), reduction='mean') +
                    F.mse_loss(gamma_norm[mask], torch.full_like(alpha_norm[mask], 90.0/angle_scale), reduction='mean'))
            total_loss += loss * torch.sum(mask)
        
        # 单斜晶系: alpha=gamma=90
        mask = (crystal_idx == 1)
        if torch.any(mask):
            loss = (F.mse_loss(alpha_norm[mask], torch.full_like(alpha_norm[mask], 90.0/angle_scale), reduction='mean') +
                    F.mse_loss(gamma_norm[mask], torch.full_like(alpha_norm[mask], 90.0/angle_scale), reduction='mean'))
            total_loss += loss * torch.sum(mask)
        
        # 三斜晶系: 无约束
        # mask = (crystal_idx == 0)
        
        # 归一化损失：除以 batch size
        batch_size = cell_params.size(0)
        return total_loss / torch.max(torch.tensor(batch_size, device=device), torch.tensor(1.0, device=device))


def eg_num_to_crystal_system_index(eg_num):
    """
    将 EG 编号转换为晶系索引
    
    Args:
        eg_num: int or torch.Tensor - EG 编号 (1-101)
    
    Returns:
        crystal_system_index: int or torch.Tensor - 晶系索引 (0-6)
    """
    if isinstance(eg_num, torch.Tensor):
        crystal_type = torch.zeros_like(eg_num)
        for idx, (eg, cs) in enumerate(EG_TO_CRYSTAL_SYSTEM.items()):
            crystal_type[eg_num == eg] = CRYSTAL_SYSTEM_TO_INDEX[cs]
        return crystal_type
    else:
        cs = EG_TO_CRYSTAL_SYSTEM.get(eg_num, 'orthorhombic')
        return CRYSTAL_SYSTEM_TO_INDEX[cs]


def get_crystal_system(eg_index):
    return EG_TO_CRYSTAL_SYSTEM.get(eg_index, 'orthorhombic')
