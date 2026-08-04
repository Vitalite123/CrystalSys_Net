import numpy as np
import torch

# Cu Kα 波长 (Å)
LAMBDA_CU = 1.54056

# 默认预处理配置
PREPROCESS_CONFIG = {
    'theta': {
        'method': 'zscore',
        'mean': 25.0,
        'std': 15.0
    },
    'intensity': {
        'method': 'max_normalize',
        'min': 0.0,
        'max': 1.0
    },
    'fwhm': {
        'method': 'zscore',
        'mean': 0.2,
        'std': 0.15
    },
    'd_squared': {
        'method': 'log_zscore',
        'eps': 1e-6,
        'mean': 0.0,
        'std': 1.0
    }
}

def compute_d_squared(theta_deg):
    """
    根据2θ角度计算d-spacing的平方
    
    Args:
        theta_deg: np.ndarray or torch.Tensor - 2θ角度（度）
    
    Returns:
        d_squared: np.ndarray or torch.Tensor - d-spacing 的平方
    """
    is_tensor = isinstance(theta_deg, torch.Tensor)
    eps = 1e-10  # 避免除零
    
    if is_tensor:
        theta_rad = theta_deg * torch.pi / 180.0
        sin_theta = torch.sin(theta_rad)
        sin_theta = torch.clamp(sin_theta, min=eps)
    else:
        theta_rad = theta_deg * np.pi / 180.0
        sin_theta = np.sin(theta_rad)
        sin_theta = np.clip(sin_theta, eps, None)
    
    d_squared = (LAMBDA_CU ** 2) / (4 * sin_theta ** 2)
    
    return d_squared

def normalize_theta(theta, config=None):
    """
    2θ Z-score 标准化
    
    Args:
        theta: np.ndarray or torch.Tensor - 峰位角度
        config: dict - 配置参数
    
    Returns:
        theta_norm: np.ndarray or torch.Tensor - 标准化后的角度
    """
    if config is None:
        config = PREPROCESS_CONFIG['theta']
    
    mean = config['mean']
    std = config['std']
    
    if isinstance(theta, torch.Tensor):
        return (theta - mean) / std
    else:
        return (theta - mean) / std

def normalize_intensity(intensity, config=None):
    """
    强度最大归一化
    
    Args:
        intensity: np.ndarray or torch.Tensor - 峰强度
        config: dict - 配置参数
    
    Returns:
        intensity_norm: np.ndarray or torch.Tensor - 归一化后的强度
    """
    if config is None:
        config = PREPROCESS_CONFIG['intensity']
    
    if isinstance(intensity, torch.Tensor):
        max_val = intensity.max(dim=-1, keepdim=True)[0]
        max_val = torch.clamp(max_val, min=1e-6)
        return intensity / max_val
    else:
        max_val = np.max(intensity)
        if max_val < 1e-6:
            max_val = 1e-6
        return intensity / max_val

def normalize_fwhm(fwhm, config=None):
    """
    FWHM Z-score 标准化
    
    Args:
        fwhm: np.ndarray or torch.Tensor - 半峰宽
        config: dict - 配置参数
    
    Returns:
        fwhm_norm: np.ndarray or torch.Tensor - 标准化后的半峰宽
    """
    if config is None:
        config = PREPROCESS_CONFIG['fwhm']
    
    mean = config['mean']
    std = config['std']
    
    if isinstance(fwhm, torch.Tensor):
        return (fwhm - mean) / std
    else:
        return (fwhm - mean) / std

def normalize_d_squared(d_squared, config=None):
    """
    d² 对数变换 + Z-score 标准化
    
    Args:
        d_squared: np.ndarray or torch.Tensor - d-spacing 的平方
        config: dict - 配置参数
    
    Returns:
        d_squared_norm: np.ndarray or torch.Tensor - 标准化后的 d²
    """
    if config is None:
        config = PREPROCESS_CONFIG['d_squared']
    
    eps = config['eps']
    mean = config['mean']
    std = config['std']
    
    if isinstance(d_squared, torch.Tensor):
        d_squared_log = torch.log(d_squared + eps)
        return (d_squared_log - mean) / std
    else:
        d_squared_log = np.log(d_squared + eps)
        return (d_squared_log - mean) / std

def process_peaks(theta, intensity, fwhm, max_peaks=20):
    """
    处理峰值表：排序、截取/填充、掩码生成
    
    Args:
        theta: np.ndarray - 峰位角度
        intensity: np.ndarray - 峰强度
        fwhm: np.ndarray - 半峰宽
        max_peaks: int - 最大峰数
    
    Returns:
        theta_out: np.ndarray - 处理后的峰位角度 (max_peaks,)
        intensity_out: np.ndarray - 处理后的峰强度 (max_peaks,)
        fwhm_out: np.ndarray - 处理后的半峰宽 (max_peaks,)
        mask: np.ndarray - 有效峰掩码 (max_peaks,) 1=真实峰, 0=填充
    """
    num_peaks = len(theta)
    
    if num_peaks == 0:
        return (
            np.zeros(max_peaks, dtype=np.float32),
            np.zeros(max_peaks, dtype=np.float32),
            np.zeros(max_peaks, dtype=np.float32),
            np.zeros(max_peaks, dtype=np.float32)
        )
    
    # 按强度降序排序
    sorted_indices = np.argsort(intensity)[::-1]
    
    if num_peaks <= max_peaks:
        # 峰数不足，需要填充
        theta_out = np.zeros(max_peaks, dtype=np.float32)
        intensity_out = np.zeros(max_peaks, dtype=np.float32)
        fwhm_out = np.zeros(max_peaks, dtype=np.float32)
        mask = np.zeros(max_peaks, dtype=np.float32)
        
        theta_out[:num_peaks] = theta[sorted_indices]
        intensity_out[:num_peaks] = intensity[sorted_indices]
        fwhm_out[:num_peaks] = fwhm[sorted_indices]
        mask[:num_peaks] = 1.0
    else:
        # 峰数超过，截取前 max_peaks 个
        top_indices = sorted_indices[:max_peaks]
        theta_out = theta[top_indices].astype(np.float32)
        intensity_out = intensity[top_indices].astype(np.float32)
        fwhm_out = fwhm[top_indices].astype(np.float32)
        mask = np.ones(max_peaks, dtype=np.float32)
    
    return theta_out, intensity_out, fwhm_out, mask

def preprocess_features(theta, intensity, fwhm, config=None):
    """
    多特征预处理函数
    
    Args:
        theta: np.ndarray - 峰位角度
        intensity: np.ndarray - 峰强度
        fwhm: np.ndarray - 半峰宽
        config: dict - 预处理配置
    
    Returns:
        features: dict - 包含所有预处理后特征的字典
    """
    if config is None:
        config = PREPROCESS_CONFIG
    
    # 计算 d²
    d_squared = compute_d_squared(theta)
    
    # 分别归一化
    theta_norm = normalize_theta(theta, config['theta'])
    intensity_norm = normalize_intensity(intensity, config['intensity'])
    fwhm_norm = normalize_fwhm(fwhm, config['fwhm'])
    d_squared_norm = normalize_d_squared(d_squared, config['d_squared'])
    
    # 处理缺失值
    fwhm_norm = np.where(fwhm > 0, fwhm_norm, config['fwhm']['mean'])
    intensity_norm = np.where(intensity > 0, intensity_norm, 0.0)
    d_squared_norm = np.where(theta > 0, d_squared_norm, 0.0)
    
    return {
        'theta': theta_norm,
        'intensity': intensity_norm,
        'fwhm': fwhm_norm,
        'd_squared': d_squared_norm,
        'd_squared_raw': d_squared
    }

def preprocess_single_sample(peaks, max_peaks=20, config=None):
    """
    预处理单个样本
    
    Args:
        peaks: dict - 包含峰位信息的字典
        max_peaks: int - 最大峰数
        config: dict - 预处理配置
    
    Returns:
        result: dict - 预处理结果
    """
    theta = peaks['theta']
    intensity = peaks['intensity']
    fwhm = peaks['fwhm']
    
    # 处理峰值表（排序、截取/填充）
    theta_proc, intensity_proc, fwhm_proc, mask = process_peaks(theta, intensity, fwhm, max_peaks)
    
    # 特征预处理
    features = preprocess_features(theta_proc, intensity_proc, fwhm_proc, config)
    
    return {
        'theta': theta_proc,
        'intensity': intensity_proc,
        'fwhm': fwhm_proc,
        'theta_norm': features['theta'],
        'intensity_norm': features['intensity'],
        'fwhm_norm': features['fwhm'],
        'd_squared_norm': features['d_squared'],
        'd_squared_raw': features['d_squared_raw'],
        'mask': mask
    }

if __name__ == '__main__':
    # 测试预处理模块
    np.random.seed(42)
    
    # 生成模拟峰位数据
    theta = np.array([8.02, 8.92, 9.18, 9.94, 11.98, 12.56, 13.30, 14.00, 14.68, 14.88,
                      15.60, 15.98, 17.36, 17.80, 19.34, 20.02, 20.42, 20.94, 21.84, 22.26], dtype=np.float32)
    intensity = np.array([28.62, 15.22, 11.06, 2.39, 7.28, 3.05, 2.89, 9.14, 5.60, 5.98,
                          8.77, 8.57, 4.45, 4.62, 6.55, 4.40, 10.34, 14.17, 2.57, 9.33], dtype=np.float32)
    fwhm = np.array([0.0957, 0.1250, 0.0950, 0.1098, 0.1105, 0.1029, 0.1119, 0.1045, 0.0757, 0.1105,
                     0.1102, 0.1331, 0.1037, 0.1257, 0.1365, 0.1135, 0.1094, 0.1457, 0.0907, 0.1239], dtype=np.float32)
    
    print("原始数据:")
    print(f"theta: {theta[:5]}...")
    print(f"intensity: {intensity[:5]}...")
    print(f"fwhm: {fwhm[:5]}...")
    
    # 测试d²计算
    d_squared = compute_d_squared(theta)
    print(f"\nd²计算结果: {d_squared[:5]}...")
    
    # 测试预处理
    features = preprocess_features(theta, intensity, fwhm)
    print(f"\n预处理结果:")
    print(f"theta_norm: {features['theta'][:5]}...")
    print(f"intensity_norm: {features['intensity'][:5]}...")
    print(f"fwhm_norm: {features['fwhm'][:5]}...")
    print(f"d_squared_norm: {features['d_squared'][:5]}...")
    
    # 测试process_peaks
    print(f"\n测试process_peaks (max_peaks=15):")
    theta_proc, intensity_proc, fwhm_proc, mask = process_peaks(theta[:10], intensity[:10], fwhm[:10], max_peaks=15)
    print(f"theta_proc: {theta_proc}")
    print(f"intensity_proc: {intensity_proc}")
    print(f"mask: {mask}")