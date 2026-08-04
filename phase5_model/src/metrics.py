"""
评估指标计算模块
包含分类任务和回归任务的各种指标实现
"""

import numpy as np
import torch

def top_k_accuracy(y_true, y_pred_probs, k=1):
    """
    计算Top-K准确率
    
    Args:
        y_true: np.ndarray or torch.Tensor - 真实标签 (N,)
        y_pred_probs: np.ndarray or torch.Tensor - 预测概率 (N, num_classes)
        k: int - Top-K值
    
    Returns:
        accuracy: float - Top-K准确率
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred_probs, torch.Tensor):
        y_pred_probs = y_pred_probs.cpu().numpy()
    
    # 获取前K个预测的索引
    top_k_indices = np.argsort(y_pred_probs, axis=1)[:, -k:]
    
    # 检查真实标签是否在前K个预测中
    correct = 0
    for i in range(len(y_true)):
        if y_true[i] in top_k_indices[i]:
            correct += 1
    
    return correct / len(y_true)

def confusion_matrix(y_true, y_pred, num_classes=None):
    """
    计算混淆矩阵
    
    Args:
        y_true: np.ndarray or torch.Tensor - 真实标签 (N,)
        y_pred: np.ndarray or torch.Tensor - 预测标签 (N,)
        num_classes: int - 类别数（可选）
    
    Returns:
        cm: np.ndarray - 混淆矩阵 (num_classes, num_classes)
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    
    if num_classes is None:
        num_classes = max(np.max(y_true), np.max(y_pred)) + 1
    
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    
    return cm

def precision_recall_f1(y_true, y_pred, num_classes=None):
    """
    计算精确率、召回率和F1分数
    
    Args:
        y_true: np.ndarray or torch.Tensor - 真实标签 (N,)
        y_pred: np.ndarray or torch.Tensor - 预测标签 (N,)
        num_classes: int - 类别数（可选）
    
    Returns:
        precision: np.ndarray - 每个类别的精确率
        recall: np.ndarray - 每个类别的召回率
        f1: np.ndarray - 每个类别的F1分数
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    
    if num_classes is None:
        num_classes = max(np.max(y_true), np.max(y_pred)) + 1
    
    precision = np.zeros(num_classes)
    recall = np.zeros(num_classes)
    f1 = np.zeros(num_classes)
    
    for c in range(num_classes):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        
        precision[c] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall[c] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1[c] = 2 * precision[c] * recall[c] / (precision[c] + recall[c]) if (precision[c] + recall[c]) > 0 else 0.0
    
    return precision, recall, f1

def macro_average_f1(y_true, y_pred, num_classes=None):
    """
    计算宏平均F1分数
    
    Args:
        y_true: np.ndarray or torch.Tensor - 真实标签 (N,)
        y_pred: np.ndarray or torch.Tensor - 预测标签 (N,)
        num_classes: int - 类别数（可选）
    
    Returns:
        macro_f1: float - 宏平均F1分数
    """
    _, _, f1 = precision_recall_f1(y_true, y_pred, num_classes)
    return np.mean(f1)

def micro_average_f1(y_true, y_pred, num_classes=None):
    """
    计算微平均F1分数
    
    Args:
        y_true: np.ndarray or torch.Tensor - 真实标签 (N,)
        y_pred: np.ndarray or torch.Tensor - 预测标签 (N,)
        num_classes: int - 类别数（可选）
    
    Returns:
        micro_f1: float - 微平均F1分数
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    
    tp = np.sum(y_true == y_pred)
    total = len(y_true)
    
    if total == 0:
        return 0.0
    
    return tp / total

# ==================== 回归指标 ====================

def mae(y_true, y_pred):
    """
    计算平均绝对误差
    
    Args:
        y_true: np.ndarray or torch.Tensor - 真实值 (N, d)
        y_pred: np.ndarray or torch.Tensor - 预测值 (N, d)
    
    Returns:
        error: float or np.ndarray - 平均绝对误差
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    
    return np.mean(np.abs(y_pred - y_true), axis=0)

def mse(y_true, y_pred):
    """
    计算均方误差
    
    Args:
        y_true: np.ndarray or torch.Tensor - 真实值 (N, d)
        y_pred: np.ndarray or torch.Tensor - 预测值 (N, d)
    
    Returns:
        error: float or np.ndarray - 均方误差
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    
    return np.mean((y_pred - y_true) ** 2, axis=0)

def rmse(y_true, y_pred):
    """
    计算均方根误差
    
    Args:
        y_true: np.ndarray or torch.Tensor - 真实值 (N, d)
        y_pred: np.ndarray or torch.Tensor - 预测值 (N, d)
    
    Returns:
        error: float or np.ndarray - 均方根误差
    """
    return np.sqrt(mse(y_true, y_pred))

def mape(y_true, y_pred, eps=1e-6):
    """
    计算平均绝对百分比误差
    
    Args:
        y_true: np.ndarray or torch.Tensor - 真实值 (N, d)
        y_pred: np.ndarray or torch.Tensor - 预测值 (N, d)
        eps: float - 避免除零的小值
    
    Returns:
        error: float or np.ndarray - 平均绝对百分比误差
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    
    return np.mean(np.abs(y_pred - y_true) / (np.abs(y_true) + eps), axis=0) * 100

def r2_score(y_true, y_pred):
    """
    计算R²分数
    
    Args:
        y_true: np.ndarray or torch.Tensor - 真实值 (N, d)
        y_pred: np.ndarray or torch.Tensor - 预测值 (N, d)
    
    Returns:
        r2: float or np.ndarray - R²分数
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    
    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    ss_tot = np.sum((y_true - np.mean(y_true, axis=0)) ** 2, axis=0)
    
    return 1 - ss_res / ss_tot

def cell_volume_error(y_true, y_pred):
    """
    计算晶胞体积误差
    
    Args:
        y_true: np.ndarray or torch.Tensor - 真实晶胞参数 (N, 6)
                [a, b, c, alpha, beta, gamma]
        y_pred: np.ndarray or torch.Tensor - 预测晶胞参数 (N, 6)
    
    Returns:
        volume_error: np.ndarray - 体积误差 (N,)
        mean_volume_error: float - 平均体积误差
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    
    def compute_volume(params):
        """计算晶胞体积"""
        a, b, c, alpha, beta, gamma = params
        
        # 转换为弧度
        alpha_rad = alpha * np.pi / 180
        beta_rad = beta * np.pi / 180
        gamma_rad = gamma * np.pi / 180
        
        # 计算体积
        volume = a * b * c * np.sqrt(
            1 + 2 * np.cos(alpha_rad) * np.cos(beta_rad) * np.cos(gamma_rad) -
            np.cos(alpha_rad) ** 2 - np.cos(beta_rad) ** 2 - np.cos(gamma_rad) ** 2
        )
        
        return volume
    
    # 计算真实体积和预测体积
    true_volumes = np.array([compute_volume(row) for row in y_true])
    pred_volumes = np.array([compute_volume(row) for row in y_pred])
    
    # 计算体积误差
    volume_error = np.abs(pred_volumes - true_volumes)
    
    return volume_error, np.mean(volume_error)

# ==================== 综合指标 ====================

def combined_score(cls_metrics, reg_metrics, weights=None):
    """
    计算综合得分
    
    Args:
        cls_metrics: dict - 分类指标
        reg_metrics: dict - 回归指标
        weights: dict - 权重配置
    
    Returns:
        score: float - 综合得分
    """
    if weights is None:
        weights = {'accuracy': 0.5, 'f1': 0.3, 'r2': 0.2}
    
    score = 0.0
    
    # 分类指标贡献
    if 'top1_acc' in cls_metrics:
        score += cls_metrics['top1_acc'] * weights.get('accuracy', 0.5)
    if 'macro_f1' in cls_metrics:
        score += cls_metrics['macro_f1'] * weights.get('f1', 0.3)
    
    # 回归指标贡献
    if 'r2' in reg_metrics:
        avg_r2 = np.mean(reg_metrics['r2']) if hasattr(reg_metrics['r2'], '__iter__') else reg_metrics['r2']
        score += avg_r2 * weights.get('r2', 0.2)
    
    return score

if __name__ == '__main__':
    # 测试指标计算
    np.random.seed(42)
    
    # 测试分类指标
    y_true = np.random.randint(0, 10, 100)
    y_pred_probs = np.random.rand(100, 10)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    print("=== 分类指标测试 ===")
    print(f"Top-1准确率: {top_k_accuracy(y_true, y_pred_probs, k=1):.4f}")
    print(f"Top-5准确率: {top_k_accuracy(y_true, y_pred_probs, k=5):.4f}")
    print(f"宏平均F1: {macro_average_f1(y_true, y_pred, num_classes=10):.4f}")
    print(f"微平均F1: {micro_average_f1(y_true, y_pred, num_classes=10):.4f}")
    
    # 测试回归指标
    y_true_reg = np.random.rand(100, 6) * 100
    y_pred_reg = y_true_reg + np.random.randn(100, 6) * 2
    
    print("\n=== 回归指标测试 ===")
    print(f"MAE: {mae(y_true_reg, y_pred_reg)}")
    print(f"RMSE: {rmse(y_true_reg, y_pred_reg)}")
    print(f"MAPE: {mape(y_true_reg, y_pred_reg)}")
    print(f"R²: {r2_score(y_true_reg, y_pred_reg)}")
    
    # 测试晶胞体积误差
    cell_true = np.array([[10, 10, 10, 90, 90, 90], [15, 15, 15, 90, 90, 90]])
    cell_pred = np.array([[10.1, 9.9, 10.0, 90.1, 89.9, 90.0], [15.2, 14.8, 15.0, 90.0, 90.0, 90.0]])
    vol_errors, mean_vol_error = cell_volume_error(cell_true, cell_pred)
    print(f"\n晶胞体积误差: {vol_errors}")
    print(f"平均体积误差: {mean_vol_error:.2f}")