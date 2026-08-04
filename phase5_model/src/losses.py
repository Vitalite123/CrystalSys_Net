"""
Loss function module
Contains classification loss, regression loss, auxiliary loss, and physics constraint loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .crystal_system_constraint import CrystalSystemConstraintLoss


class ClassificationLoss(nn.Module):
    """Extinction group classification loss (cross-entropy with label smoothing)"""
    
    def __init__(self, label_smoothing=0.1):
        super().__init__()
        self.loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    
    def forward(self, pred_eg, target_eg):
        """
        Args:
            pred_eg: (B, num_eg) - EG classification logits
            target_eg: (B,) - Ground truth EG indices
        
        Returns:
            loss: scalar - Classification loss
        """
        return self.loss_fn(pred_eg, target_eg)


class MAPELoss(nn.Module):
    """Mean Absolute Percentage Error loss"""
    
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps
    
    def forward(self, y_pred, y_true):
        """
        Args:
            y_pred: (B, 6) - Predicted cell parameters
            y_true: (B, 6) - Ground truth cell parameters
        
        Returns:
            loss: scalar - MAPE loss
        """
        mask = (y_true != 0).float()
        error = torch.abs(y_pred - y_true) / (torch.abs(y_true) + self.eps)
        return torch.mean(error * mask)


class RegressionLoss(nn.Module):
    """Regression loss wrapper - wraps CombinedLoss with default weights"""
    
    def __init__(self, mae_weight=0.7, mse_weight=0.3, volume_weight=0.1):
        super().__init__()
        self.loss_fn = CombinedLoss(mae_weight=mae_weight, mse_weight=mse_weight, volume_weight=volume_weight)
    
    def forward(self, y_pred, y_true, eg_idx=None):
        """
        Args:
            y_pred: (B, 6) - Predicted cell parameters
            y_true: (B, 6) - Ground truth cell parameters
            eg_idx: (B,) - EG indices (optional, for crystal system specific handling)
        
        Returns:
            loss: scalar - Regression loss
        """
        return self.loss_fn(y_pred, y_true)


class CombinedLoss(nn.Module):
    """Combined loss (MAE + MSE) with per-parameter independent normalization and volume loss"""
    
    def __init__(self, mae_weight=0.7, mse_weight=0.3, normalize=True, volume_weight=0.1):
        """
        Args:
            mae_weight: Weight for MAE loss
            mse_weight: Weight for MSE loss
            normalize: Whether to normalize the loss
            volume_weight: Weight for volume loss
        """
        super().__init__()
        self.mae_weight = mae_weight
        self.mse_weight = mse_weight
        self.volume_weight = volume_weight
        self.normalize = normalize
        self.mae_fn = nn.L1Loss(reduction='none')  # Use 'none' for per-parameter loss
        self.mse_fn = nn.MSELoss(reduction='none')  # Use 'none' for per-parameter loss
        
        # Per-parameter independent normalization scales
        # Based on typical zeolite crystal parameter ranges
        # Index 0-2: a, b, c (Angstrom) - typical range 5-30 A
        # Index 3-5: alpha, beta, gamma (degrees) - typical range 60-120 degree
        self.register_buffer('scale_lengths', torch.tensor([15.0, 15.0, 15.0]))   # a, b, c scale
        # 角度归一化：使用相对于90°的偏移量，更好地处理六方晶系的120°
        # alpha, beta 通常接近90°，gamma 在六方晶系中为120°
        self.register_buffer('scale_angles', torch.tensor([30.0, 30.0, 30.0]))    # alpha, beta, gamma scale
        self.register_buffer('angle_reference', torch.tensor([90.0, 90.0, 90.0]))  # 角度参考值
        
        # Volume normalization scale (typical volume range: 100-22500 A^3 based on 95% percentile)
        self.register_buffer('scale_volume', torch.tensor(5000.0))  # volume scale
        # Maximum allowed volume for clipping (50x50x50 = 125000 A^3)
        self.register_buffer('max_volume', torch.tensor(125000.0))
    
    def forward(self, y_pred, y_true, reduction='mean'):
        """
        Args:
            y_pred: (B, 6) or (B, N, 6) - Predicted cell parameters [a, b, c, alpha, beta, gamma]
            y_true: (B, 6) or (B, 1, 6) - Ground truth cell parameters
            reduction: 'mean' (default) or 'none' - How to reduce the loss
        
        Returns:
            loss: scalar or (B,) - Combined loss with per-parameter normalization
        """
        # Handle (B, N, 6) input shape for TopN predictions
        original_shape = y_pred.shape
        if len(original_shape) == 3:
            # (B, N, 6) -> (B*N, 6)
            B, N = original_shape[0], original_shape[1]
            y_pred_flat = y_pred.view(-1, 6)
            # Expand target to match: (B, 6) -> (B*N, 6) or (B, 1, 6) -> (B*N, 6)
            if len(y_true.shape) == 3:
                y_true_flat = y_true.repeat(1, N, 1).view(-1, 6)
            else:
                y_true_flat = y_true.repeat(N, 1)
        else:
            y_pred_flat = y_pred
            y_true_flat = y_true
        
        if self.normalize:
            # Split parameters
            pred_lengths = y_pred_flat[:, :3]   # a, b, c
            pred_angles = y_pred_flat[:, 3:6]   # alpha, beta, gamma
            true_lengths = y_true_flat[:, :3]
            true_angles = y_true_flat[:, 3:6]
            
            # Normalize separately with independent scales
            pred_lengths_norm = pred_lengths / self.scale_lengths.to(y_pred.device)
            true_lengths_norm = true_lengths / self.scale_lengths.to(y_pred.device)
            
            # 角度归一化：使用相对于参考值的偏移量
            # 这样可以更好地处理六方晶系的 gamma=120°
            angle_ref = self.angle_reference.to(y_pred.device)
            angle_scale = self.scale_angles.to(y_pred.device)
            pred_angles_norm = (pred_angles - angle_ref) / angle_scale
            true_angles_norm = (true_angles - angle_ref) / angle_scale
            
            # Compute losses for lengths (keep per-sample)
            mae_lengths = self.mae_fn(pred_lengths_norm, true_lengths_norm).mean(dim=-1)  # (B*N,)
            mse_lengths = self.mse_fn(pred_lengths_norm, true_lengths_norm).mean(dim=-1)  # (B*N,)
            
            # Compute losses for angles (keep per-sample)
            mae_angles = self.mae_fn(pred_angles_norm, true_angles_norm).mean(dim=-1)  # (B*N,)
            mse_angles = self.mse_fn(pred_angles_norm, true_angles_norm).mean(dim=-1)  # (B*N,)
            
            # Combine with equal weights
            mae_loss = mae_lengths + mae_angles  # (B*N,)
            mse_loss = mse_lengths + mse_angles  # (B*N,)
        else:
            mae_loss = self.mae_fn(y_pred_flat, y_true_flat).mean(dim=-1)  # (B*N,)
            mse_loss = self.mse_fn(y_pred_flat, y_true_flat).mean(dim=-1)  # (B*N,)
        
        # Compute volume loss
        # Volume = a * b * c (approximation for orthogonal systems)
        # For non-orthogonal systems, this is a simplified approximation
        pred_volume = y_pred_flat[:, 0] * y_pred_flat[:, 1] * y_pred_flat[:, 2]  # (B*N,)
        true_volume = y_true_flat[:, 0] * y_true_flat[:, 1] * y_true_flat[:, 2]  # (B*N,)
        
        # Clip extreme volume values to prevent overflow and stabilize training
        # Maximum volume is set to 50x50x50 = 125000 A^3
        max_vol = self.max_volume.to(y_pred.device)
        pred_volume = torch.clamp(pred_volume, min=0.0, max=max_vol)
        true_volume = torch.clamp(true_volume, min=0.0, max=max_vol)
        
        # Normalize volume
        pred_volume_norm = pred_volume / self.scale_volume.to(y_pred.device)
        true_volume_norm = true_volume / self.scale_volume.to(y_pred.device)
        
        # Volume loss (MSE)
        volume_loss = self.mse_fn(pred_volume_norm, true_volume_norm)  # (B*N,)
        
        # Combine all losses
        combined_loss = (self.mae_weight * mae_loss + 
                        self.mse_weight * mse_loss + 
                        self.volume_weight * volume_loss)  # (B*N,)
        
        # Reshape back to (B, N) if needed
        if len(original_shape) == 3:
            combined_loss = combined_loss.view(B, N)
        
        # Apply reduction
        if reduction == 'mean':
            return combined_loss.mean()
        elif reduction == 'none':
            return combined_loss
        else:
            raise ValueError(f"Unknown reduction: {reduction}")


class RMSELoss(nn.Module):
    """Root Mean Squared Error loss"""
    
    def __init__(self):
        super().__init__()
    
    def forward(self, y_pred, y_true):
        """
        Args:
            y_pred: (B, 6) - Predicted cell parameters
            y_true: (B, 6) - Ground truth cell parameters
        
        Returns:
            loss: scalar - RMSE loss
        """
        return torch.sqrt(torch.mean((y_pred - y_true) ** 2))


class EnsembleAuxiliaryLoss(nn.Module):
    """Ensemble auxiliary loss (individual losses from all regressors)"""
    
    def __init__(self):
        super().__init__()
    
    def forward(self, all_preds, target_cell, eg_probs):
        """
        Args:
            all_preds: (B, 6, num_eg) - Outputs from all regressors
            target_cell: (B, 6) - Ground truth cell parameters
            eg_probs: (B, num_eg) - EG classification probabilities
        
        Returns:
            aux_loss: scalar - Auxiliary loss
        """
        errors = torch.abs(all_preds - target_cell.unsqueeze(2))
        per_regressor_loss = errors.mean(dim=1)
        weighted_loss = per_regressor_loss * eg_probs
        aux_loss = weighted_loss.sum(dim=1).mean()
        
        return aux_loss


class PhysicsConstraintLoss(nn.Module):
    """
    Soft physics constraint loss.
    Uses ReLU-based penalty for values outside allowed ranges.
    Constraints are based on actual dataset statistics.
    """
    
    def __init__(self, lambda_range=0.01, lambda_angle=0.01):
        super().__init__()
        self.lambda_range = lambda_range
        self.lambda_angle = lambda_angle
        
        # Length constraints (Angstrom) - based on actual statistics (4.5-75 A)
        self.length_bounds = torch.tensor([
            [4.5, 55.0],   # a
            [4.5, 60.0],   # b
            [4.5, 75.0]    # c
        ])
        
        # Angle constraints (degrees) - based on actual statistics (10-165 deg)
        self.angle_bounds = torch.tensor([
            [20.0, 160.0],  # alpha
            [10.0, 165.0],  # beta
            [20.0, 155.0]   # gamma
        ])
        
        # Angle sum constraint
        self.sum_min, self.sum_max = 85.0, 350.0
    
    def forward(self, pred_cell):
        """
        Compute physics constraint violation loss.
        
        Args:
            pred_cell: (B, 6) tensor - [a, b, c, alpha, beta, gamma]
        
        Returns:
            loss: scalar tensor - Constraint violation loss
        """
        device = pred_cell.device
        
        # Move bounds to device
        length_bounds = self.length_bounds.to(device)
        angle_bounds = self.angle_bounds.to(device)
        
        # Extract length and angle predictions
        lengths = pred_cell[:, :3]
        angles = pred_cell[:, 3:]
        
        # Length constraint loss
        length_lower_violation = torch.relu(length_bounds[:, 0] - lengths)
        length_upper_violation = torch.relu(lengths - length_bounds[:, 1])
        length_loss = (length_lower_violation + length_upper_violation).sum(dim=1).mean()
        
        # Angle constraint loss
        angle_lower_violation = torch.relu(angle_bounds[:, 0] - angles)
        angle_upper_violation = torch.relu(angles - angle_bounds[:, 1])
        angle_loss = (angle_lower_violation + angle_upper_violation).sum(dim=1).mean()
        
        # Angle sum constraint loss
        angle_sum = angles.sum(dim=1)
        sum_lower_violation = torch.relu(self.sum_min - angle_sum)
        sum_upper_violation = torch.relu(angle_sum - self.sum_max)
        sum_loss = (sum_lower_violation + sum_upper_violation).mean()
        
        # Total constraint loss
        total_loss = (
            self.lambda_range * length_loss +
            self.lambda_angle * (angle_loss + sum_loss)
        )
        
        return total_loss


class TotalLoss(nn.Module):
    """Total loss function with physics constraints and crystal system constraints"""
    
    def __init__(self, lambda_cls=1.0, lambda_reg=0.3, lambda_aux=0.1, 
                 lambda_constraint=0.001, lambda_crystal=0.1, lambda_volume=0.05, label_smoothing=0.1):
        super().__init__()
        self.lambda_cls = lambda_cls
        self.lambda_reg = lambda_reg
        self.lambda_aux = lambda_aux
        self.lambda_constraint = lambda_constraint  # Physics constraint weight
        self.lambda_crystal = lambda_crystal  # Crystal system constraint weight
        self.lambda_volume = lambda_volume  # Volume loss weight
        
        self.cls_loss_fn = ClassificationLoss(label_smoothing=label_smoothing)
        self.reg_loss_fn = CombinedLoss(mae_weight=0.5, mse_weight=0.5, volume_weight=lambda_volume)
        self.aux_loss_fn = EnsembleAuxiliaryLoss()
        self.constraint_loss_fn = PhysicsConstraintLoss()  # Add physics constraint loss
        self.crystal_loss_fn = CrystalSystemConstraintLoss()  # Add crystal system constraint loss
    
    def forward(self, pred_eg, pred_cell, all_preds, target_eg, target_cell, eg_num=None, top5_weights=None):
        """
        Args:
            pred_eg: (B, num_eg) - EG classification logits
            pred_cell: (B, 5, 7) - Top5输出，每个包含 [EG索引, a, b, c, alpha, beta, gamma]
            all_preds: (B, 6, num_eg) - Outputs from all regressors (Ensemble mode)
            target_eg: (B,) - Ground truth EG indices (0-100)
            target_cell: (B, 6) - Ground truth cell parameters
            eg_num: (B,) - EG numbers (1-101) for crystal system constraint
            top5_weights: (B, 5) - Top5回归器的权重（用于损失计算）
        
        Returns:
            total_loss: scalar - Total loss
            loss_dict: dict - Individual loss components
        """
        # Classification loss
        loss_cls = self.cls_loss_fn(pred_eg, target_eg)
        
        # Regression loss: 使用 Top5 损失加权平均（修正后）
        # pred_cell: (B, 5, 7) -> 提取晶胞参数部分 (B, 5, 6)
        top5_cell_params = pred_cell[:, :, 1:]  # (B, 5, 6) - 保持原始预测不变
        
        # 使用 Top5 权重对损失值进行加权平均
        if top5_weights is not None:
            # 步骤1: Top1 权重加倍
            weights_adjusted = top5_weights.clone()
            weights_adjusted[:, 0] = weights_adjusted[:, 0] * 2  # Top1 权重加倍
            
            # 步骤2: 归一化权重
            weights_normalized = weights_adjusted / (weights_adjusted.sum(dim=1, keepdim=True) + 1e-8)
            
            # 步骤3: 分别计算每个 Top 的损失
            target_expanded = target_cell.unsqueeze(1)  # (B, 1, 6) -> (B, 5, 6) 通过广播
            losses_per_top = self.reg_loss_fn(top5_cell_params, target_expanded, reduction='none')  # (B, 5)
            
            # 步骤4: 损失值加权平均
            loss_reg_per_sample = torch.einsum('bi,bi->b', losses_per_top, weights_normalized)  # (B,)
            loss_reg = loss_reg_per_sample.mean()  # scalar
            
            # 加权融合预测（用于约束损失）
            weighted_pred = torch.einsum('bij,bi->bj', top5_cell_params, weights_normalized)  # (B, 6)
        else:
            # 如果没有提供权重，使用 Top1 计算损失
            loss_reg = self.reg_loss_fn(top5_cell_params[:, 0, :], target_cell)
            weighted_pred = top5_cell_params[:, 0, :]  # (B, 6)
        
        # Auxiliary loss (only in Ensemble mode)
        if all_preds is not None:
            eg_probs = F.softmax(pred_eg, dim=1)
            loss_aux = self.aux_loss_fn(all_preds, target_cell, eg_probs)
        else:
            loss_aux = torch.tensor(0.0, device=pred_eg.device)
        
        # Physics constraint loss: 使用加权融合后的预测
        loss_constraint = self.constraint_loss_fn(weighted_pred)
        
        # Crystal system constraint loss (NEW)
        # Use eg_num (1-101) for crystal system constraint
        # If eg_num is None, convert target_eg (0-100) to eg_num (1-101) by adding 1
        if eg_num is not None:
            crystal_eg_indices = eg_num
        else:
            # Convert classification index (0-100) to EG number (1-101)
            crystal_eg_indices = target_eg + 1
        loss_crystal = self.crystal_loss_fn(weighted_pred, crystal_eg_indices)
        
        # Total loss
        total_loss = (
            self.lambda_cls * loss_cls +
            self.lambda_reg * loss_reg +
            self.lambda_aux * loss_aux +
            self.lambda_constraint * loss_constraint +
            self.lambda_crystal * loss_crystal
        )
        
        loss_dict = {
            'total': total_loss.item(),
            'cls': loss_cls.item(),
            'reg': loss_reg.item(),
            'aux': loss_aux.item() if all_preds is not None else 0.0,
            'constraint': loss_constraint.item(),
            'crystal': loss_crystal.item()  # Include crystal constraint loss in dict
        }
        
        return total_loss, loss_dict


if __name__ == '__main__':
    # Test loss functions
    batch_size = 4
    num_eg = 101
    
    # Generate test data
    pred_eg = torch.randn(batch_size, num_eg)
    pred_cell = torch.randn(batch_size, 6) * 20  # Cell parameters
    all_preds = torch.randn(batch_size, 6, num_eg)
    target_eg = torch.randint(0, num_eg, (batch_size,))
    target_cell = torch.rand(batch_size, 6) * 50  # Ground truth cell parameters
    
    # Test classification loss
    cls_loss_fn = ClassificationLoss()
    cls_loss = cls_loss_fn(pred_eg, target_eg)
    print(f"Classification loss: {cls_loss.item():.4f}")
    
    # Test MAPE loss
    mape_loss_fn = MAPELoss()
    mape_loss = mape_loss_fn(pred_cell, target_cell)
    print(f"MAPE loss: {mape_loss.item():.4f}")
    
    # Test RMSE loss
    rmse_loss_fn = RMSELoss()
    rmse_loss = rmse_loss_fn(pred_cell, target_cell)
    print(f"RMSE loss: {rmse_loss.item():.4f}")
    
    # Test auxiliary loss
    aux_loss_fn = EnsembleAuxiliaryLoss()
    eg_probs = F.softmax(pred_eg, dim=1)
    aux_loss = aux_loss_fn(all_preds, target_cell, eg_probs)
    print(f"Auxiliary loss: {aux_loss.item():.4f}")
    
    # Test physics constraint loss
    constraint_loss_fn = PhysicsConstraintLoss()
    constraint_loss = constraint_loss_fn(pred_cell)
    print(f"Physics constraint loss: {constraint_loss.item():.4f}")
    
    # Test total loss with constraints
    total_loss_fn = TotalLoss(lambda_constraint=0.001)
    total_loss, loss_dict = total_loss_fn(pred_eg, pred_cell, all_preds, target_eg, target_cell)
    print(f"\nTotal loss: {total_loss.item():.4f}")
    print(f"Loss components: {loss_dict}")