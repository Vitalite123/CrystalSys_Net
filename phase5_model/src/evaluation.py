"""
模型评估模块 - Phase 5

Phase 5评估流程:
1. 使用分类器预测EG类别
2. 获取Top5 EG预测结果和置信度
3. 将Top5 EG转换为对应的晶系索引
4. 激活对应的晶系回归器进行晶胞参数预测
5. 结果分别保存（EG TOP1, 概率，晶胞参数；EG Top2, 概率，晶胞参数...）
6. 损失值加权平均，用于优化
"""

import torch
import numpy as np
import os
import csv
from datetime import datetime

from .metrics import (
    top_k_accuracy,
    confusion_matrix,
    macro_average_f1,
    micro_average_f1,
    mae,
    rmse,
    mape,
    r2_score,
    cell_volume_error,
    combined_score
)
from .crystal_system_constraint import (
    EG_TO_CRYSTAL_SYSTEM,
    CRYSTAL_SYSTEM_TO_INDEX,
    CRYSTAL_SYSTEM_NAMES,
)


class Phase5ModelEvaluator:
    """
    Phase 5模型评估器类 - 支持7个晶系回归器的评估
    
    评估流程:
    1. 使用分类器预测EG类别
    2. 获取Top5 EG预测结果和置信度
    3. 将Top5 EG转换为对应的晶系索引
    4. 激活对应的晶系回归器进行晶胞参数预测
    5. 结果分别保存（EG TOP1, 概率，晶胞参数；EG Top2, 概率，晶胞参数...）
    6. 损失值加权平均，用于优化
    """
    
    def __init__(self, classifier, regressors, dataloader, device):
        """
        初始化评估器
        
        Args:
            classifier: ClassificationModel - 分类器模型
            regressors: CrystalSystemRegressors - 7个晶系回归器集合
            dataloader: torch.utils.data.DataLoader - 评估数据集
            device: torch.device - 计算设备
        """
        self.classifier = classifier
        self.regressors = regressors
        self.dataloader = dataloader
        self.device = device
        
        self.classifier.eval()
        self.regressors.eval()
        
        # 存储预测结果
        self.predictions = {
            # 分类结果
            'eg_probs': [],
            'eg_pred': [],
            'eg_true': [],
            # Top5 分别记录
            'top5_eg_indices': [],      # (B, 5) - Top5 EG编号
            'top5_eg_probs': [],        # (B, 5) - Top5 EG概率
            'top5_crystal_indices': [], # (B, 5) - Top5晶系索引
            'top5_cell_pred': [],       # (B, 5, 6) - Top5晶胞参数预测
            # 真实值
            'cell_true': [],
            # 加权融合结果（用于综合指标）
            'cell_pred_weighted': [],
        }
    
    def _collect_predictions(self):
        """
        收集所有预测结果
        """
        self.predictions = {
            'eg_probs': [],
            'eg_pred': [],
            'eg_true': [],
            'top5_eg_indices': [],
            'top5_eg_probs': [],
            'top5_crystal_indices': [],
            'top5_cell_pred': [],
            'cell_true': [],
            'cell_pred_weighted': [],
        }
        
        with torch.no_grad():
            for batch in self.dataloader:
                # 移到设备
                theta_norm = batch['theta_norm'].to(self.device)
                intensity_norm = batch['intensity_norm'].to(self.device)
                fwhm_norm = batch['fwhm_norm'].to(self.device)
                d_squared_norm = batch['d_squared_norm'].to(self.device)
                mask = batch['mask'].to(self.device)
                
                # ========== 分类器前向传播 ==========
                x_embed = self.classifier.embedding(
                    theta_norm, intensity_norm, fwhm_norm, d_squared_norm, mask
                )
                x_cnn = self.classifier.cnn(x_embed)
                x_transformer = self.classifier.transformer(x_cnn, mask)
                pred_eg = self.classifier.classifier(x_transformer, mask)  # (B, 101)
                
                # ========== 获取Top5 EG预测 ==========
                eg_probs = torch.softmax(pred_eg, dim=1)
                top5_eg_indices = torch.topk(eg_probs, k=5, dim=1).indices  # (B, 5)
                top5_probs = torch.gather(eg_probs, dim=1, index=top5_eg_indices)  # (B, 5)
                
                # ========== 将Top5 EG转换为晶系索引 ==========
                # EG编号是1-101，需要转换为0-100的索引来查找映射
                top5_crystal_indices = torch.zeros_like(top5_eg_indices)
                for i in range(5):
                    for j in range(top5_eg_indices.size(0)):
                        eg_num = int(top5_eg_indices[j, i])  # 1-101
                        cs = EG_TO_CRYSTAL_SYSTEM.get(eg_num, 'orthorhombic')
                        top5_crystal_indices[j, i] = CRYSTAL_SYSTEM_TO_INDEX[cs]
                
                # ========== 激活对应的晶系回归器 ==========
                top5_cell_pred = self.regressors.forward_top5(
                    x_embed, top5_crystal_indices, mask
                )  # (B, 5, 6)
                
                # ========== 计算置信度加权回归预测 ==========
                # Top1权重加倍（与训练损失计算一致）
                weights_adjusted = top5_probs.clone()
                weights_adjusted[:, 0] = weights_adjusted[:, 0] * 2
                weights_normalized = weights_adjusted / (weights_adjusted.sum(dim=1, keepdim=True) + 1e-8)
                
                weighted_cell_pred = torch.einsum('bij,bi->bj', top5_cell_pred, weights_normalized)  # (B, 6)
                
                # 收集结果
                self.predictions['eg_probs'].append(pred_eg.cpu())
                self.predictions['eg_pred'].append(torch.argmax(pred_eg, dim=1).cpu())
                self.predictions['eg_true'].append(batch['eg_idx'].cpu())
                self.predictions['top5_eg_indices'].append(top5_eg_indices.cpu())
                self.predictions['top5_eg_probs'].append(top5_probs.cpu())
                self.predictions['top5_crystal_indices'].append(top5_crystal_indices.cpu())
                self.predictions['top5_cell_pred'].append(top5_cell_pred.cpu())
                self.predictions['cell_true'].append(batch['cell_params'].cpu())
                self.predictions['cell_pred_weighted'].append(weighted_cell_pred.cpu())
        
        # 合并结果
        for key in self.predictions:
            self.predictions[key] = torch.cat(self.predictions[key], dim=0)
    
    def evaluate(self):
        """
        执行完整评估
        
        Returns:
            results: dict - 评估结果字典
        """
        # 收集预测
        self._collect_predictions()
        
        results = {}
        
        # 分类指标
        results['classification'] = self._compute_classification_metrics()
        
        # 回归指标（加权融合结果）
        results['regression'] = self._compute_regression_metrics()
        
        # Top5分别记录的回归指标
        results['top5_regression'] = self._compute_top5_regression_metrics()
        
        # 综合指标
        results['combined'] = self._compute_combined_metrics(results)
        
        return results
    
    def _compute_classification_metrics(self):
        """计算分类任务指标"""
        y_true = self.predictions['eg_true']
        y_pred = self.predictions['eg_pred']
        y_probs = self.predictions['eg_probs']
        num_classes = y_probs.size(1)
        
        metrics = {}
        
        # Top-K准确率
        metrics['top1_acc'] = top_k_accuracy(y_true, y_probs, k=1)
        metrics['top5_acc'] = top_k_accuracy(y_true, y_probs, k=5)
        metrics['top10_acc'] = top_k_accuracy(y_true, y_probs, k=10)
        
        # F1分数
        metrics['macro_f1'] = macro_average_f1(y_true, y_pred, num_classes=num_classes)
        metrics['micro_f1'] = micro_average_f1(y_true, y_pred, num_classes=num_classes)
        
        # 混淆矩阵
        cm = confusion_matrix(y_true, y_pred, num_classes=num_classes)
        metrics['confusion_matrix'] = cm
        metrics['cm_diagonal_sum'] = int(np.trace(cm))
        metrics['cm_total'] = int(np.sum(cm))
        metrics['cm_accuracy'] = float(np.trace(cm) / np.sum(cm))
        
        # Top-N混淆类别对
        cm_no_diag = cm.copy()
        np.fill_diagonal(cm_no_diag, 0)
        metrics['cm_top_confusions'] = self._get_top_confusions(cm_no_diag, top_n=5)
        
        metrics['num_classes'] = num_classes
        metrics['num_samples'] = len(y_true)
        
        return metrics
    
    def _get_top_confusions(self, cm_no_diag, top_n=5):
        """获取Top-N混淆类别对"""
        confusions = []
        for true_cls in range(cm_no_diag.shape[0]):
            for pred_cls in range(cm_no_diag.shape[1]):
                count = int(cm_no_diag[true_cls, pred_cls])
                if count > 0:
                    confusions.append((true_cls, pred_cls, count))
        
        confusions.sort(key=lambda x: x[2], reverse=True)
        return confusions[:top_n]
    
    def _compute_regression_metrics(self):
        """计算回归任务指标（基于加权融合结果）"""
        y_true = self.predictions['cell_true']
        y_pred = self.predictions['cell_pred_weighted']
        
        metrics = {}
        
        # 各参数的MAE
        mae_values = mae(y_true, y_pred)
        metrics['mae'] = {
            'a': float(mae_values[0]),
            'b': float(mae_values[1]),
            'c': float(mae_values[2]),
            'alpha': float(mae_values[3]),
            'beta': float(mae_values[4]),
            'gamma': float(mae_values[5])
        }
        metrics['mae_mean'] = float(np.mean(mae_values))
        
        # 各参数的RMSE
        rmse_values = rmse(y_true, y_pred)
        metrics['rmse'] = {
            'a': float(rmse_values[0]),
            'b': float(rmse_values[1]),
            'c': float(rmse_values[2]),
            'alpha': float(rmse_values[3]),
            'beta': float(rmse_values[4]),
            'gamma': float(rmse_values[5])
        }
        metrics['rmse_mean'] = float(np.mean(rmse_values))
        
        # 各参数的MAPE
        mape_values = mape(y_true, y_pred)
        metrics['mape'] = {
            'a': float(mape_values[0]),
            'b': float(mape_values[1]),
            'c': float(mape_values[2]),
            'alpha': float(mape_values[3]),
            'beta': float(mape_values[4]),
            'gamma': float(mape_values[5])
        }
        metrics['mape_mean'] = float(np.mean(mape_values))
        
        # 各参数的R²
        r2_values = r2_score(y_true, y_pred)
        metrics['r2'] = {
            'a': float(r2_values[0]),
            'b': float(r2_values[1]),
            'c': float(r2_values[2]),
            'alpha': float(r2_values[3]),
            'beta': float(r2_values[4]),
            'gamma': float(r2_values[5])
        }
        metrics['r2_mean'] = float(np.mean(r2_values))
        
        # 晶胞体积误差
        vol_errors, mean_vol_error = cell_volume_error(y_true, y_pred)
        metrics['volume_error_mean'] = float(mean_vol_error)
        metrics['volume_error_std'] = float(np.std(vol_errors))
        
        return metrics
    
    def _compute_top5_regression_metrics(self):
        """
        计算Top5分别记录的回归指标
        
        Returns:
            metrics: dict - Top5回归指标字典
        """
        y_true = self.predictions['cell_true']
        top5_cell_pred = self.predictions['top5_cell_pred']  # (B, 5, 6)
        top5_eg_indices = self.predictions['top5_eg_indices']  # (B, 5)
        top5_probs = self.predictions['top5_eg_probs']  # (B, 5)
        
        metrics = {}
        
        # 对每个Top5位置分别计算指标
        for rank in range(5):
            rank_pred = top5_cell_pred[:, rank, :]  # (B, 6)
            
            mae_values = mae(y_true, rank_pred)
            rmse_values = rmse(y_true, rank_pred)
            r2_values = r2_score(y_true, rank_pred)
            
            metrics[f'top{rank+1}'] = {
                'mae_mean': float(np.mean(mae_values)),
                'rmse_mean': float(np.mean(rmse_values)),
                'r2_mean': float(np.mean(r2_values)),
                'mae': {
                    'a': float(mae_values[0]),
                    'b': float(mae_values[1]),
                    'c': float(mae_values[2]),
                    'alpha': float(mae_values[3]),
                    'beta': float(mae_values[4]),
                    'gamma': float(mae_values[5])
                },
                'avg_prob': float(top5_probs[:, rank].mean()),
            }
        
        # 计算加权平均损失（用于优化）
        # Top1权重加倍后归一化
        weights_adjusted = top5_probs.clone()
        weights_adjusted[:, 0] = weights_adjusted[:, 0] * 2
        weights_normalized = weights_adjusted / (weights_adjusted.sum(dim=1, keepdim=True) + 1e-8)
        
        # 加权MAE
        weighted_mae = torch.zeros(y_true.size(0), 6)
        for rank in range(5):
            rank_pred = top5_cell_pred[:, rank, :]
            rank_mae = torch.abs(y_true - rank_pred)
            weighted_mae += rank_mae * weights_normalized[:, rank:rank+1]
        
        metrics['weighted_mae_mean'] = float(weighted_mae.mean())
        
        # 加权RMSE
        weighted_mse = torch.zeros(y_true.size(0), 6)
        for rank in range(5):
            rank_pred = top5_cell_pred[:, rank, :]
            rank_mse = (y_true - rank_pred) ** 2
            weighted_mse += rank_mse * weights_normalized[:, rank:rank+1]
        
        metrics['weighted_rmse_mean'] = float(torch.sqrt(weighted_mse.mean()))
        
        return metrics
    
    def _compute_combined_metrics(self, results):
        """计算综合指标"""
        cls_metrics = {
            'top1_acc': results['classification']['top1_acc'],
            'macro_f1': results['classification']['macro_f1']
        }
        
        reg_metrics = {
            'r2': results['regression']['r2_mean']
        }
        
        score = combined_score(cls_metrics, reg_metrics)
        
        return {
            'combined_score': float(score)
        }
    
    def generate_report(self, results):
        """
        生成格式化评估报告
        
        Args:
            results: dict - 评估结果字典
        
        Returns:
            report: str - 格式化报告
        """
        report = []
        report.append("=" * 60)
        report.append("    XRD指标化模型评估报告 (Phase 5)")
        report.append("=" * 60)
        report.append("")
        
        # 基本信息
        report.append("[评估信息]")
        report.append(f"- 评估时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"- 样本数量: {results['classification']['num_samples']}")
        report.append(f"- 消光群类别数: {results['classification']['num_classes']}")
        report.append(f"- 晶系回归器数量: 7 ({', '.join(CRYSTAL_SYSTEM_NAMES)})")
        report.append(f"- 模型架构: CNN+Transformer分类器 + 7个晶系回归器")
        report.append("")
        
        # 分类指标
        report.append("[分类任务评估]")
        report.append(f"Top-1准确率: {results['classification']['top1_acc'] * 100:.2f}%")
        report.append(f"Top-5准确率: {results['classification']['top5_acc'] * 100:.2f}%")
        report.append(f"Top-10准确率: {results['classification']['top10_acc'] * 100:.2f}%")
        report.append(f"宏平均F1: {results['classification']['macro_f1']:.4f}")
        report.append(f"微平均F1: {results['classification']['micro_f1']:.4f}")
        report.append("")
        
        # 混淆矩阵统计
        report.append("[混淆矩阵统计]")
        report.append(f"正确分类数: {results['classification']['cm_diagonal_sum']}")
        report.append(f"总样本数: {results['classification']['cm_total']}")
        report.append(f"总体准确率: {results['classification']['cm_accuracy'] * 100:.2f}%")
        report.append("")
        
        # Top-N混淆类别对
        report.append("[Top-5混淆类别对]")
        top_confusions = results['classification']['cm_top_confusions']
        if top_confusions:
            for i, (true_cls, pred_cls, count) in enumerate(top_confusions, 1):
                report.append(f"  {i}. 真实EG={true_cls} → 预测EG={pred_cls} (错误数={count})")
        else:
            report.append("  无错误分类")
        report.append("")
        
        # Top5分别记录的回归指标
        report.append("[Top5回归评估（分别记录）]")
        for rank in range(5):
            top5 = results['top5_regression'][f'top{rank+1}']
            report.append(f"  Top{rank+1}:")
            report.append(f"    平均概率: {top5['avg_prob']:.4f}")
            report.append(f"    MAE (a,b,c): {top5['mae']['a']:.4f}, {top5['mae']['b']:.4f}, {top5['mae']['c']:.4f}")
            report.append(f"    MAE (α,β,γ): {top5['mae']['alpha']:.4f}, {top5['mae']['beta']:.4f}, {top5['mae']['gamma']:.4f}")
            report.append(f"    平均MAE: {top5['mae_mean']:.4f}")
            report.append(f"    平均RMSE: {top5['rmse_mean']:.4f}")
            report.append(f"    平均R²: {top5['r2_mean']:.4f}")
        report.append("")
        
        # 加权平均损失（用于优化）
        report.append("[加权平均损失（用于优化）]")
        report.append(f"  加权平均MAE: {results['top5_regression']['weighted_mae_mean']:.4f}")
        report.append(f"  加权平均RMSE: {results['top5_regression']['weighted_rmse_mean']:.4f}")
        report.append("")
        
        # 回归指标（加权融合结果）
        report.append("[回归任务评估（加权融合结果）]")
        report.append("晶胞参数 MAE:")
        report.append(f"  a: {results['regression']['mae']['a']:.4f} A")
        report.append(f"  b: {results['regression']['mae']['b']:.4f} A")
        report.append(f"  c: {results['regression']['mae']['c']:.4f} A")
        report.append(f"  alpha: {results['regression']['mae']['alpha']:.4f} deg")
        report.append(f"  beta: {results['regression']['mae']['beta']:.4f} deg")
        report.append(f"  gamma: {results['regression']['mae']['gamma']:.4f} deg")
        report.append("")
        report.append(f"平均RMSE: {results['regression']['rmse_mean']:.4f}")
        report.append(f"平均MAPE: {results['regression']['mape_mean']:.4f}%")
        report.append(f"平均R2: {results['regression']['r2_mean']:.4f}")
        report.append(f"晶胞体积平均误差: {results['regression']['volume_error_mean']:.2f} A3")
        report.append("")
        
        # 综合指标
        report.append("[综合评估]")
        report.append(f"综合得分: {results['combined']['combined_score']:.4f}/1.0")
        report.append("")
        
        report.append("=" * 60)
        report.append("评估完成")
        report.append("=" * 60)
        
        return "\n".join(report)
    
    def save_report(self, results, output_dir='./reports', filename=None):
        """
        保存评估报告到文件，同时保存混淆矩阵到CSV
        
        Args:
            results: dict - 评估结果字典
            output_dir: str - 输出目录
            filename: str - 输出文件名（可选）
        
        Returns:
            filepath: str - 保存的文件路径
        """
        os.makedirs(output_dir, exist_ok=True)
        
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'evaluation_report_{timestamp}.txt'
        else:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        filepath = os.path.join(output_dir, filename)
        report = self.generate_report(results)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"评估报告已保存到: {filepath}")
        
        # 保存混淆矩阵到CSV文件
        cm = results['classification'].get('confusion_matrix')
        if cm is not None:
            cm_filename = f'confusion_matrix_{timestamp}.csv'
            cm_filepath = os.path.join(output_dir, cm_filename)
            with open(cm_filepath, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([f'EG_{i}' for i in range(cm.shape[0])])
                for row in cm:
                    writer.writerow(row.astype(int).tolist())
            
            print(f"混淆矩阵已保存到: {cm_filepath}")
        
        # 保存Top5详细结果到CSV
        self._save_top5_details(results, output_dir, timestamp)
        
        return filepath
    
    def _save_top5_details(self, results, output_dir, timestamp):
        """保存Top5详细结果到CSV"""
        top5_filename = f'top5_details_{timestamp}.csv'
        top5_filepath = os.path.join(output_dir, top5_filename)
        
        with open(top5_filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            # 表头
            writer.writerow([
                'Rank', 'Avg_Prob', 'MAE_a', 'MAE_b', 'MAE_c',
                'MAE_alpha', 'MAE_beta', 'MAE_gamma',
                'Avg_MAE', 'Avg_RMSE', 'Avg_R2'
            ])
            
            for rank in range(5):
                top5 = results['top5_regression'][f'top{rank+1}']
                writer.writerow([
                    f'Top{rank+1}',
                    f"{top5['avg_prob']:.4f}",
                    f"{top5['mae']['a']:.4f}",
                    f"{top5['mae']['b']:.4f}",
                    f"{top5['mae']['c']:.4f}",
                    f"{top5['mae']['alpha']:.4f}",
                    f"{top5['mae']['beta']:.4f}",
                    f"{top5['mae']['gamma']:.4f}",
                    f"{top5['mae_mean']:.4f}",
                    f"{top5['rmse_mean']:.4f}",
                    f"{top5['r2_mean']:.4f}",
                ])
            
            # 加权平均
            writer.writerow([
                'Weighted', '-', '-', '-', '-', '-', '-', '-',
                f"{results['top5_regression']['weighted_mae_mean']:.4f}",
                f"{results['top5_regression']['weighted_rmse_mean']:.4f}",
                '-'
            ])
        
        print(f"Top5详细结果已保存到: {top5_filepath}")


def evaluate_model(classifier, regressors, dataloader, device, output_dir='./reports'):
    """
    便捷函数：执行模型评估并保存报告
    
    Args:
        classifier: ClassificationModel - 分类器模型
        regressors: CrystalSystemRegressors - 7个晶系回归器集合
        dataloader: torch.utils.data.DataLoader - 评估数据集
        device: torch.device - 计算设备
        output_dir: str - 输出目录
    
    Returns:
        results: dict - 评估结果字典
    """
    evaluator = Phase5ModelEvaluator(classifier, regressors, dataloader, device)
    results = evaluator.evaluate()
    evaluator.save_report(results, output_dir)
    
    return results
