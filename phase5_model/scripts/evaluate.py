"""
模型评估脚本 - Phase 5架构
支持7个晶系回归器评估，Top5分别记录和损失加权平均

使用方法:
    python scripts/evaluate.py --classifier_path best_classifier.pth --regressors_path best_regressors.pth

参数说明:
    --classifier_path: 分类器权重文件路径
    --regressors_path: 回归器集合权重文件路径
    --dataset_path: 数据集CSV文件路径
    --output_dir: 报告输出目录
    --batch_size: 批处理大小
    --num_samples: 评估样本数（None表示全部）
"""

import argparse
import torch
from torch.utils.data import DataLoader, random_split

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.model import ClassificationModel
from src.regressors import CrystalSystemRegressors
from src.dataset import XRDataset, collate_fn
from src.evaluation import Phase5ModelEvaluator
from src.crystal_system_constraint import CRYSTAL_SYSTEM_NAMES


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='XRD指标化模型评估 - Phase 5架构')
    
    parser.add_argument('--classifier_path', type=str, 
                        default='models/best_classifier.pth',
                        help='分类器权重文件路径')
    parser.add_argument('--regressors_path', type=str,
                        default='models/best_regressors.pth',
                        help='回归器集合权重文件路径')
    parser.add_argument('--dataset_path', type=str,
                        default=r'c:\Users\xiaob\Documents\ZeoXRDIndexing_AI\data_integration\aligned_peak_cif_complete_updated.csv',
                        help='数据集CSV文件路径')
    parser.add_argument('--output_dir', type=str,
                        default='./reports',
                        help='报告输出目录')
    parser.add_argument('--batch_size', type=int,
                        default=32,
                        help='批处理大小')
    parser.add_argument('--num_samples', type=int,
                        default=None,
                        help='评估样本数（None表示全部）')
    
    return parser.parse_args()


def main():
    """主函数"""
    # 解析参数
    args = parse_args()
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    print(f"Phase 5架构: CNN+Transformer分类器 + 7个晶系回归器")
    print(f"晶系: {', '.join(CRYSTAL_SYSTEM_NAMES)}")
    
    # 加载数据集
    print(f"\n加载数据集: {args.dataset_path}")
    dataset = XRDataset(args.dataset_path, max_peaks=20)
    
    # 如果指定了样本数，随机抽取
    if args.num_samples is not None and args.num_samples < len(dataset):
        print(f"抽取 {args.num_samples} 个样本进行评估")
        eval_dataset, _ = random_split(dataset, [args.num_samples, len(dataset) - args.num_samples])
    else:
        eval_dataset = dataset
    
    # 创建数据加载器
    eval_loader = DataLoader(eval_dataset, batch_size=args.batch_size, 
                            collate_fn=collate_fn, shuffle=False)
    print(f"评估数据集大小: {len(eval_dataset)}")
    
    # 创建模型
    print("\n创建模型...")
    
    # 创建分类器（与Phase 3相同）
    classifier = ClassificationModel(d_model=256, num_eg=dataset.num_eg_classes)
    
    # 创建7个晶系回归器集合（Phase 5关键修改）
    regressors = CrystalSystemRegressors(d_model=256, dropout=0.2)
    
    # 加载分类器权重
    print(f"加载分类器权重: {args.classifier_path}")
    try:
        classifier.load_state_dict(torch.load(args.classifier_path, map_location=device))
        print("分类器权重加载成功")
    except FileNotFoundError:
        print(f"警告: 未找到分类器文件 {args.classifier_path}，使用随机初始化权重")
    
    # 加载回归器权重
    print(f"加载回归器权重: {args.regressors_path}")
    try:
        regressors.load_state_dict(torch.load(args.regressors_path, map_location=device))
        print("回归器权重加载成功")
    except FileNotFoundError:
        print(f"警告: 未找到回归器文件 {args.regressors_path}，使用随机初始化权重")
    
    classifier.to(device)
    regressors.to(device)
    
    print(f"\n模型参数统计:")
    print(f"  分类器参数: {sum(p.numel() for p in classifier.parameters() if p.requires_grad):,}")
    print(f"  晶系回归器参数: {sum(p.numel() for p in regressors.parameters() if p.requires_grad):,}")
    print(f"  总参数: {sum(p.numel() for p in list(classifier.parameters()) + list(regressors.parameters()) if p.requires_grad):,}")
    
    # 创建评估器并执行评估
    print("\n开始评估...")
    evaluator = Phase5ModelEvaluator(classifier, regressors, eval_loader, device)
    results = evaluator.evaluate()
    
    # 生成并打印报告
    print("\n" + "=" * 60)
    print("评估报告")
    print("=" * 60)
    report = evaluator.generate_report(results)
    print(report)
    
    # 保存报告
    print(f"\n保存评估报告到: {args.output_dir}")
    evaluator.save_report(results, output_dir=args.output_dir)
    
    print("\n评估完成！")


if __name__ == '__main__':
    main()
