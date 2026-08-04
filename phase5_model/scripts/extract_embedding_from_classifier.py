"""
提取分类器最佳模型中的 embedding 层参数到独立文件
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
from src.model import MultiFeatureEmbedding

# 配置
MODEL_PATH = 'models_cls_20260611/best_classifier_final.pth'
OUTPUT_PATH = 'models/embedding_params.pth'

def extract_embedding(model_path, output_path):
    """从分类器模型中提取 embedding 参数"""
    
    print(f"Loading classifier model from: {model_path}")
    state_dict = torch.load(model_path, map_location='cpu')
    
    # 提取 embedding 相关参数（key 以 "embedding." 开头）
    embedding_params = {}
    for key, value in state_dict.items():
        if key.startswith('embedding.'):
            # 移除 "embedding." 前缀，使其可以直接加载到 MultiFeatureEmbedding
            new_key = key.replace('embedding.', '', 1)
            embedding_params[new_key] = value
            print(f"  {key} -> {new_key} (shape: {value.shape})")
    
    print(f"\nExtracted {len(embedding_params)} embedding parameters")
    
    # 保存为独立文件
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(embedding_params, output_path)
    print(f"Saved to: {output_path}")
    
    # 验证：加载到独立的 embedding 模型
    print("\nVerifying embedding weights can be loaded...")
    embedding = MultiFeatureEmbedding(d_model=256, max_peaks=20, dropout=0.1)
    missing, unexpected = embedding.load_state_dict(embedding_params, strict=True)
    
    if not missing and not unexpected:
        print("  Verification PASSED - all weights loaded correctly")
    else:
        if missing:
            print(f"  Missing keys: {missing}")
        if unexpected:
            print(f"  Unexpected keys: {unexpected}")
    
    # 打印参数统计
    total_params = sum(v.numel() for v in embedding_params.values())
    trainable_params = sum(v.numel() for v in embedding_params.values() if v.requires_grad)
    print(f"\nEmbedding parameter summary:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    return embedding_params


if __name__ == '__main__':
    extract_embedding(MODEL_PATH, OUTPUT_PATH)
