# -*- coding: utf-8 -*-
"""测试 model_predictor 完整推理流程"""
import sys
import os

INFERENCE_DIR = r'c:\Users\xiaob\Documents\ZeoXRDIndexing_AI\inference'
sys.path.insert(0, INFERENCE_DIR)

from src.data_loader import load_xyd
from src.peak_extraction import extract_peaks
from src.model_predictor import XRDIndexingPredictor

xyd_path = r'c:\Users\xiaob\Documents\ZeoXRDIndexing_AI\SimXRD_IZA\SimXRD_IZA\ABW_xrd.xyd'
print(f"加载文件: {xyd_path}")
df = load_xyd(xyd_path)
print(f"数据点: {len(df)}")

print("\n寻峰...")
peaks_df, intermediate = extract_peaks(
    df['2theta'].values, df['intensity'].values, return_intermediate=True
)
print(f"寻到 {len(peaks_df)} 个峰")

print("\n加载模型并推理...")
predictor = XRDIndexingPredictor()
top5 = predictor.predict(peaks_df, top_k=5)

print("\n=== Top5 推理结果 ===")
for r in top5:
    cp = r['cell_params_initial']
    sg_str = ', '.join(f'{n}({nm})' for n, nm in zip(r['sg_nums'][:5], r['sg_names'][:5]))
    print(f"#{r['rank']} {r['eg_label']} (p={r['probability']:.4f}) "
          f"[{r['crystal_system']}] "
          f"a={cp['a']:.3f} b={cp['b']:.3f} c={cp['c']:.3f} "
          f"alpha={cp['alpha']:.1f} beta={cp['beta']:.1f} gamma={cp['gamma']:.1f}")
    print(f"   SGs ({len(r['sg_nums'])} 个): {sg_str}{'...' if len(r['sg_nums']) > 5 else ''}")

# 验证：ABW 真实晶系为正交，空间群 Cmcm(63)/Imma(74)
print("\n=== 验证 ===")
print("ABW 真实晶系: orthorhombic")
print("ABW 真实空间群: Cmcm(63) 或 Imma(74)")
print(f"Top1 预测晶系: {top5[0]['crystal_system']}")
print(f"Top1 预测空间群: {top5[0]['sg_nums']}")
print(f"匹配 Imma(74): {74 in top5[0]['sg_nums']}")
