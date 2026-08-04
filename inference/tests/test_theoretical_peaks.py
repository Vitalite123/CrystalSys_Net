# -*- coding: utf-8 -*-
"""
Phase A 步骤 6 测试脚本：对 TOP5 EG 的所有 SG 依次计算理论峰。

完整流程：
    1. 读 xyd → 寻峰 → 得到实验峰值表
    2. 加载分类器 + 7 个回归器 → 推理 TOP5 EG + 初始晶胞参数
    3. 对 TOP5 中每个 EG 的所有 SG：
       a. 用 (SG, 晶胞参数) 计算理论峰
       b. 保存 CSV 到 outputs/theoretical/<base>_rank{N}_sg{M}_theo.csv
    4. 打印汇总表

输出文件：
    inference/outputs/theoretical/<base>_rank{N}_sg{M}_theo.csv
    格式：2theta,d,(h;k;l),F,rel_I（与 SimMat_IZA/scripts/cif_to_peaks_SimMat.py 一致）
"""
import os
import sys
import numpy as np

INFERENCE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(INFERENCE_DIR))

from src.data_loader import load_xyd
from src.peak_extraction import extract_peaks
from src.model_predictor import XRDIndexingPredictor
from src.theoretical_peaks import (
    compute_theoretical_peaks_for_top5,
    WAVELENGTH, TWO_THETA_MIN, TWO_THETA_MAX,
)


def main():
    # ========== 输入文件 ==========
    xyd_path = r'c:\Users\xiaob\Documents\ZeoXRDIndexing_AI\SimXRD_IZA\SimXRD_IZA\ABW_xrd.xyd'
    base_name = os.path.splitext(os.path.basename(xyd_path))[0]  # 'ABW_xrd'
    output_dir = os.path.join(INFERENCE_DIR, 'outputs', 'theoretical')
    os.makedirs(output_dir, exist_ok=True)

    print(f"输入文件: {xyd_path}")
    print(f"基础名: {base_name}")
    print(f"输出目录: {output_dir}")
    print(f"波长: {WAVELENGTH} Å, 2θ 范围: {TWO_THETA_MIN}-{TWO_THETA_MAX}°")
    print()

    # ========== 步骤 1-2: 读取 + 寻峰 ==========
    print("=" * 70)
    print("步骤 1-2: 读取 xyd + 寻峰")
    print("=" * 70)
    df = load_xyd(xyd_path)
    print(f"  数据点数: {len(df)}")

    peaks_df, _ = extract_peaks(
        df['2theta'].values, df['intensity'].values,
        return_intermediate=True,
    )
    print(f"  寻到 {len(peaks_df)} 个峰")
    print(f"  实验峰 2θ 范围: {peaks_df['2theta'].min():.4f} - {peaks_df['2theta'].max():.4f}°")

    # ========== 步骤 3-4: 模型推理 TOP5（概率筛选 >50%） ==========
    print()
    print("=" * 70)
    print("步骤 3-4: 加载模型并推理 TOP5（默认 min_probability=0.5）")
    print("=" * 70)
    predictor = XRDIndexingPredictor()
    # 先获取未筛选的 TOP5 供对照
    top5_raw = predictor.predict(peaks_df, top_k=5, min_probability=0.0)
    # 再做概率筛选（使用默认 0.5）
    top5 = predictor.predict(peaks_df, top_k=5)

    # 打印对照
    print(f"\n未筛选 TOP5（共 {len(top5_raw)} 个）:")
    print(f"{'Rank':<5}{'EG':<8}{'Prob':<10}{'Crystal Sys':<16}{'SGs':<30}")
    for r in top5_raw:
        sg_str = ','.join(str(s) for s in r['sg_nums'])
        mark = ' *' if r['probability'] > 0.5 else ''
        print(f"#{r['rank']:<4}{r['eg_label']:<8}{r['probability']:<10.4f}{r['crystal_system']:<16}"
              f"{sg_str:<30}{mark}")

    print(f"\n筛选后 TOP-N（probability > 0.5，共 {len(top5)} 个）:")
    print(f"{'Rank':<5}{'EG':<8}{'Prob':<10}{'Crystal Sys':<16}{'SGs':<30}{'a':<10}{'b':<10}{'c':<10}")
    for r in top5:
        cp = r['cell_params_initial']
        sg_str = ','.join(str(s) for s in r['sg_nums'])
        print(f"#{r['rank']:<4}{r['eg_label']:<8}{r['probability']:<10.4f}{r['crystal_system']:<16}"
              f"{sg_str:<30}{cp['a']:<10.3f}{cp['b']:<10.3f}{cp['c']:<10.3f}")

    if len(top5) == 0:
        print("\n[警告] 筛选后无候选，跳过理论峰计算。")
        return

    # ========== 步骤 6: 对筛选后 TOP-N 的所有 SG 计算理论峰 ==========
    print()
    print("=" * 70)
    print(f"步骤 6: 对筛选后 TOP-N（{len(top5)} 个 EG）的所有 SG 计算理论峰")
    print("=" * 70)

    top5_with_theo = compute_theoretical_peaks_for_top5(
        top5,
        wavelength=WAVELENGTH,
        two_theta_min=TWO_THETA_MIN,
        two_theta_max=TWO_THETA_MAX,
        output_dir=output_dir,
        base_name=base_name,
    )

    # ========== 汇总打印 ==========
    print()
    print("=" * 70)
    print("理论峰计算汇总")
    print("=" * 70)
    print(f"{'Rank':<5}{'EG':<8}{'SG':<8}{'SG Name':<12}{'#Peaks':<10}{'Status':<15}{'CSV':<50}")
    for cand in top5_with_theo:
        for theo in cand['theoretical_peaks']:
            csv_name = os.path.basename(theo['csv_path']) if theo['csv_path'] else '-'
            print(f"#{cand['rank']:<4}{cand['eg_label']:<8}"
                  f"{theo['sg_num']:<8}{theo['sg_name']:<12}{theo['n_peaks']:<10}"
                  f"{theo['status']:<15}{csv_name:<50}")

    # ========== Top1 第一个 SG 详细输出 ==========
    print()
    print("=" * 70)
    print("Top1 第一个 SG 的理论峰前 10 条（详细）")
    print("=" * 70)
    top1 = top5_with_theo[0]
    if top1['theoretical_peaks']:
        theo0 = top1['theoretical_peaks'][0]
        print(f"Rank #1, EG={top1['eg_label']}, SG={theo0['sg_num']}({theo0['sg_name']})")
        print(f"晶胞参数: a={top1['cell_params_initial']['a']:.3f} "
              f"b={top1['cell_params_initial']['b']:.3f} "
              f"c={top1['cell_params_initial']['c']:.3f} "
              f"α={top1['cell_params_initial']['alpha']:.1f} "
              f"β={top1['cell_params_initial']['beta']:.1f} "
              f"γ={top1['cell_params_initial']['gamma']:.1f}")
        print(f"理论峰总数: {theo0['n_peaks']}")
        print(f"CSV: {theo0['csv_path']}")
        print()
        print(theo0['peaks_df'].head(10).to_string(index=False))

    # ========== 验证: 实验峰 vs Top1 理论峰（粗略） ==========
    print()
    print("=" * 70)
    print("验证: 实验峰 vs Top1 第一个 SG 理论峰（2θ 最近邻）")
    print("=" * 70)
    if top1['theoretical_peaks']:
        theo_df = top1['theoretical_peaks'][0]['peaks_df']
        exp_2th = peaks_df['2theta'].values
        theo_2th = theo_df['2theta'].values

        # 对每个实验峰，找最近的理论峰
        print(f"{'exp_2th':<12}{'nearest_theo_2th':<20}{'diff':<10}{'hkl':<15}")
        n_matched = 0
        tol = 0.3  # 容差 0.3°
        for i, e in enumerate(exp_2th[:15]):  # 只看前 15 个实验峰
            diffs = np.abs(theo_2th - e)
            j = np.argmin(diffs)
            min_diff = diffs[j]
            hkl = (theo_df.iloc[j]['h'], theo_df.iloc[j]['k'], theo_df.iloc[j]['l'])
            star = '*' if min_diff < tol else ' '
            if min_diff < tol:
                n_matched += 1
            print(f"{e:<12.4f}{theo_2th[j]:<20.4f}{min_diff:<10.4f}({hkl[0]},{hkl[1]},{hkl[2]}){star}")

        # 全部实验峰匹配统计
        n_total_matched = 0
        for e in exp_2th:
            diffs = np.abs(theo_2th - e)
            if diffs.min() < tol:
                n_total_matched += 1
        print(f"\n实验峰总数: {len(exp_2th)}")
        print(f"在 {tol}° 容差内匹配到的实验峰: {n_total_matched} ({100*n_total_matched/len(exp_2th):.1f}%)")

    # ========== 输出文件清单 ==========
    print()
    print("=" * 70)
    print(f"输出文件清单（目录: {output_dir}）")
    print("=" * 70)
    csv_files = []
    for cand in top5_with_theo:
        for theo in cand['theoretical_peaks']:
            if theo['csv_path'] and os.path.exists(theo['csv_path']):
                csv_files.append(theo['csv_path'])
    for f in csv_files:
        size = os.path.getsize(f)
        print(f"  {os.path.basename(f):<60} ({size} bytes)")
    print(f"\n共 {len(csv_files)} 个 CSV 文件")


if __name__ == '__main__':
    main()
