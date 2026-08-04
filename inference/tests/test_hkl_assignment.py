# -*- coding: utf-8 -*-
"""
测试 hkl 标定模块：端到端验证实验峰与理论峰的匹配效果。

执行流程：
    1. 读取 xyd 文件
    2. 寻峰
    3. 模型推理 TOP-N（概率 >0.5）
    4. 理论峰计算（对 TOP-N 的所有 SG）
    5. hkl 标定（对 TOP-N 的所有 SG）
    6. 汇总匹配结果并验证

输出文件：
    inference/outputs/hkl/<base>_rank{N}_sg{M}_hkl.csv
"""
import os
import sys

INFERENCE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(INFERENCE_DIR))

import numpy as np
import pandas as pd

from src.data_loader import load_xyd
from src.peak_extraction import extract_peaks
from src.model_predictor import XRDIndexingPredictor
from src.theoretical_peaks import compute_theoretical_peaks_for_top5
from src.hkl_assignment import assign_hkl_for_top5, DEFAULT_TOLERANCE, DEFAULT_SIGMA


def main():
    xyd_path = os.path.join(
        os.path.dirname(INFERENCE_DIR),
        'SimXRD_IZA', 'SimXRD_IZA', 'ABW_xrd.xyd'
    )
    base_name = os.path.splitext(os.path.basename(xyd_path))[0]
    output_dir = os.path.join(INFERENCE_DIR, 'outputs', 'hkl')
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 70)
    print(f"测试: {base_name}")
    print(f"输出目录: {output_dir}")
    print(f"匹配容差: {DEFAULT_TOLERANCE}°")
    print(f"建议 sigma (smear): {DEFAULT_SIGMA}°")
    print("=" * 70)

    # ========== 步骤 1-2: 读取 xyd + 寻峰 ==========
    print()
    print("步骤 1-2: 读取 xyd + 寻峰")
    print("=" * 70)
    df = load_xyd(xyd_path)
    print(f"  数据点数: {len(df)}")

    peaks_df = extract_peaks(
        df['2theta'].values, df['intensity'].values,
        return_intermediate=False,
    )
    print(f"  寻到 {len(peaks_df)} 个峰")

    # ========== 步骤 3-4: 模型推理 TOP-N ==========
    print()
    print("步骤 3-4: 加载模型并推理 TOP-N（默认 min_probability=0.5）")
    print("=" * 70)
    predictor = XRDIndexingPredictor()
    top5 = predictor.predict(peaks_df, top_k=5)

    print(f"\n筛选后 TOP-N（共 {len(top5)} 个）:")
    print(f"{'Rank':<5}{'EG':<8}{'Prob':<10}{'Crystal Sys':<16}{'SGs':<30}")
    for r in top5:
        sg_str = ','.join(str(s) for s in r['sg_nums'])
        print(f"#{r['rank']:<4}{r['eg_label']:<8}{r['probability']:<10.4f}{r['crystal_system']:<16}"
              f"{sg_str:<30}")

    if len(top5) == 0:
        print("\n[警告] 筛选后无候选，跳过后续步骤。")
        return

    # ========== 步骤 5: 理论峰计算 ==========
    print()
    print(f"步骤 5: 对 TOP-N（{len(top5)} 个 EG）的所有 SG 计算理论峰")
    print("=" * 70)

    top5_with_theo = compute_theoretical_peaks_for_top5(
        top5,
        output_dir=os.path.join(INFERENCE_DIR, 'outputs', 'theoretical'),
        base_name=base_name,
    )

    # ========== 步骤 6: hkl 标定 ==========
    print()
    print(f"步骤 6: hkl 标定（容差={DEFAULT_TOLERANCE}°）")
    print("=" * 70)

    top5_with_hkl = assign_hkl_for_top5(
        top5_with_theo,
        peaks_df,
        tolerance_deg=DEFAULT_TOLERANCE,
        adaptive_tolerance=False,
        output_dir=output_dir,
        base_name=base_name,
    )

    # ========== 汇总结果 ==========
    print()
    print("=" * 70)
    print("hkl 标定结果汇总")
    print("=" * 70)
    print(f"{'Rank':<5}{'EG':<8}{'SG':<8}{'SG Name':<12}{'Matched':<10}{'Total':<6}{'Rate':<8}{'CSV'}")

    all_hkl_files = []
    best_match = None
    best_rate = 0.0

    for cand in top5_with_hkl:
        rank = cand['rank']
        eg_label = cand['eg_label']
        for hkl in cand.get('hkl_assignment', []):
            sg_num = hkl['sg_num']
            sg_name = hkl.get('sg_name', '')
            n_matched = hkl['n_matched']
            n_total = hkl['n_total']
            rate = hkl['match_rate']
            csv_path = hkl.get('csv_path', '')

            print(f"#{rank:<4}{eg_label:<8}{sg_num:<8}{sg_name:<12}{n_matched:<10}{n_total:<6}"
                  f"{rate*100:<7.1f}% {os.path.basename(csv_path) if csv_path else ''}")

            if csv_path:
                all_hkl_files.append(csv_path)

            if rate > best_rate:
                best_rate = rate
                best_match = {
                    'rank': rank, 'eg_label': eg_label, 'sg_num': sg_num,
                    'sg_name': sg_name, 'hkl_df': hkl['hkl_df'],
                }

    # ========== 详细展示最佳匹配 ==========
    if best_match and best_match['hkl_df'] is not None:
        print()
        print("=" * 70)
        print(f"最佳匹配详情: Rank #{best_match['rank']}, {best_match['eg_label']}, "
              f"SG={best_match['sg_num']}({best_match['sg_name']})")
        print("=" * 70)

        hkl_df = best_match['hkl_df']
        matched_df = hkl_df[hkl_df['matched']].copy()
        unmatched_df = hkl_df[~hkl_df['matched']].copy()

        print(f"\n匹配成功的实验峰 ({len(matched_df)}/{len(hkl_df)}):")
        print(f"{'2theta_exp':<14}{'2theta_theo':<14}{'delta_2theta':<14}{'hkl':<12}")
        for _, row in matched_df.sort_values('2theta').iterrows():
            hkl_str = row['assigned_hkl_str'] if row['assigned_hkl_str'] else '-'
            print(f"{row['2theta']:<14.4f}{row['theoretical_2theta']:<14.4f}"
                  f"{row['delta_2theta']:<14.4f}{hkl_str:<12}")

        if len(unmatched_df) > 0:
            print(f"\n未匹配的实验峰 ({len(unmatched_df)}):")
            print(f"{'2theta_exp':<14}{'FWHM':<10}")
            for _, row in unmatched_df.sort_values('2theta').iterrows():
                print(f"{row['2theta']:<14.4f}{row.get('FWHM', '-'):<10}")

        # 统计 delta_2theta
        if len(matched_df) > 0:
            deltas = matched_df['delta_2theta'].values
            print(f"\nΔ2θ 统计（仅匹配峰）:")
            print(f"  均值: {np.mean(deltas):.4f}°")
            print(f"  标准差: {np.std(deltas):.4f}°")
            print(f"  最小值: {np.min(deltas):.4f}°")
            print(f"  最大值: {np.max(deltas):.4f}°")
            print(f"  RMS: {np.sqrt(np.mean(deltas**2)):.4f}°")

    # ========== 输出文件清单 ==========
    print()
    print("=" * 70)
    print(f"输出文件清单（目录: {output_dir}）")
    print("=" * 70)
    for f in all_hkl_files:
        size = os.path.getsize(f)
        print(f"  {os.path.basename(f):<50} ({size} bytes)")
    print(f"共 {len(all_hkl_files)} 个 CSV 文件")


if __name__ == '__main__':
    main()
