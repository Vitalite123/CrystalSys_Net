# -*- coding: utf-8 -*-
"""
hkl 标定模块：实验峰 ↔ 理论峰匹配，给每个实验峰赋予最可能的 (h,k,l)。

技术路线：
    1. scipy.spatial.cKDTree 做 2θ 最近邻搜索（O(N log M) 高效匹配）
    2. 支持固定容差和基于 FWHM 的自适应容差
    3. 多解处理：返回 top3 候选

关键约定：
    - 容差默认 0.3°（与 inference_plan.md §4.6 一致）
    - 自适应容差：tolerance = max(0.3, 1.5 × FWHM)
    - sigma 建议：基于 FWHM 中位数，σ = FWHM_median / 2.355 ≈ 0.085°
      （高斯峰 FWHM = 2.355σ）

注意：
    - pymatgen 没有内置 hkl 标定模块，匹配逻辑自行实现
    - pymatgen.DiffractionPattern.smear(sigma, func='gaussian') 可用于可视化对比
"""
import os
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


# =============================================================================
# 常量
# =============================================================================
DEFAULT_TOLERANCE = 0.3           # 默认匹配容差（度）
DEFAULT_SIGMA = 0.085             # 默认高斯展宽 sigma（度）
                                   # 基于 ABW FWHM 中位数≈0.20°, FWHM=2.355σ → σ≈0.085


def assign_hkl(
    exp_peaks: pd.DataFrame,
    theo_peaks: pd.DataFrame,
    tolerance_deg: float = DEFAULT_TOLERANCE,
    adaptive_tolerance: bool = False,
    max_candidates: int = 3,
) -> pd.DataFrame:
    """
    将实验峰与理论峰匹配，给每个实验峰赋予最可能的 (h,k,l)。

    Args:
        exp_peaks: pd.DataFrame - 实验峰值表，列 ['2theta', 'd', 'I', 'FWHM']
        theo_peaks: pd.DataFrame - 理论峰值表，列 ['2theta', 'd', 'h', 'k', 'l', 'F', 'rel_I']
        tolerance_deg: float - 匹配容差（度），默认 0.3°
        adaptive_tolerance: bool - 是否使用自适应容差（基于 FWHM）
        max_candidates: int - 每个实验峰最多返回的候选数，默认 3

    Returns:
        pd.DataFrame - 实验峰值表追加列：
            'assigned_hkl': tuple (h,k,l) 或 None（未匹配）
            'assigned_hkl_str': str '(h;k;l)' 或 ''
            'theoretical_2theta': float - 匹配到的理论 2θ
            'delta_2theta': float - 2θ_exp - 2θ_theo
            'delta_2theta_abs': float - |delta_2theta|
            'hkl_candidates': list[tuple] - 候选 hkl 列表（按距离排序）
            'matched': bool - 是否匹配成功

    Raises:
        ValueError: 输入 DataFrame 缺少必需列
    """
    required_exp_cols = ['2theta']
    required_theo_cols = ['2theta', 'h', 'k', 'l']
    missing_exp = [c for c in required_exp_cols if c not in exp_peaks.columns]
    missing_theo = [c for c in required_theo_cols if c not in theo_peaks.columns]
    if missing_exp:
        raise ValueError(f"实验峰值表缺少必需列: {missing_exp}")
    if missing_theo:
        raise ValueError(f"理论峰值表缺少必需列: {missing_theo}")

    if len(theo_peaks) == 0:
        result = exp_peaks.copy()
        result['assigned_hkl'] = None
        result['assigned_hkl_str'] = ''
        result['theoretical_2theta'] = np.nan
        result['delta_2theta'] = np.nan
        result['delta_2theta_abs'] = np.nan
        result['hkl_candidates'] = [[] for _ in range(len(result))]
        result['matched'] = False
        return result

    result = exp_peaks.copy()

    exp_2theta = result['2theta'].values.reshape(-1, 1)
    theo_2theta = theo_peaks['2theta'].values.reshape(-1, 1)

    tree = cKDTree(theo_2theta)

    hkl_values = [tuple(row[['h', 'k', 'l']].astype(int))
                  for _, row in theo_peaks.iterrows()]

    assigned_hkl = []
    assigned_hkl_str = []
    theo_2theta_list = []
    delta_list = []
    delta_abs_list = []
    candidates_list = []
    matched_list = []

    for i, exp_val in enumerate(exp_2theta):
        if adaptive_tolerance and 'FWHM' in result.columns:
            fwhm = result.iloc[i]['FWHM'] if not pd.isna(result.iloc[i]['FWHM']) else 0.2
            tol = max(tolerance_deg, 1.5 * fwhm)
        else:
            tol = tolerance_deg

        dists, indices = tree.query(exp_val, k=max_candidates, distance_upper_bound=tol)

        candidates = []
        for j in range(max_candidates):
            if dists[j] < tol and indices[j] < len(theo_peaks):
                candidates.append({
                    'hkl': hkl_values[indices[j]],
                    'theo_2theta': float(theo_peaks.iloc[indices[j]]['2theta']),
                    'delta': float(exp_val[0] - theo_peaks.iloc[indices[j]]['2theta']),
                    'delta_abs': float(dists[j]),
                })

        candidates.sort(key=lambda x: x['delta_abs'])

        if candidates:
            best = candidates[0]
            assigned_hkl.append(best['hkl'])
            assigned_hkl_str.append(f"({best['hkl'][0]};{best['hkl'][1]};{best['hkl'][2]})")
            theo_2theta_list.append(best['theo_2theta'])
            delta_list.append(best['delta'])
            delta_abs_list.append(best['delta_abs'])
            candidates_list.append([c['hkl'] for c in candidates])
            matched_list.append(True)
        else:
            assigned_hkl.append(None)
            assigned_hkl_str.append('')
            theo_2theta_list.append(np.nan)
            delta_list.append(np.nan)
            delta_abs_list.append(np.nan)
            candidates_list.append([])
            matched_list.append(False)

    result['assigned_hkl'] = assigned_hkl
    result['assigned_hkl_str'] = assigned_hkl_str
    result['theoretical_2theta'] = theo_2theta_list
    result['delta_2theta'] = delta_list
    result['delta_2theta_abs'] = delta_abs_list
    result['hkl_candidates'] = candidates_list
    result['matched'] = matched_list

    return result


def assign_hkl_for_top5(
    top5_with_theo: list,
    exp_peaks: pd.DataFrame,
    tolerance_deg: float = DEFAULT_TOLERANCE,
    adaptive_tolerance: bool = False,
    output_dir: str = None,
    base_name: str = None,
) -> list:
    """
    对 TOP-N 的每个 EG 的所有 SG 候选依次做 hkl 标定。

    Args:
        top5_with_theo: list[dict] - compute_theoretical_peaks_for_top5() 的返回值
            每项含: rank, eg_num, sg_nums, theoretical_peaks[... peaks_df ...], ...
        exp_peaks: pd.DataFrame - 实验峰值表
        tolerance_deg: float - 匹配容差
        adaptive_tolerance: bool - 是否自适应容差
        output_dir: str - 若非 None，每个 (rank, sg) 保存一个 CSV
            文件名: <base_name>_rank{rank}_sg{sg_num}_hkl.csv
        base_name: str - 文件名前缀

    Returns:
        list[dict]，与输入长度相同，每项追加 'hkl_assignment' 字段：
            [{
                'rank': 1, 'eg_num': 40, 'sg_nums': [46, 74], ...,
                'hkl_assignment': [  # 与 sg_nums 一一对应
                    {'sg_num': 46, 'sg_name': 'Pccm', 'hkl_df': df, 'csv_path': str|None,
                     'n_matched': int, 'n_total': int, 'match_rate': float},
                    ...
                ]
            }, ...]
    """
    output_results = []
    for cand in top5_with_theo:
        rank = cand['rank']
        sg_nums = cand.get('sg_nums', [])
        theo_peaks_list = cand.get('theoretical_peaks', [])

        hkl_list = []
        for sg_idx, sg_num in enumerate(sg_nums):
            sg_name = None
            peaks_df = None

            if sg_idx < len(theo_peaks_list):
                sg_name = theo_peaks_list[sg_idx].get('sg_name', None)
                peaks_df = theo_peaks_list[sg_idx].get('peaks_df', None)

            try:
                csv_path = None
                if output_dir and base_name:
                    csv_path = os.path.join(
                        output_dir,
                        f"{base_name}_rank{rank}_sg{sg_num}_hkl.csv"
                    )

                if peaks_df is None:
                    hkl_df = None
                    n_matched = 0
                    n_total = len(exp_peaks)
                    status = 'no_theo_peaks'
                else:
                    hkl_df = assign_hkl(
                        exp_peaks,
                        peaks_df,
                        tolerance_deg=tolerance_deg,
                        adaptive_tolerance=adaptive_tolerance,
                    )

                    n_matched = int(hkl_df['matched'].sum())
                    n_total = len(hkl_df)
                    match_rate = n_matched / n_total if n_total > 0 else 0.0
                    status = 'ok'

                    if csv_path:
                        os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
                        hkl_df.to_csv(csv_path, index=False, encoding='utf-8')

                        # 写 SHELX .hkl（仅 matched=True 的峰）
                        from .shelx_export import df_to_shelx_hkl
                        shelx_path = os.path.splitext(csv_path)[0] + '.hkl'
                        df_to_shelx_hkl(
                            hkl_df, shelx_path,
                            hkl_source='tuple',
                            f2_col='I',
                            sigma_default=1.0,
                            matched_only=True,
                        )

                hkl_list.append({
                    'sg_num': sg_num,
                    'sg_name': sg_name,
                    'peaks_df': peaks_df,
                    'hkl_df': hkl_df,
                    'csv_path': csv_path,
                    'n_matched': n_matched,
                    'n_total': n_total,
                    'match_rate': match_rate,
                    'status': status,
                })
            except Exception as e:
                hkl_list.append({
                    'sg_num': sg_num,
                    'sg_name': sg_name,
                    'hkl_df': None,
                    'csv_path': None,
                    'n_matched': 0,
                    'n_total': len(exp_peaks),
                    'match_rate': 0.0,
                    'status': f'error: {e}',
                })

        new_cand = dict(cand)
        new_cand['hkl_assignment'] = hkl_list
        output_results.append(new_cand)

    return output_results


if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.theoretical_peaks import compute_theoretical_peaks

    print("=" * 60)
    print("自测: SG=74 (Imma), a=10.011, b=5.876, c=8.888, 90/90/90")
    print("=" * 60)

    df_theo = compute_theoretical_peaks(
        sg_number=74,
        a=10.011, b=5.876, c=8.888,
        alpha=90.0, beta=90.0, gamma=90.0,
    )

    df_exp = pd.DataFrame({
        '2theta': [17.70, 18.08, 19.96, 26.80, 30.40],
        'd': [5.005, 4.901, 4.444, 3.323, 2.938],
        'I': [100, 80, 60, 40, 30],
        'FWHM': [0.2, 0.2, 0.2, 0.2, 0.2],
    })

    result = assign_hkl(df_exp, df_theo, tolerance_deg=0.3)

    print(f"\n实验峰数: {len(df_exp)}")
    print(f"匹配成功: {result['matched'].sum()}/{len(result)}")
    print()
    print(result[['2theta', 'assigned_hkl_str', 'theoretical_2theta', 'delta_2theta']].to_string(index=False))
