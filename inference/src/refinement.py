# -*- coding: utf-8 -*-
"""
最小二乘精修模块：用已标定的实验峰 hkl 列表，对晶胞参数做最小二乘精修。

技术路线：
    1. 度规张量 G 统一公式：1/d² = [h,k,l]·G⁻¹·[h,k,l]ᵀ
    2. 2θ_calc = 2·arcsin(λ/(2d)) + zero_shift
    3. 目标函数：minimize Σ(2θ_exp - 2θ_calc)²
    4. 优化器：scipy.optimize.least_squares
    5. 参数边界：根据晶系约束固定非独立参数
    6. 迭代离群剔除：精修前剔除 |Δ2θ| > 3σ 的离群峰，迭代 2-3 次

关键约定：
    - 精修仅优化 CRYSTAL_SYSTEM_OPTIMIZABLE 中定义的独立参数
    - zero_shift 作为加性偏移参数单独优化
    - 输出：精修后晶胞参数、协方差矩阵、残差、R 因子
"""
import os
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.linalg import inv

from .model_predictor import CRYSTAL_SYSTEM_FILL_RULE, CRYSTAL_SYSTEM_TO_REGRESSOR_CONFIG

WAVELENGTH = 1.54056
MAX_ITERATIONS = 3
OUTLIER_THRESHOLD = 3.0


def build_metric_tensor(a, b, c, alpha_deg, beta_deg, gamma_deg):
    """
    构建晶胞度规张量 G。

    公式：
        G_11 = a²
        G_22 = b²
        G_33 = c²
        G_12 = G_21 = ab·cos(γ)
        G_13 = G_31 = ac·cos(β)
        G_23 = G_32 = bc·cos(α)

    Args:
        a, b, c: 晶胞边长（Å）
        alpha_deg, beta_deg, gamma_deg: 晶胞夹角（度）

    Returns:
        np.ndarray (3x3) - 度规张量 G
    """
    alpha = np.deg2rad(alpha_deg)
    beta = np.deg2rad(beta_deg)
    gamma = np.deg2rad(gamma_deg)

    G = np.zeros((3, 3))
    G[0, 0] = a * a
    G[1, 1] = b * b
    G[2, 2] = c * c
    G[0, 1] = G[1, 0] = a * b * np.cos(gamma)
    G[0, 2] = G[2, 0] = a * c * np.cos(beta)
    G[1, 2] = G[2, 1] = b * c * np.cos(alpha)

    return G


def calc_two_theta(h, k, l, G, wavelength=WAVELENGTH, zero_shift=0.0):
    """
    根据度规张量计算衍射角 2θ。

    公式：
        1/d² = [h,k,l]·G⁻¹·[h,k,l]ᵀ
        2θ = 2·arcsin(λ/(2d)) + zero_shift

    Args:
        h, k, l: Miller 指数
        G: np.ndarray (3x3) - 度规张量
        wavelength: 波长（Å），默认 Cu Ka1 = 1.54056
        zero_shift: 零点漂移（度），默认 0

    Returns:
        float - 2θ（度），无效反射返回 np.nan
    """
    G_inv = inv(G)
    hkl = np.array([h, k, l], dtype=float)
    inv_d2 = hkl @ G_inv @ hkl

    if inv_d2 <= 0:
        return np.nan

    d = 1.0 / np.sqrt(inv_d2)
    sin_theta = wavelength / (2 * d)

    if abs(sin_theta) > 1.0:
        return np.nan

    theta = np.arcsin(sin_theta)
    two_theta = 2 * np.rad2deg(theta) + zero_shift

    return two_theta


def refine_cell_parameters(
    hkl_df: pd.DataFrame,
    initial_params: dict,
    crystal_system: str,
    wavelength: float = WAVELENGTH,
    max_iterations: int = MAX_ITERATIONS,
    outlier_threshold: float = OUTLIER_THRESHOLD,
):
    """
    对晶胞参数做最小二乘精修。

    Args:
        hkl_df: pd.DataFrame - hkl 标定结果表，必须包含列：
            '2theta', 'h', 'k', 'l'（来自 assigned_hkl 拆分）
        initial_params: dict - 初始晶胞参数 {'a', 'b', 'c', 'alpha', 'beta', 'gamma'}
        crystal_system: str - 晶系名称（cubic/tetragonal/hexagonal/trigonal/orthorhombic/monoclinic/triclinic）
        wavelength: float - 波长（Å）
        max_iterations: int - 迭代次数（含离群剔除）
        outlier_threshold: float - 离群峰阈值（σ倍数）

    Returns:
        dict: {
            'refined_params': dict - 精修后晶胞参数
            'zero_shift': float - 精修后零点漂移
            'std_errors': dict - 参数标准误差
            'residuals': np.ndarray - 残差向量
            'gof': float - 拟合优度
            'r_factor': float - R 因子
            'n_peaks_used': int - 参与精修的峰数
            'n_peaks_rejected': int - 被剔除的离群峰数
            'converged': bool - 是否收敛
            'message': str - 收敛信息
        }
    """
    required_cols = ['2theta', 'h', 'k', 'l']
    missing = [c for c in required_cols if c not in hkl_df.columns]
    if missing:
        raise ValueError(f"hkl_df 缺少必需列: {missing}")

    df = hkl_df.copy()
    df = df[(df['h'] != 0) | (df['k'] != 0) | (df['l'] != 0)].copy()

    if len(df) < 3:
        return {
            'refined_params': initial_params,
            'zero_shift': 0.0,
            'std_errors': {},
            'residuals': np.array([]),
            'gof': np.nan,
            'r_factor': np.nan,
            'n_peaks_used': len(df),
            'n_peaks_rejected': 0,
            'converged': False,
            'message': f'有效峰数不足 ({len(df)} < 3)，跳过精修',
        }

    initial_params = dict(initial_params)
    for key in ['a', 'b', 'c']:
        if initial_params.get(key, 0) <= 0:
            initial_params[key] = abs(initial_params[key]) if initial_params[key] != 0 else 10.0
    for key in ['alpha', 'beta', 'gamma']:
        val = initial_params.get(key, 90.0)
        if val < 50.0 or val > 130.0:
            initial_params[key] = 90.0

    if crystal_system in CRYSTAL_SYSTEM_TO_REGRESSOR_CONFIG:
        opt_keys = CRYSTAL_SYSTEM_TO_REGRESSOR_CONFIG[crystal_system]['params']
    else:
        opt_keys = ['a', 'b', 'c']

    x0 = np.array([initial_params[k] for k in opt_keys], dtype=float)
    x0 = np.append(x0, 0.0)

    lb = []
    ub = []
    for k in opt_keys:
        if k in ['a', 'b', 'c']:
            val = initial_params[k]
            if val <= 0:
                val = abs(val) if val != 0 else 10.0
            lb_val = max(0.1, 0.5 * val)
            ub_val = max(lb_val + 1.0, 2.0 * val)
            lb.append(lb_val)
            ub.append(ub_val)
        else:
            lb.append(60.0)
            ub.append(150.0)
    lb.append(-1.0)
    ub.append(1.0)

    for i in range(len(x0)):
        x0[i] = max(lb[i], min(ub[i], x0[i]))

    rejected_indices = set()
    all_residuals = None

    def residuals(x):
        opt_vals = x[:-1]
        zero_shift_val = x[-1]

        current_params = dict(initial_params)
        for i, k in enumerate(opt_keys):
            current_params[k] = opt_vals[i]

        G = build_metric_tensor(
            current_params['a'], current_params['b'], current_params['c'],
            current_params['alpha'], current_params['beta'], current_params['gamma']
        )

        calc_2theta = np.array([
            calc_two_theta(row['h'], row['k'], row['l'], G, wavelength, zero_shift_val)
            for _, row in df.iterrows()
        ])

        mask = ~np.isnan(calc_2theta)
        diff = np.where(mask, df['2theta'].values - calc_2theta, 0.0)

        weights = np.ones(len(diff))
        theta_rad = np.deg2rad(df['2theta'].values)
        valid_theta = theta_rad > 0.01
        weights[valid_theta] = (np.cos(theta_rad[valid_theta]) ** 2) / (theta_rad[valid_theta] ** 2)
        weights = weights / np.mean(weights)

        return diff * weights

    for iteration in range(max_iterations):
        result = least_squares(
            residuals,
            x0,
            bounds=(lb, ub),
            method='trf',
            max_nfev=1000,
        )

        all_residuals = result.fun

        if iteration < max_iterations - 1:
            abs_residuals = np.abs(all_residuals)
            sigma = np.std(abs_residuals) if len(abs_residuals) > 0 else 0.3
            threshold = outlier_threshold * sigma

            new_outliers = set(np.where(abs_residuals > threshold)[0])
            rejected_indices.update(new_outliers)

            if len(new_outliers) == 0:
                break

            df = df.iloc[[i for i in range(len(df)) if i not in rejected_indices]].copy()
            x0 = result.x

            if len(df) < 3:
                break

    refined_opt_vals = result.x[:-1]
    refined_zero_shift = float(result.x[-1])

    refined_params = dict(initial_params)
    for i, k in enumerate(opt_keys):
        refined_params[k] = float(refined_opt_vals[i])

    fill_rule = CRYSTAL_SYSTEM_FILL_RULE.get(crystal_system, {})
    for key, val in fill_rule.items():
        if isinstance(val, str) and not val.startswith('out['):
            refined_params[key] = refined_params[val]
        elif isinstance(val, (int, float)):
            refined_params[key] = float(val)

    std_errors = {}
    if result.jac is not None:
        try:
            J = result.jac
            n = len(all_residuals)
            p = len(opt_keys) + 1
            if n > p:
                s2 = np.sum(all_residuals**2) / (n - p)
                cov = s2 * inv(J.T @ J)
            else:
                cov = inv(J.T @ J)
            for i, k in enumerate(opt_keys):
                std_errors[k] = float(np.sqrt(cov[i, i])) if i < cov.shape[0] else np.nan
            std_errors['zero_shift'] = float(np.sqrt(cov[-1, -1])) if cov.shape[0] > len(opt_keys) else np.nan
        except np.linalg.LinAlgError:
            pass

    valid_mask = ~np.isnan(all_residuals)
    valid_residuals = all_residuals[valid_mask]
    n_used = len(valid_residuals)

    gof = np.sqrt(np.mean(valid_residuals**2)) if n_used > 0 else np.nan

    theta_obs = df['2theta'].values
    r_factor = np.sum(np.abs(valid_residuals)) / np.sum(theta_obs) if n_used > 0 else np.nan

    return {
        'refined_params': refined_params,
        'zero_shift': refined_zero_shift,
        'std_errors': std_errors,
        'residuals': valid_residuals,
        'gof': gof,
        'r_factor': r_factor,
        'n_peaks_used': n_used,
        'n_peaks_rejected': len(rejected_indices),
        'converged': result.success,
        'message': result.message,
        'opt_keys': opt_keys,
    }


def refine_all_candidates(
    top5_with_hkl: list,
    exp_peaks: pd.DataFrame,
    wavelength: float = WAVELENGTH,
    tolerance_deg: float = 0.3,
    output_dir: str = None,
    base_name: str = None,
):
    """
    对 TOP-N 每个 (EG, SG) 候选分别精修，并重新生成理论峰和 hkl 标定。

    Args:
        top5_with_hkl: list[dict] - assign_hkl_for_top5() 的返回值
        exp_peaks: pd.DataFrame - 实验峰值表
        wavelength: float - 波长
        tolerance_deg: float - hkl 标定容差
        output_dir: str - 输出目录
        base_name: str - 文件名前缀

    Returns:
        list[dict]，与输入长度相同，每项追加 'refinement' 字段：
            [{
                'rank': 1, 'eg_num': 40, 'sg_nums': [46, 74], ...,
                'hkl_assignment': [...],
                'refinement': [  # 与 sg_nums 一一对应
                    {
                        'sg_num': 46, 'sg_name': 'Pccm',
                        'refined_params': {...}, 'zero_shift': float,
                        'gof': float, 'r_factor': float, 'converged': bool,
                        'refined_theo_peaks': pd.DataFrame,
                        'refined_hkl_df': pd.DataFrame,
                        'csv_path': str|None,
                    },
                    ...
                ]
            }, ...]
    """
    from .theoretical_peaks import compute_theoretical_peaks
    from .hkl_assignment import assign_hkl

    for cand in top5_with_hkl:
        rank = cand['rank']
        crystal_system = cand.get('crystal_system', 'orthorhombic')
        initial_params = cand.get('cell_params_initial', {})
        hkl_list = cand.get('hkl_assignment', [])

        refinement_list = []
        for hkl in hkl_list:
            sg_num = hkl['sg_num']
            sg_name = hkl.get('sg_name', '')
            hkl_df = hkl.get('hkl_df', None)

            if hkl_df is None or len(hkl_df) == 0:
                refinement_list.append({
                    'sg_num': sg_num,
                    'sg_name': sg_name,
                    'refined_params': None,
                    'zero_shift': 0.0,
                    'gof': np.nan,
                    'r_factor': np.nan,
                    'converged': False,
                    'message': '无有效 hkl 标定结果',
                    'refined_theo_peaks': None,
                    'refined_hkl_df': None,
                    'csv_path': None,
                })
                continue

            matched_df = hkl_df[hkl_df['matched']].copy()

            if 'assigned_hkl' in matched_df.columns:
                matched_df[['h', 'k', 'l']] = pd.DataFrame(
                    matched_df['assigned_hkl'].tolist(), index=matched_df.index
                )

            result = refine_cell_parameters(
                matched_df,
                initial_params,
                crystal_system,
                wavelength=wavelength,
            )

            refined_params = result['refined_params']
            zero_shift = result['zero_shift']

            refined_theo_peaks = compute_theoretical_peaks(
                sg_number=sg_num,
                a=refined_params['a'],
                b=refined_params['b'],
                c=refined_params['c'],
                alpha=refined_params['alpha'],
                beta=refined_params['beta'],
                gamma=refined_params['gamma'],
                wavelength=wavelength,
            )

            refined_hkl_df = assign_hkl(
                exp_peaks,
                refined_theo_peaks,
                tolerance_deg=tolerance_deg,
                adaptive_tolerance=False,
            )

            csv_path = None
            if output_dir and base_name:
                csv_path = os.path.join(
                    output_dir,
                    f"{base_name}_rank{rank}_sg{sg_num}_refined_hkl.csv"
                )
                os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
                refined_hkl_df.to_csv(csv_path, index=False, encoding='utf-8')

                # 写 SHELX .hkl（仅 matched=True 的峰）
                from .shelx_export import df_to_shelx_hkl
                shelx_path = os.path.splitext(csv_path)[0] + '.hkl'
                df_to_shelx_hkl(
                    refined_hkl_df, shelx_path,
                    hkl_source='tuple',
                    f2_col='I',
                    sigma_default=1.0,
                    matched_only=True,
                )

            refinement_list.append({
                'sg_num': sg_num,
                'sg_name': sg_name,
                'refined_params': refined_params,
                'zero_shift': zero_shift,
                'std_errors': result.get('std_errors', {}),
                'gof': result['gof'],
                'r_factor': result['r_factor'],
                'n_peaks_used': result['n_peaks_used'],
                'n_peaks_rejected': result['n_peaks_rejected'],
                'converged': result['converged'],
                'message': result['message'],
                'refined_theo_peaks': refined_theo_peaks,
                'refined_hkl_df': refined_hkl_df,
                'csv_path': csv_path,
            })

        cand['refinement'] = refinement_list

    return top5_with_hkl


if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from src.theoretical_peaks import compute_theoretical_peaks
    from src.hkl_assignment import assign_hkl

    print("=" * 60)
    print("自测: SG=46 (Pccm), 初始晶胞 a=10.011, b=5.876, c=8.888")
    print("=" * 60)

    initial_params = {'a': 10.011, 'b': 5.876, 'c': 8.888,
                      'alpha': 90.0, 'beta': 90.0, 'gamma': 90.0}
    df_theo = compute_theoretical_peaks(46, **initial_params)

    df_exp = pd.DataFrame({
        '2theta': [17.70, 18.06, 19.78, 26.88, 35.22, 38.32, 47.24, 47.48, 51.54, 54.66, 55.26, 56.08],
        'I': [100, 80, 60, 40, 30, 25, 20, 15, 18, 12, 10, 8],
        'FWHM': [0.2] * 12,
    })

    hkl_df = assign_hkl(df_exp, df_theo, tolerance_deg=0.3)
    matched_df = hkl_df[hkl_df['matched']].copy()
    matched_df[['h', 'k', 'l']] = pd.DataFrame(
        matched_df['assigned_hkl'].tolist(), index=matched_df.index
    )

    result = refine_cell_parameters(matched_df, initial_params, 'orthorhombic')

    print(f"\n精修前参数: a={initial_params['a']:.4f}, b={initial_params['b']:.4f}, c={initial_params['c']:.4f}")
    print(f"精修后参数: a={result['refined_params']['a']:.4f}, b={result['refined_params']['b']:.4f}, c={result['refined_params']['c']:.4f}")
    print(f"零点漂移: {result['zero_shift']:.4f}°")
    print(f"GOF (RMS Δ2θ): {result['gof']:.4f}°")
    print(f"R 因子: {result['r_factor']:.4f}")
    print(f"收敛: {result['converged']}")
    print(f"使用峰数: {result['n_peaks_used']}, 剔除峰数: {result['n_peaks_rejected']}")
