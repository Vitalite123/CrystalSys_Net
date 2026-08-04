# -*- coding: utf-8 -*-
"""
R因子计算模块
计算各种拟合优度指标（遵循 Rietveld/Pawley 标准定义）

Rwp  = 100 × sqrt( Σ (y_obs - y_calc)² / Σ y_obs² )
Rexp = 100 × sqrt( (N - P) / N )
GoF  = Rwp / Rexp
χ²   = Σ (y_obs - y_calc)² / (N - P)

其中 N = 数据点数，P = 精修结构参数数（不含峰强度）。

注：对于真实实验数据（Poisson 噪声），Rwp 应使用加权公式
    w_i = 1/y_obs,i。当前使用未加权公式因为模拟数据无计数噪声。
"""

import numpy as np


class RFactorCalculator:
    """
    R因子计算器类
    计算各种拟合优度指标：Rwp, Rp, Rexp, GoF等
    """

    def __init__(self):
        pass

    def calculate(self, observed, calculated, n_params: int = 10):
        """
        计算 R 因子

        参数:
            observed: 观测强度数组（已减背景）
            calculated: 计算强度数组
            n_params: 精修的结构参数数量（默认 10，用于 Rexp）

        返回:
            dict: 包含各种R因子的字典
        """
        observed = np.asarray(observed)
        calculated = np.asarray(calculated)

        valid_mask = observed > 0
        if not np.any(valid_mask):
            return {
                'Rwp': np.nan,
                'Rp': np.nan,
                'Rexp': np.nan,
                'GoF': np.nan,
                'chi2': np.nan,
                'R1': np.nan,
            }

        obs_valid = observed[valid_mask]
        calc_valid = calculated[valid_mask]

        residual = obs_valid - calc_valid

        # Rwp（未加权）: 与优化目标函数一致
        rwp = np.sqrt(np.sum(residual ** 2) / np.sum(obs_valid ** 2)) * 100

        # Rp（profile R-factor）
        rp = np.sum(np.abs(residual)) / np.sum(obs_valid) * 100

        # Rexp: sqrt((N - P) / N) × 100
        n_data = len(obs_valid)
        n_effective = max(n_data - n_params, 1)
        r_exp = np.sqrt(n_effective / n_data) * 100

        # GoF = Rwp / Rexp
        gof = rwp / r_exp if r_exp > 0 else np.nan

        # χ² = Σ (y_obs - y_calc)² / (N - P)
        chi2 = np.sum(residual ** 2) / n_effective

        # Bragg R-factor (R1)
        r1 = np.sum(np.abs(residual)) / np.sum(obs_valid) * 100

        return {
            'Rwp': rwp,
            'Rp': rp,
            'Rexp': r_exp,
            'GoF': gof,
            'chi2': chi2,
            'R1': r1,
        }
