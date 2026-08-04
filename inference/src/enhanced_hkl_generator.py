# -*- coding: utf-8 -*-
"""
HKL生成器模块
根据空间群和晶胞参数生成HKL反射列表
"""

import numpy as np
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Structure
from pymatgen.analysis.diffraction.xrd import XRDCalculator

WAVELENGTH = 1.54056


class EnhancedHKLGenerator:
    """
    增强版HKL生成器
    根据空间群和晶胞参数生成HKL反射列表
    """
    
    def __init__(self):
        self.wavelength = WAVELENGTH
    
    def generate_hkl_list(self, space_group, cell_params, two_theta_range, max_hkl=10):
        """
        生成HKL反射列表（使用缓存快速路径）
        
        参数:
            space_group: 空间群编号（1-230）
            cell_params: 晶胞参数字典 {'a', 'b', 'c', 'alpha', 'beta', 'gamma'}
            two_theta_range: 2θ范围 (min, max)
            max_hkl: 最大HKL指数
            
        返回:
            List[Tuple]: [(h, k, l, d, two_theta), ...]
        """
        # 优先使用缓存快速路径
        try:
            from .theoretical_peaks_cache import (
                get_allowed_hkls_for_sg, compute_d_and_two_theta
            )
            hkl_list = get_allowed_hkls_for_sg(
                space_group, max_hkl=max_hkl, wavelength=self.wavelength
            )
            rows = compute_d_and_two_theta(
                hkl_list,
                cell_params['a'], cell_params['b'], cell_params['c'],
                cell_params['alpha'], cell_params['beta'], cell_params['gamma'],
                self.wavelength, two_theta_range[0], two_theta_range[1]
            )
            return [(r['h'], r['k'], r['l'], r['d'], r['2theta']) for r in rows]
        except Exception:
            # 缓存失败时回退到原 pymatgen 路径
            pass

        # 原 pymatgen 路径（fallback）
        a = cell_params['a']
        b = cell_params['b']
        c = cell_params['c']
        alpha = cell_params['alpha']
        beta = cell_params['beta']
        gamma = cell_params['gamma']
        
        lattice = Lattice.from_parameters(a, b, c, alpha, beta, gamma)
        
        structure = Structure.from_spacegroup(
            space_group, lattice,
            ['Si'], [[0.0, 0.0, 0.0]],
        )
        
        xrd_calc = XRDCalculator(wavelength=self.wavelength)
        
        pattern = xrd_calc.get_pattern(structure, scaled=True, two_theta_range=two_theta_range)
        
        hkl_list = []
        
        for i, (two_theta, hkls, d) in enumerate(zip(pattern.x, pattern.hkls, pattern.d_hkls)):
            if hkls:
                if isinstance(hkls[0], dict) and 'h' in hkls[0]:
                    h, k, l = hkls[0]['h'], hkls[0]['k'], hkls[0]['l']
                elif isinstance(hkls[0], (tuple, list)) and len(hkls[0]) >= 3:
                    h, k, l = hkls[0][:3]
                else:
                    h, k, l = 0, 0, 0
                
                hkl_list.append((h, k, l, float(d), float(two_theta)))
        
        return hkl_list
