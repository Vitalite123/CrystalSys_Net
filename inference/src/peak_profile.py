# -*- coding: utf-8 -*-
"""
峰形函数模块
提供伪Voigt峰形函数的实现，支持UVW参数化峰宽
"""

import numpy as np
from scipy.special import voigt_profile


class PeakProfile:
    """
    峰形函数类
    实现伪Voigt峰形，支持UVW参数化峰宽
    """
    
    def __init__(self):
        self.U = 0.005
        self.V = 0.01
        self.W = 0.005
        self.eta = 0.3
    
    def set_params(self, U, V, W, eta):
        """
        设置峰形参数
        
        参数:
            U, V, W: 峰宽参数
            eta: 高斯/洛伦兹混合比例（0=纯高斯，1=纯洛伦兹）
        """
        self.U = U
        self.V = V
        self.W = W
        self.eta = eta
    
    def _calculate_fwhm(self, two_theta):
        """
        计算FWHM（使用UVW参数化）
        
        参数:
            two_theta: 2θ角度（度）
            
        返回:
            FWHM值
        """
        theta = np.radians(two_theta / 2)
        tan_theta = np.tan(theta)
        fwhm_sq = self.U * tan_theta**2 + self.V * tan_theta + self.W
        if fwhm_sq <= 0:
            return 0.1
        return np.sqrt(fwhm_sq)
    
    def pseudo_voigt(self, two_theta, center, intensity):
        """
        伪Voigt峰形函数
        
        参数:
            two_theta: 2θ角度数组（度）
            center: 峰中心位置（度）
            intensity: 峰强度
            
        返回:
            峰形值数组
        """
        fwhm = self._calculate_fwhm(center)
        
        sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
        gamma = fwhm / 2
        
        voigt = voigt_profile(two_theta - center, sigma, gamma)
        
        return intensity * voigt
