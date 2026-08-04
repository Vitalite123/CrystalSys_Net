# -*- coding: utf-8 -*-
"""
背景拟合模块
提供多项式背景拟合功能
"""

import numpy as np
from numpy.polynomial import Polynomial


class BackgroundFitter:
    """
    背景拟分类
    使用多项式拟合背景
    """
    
    def __init__(self, degree=3):
        self.degree = degree
        self.polynomial = None
    
    def fit_background(self, two_theta, intensity):
        """
        拟合背景
        
        参数:
            two_theta: 2θ角度数组（度）
            intensity: 强度数组
            
        返回:
            背景值数组
        """
        two_theta = np.asarray(two_theta)
        intensity = np.asarray(intensity)
        
        n_points = len(two_theta)
        if n_points <= self.degree + 1:
            return np.zeros_like(intensity)
        
        background_points = self._select_background_points(two_theta, intensity)
        
        if len(background_points) < self.degree + 1:
            return np.zeros_like(intensity)
        
        bg_two_theta = two_theta[background_points]
        bg_intensity = intensity[background_points]
        
        self.polynomial = Polynomial.fit(bg_two_theta, bg_intensity, self.degree)
        
        return self.polynomial(two_theta)
    
    def _select_background_points(self, two_theta, intensity):
        """
        选择背景点
        
        参数:
            two_theta: 2θ角度数组（度）
            intensity: 强度数组
            
        返回:
            背景点的索引数组
        """
        n_points = len(two_theta)
        n_segments = max(10, int(n_points / 100))
        
        segment_size = n_points // n_segments
        
        background_indices = []
        
        for i in range(n_segments):
            start = i * segment_size
            end = min((i + 1) * segment_size, n_points)
            
            if start < end:
                segment_intensity = intensity[start:end]
                
                idx_in_segment = np.argmin(segment_intensity)
                
                background_indices.append(start + idx_in_segment)
        
        return np.array(background_indices)
