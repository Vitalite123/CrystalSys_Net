# -*- coding: utf-8 -*-
"""
可视化模块：用 Plotly 生成 XRD 推理各阶段的图表。

当前覆盖（Phase A 步骤 1-4 对应的可视化）：
    1. plot_raw_xrd           - 原始谱图
    2. plot_peak_extraction   - 寻峰过程（4 条曲线：原始 / Kα2 校正 / 背景 / 扣背景后 + 峰位标记）
    3. plot_experimental_peaks - 实验峰值表（2θ vs 归一化强度，带 FWHM 误差棒）
    4. plot_top5_probabilities - Top5 EG 概率条形图（占位，待 Phase A 步骤 5）

后续将扩展（Phase A 步骤 5-8 对应的可视化）：
    5. plot_top5_cell_params  - Top5 晶胞参数对比
    6. plot_theoretical_vs_exp - 理论峰 vs 实验峰对比
    7. plot_hkl_assignment    - hkl 标定结果
    8. plot_refinement        - 精修前后对比

所有函数返回 plotly.graph_objects.Figure 对象，可由前端直接渲染。
"""
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np


# 配色方案（与原 find_peaks 脚本输出 PNG 视觉一致）
COLOR_RAW = '#888888'           # 原始谱图（灰）
COLOR_KALPHA2 = '#4C72B0'       # Kα2 校正后（蓝）
COLOR_BASELINE = '#DD8452'      # 背景（橙）
COLOR_CLEAN = '#55A868'         # 扣背景后（绿）
COLOR_PEAKS = '#C44E52'        # 峰位标记（红）
COLOR_EXPERIMENTAL = '#4C72B0'  # 实验峰（蓝）
COLOR_THEORETICAL = '#C44E52'   # 理论峰（红）


def plot_raw_xrd(x, y, title='原始 XRD 谱图'):
    """
    绘制原始 XRD 谱图。

    Args:
        x: np.ndarray - 2θ 角度
        y: np.ndarray - 强度
        title: str

    Returns:
        plotly.graph_objects.Figure
    """
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=y,
        mode='lines',
        name='原始谱图',
        line=dict(color=COLOR_RAW, width=1),
    ))
    fig.update_layout(
        title=title,
        xaxis_title='2θ (°)',
        yaxis_title='强度 (a.u.)',
        template='plotly_white',
        hovermode='x unified',
        height=450,
    )
    return fig


def plot_peak_extraction(intermediate, peaks_df=None, title='寻峰过程（Rachinger + AsLS + find_peaks）'):
    """
    绘制寻峰过程：4 条曲线叠加 + 峰位竖线标记。

    Args:
        intermediate: dict - extract_peaks(return_intermediate=True) 返回的中间结果
            必须包含键：x, y, y_nokalpha2, baseline, y_clean, step, peaks_idx
        peaks_df: pd.DataFrame or None - 实验峰值表（列 2theta, d, I, FWHM）
            若提供，则在峰位标记 2θ 位置画竖线
        title: str

    Returns:
        plotly.graph_objects.Figure
    """
    x = intermediate['x']
    y_raw = intermediate['y']
    y_nokα2 = intermediate['y_nokalpha2']
    baseline = intermediate['baseline']
    y_clean = intermediate['y_clean']
    step = intermediate.get('step', 0.02)
    peaks_idx = intermediate.get('peaks_idx', np.array([]))

    fig = go.Figure()

    # 1. 原始谱图
    fig.add_trace(go.Scatter(
        x=x, y=y_raw,
        mode='lines',
        name='原始谱图',
        line=dict(color=COLOR_RAW, width=1),
        opacity=0.6,
    ))

    # 2. Kα2 校正后
    fig.add_trace(go.Scatter(
        x=x, y=y_nokα2,
        mode='lines',
        name='Kα2 校正后',
        line=dict(color=COLOR_KALPHA2, width=1.2),
    ))

    # 3. 背景
    fig.add_trace(go.Scatter(
        x=x, y=baseline,
        mode='lines',
        name='AsLS 背景',
        line=dict(color=COLOR_BASELINE, width=1.5, dash='dash'),
    ))

    # 4. 扣背景后
    fig.add_trace(go.Scatter(
        x=x, y=y_clean,
        mode='lines',
        name='扣背景后',
        line=dict(color=COLOR_CLEAN, width=1.2),
        fill='tozeroy',
        fillcolor='rgba(85, 168, 104, 0.1)',
    ))

    # 5. 峰位标记（竖线）
    if len(peaks_idx) > 0:
        peak_2thetas = x[peaks_idx]
        peak_intensities = y_clean[peaks_idx]
        # 用 markers 标记峰顶
        fig.add_trace(go.Scatter(
            x=peak_2thetas,
            y=peak_intensities,
            mode='markers',
            name=f'寻峰结果 ({len(peaks_idx)} 个)',
            marker=dict(color=COLOR_PEAKS, size=8, symbol='triangle-up'),
        ))

    fig.update_layout(
        title=f"{title}<br><sup>步长={step:.4f}°，寻到 {len(peaks_idx)} 个峰</sup>",
        xaxis_title='2θ (°)',
        yaxis_title='强度 (a.u.)',
        template='plotly_white',
        hovermode='x unified',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        height=500,
    )
    return fig


def plot_experimental_peaks(peaks_df, title='实验峰值表'):
    """
    绘制实验峰值表：2θ vs 归一化强度，带 FWHM 误差棒。

    Args:
        peaks_df: pd.DataFrame - 列 ['2theta', 'd', 'I', 'FWHM']
        title: str

    Returns:
        plotly.graph_objects.Figure
    """
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=peaks_df['2theta'],
        y=peaks_df['I'],
        mode='markers',
        name=f'实验峰 ({len(peaks_df)} 个)',
        marker=dict(color=COLOR_EXPERIMENTAL, size=10, symbol='circle'),
        error_x=dict(
            type='data',
            array=peaks_df['FWHM'] / 2,
            visible=True,
            color='#888888',
            thickness=1.5,
        ),
        hovertemplate='2θ=%{x:.4f}°<br>I=%{y:.2f}<extra></extra>',
    ))

    fig.update_layout(
        title=title,
        xaxis_title='2θ (°)',
        yaxis_title='归一化强度 (%)',
        template='plotly_white',
        hovermode='x unified',
        height=450,
    )
    return fig


def plot_top5_probabilities(top5_results, title='Top5 EG 分类概率'):
    """
    绘制 Top5 EG 概率条形图（占位：等 Phase A 步骤 5 model_predictor 完成后接入）。

    Args:
        top5_results: list[dict] - 每项含 'rank', 'eg_num', 'eg_label', 'probability', 'crystal_system'
        title: str

    Returns:
        plotly.graph_objects.Figure
    """
    labels = [f"#{r['rank']} {r['eg_label']}<br>({r.get('crystal_system', '?')})"
              for r in top5_results]
    probs = [r['probability'] * 100 for r in top5_results]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=labels,
        y=probs,
        marker_color=[COLOR_PEAKS if i == 0 else COLOR_KALPHA2 for i in range(len(probs))],
        text=[f'{p:.2f}%' for p in probs],
        textposition='outside',
    ))

    fig.update_layout(
        title=title,
        xaxis_title='排名 / EG',
        yaxis_title='概率 (%)',
        template='plotly_white',
        height=400,
        showlegend=False,
    )
    return fig


def plot_top5_summary(top5_results, title='Top5 预测结果汇总'):
    """
    绘制 Top5 汇总表（HTML 表格形式，用于 Web 展示）。

    Args:
        top5_results: list[dict] - 每项含 'rank', 'eg_num', 'eg_label', 'probability',
                                    'crystal_system', 'cell_params_initial', 'sg_nums'
        title: str

    Returns:
        plotly.graph_objects.Figure (table 类型)
    """
    headers = ['排名', 'EG', '概率', '晶系', '晶胞参数 (a, b, c, α, β, γ)', 'SG 候选数']
    cells = [
        [r['rank'] for r in top5_results],
        [r['eg_label'] for r in top5_results],
        [f"{r['probability']*100:.2f}%" for r in top5_results],
        [r.get('crystal_system', '?') for r in top5_results],
        [],
        [len(r.get('sg_nums', [])) for r in top5_results],
    ]

    for r in top5_results:
        cp = r.get('cell_params_initial', {})
        if cp:
            cells[4].append(
                f"a={cp.get('a', 0):.3f}, b={cp.get('b', 0):.3f}, c={cp.get('c', 0):.3f}<br>"
                f"α={cp.get('alpha', 0):.1f}°, β={cp.get('beta', 0):.1f}°, γ={cp.get('gamma', 0):.1f}°"
            )
        else:
            cells[4].append('（待回归）')

    fig = go.Figure(data=[go.Table(
        header=dict(values=[f"<b>{h}</b>" for h in headers],
                    fill_color='#4C72B0',
                    font=dict(color='white', size=12),
                    align='center'),
        cells=dict(values=cells,
                   fill_color=[['#F0F4F8' if i % 2 == 0 else 'white' for i in range(len(top5_results))]],
                   align='center',
                   height=40),
    )])

    fig.update_layout(
        title=title,
        height=200 + 40 * len(top5_results),
    )
    return fig


def plot_peaks_comparison(exp_peaks_df, theo_peaks_df=None,
                          title='实验峰 vs 理论峰'):
    """
    绘制实验峰与理论峰对比图（占位：等 Phase A 步骤 6 theoretical_peaks 完成后接入）。

    Args:
        exp_peaks_df: pd.DataFrame - 实验峰值表（列 2theta, I）
        theo_peaks_df: pd.DataFrame or None - 理论峰值表（列 twotheta, rel_I）
        title: str

    Returns:
        plotly.graph_objects.Figure
    """
    fig = go.Figure()

    # 实验峰（竖线，stem 风格）
    if exp_peaks_df is not None and len(exp_peaks_df) > 0:
        fig.add_trace(go.Bar(
            x=exp_peaks_df['2theta'],
            y=exp_peaks_df['I'],
            name=f'实验峰 ({len(exp_peaks_df)} 个)',
            marker_color=COLOR_EXPERIMENTAL,
            opacity=0.6,
            width=0.05,
        ))

    # 理论峰（竖线，stem 风格）
    if theo_peaks_df is not None and len(theo_peaks_df) > 0:
        two_theta_col = 'twotheta' if 'twotheta' in theo_peaks_df.columns else '2theta'
        rel_i_col = 'rel_I' if 'rel_I' in theo_peaks_df.columns else 'I'
        fig.add_trace(go.Bar(
            x=theo_peaks_df[two_theta_col],
            y=theo_peaks_df[rel_i_col] * 100,
            name=f'理论峰 ({len(theo_peaks_df)} 个)',
            marker_color=COLOR_THEORETICAL,
            opacity=0.6,
            width=0.05,
        ))

    fig.update_layout(
        title=title,
        xaxis_title='2θ (°)',
        yaxis_title='归一化强度 (%)',
        template='plotly_white',
        barmode='overlay',
        hovermode='x unified',
        height=450,
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
    )
    return fig


def plot_theoretical_stems(theo_peaks_df, exp_peaks_df=None,
                           title='理论峰 vs 实验峰', sg_name=''):
    """
    绘制理论峰与实验峰对比图（stem 风格）。

    Args:
        theo_peaks_df: pd.DataFrame - 理论峰值表（列 2theta, h, k, l）
        exp_peaks_df: pd.DataFrame or None - 实验峰值表（列 2theta, I, FWHM）
        title: str
        sg_name: str - 空间群名称（用于标题）

    Returns:
        plotly.graph_objects.Figure
    """
    fig = go.Figure()

    if exp_peaks_df is not None and len(exp_peaks_df) > 0:
        fig.add_trace(go.Scatter(
            x=exp_peaks_df['2theta'],
            y=exp_peaks_df['I'],
            mode='markers',
            name=f'实验峰 ({len(exp_peaks_df)} 个)',
            marker=dict(color=COLOR_EXPERIMENTAL, size=8, symbol='circle'),
            error_x=dict(
                type='data',
                array=exp_peaks_df['FWHM'] / 2 if 'FWHM' in exp_peaks_df.columns else None,
                visible=True,
                color='#888888',
                thickness=1.5,
            ),
            hovertemplate='实验 2θ=%{x:.4f}°<br>I=%{y:.2f}<extra></extra>',
        ))

    if theo_peaks_df is not None and len(theo_peaks_df) > 0:
        two_theta_col = 'twotheta' if 'twotheta' in theo_peaks_df.columns else '2theta'
        y_max = exp_peaks_df['I'].max() if (exp_peaks_df is not None and len(exp_peaks_df) > 0) else 100

        fig.add_trace(go.Scatter(
            x=theo_peaks_df[two_theta_col],
            y=[y_max * 0.95] * len(theo_peaks_df),
            mode='markers',
            name=f'理论峰 ({len(theo_peaks_df)} 个)',
            marker=dict(color=COLOR_THEORETICAL, size=12, symbol='line-ns'),
            hovertemplate='理论 2θ=%{x:.4f}°<extra></extra>',
        ))

        for _, row in theo_peaks_df.iterrows():
            h, k, l = int(row['h']), int(row['k']), int(row['l'])
            hkl_str = f"{h}{k}{l}"
            fig.add_annotation(
                x=row[two_theta_col],
                y=y_max * 0.85,
                text=hkl_str,
                showarrow=False,
                font=dict(color=COLOR_THEORETICAL, size=10),
                textangle=-90,
                opacity=0.8,
            )

    title_suffix = f"（SG: {sg_name}）" if sg_name else ""
    fig.update_layout(
        title=f"{title}{title_suffix}",
        xaxis_title='2θ (°)',
        yaxis_title='归一化强度 (%)',
        template='plotly_white',
        hovermode='x unified',
        height=450,
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
    )
    return fig


def plot_hkl_assignment(hkl_df, title='hkl 标定结果', tolerance=0.3):
    """
    绘制 hkl 标定结果图（上下子图）。

    Args:
        hkl_df: pd.DataFrame - hkl 标定结果表（列 2theta, I, assigned_hkl_str, theoretical_2theta, delta_2theta, matched）
        title: str
        tolerance: float - 匹配容差（度），用于残差图的参考线

    Returns:
        plotly.graph_objects.Figure
    """
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('实验峰与理论峰匹配', f'残差 Δ2θ（容差 ±{tolerance}°）'),
        shared_xaxes=True,
        vertical_spacing=0.08,
    )

    matched_df = hkl_df[hkl_df['matched']]
    unmatched_df = hkl_df[~hkl_df['matched']]

    fig.add_trace(go.Scatter(
        x=hkl_df['2theta'],
        y=hkl_df['I'],
        mode='markers',
        name='实验峰',
        marker=dict(color=COLOR_EXPERIMENTAL, size=10, symbol='circle'),
        hovertemplate='2θ=%{x:.4f}°<br>I=%{y:.2f}<extra></extra>',
    ), row=1, col=1)

    if len(matched_df) > 0:
        fig.add_trace(go.Scatter(
            x=matched_df['theoretical_2theta'],
            y=matched_df['I'],
            mode='markers',
            name='匹配理论峰',
            marker=dict(color=COLOR_THEORETICAL, size=8, symbol='diamond'),
            hovertemplate='理论 2θ=%{x:.4f}°<extra></extra>',
        ), row=1, col=1)

        for _, row_data in matched_df.iterrows():
            fig.add_trace(go.Scatter(
                x=[row_data['2theta'], row_data['theoretical_2theta']],
                y=[row_data['I'], row_data['I']],
                mode='lines',
                name='匹配连线',
                line=dict(color='#FFA500', width=2, dash='dash'),
                showlegend=False,
                opacity=0.6,
            ), row=1, col=1)

            if 'assigned_hkl_str' in row_data and row_data['assigned_hkl_str']:
                fig.add_annotation(
                    x=row_data['theoretical_2theta'],
                    y=row_data['I'] + max(hkl_df['I']) * 0.05,
                    text=row_data['assigned_hkl_str'],
                    showarrow=False,
                    font=dict(color=COLOR_THEORETICAL, size=9),
                )

    fig.add_trace(go.Scatter(
        x=matched_df['2theta'] if len(matched_df) > 0 else [],
        y=matched_df['delta_2theta'] if len(matched_df) > 0 else [],
        mode='markers',
        name='已匹配',
        marker=dict(color='#55A868', size=8, symbol='circle'),
        hovertemplate='2θ=%{x:.4f}°<br>Δ2θ=%{y:.4f}°<extra></extra>',
    ), row=2, col=1)

    fig.add_trace(go.Scatter(
        x=unmatched_df['2theta'] if len(unmatched_df) > 0 else [],
        y=[0] * len(unmatched_df),
        mode='markers',
        name='未匹配',
        marker=dict(color='#C44E52', size=8, symbol='x'),
        hovertemplate='2θ=%{x:.4f}°<br>未匹配<extra></extra>',
    ), row=2, col=1)

    fig.add_hline(
        y=tolerance,
        line_dash='dash',
        line_color='#888888',
        row=2, col=1,
        annotation_text=f'+{tolerance}°',
        annotation_position='right',
    )
    fig.add_hline(
        y=-tolerance,
        line_dash='dash',
        line_color='#888888',
        row=2, col=1,
        annotation_text=f'-{tolerance}°',
        annotation_position='right',
    )

    fig.update_layout(
        title=title,
        xaxis_title='2θ (°)',
        yaxis_title='归一化强度 (%)',
        yaxis2_title='Δ2θ (°)',
        template='plotly_white',
        height=600,
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
    )
    return fig


def plot_hkl_table(hkl_df, title='hkl 标定表'):
    """
    绘制 hkl 标定结果表格。

    Args:
        hkl_df: pd.DataFrame - hkl 标定结果表
        title: str

    Returns:
        plotly.graph_objects.Figure (table 类型)
    """
    headers = ['2θ_exp (°)', 'I (%)', 'FWHM (°)', 'assigned hkl', '2θ_theo (°)', 'Δ2θ (°)', '匹配']

    cells = [
        [f"{r['2theta']:.4f}" for _, r in hkl_df.iterrows()],
        [f"{r['I']:.2f}" for _, r in hkl_df.iterrows()] if 'I' in hkl_df.columns else [''] * len(hkl_df),
        [f"{r['FWHM']:.4f}" for _, r in hkl_df.iterrows()] if 'FWHM' in hkl_df.columns else [''] * len(hkl_df),
        [r.get('assigned_hkl_str', '') for _, r in hkl_df.iterrows()],
        [f"{r['theoretical_2theta']:.4f}" if not pd.isna(r['theoretical_2theta']) else ''
         for _, r in hkl_df.iterrows()] if 'theoretical_2theta' in hkl_df.columns else [''] * len(hkl_df),
        [f"{r['delta_2theta']:.4f}" if not pd.isna(r['delta_2theta']) else ''
         for _, r in hkl_df.iterrows()] if 'delta_2theta' in hkl_df.columns else [''] * len(hkl_df),
        ['✅' if r.get('matched', False) else '❌' for _, r in hkl_df.iterrows()],
    ]

    cell_colors = []
    for _, r in hkl_df.iterrows():
        if r.get('matched', False):
            cell_colors.append('#E8F5E9')
        else:
            cell_colors.append('#FFEBEE')

    fig = go.Figure(data=[go.Table(
        header=dict(values=[f"<b>{h}</b>" for h in headers],
                    fill_color='#4C72B0',
                    font=dict(color='white', size=11),
                    align='center'),
        cells=dict(values=cells,
                   fill_color=[cell_colors],
                   align='center',
                   font=dict(size=10),
                   height=35),
    )])

    n_matched = hkl_df['matched'].sum() if 'matched' in hkl_df.columns else 0
    fig.update_layout(
        title=f"{title}<br><sup>共 {len(hkl_df)} 个峰，匹配 {n_matched} 个 ({n_matched/len(hkl_df)*100:.1f}%)</sup>",
        height=200 + 35 * min(len(hkl_df), 20),
    )
    return fig


def plot_refinement_comparison(
    hkl_df_before: pd.DataFrame,
    hkl_df_after: pd.DataFrame,
    refinement_result: dict,
    title='精修前后对比',
):
    """
    绘制精修前后 Δ2θ 对比图（上下子图）。

    Args:
        hkl_df_before: pd.DataFrame - 精修前 hkl 标定结果
        hkl_df_after: pd.DataFrame - 精修后 hkl 标定结果
        refinement_result: dict - 精修结果（含 refined_params, zero_shift, gof, r_factor）
        title: str

    Returns:
        plotly.graph_objects.Figure
    """
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=(
            f'精修前 Δ2θ（RMS={refinement_result.get("initial_gof", "N/A")}°）',
            f'精修后 Δ2θ（RMS={refinement_result.get("gof", "N/A"):.4f}°）'
        ),
        shared_xaxes=True,
        vertical_spacing=0.1,
    )

    matched_before = hkl_df_before[hkl_df_before['matched']]
    matched_after = hkl_df_after[hkl_df_after['matched']]

    fig.add_trace(go.Scatter(
        x=matched_before['2theta'],
        y=matched_before['delta_2theta'],
        mode='markers',
        name='已匹配',
        marker=dict(color='#C44E52', size=8, symbol='circle'),
        hovertemplate='2θ=%{x:.4f}°<br>Δ2θ=%{y:.4f}°<extra></extra>',
    ), row=1, col=1)

    fig.add_hline(y=0.3, line_dash='dash', line_color='#888888', row=1, col=1)
    fig.add_hline(y=-0.3, line_dash='dash', line_color='#888888', row=1, col=1)

    fig.add_trace(go.Scatter(
        x=matched_after['2theta'],
        y=matched_after['delta_2theta'],
        mode='markers',
        name='已匹配',
        marker=dict(color='#55A868', size=8, symbol='circle'),
        hovertemplate='2θ=%{x:.4f}°<br>Δ2θ=%{y:.4f}°<extra></extra>',
    ), row=2, col=1)

    fig.add_hline(y=0.3, line_dash='dash', line_color='#888888', row=2, col=1)
    fig.add_hline(y=-0.3, line_dash='dash', line_color='#888888', row=2, col=1)

    fig.update_layout(
        title=f"{title}<br><sup>零点漂移={refinement_result.get('zero_shift', 0):.4f}°, R因子={refinement_result.get('r_factor', 0):.4f}</sup>",
        xaxis_title='2θ (°)',
        yaxis_title='Δ2θ (°)',
        yaxis2_title='Δ2θ (°)',
        template='plotly_white',
        height=600,
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
    )
    return fig


def plot_refinement_summary(refinement_result: dict, title='精修结果汇总'):
    """
    绘制精修结果汇总表格。

    Args:
        refinement_result: dict - 精修结果
        title: str

    Returns:
        plotly.graph_objects.Figure (table 类型)
    """
    refined_params = refinement_result.get('refined_params', {})
    std_errors = refinement_result.get('std_errors', {})

    rows = []
    for param in ['a', 'b', 'c', 'alpha', 'beta', 'gamma']:
        if param in refined_params:
            val = refined_params[param]
            err = std_errors.get(param, 0)
            rows.append([param, f'{val:.4f}', f'{err:.4f}'])
    rows.append(['zero_shift', f"{refinement_result.get('zero_shift', 0):.4f}",
                 f"{std_errors.get('zero_shift', 0):.4f}"])

    rows.append(['', '', ''])
    rows.append(['GOF (RMS Δ2θ)', f"{refinement_result.get('gof', 'N/A'):.4f}°", ''])
    rows.append(['R 因子', f"{refinement_result.get('r_factor', 'N/A'):.4f}", ''])
    rows.append(['收敛', str(refinement_result.get('converged', False)), ''])
    rows.append(['使用峰数', str(refinement_result.get('n_peaks_used', 0)), ''])
    rows.append(['剔除峰数', str(refinement_result.get('n_peaks_rejected', 0)), ''])

    fig = go.Figure(data=[go.Table(
        header=dict(values=['<b>参数</b>', '<b>精修值</b>', '<b>标准误差</b>'],
                    fill_color='#4C72B0',
                    font=dict(color='white', size=11),
                    align='center'),
        cells=dict(values=[[r[0] for r in rows],
                           [r[1] for r in rows],
                           [r[2] for r in rows]],
                   fill_color=[['#F0F4F8' if i % 2 == 0 else 'white' for i in range(len(rows))]],
                   align='center',
                   font=dict(size=10),
                   height=30),
    )])

    fig.update_layout(
        title=title,
        height=120 + 30 * len(rows),
    )
    return fig


def figures_to_html(figures, output_path, title='XRD 指标化推理结果'):
    """
    将多个 Plotly Figure 保存为单个 HTML 文件。

    Args:
        figures: list[(section_title, fig)] - 每项为 (段落标题, Figure)
        output_path: str - 输出 HTML 路径
        title: str - HTML 页面标题
    """
    from plotly.io import to_html

    html_parts = [f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>{title}</title>
    <style>
        body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 20px; background: #fafafa; }}
        h1 {{ color: #333; border-bottom: 2px solid #4C72B0; padding-bottom: 10px; }}
        h2 {{ color: #4C72B0; margin-top: 40px; }}
        .figure-container {{ background: white; padding: 15px; border-radius: 8px;
                            box-shadow: 0 1px 3px rgba(0,0,0,0.1); margin-bottom: 20px; }}
    </style>
</head>
<body>
    <h1>{title}</h1>
"""]

    for section_title, fig in figures:
        html_parts.append(f'<div class="figure-container">')
        html_parts.append(f'<h2>{section_title}</h2>')
        html_parts.append(to_html(fig, include_plotlyjs='cdn' if section_title == figures[0][0] else False,
                                   full_html=False))
        html_parts.append('</div>')

    html_parts.append("""
</body>
</html>
""")

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(html_parts))
