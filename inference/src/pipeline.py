# -*- coding: utf-8 -*-
"""
主流水线模块：串联 Phase A 步骤 1-8，输入文件路径输出完整结果对象。

关键流程：
    1. load_xyd() → 读取 xyd 文件
    2. extract_peaks() → 背景扣除 + 寻峰
    3. predict() → 分类器 + 回归器推理 TOP-N
    4. compute_theoretical_peaks_for_top5() → 理论峰计算
    5. assign_hkl_for_top5() → hkl 标定
    6. refine_all_candidates() → 最小二乘精修（含零点漂移）
    7. 按精修 R 因子对所有 (EG, SG) 组合全局排序
    8. 保存中间结果 + 生成可视化 HTML

输出：完整结果字典，包含所有步骤的中间数据和最终结果
"""
import os
import sys
import logging
import numpy as np
import pandas as pd

from .data_loader import load_xyd
from .peak_extraction import extract_peaks
from .model_predictor import XRDIndexingPredictor
from .theoretical_peaks import compute_theoretical_peaks_for_top5
from .hkl_assignment import assign_hkl_for_top5, DEFAULT_TOLERANCE
from .refinement import refine_all_candidates
from .pawley_refinement import pawley_refine_all_candidates
from .pipeline_errors import make_error_result
from .visualizer import (
    plot_raw_xrd,
    plot_peak_extraction,
    plot_experimental_peaks,
    plot_top5_probabilities,
    plot_top5_summary,
    plot_theoretical_stems,
    plot_hkl_assignment,
    plot_hkl_table,
    plot_refinement_comparison,
    plot_refinement_summary,
    figures_to_html,
)

logger = logging.getLogger(__name__)


class InferencePipeline:
    """
    XRD 指标化推理主流水线。

    Args:
        classifier_path: str - 分类器权重路径
        regressors_root: str - 回归器权重根目录
        wavelength: float - X 射线波长（Å），默认 Cu Ka1 = 1.54056
        device: str - 推理设备，'cpu' 或 'cuda'
        min_probability: float - EG 概率筛选阈值，默认 0.5
    """

    def __init__(self,
                 classifier_path=None,
                 regressors_root=None,
                 wavelength=1.54056,
                 device='cpu',
                 min_probability=0.5):
        self.wavelength = wavelength
        self.device = device
        self.min_probability = min_probability
        self.predictor = XRDIndexingPredictor(
            classifier_path=classifier_path,
            regressors_root=regressors_root,
            device=device,
        )

    def run(self, xyd_path: str, output_dir: str = None,
            generate_html: bool = False) -> dict:
        """
        执行完整推理流程。

        Args:
            xyd_path: str - xyd 文件路径
            output_dir: str - 输出目录（用于保存 CSV 和 HTML），默认 None
            generate_html: bool - 是否生成可视化 HTML

        Returns:
            dict - 完整推理结果：
                {
                    'xyd_path': str,
                    'raw_data': DataFrame,
                    'peaks_df': DataFrame,
                    'intermediate': dict,
                    'top5': list[dict],
                    'top5_with_hkl': list[dict],
                    'top5_with_refinement': list[dict],
                    'global_ranking': list[dict],  # 按 R 因子全局排序的 (EG, SG) 组合
                    'best_candidate': dict,        # 最佳 (EG, SG) 组合
                    'html_path': str|None,
                }
        """
        base_name = os.path.splitext(os.path.basename(xyd_path))[0]

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            theoretical_dir = os.path.join(output_dir, 'theoretical')
            hkl_dir = os.path.join(output_dir, 'hkl')
            refined_dir = os.path.join(output_dir, 'refined')
        else:
            theoretical_dir = None
            hkl_dir = None
            refined_dir = None

        figures = []

        # ===== Step 1: 读取数据（致命错误：文件问题） =====
        logger.info(f"[Pipeline] Step 1/8 读取数据: {xyd_path}")
        try:
            raw_data = load_xyd(xyd_path)
        except FileNotFoundError as e:
            logger.error(f"文件不存在: {xyd_path}")
            return make_error_result(xyd_path, 'load_xyd', f'文件不存在: {e}',
                                      recoverable=False)
        except Exception as e:
            logger.error(f"文件解析失败: {xyd_path}: {e}")
            return make_error_result(xyd_path, 'load_xyd', f'文件解析失败: {e}',
                                      recoverable=False)

        x, y = raw_data['2theta'].values, raw_data['intensity'].values
        logger.info(f"[Pipeline] Step 1 完成: {len(raw_data)} 个数据点")

        if generate_html:
            fig = plot_raw_xrd(x, y, title='1. 原始 XRD 谱图')
            figures.append(('1. 原始谱图', fig))

        # ===== Step 2: 寻峰（致命错误：零峰） =====
        logger.info(f"[Pipeline] Step 2/8 寻峰...")
        try:
            peaks_df, intermediate = extract_peaks(x, y, return_intermediate=True)
        except Exception as e:
            logger.error(f"寻峰异常: {e}")
            return make_error_result(xyd_path, 'extract_peaks', f'寻峰异常: {e}',
                                      recoverable=False, raw_data=raw_data)

        logger.info(f"[Pipeline] Step 2 完成: {len(peaks_df)} 个峰")

        # 零峰检查
        if len(peaks_df) == 0:
            logger.warning(f"寻峰结果为 0 个峰，终止流程")
            return make_error_result(
                xyd_path, 'extract_peaks',
                '未检测到峰，请降低 i_threshold 或检查数据质量',
                recoverable=True,
                raw_data=raw_data, intermediate=intermediate, peaks_df=peaks_df
            )

        if output_dir:
            peaks_csv_path = os.path.join(output_dir, f'{base_name}_peaks.csv')
            peaks_df.to_csv(peaks_csv_path, index=False, encoding='utf-8')

        if generate_html:
            fig = plot_peak_extraction(intermediate, peaks_df,
                                       title='2. 寻峰过程（Rachinger + AsLS + find_peaks）')
            figures.append(('2. 寻峰过程', fig))
            fig = plot_experimental_peaks(peaks_df, title=f'3. 实验峰值表（{len(peaks_df)} 个峰）')
            figures.append(('3. 实验峰值表', fig))

        # ===== Step 3: 模型推理 TOP-N（致命错误：predict 异常） =====
        logger.info(f"[Pipeline] Step 3/8 模型推理 (分类器+回归器)...")
        try:
            top5 = self.predictor.predict(peaks_df, top_k=5,
                                           min_probability=self.min_probability)
        except Exception as e:
            logger.error(f"模型推理失败: {e}")
            return make_error_result(
                xyd_path, 'predict', f'模型推理失败: {e}',
                recoverable=False,
                raw_data=raw_data, peaks_df=peaks_df, intermediate=intermediate
            )

        if generate_html:
            fig = plot_top5_probabilities(top5, title='4. Top-N EG 分类概率')
            figures.append(('4. Top-N 分类概率', fig))
            fig = plot_top5_summary(top5, title='5. Top-N 预测结果汇总表')
            figures.append(('5. Top-N 汇总表', fig))

        logger.info(f"[Pipeline] Step 3 完成: {len(top5)} 个 EG 候选")

        if len(top5) == 0:
            return make_error_result(
                xyd_path, 'predict', '无 EG 候选通过概率筛选',
                recoverable=True,
                raw_data=raw_data, peaks_df=peaks_df,
                intermediate=intermediate, top5=[]
            )

        # 过滤无 SG 候选的 EG
        filtered_top5 = []
        for cand in top5:
            if not cand.get('sg_nums'):
                logger.warning(f"EG{cand['eg_num']} 无 SG 候选，跳过")
                continue
            filtered_top5.append(cand)
        if not filtered_top5:
            return make_error_result(
                xyd_path, 'predict', '所有 EG 候选均无 SG 映射',
                recoverable=True,
                raw_data=raw_data, peaks_df=peaks_df, top5=top5
            )
        top5 = filtered_top5

        # ===== Step 4: 理论峰计算 =====
        # 统计所有 SG 候选数
        total_sg = sum(len(c.get('sg_nums', [])) for c in top5)
        logger.info(f"[Pipeline] Step 4/8 理论峰计算 ({len(top5)} EG, {total_sg} SG 候选)...")
        for i, cand in enumerate(top5):
            logger.info(f'[Pipeline]   Candidate {i+1}: EG{cand["eg_num"]}, '
                        f'CS={cand["crystal_system"]}, SGs={cand.get("sg_nums", [])}')

        try:
            top5_with_theo = compute_theoretical_peaks_for_top5(
                top5,
                output_dir=theoretical_dir,
                base_name=base_name,
            )
        except Exception as e:
            logger.error(f"理论峰计算整体失败: {e}")
            return make_error_result(
                xyd_path, 'theoretical_peaks', str(e),
                recoverable=False,
                raw_data=raw_data, peaks_df=peaks_df, top5=top5
            )

        # ===== Step 5: hkl 标定（可恢复：失败降级） =====
        logger.info(f"[Pipeline] Step 5/8 hkl 标定...")
        try:
            top5_with_hkl = assign_hkl_for_top5(
                top5_with_theo,
                peaks_df,
                tolerance_deg=DEFAULT_TOLERANCE,
                adaptive_tolerance=False,
                output_dir=hkl_dir,
                base_name=base_name,
            )
        except Exception as e:
            logger.warning(f"hkl 标定异常: {e}，跳过该步骤")
            top5_with_hkl = top5_with_theo  # 降级：跳过 hkl 标定
        logger.info(f"[Pipeline] Step 5 完成")

        # ===== Step 6: 精修前可视化 =====
        if generate_html:
            for cand in top5_with_hkl:
                for hkl in cand.get('hkl_assignment', []):
                    if hkl['peaks_df'] is None:
                        continue
                    title = f"6. 精修前理论峰 — Rank #{cand['rank']} {cand['eg_label']} SG={hkl['sg_num']}({hkl.get('sg_name', '')})"
                    fig = plot_theoretical_stems(hkl['peaks_df'], peaks_df, title=title, sg_name=hkl.get('sg_name', ''))
                    figures.append((title, fig))

        # ===== Step 7: 最小二乘精修（可恢复：失败降级） =====
        logger.info(f"[Pipeline] Step 7/8 最小二乘精修...")
        try:
            top5_with_refinement = refine_all_candidates(
                top5_with_hkl,
                peaks_df,
                wavelength=self.wavelength,
                tolerance_deg=DEFAULT_TOLERANCE,
                output_dir=refined_dir,
                base_name=base_name,
            )
        except Exception as e:
            logger.warning(f"精修异常: {e}，降级返回未精修结果")
            top5_with_refinement = top5_with_hkl  # 降级：跳过精修
        logger.info(f"[Pipeline] Step 7 完成")

        # ===== Step 8: 全局排序 =====
        global_ranking = []
        for cand in top5_with_refinement:
            for ref in cand.get('refinement', []):
                if np.isnan(ref['gof']):
                    continue
                global_ranking.append({
                    'rank': cand['rank'],
                    'eg_num': cand['eg_num'],
                    'eg_label': cand['eg_label'],
                    'crystal_system': cand['crystal_system'],
                    'sg_num': ref['sg_num'],
                    'sg_name': ref['sg_name'],
                    'initial_params': cand.get('cell_params_initial', {}),
                    'refined_params': ref.get('refined_params', {}),
                    'zero_shift': ref['zero_shift'],
                    'gof': ref['gof'],
                    'r_factor': ref['r_factor'],
                    'n_peaks_used': ref['n_peaks_used'],
                    'n_peaks_rejected': ref['n_peaks_rejected'],
                    'converged': ref['converged'],
                    'refined_hkl_df': ref.get('refined_hkl_df'),
                    'refined_theo_peaks': ref.get('refined_theo_peaks'),
                    'pre_refinement_hkl_df': None,
                })

                for hkl in cand.get('hkl_assignment', []):
                    if hkl['sg_num'] == ref['sg_num']:
                        global_ranking[-1]['pre_refinement_hkl_df'] = hkl.get('hkl_df')
                        break

        global_ranking.sort(key=lambda x: x['gof'] if not np.isnan(x['gof']) else np.inf)

        best_candidate = global_ranking[0] if global_ranking else None
        logger.info(f"[Pipeline] Step 8 完成: {len(global_ranking)} 个 (EG,SG) 组合，"
                    f"最佳={best_candidate['eg_label']}/{best_candidate['sg_num']}" if best_candidate
                    else f"[Pipeline] Step 8 完成: 无有效候选")

        # ===== Step 9: 精修后可视化 =====
        if generate_html and best_candidate:
            rank = best_candidate['rank']
            eg_label = best_candidate['eg_label']
            sg_num = best_candidate['sg_num']
            sg_name = best_candidate['sg_name']

            title_ref_theo = f"7. 精修后理论峰 — Rank #{rank} {eg_label} SG={sg_num}({sg_name})"
            fig = plot_theoretical_stems(
                best_candidate['refined_theo_peaks'], peaks_df,
                title=title_ref_theo, sg_name=sg_name
            )
            figures.append((title_ref_theo, fig))

            title_ref_hkl = f"8. 精修后 hkl 标定 — Rank #{rank} {eg_label} SG={sg_num}({sg_name})"
            fig = plot_hkl_assignment(
                best_candidate['refined_hkl_df'], title=title_ref_hkl, tolerance=DEFAULT_TOLERANCE
            )
            figures.append((title_ref_hkl, fig))

            fig = plot_hkl_table(
                best_candidate['refined_hkl_df'],
                title=f"9. 精修后 hkl 标定表 — Rank #{rank} {eg_label}"
            )
            figures.append(('9. 精修后 hkl 标定表', fig))

            refinement_result = dict(best_candidate)
            if best_candidate['pre_refinement_hkl_df'] is not None:
                matched = best_candidate['pre_refinement_hkl_df'][best_candidate['pre_refinement_hkl_df']['matched']]
                if len(matched) > 0:
                    refinement_result['initial_gof'] = np.sqrt(np.mean(matched['delta_2theta']**2))
                else:
                    refinement_result['initial_gof'] = np.nan
            else:
                refinement_result['initial_gof'] = np.nan

            pre_hkl = best_candidate['pre_refinement_hkl_df']
            if pre_hkl is None or pre_hkl.empty:
                pre_hkl = peaks_df
            fig = plot_refinement_comparison(
                pre_hkl,
                best_candidate['refined_hkl_df'],
                refinement_result,
                title=f"10. 精修前后对比 — Rank #{rank} {eg_label} SG={sg_num}({sg_name})"
            )
            figures.append(('10. 精修前后对比', fig))

            fig = plot_refinement_summary(
                refinement_result,
                title=f"11. 精修结果汇总 — Rank #{rank} {eg_label} SG={sg_num}({sg_name})"
            )
            figures.append(('11. 精修结果汇总', fig))

        # ===== 生成 HTML =====
        html_path = None
        if generate_html and output_dir and figures:
            html_path = os.path.join(output_dir, f'{base_name}_visualization.html')
            figures_to_html(figures, html_path, title=f'XRD 指标化推理结果 - {base_name}')

        return {
            'xyd_path': xyd_path,
            'raw_data': raw_data,
            'peaks_df': peaks_df,
            'intermediate': intermediate,
            'top5': top5,
            'top5_with_hkl': top5_with_hkl,
            'top5_with_refinement': top5_with_refinement,
            'global_ranking': global_ranking,
            'best_candidate': best_candidate,
            'html_path': html_path,
            'status': 'success',
            'message': 'success',
        }

    def run_pawley(self, top5_with_refinement, raw_data, output_dir=None, base_name=None):
        """
        执行 Pawley 精修（独立步骤）。

        Args:
            top5_with_refinement: list - 来自 run() 方法的精修结果
            raw_data: DataFrame - 原始谱图数据
            output_dir: str - 输出目录
            base_name: str - 文件名前缀

        Returns:
            dict: {
                'top5_with_pawley': list,
                'global_ranking': list,
            }
        """
        pawley_dir = os.path.join(output_dir, 'pawley') if output_dir else None
        top5_with_pawley = pawley_refine_all_candidates(
            top5_with_refinement,
            raw_data,
            wavelength=self.wavelength,
            d_min=1.0,
            max_peaks=50,
            output_dir=pawley_dir if pawley_dir else None,
            base_name=base_name if pawley_dir else None,
        )

        global_ranking = []
        for cand in top5_with_pawley:
            for pawley in cand.get('pawley', []):
                if np.isnan(pawley['rwp']):
                    continue
                
                # 安全获取 initial_params
                initial_params = cand.get('cell_params_initial', {})
                if not initial_params and cand.get('refinement'):
                    initial_params = cand['refinement'][0].get('refined_params', {}) if cand['refinement'] else {}
                
                global_ranking.append({
                    'rank': cand['rank'],
                    'eg_num': cand['eg_num'],
                    'eg_label': cand['eg_label'],
                    'crystal_system': cand['crystal_system'],
                    'sg_num': pawley['sg_num'],
                    'sg_name': pawley['sg_name'],
                    'initial_params': initial_params,
                    'refined_params': pawley.get('refined_params', {}),
                    'zero_shift': pawley['zero_shift'],
                    'pawley_rwp': pawley['rwp'],
                    'pawley_goff': pawley['goff'],
                    'pawley_chi2': pawley['chi2'],
                    'pawley_converged': pawley['converged'],
                    'pawley_n_peaks': pawley['n_peaks'],
                })

        global_ranking.sort(key=lambda x: x['pawley_rwp'] if not np.isnan(x['pawley_rwp']) else np.inf)

        return {
            'top5_with_pawley': top5_with_pawley,
            'global_ranking': global_ranking,
        }

    def run_batch(self, xyd_paths: list, output_root: str = None,
                  generate_html: bool = False,
                  continue_on_error: bool = True) -> dict:
        """
        批量处理多个 xyd 文件。

        Args:
            xyd_paths: list[str] - xyd 文件路径列表
            output_root: str - 输出根目录，每个文件创建子目录 output_root/<base_name>/
            generate_html: bool - 是否生成可视化 HTML
            continue_on_error: bool - 单文件失败时是否继续后续文件

        Returns:
            dict: {
                'results': list[dict],         # 成功结果（每个为 run() 返回）
                'failed': list[dict],          # 失败结果（含 xyd_path/error_step/error_message）
                'success_count': int,
                'failed_count': int,
                'total_count': int,
            }
        """
        results, failed = [], []
        total = len(xyd_paths)
        for i, xyd_path in enumerate(xyd_paths, 1):
            base = os.path.splitext(os.path.basename(xyd_path))[0]
            out_dir = os.path.join(output_root, base) if output_root else None
            logger.info(f"[Batch {i}/{total}] Processing: {xyd_path}")
            try:
                r = self.run(xyd_path, output_dir=out_dir, generate_html=generate_html)
                if r.get('status') == 'error':
                    if continue_on_error:
                        failed.append({
                            'xyd_path': xyd_path,
                            'error_step': r.get('error_step'),
                            'error_message': r.get('error_message'),
                            'recoverable': r.get('recoverable', False),
                        })
                        logger.warning(f"[Batch {i}/{total}] Failed (recoverable={r.get('recoverable')}): "
                                       f"{r.get('error_step')} - {r.get('error_message')}")
                        continue
                    else:
                        failed.append({
                            'xyd_path': xyd_path,
                            'error_step': r.get('error_step'),
                            'error_message': r.get('error_message'),
                            'recoverable': r.get('recoverable', False),
                        })
                        return {
                            'results': results,
                            'failed': failed,
                            'success_count': len(results),
                            'failed_count': len(failed),
                            'total_count': total,
                        }
                results.append(r)
                logger.info(f"[Batch {i}/{total}] Success: {len(r.get('peaks_df', []))} peaks")
            except Exception as e:
                if continue_on_error:
                    failed.append({
                        'xyd_path': xyd_path,
                        'error_step': 'unexpected',
                        'error_message': str(e),
                        'recoverable': False,
                    })
                    logger.error(f"[Batch {i}/{total}] Unexpected error: {e}")
                    continue
                else:
                    raise
        return {
            'results': results,
            'failed': failed,
            'success_count': len(results),
            'failed_count': len(failed),
            'total_count': total,
        }

    @staticmethod
    def discover_xyd_files(input_path: str) -> list:
        """
        从路径发现 xyd 文件。目录输入则递归查找 .xyd/.xy/.txt。

        Args:
            input_path: str - 单文件或目录路径

        Returns:
            list[str]: xyd 文件绝对路径列表（按文件名排序）
        """
        ALLOWED_EXT = ('.xyd', '.xy', '.txt')
        if os.path.isfile(input_path):
            return [os.path.abspath(input_path)]
        if os.path.isdir(input_path):
            found = []
            for root, _, files in os.walk(input_path):
                for f in files:
                    if os.path.splitext(f)[1].lower() in ALLOWED_EXT:
                        found.append(os.path.abspath(os.path.join(root, f)))
            return sorted(found)
        return []


def main():
    import argparse

    parser = argparse.ArgumentParser(description='XRD 指标化推理主流水线')
    parser.add_argument('xyd_path', type=str, help='xyd 文件路径')
    parser.add_argument('--output_dir', type=str, default=None, help='输出目录')
    parser.add_argument('--generate_html', action='store_true', help='生成可视化 HTML')
    parser.add_argument('--wavelength', type=float, default=1.54056, help='X 射线波长（Å）')
    parser.add_argument('--min_prob', type=float, default=0.5, help='EG 概率筛选阈值')
    args = parser.parse_args()

    pipeline = InferencePipeline(
        wavelength=args.wavelength,
        min_probability=args.min_prob,
    )

    result = pipeline.run(args.xyd_path, args.output_dir, args.generate_html)

    print("=" * 70)
    print("推理结果汇总")
    print("=" * 70)
    print(f"输入文件: {result['xyd_path']}")
    print(f"寻峰数量: {len(result['peaks_df'])}")
    print(f"EG 候选数: {len(result['top5'])}")
    print(f"(EG, SG) 组合数: {len(result['global_ranking'])}")

    if result['best_candidate']:
        bc = result['best_candidate']
        print()
        print("最佳候选:")
        print(f"  EG: {bc['eg_label']} (#{bc['eg_num']})")
        print(f"  SG: {bc['sg_num']} ({bc['sg_name']})")
        print(f"  晶系: {bc['crystal_system']}")
        print(f"  初始晶胞: a={bc['initial_params'].get('a', 0):.4f}, "
              f"b={bc['initial_params'].get('b', 0):.4f}, c={bc['initial_params'].get('c', 0):.4f}")
        print(f"  精修晶胞: a={bc['refined_params'].get('a', 0):.4f}, "
              f"b={bc['refined_params'].get('b', 0):.4f}, c={bc['refined_params'].get('c', 0):.4f}")
        print(f"  零点漂移: {bc['zero_shift']:.4f}°")
        print(f"  GOF (RMS Δ2θ): {bc['gof']:.4f}°")
        print(f"  R 因子: {bc['r_factor']:.4f}")
        print(f"  收敛: {bc['converged']}")
        print(f"  使用峰数: {bc['n_peaks_used']}")

    if result['html_path']:
        print(f"\n可视化 HTML: {result['html_path']}")

    print("\n=== 完成 ===")


if __name__ == '__main__':
    main()
