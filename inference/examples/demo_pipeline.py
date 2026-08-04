# -*- coding: utf-8 -*-
"""
XRD 指标化推理 CLI 演示脚本（支持单文件/多文件/目录批处理）。

用法：
    # 单文件（兼容原用法）
    python examples/demo_pipeline.py <xyd_path> [--output_dir <dir>] [--generate_html]

    # 多文件
    python examples/demo_pipeline.py f1.xyd f2.xyd --output_dir outputs

    # 目录批量（递归查找 .xyd/.xy/.txt）
    python examples/demo_pipeline.py path/to/xyd_dir/ --output_dir out --summary_csv summary.csv

示例：
    python examples/demo_pipeline.py ../SimXRD_IZA/SimXRD_IZA/ABW_xrd.xyd --output_dir ../outputs --generate_html
"""
import sys
import os
import csv

INFERENCE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, INFERENCE_DIR)

from src.pipeline import InferencePipeline


def _write_summary_csv(summary_csv: str, batch_result: dict):
    """将批处理结果写入 summary CSV。"""
    fieldnames = [
        'filename', 'status', 'error_step', 'error_message',
        'n_peaks', 'best_eg_label', 'best_sg_num', 'best_sg_name', 'best_gof',
    ]
    os.makedirs(os.path.dirname(os.path.abspath(summary_csv)), exist_ok=True)
    with open(summary_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for r in batch_result.get('results', []):
            bc = r.get('best_candidate')
            writer.writerow({
                'filename': os.path.basename(r.get('xyd_path', '')),
                'status': r.get('status', 'success'),
                'error_step': '',
                'error_message': '',
                'n_peaks': len(r.get('peaks_df', [])),
                'best_eg_label': bc.get('eg_label', '') if bc else '',
                'best_sg_num': bc.get('sg_num', '') if bc else '',
                'best_sg_name': bc.get('sg_name', '') if bc else '',
                'best_gof': f"{bc.get('gof', 0):.4f}" if bc else '',
            })

        for fl in batch_result.get('failed', []):
            writer.writerow({
                'filename': os.path.basename(fl.get('xyd_path', '')),
                'status': 'error',
                'error_step': fl.get('error_step', ''),
                'error_message': fl.get('error_message', ''),
                'n_peaks': '',
                'best_eg_label': '',
                'best_sg_num': '',
                'best_sg_name': '',
                'best_gof': '',
            })


def _print_single_result(result):
    """打印单文件推理结果。"""
    print()
    print("=" * 70)
    print("推理结果汇总")
    print("=" * 70)
    print(f"[步骤 1] 读取数据: {len(result['raw_data'])} 个数据点")
    print(f"[步骤 2] 寻峰结果: {len(result['peaks_df'])} 个峰")
    print(f"[步骤 3] EG 候选: {len(result['top5'])} 个")

    if result['top5']:
        print("\n[步骤 3] Top-N EG 候选:")
        print(f"{'Rank':<5}{'EG':<8}{'Prob':<10}{'Crystal Sys':<16}{'SGs':<30}")
        for r in result['top5']:
            sg_str = ','.join(str(s) for s in r.get('sg_nums', []))
            print(f"#{r['rank']:<4}{r['eg_label']:<8}{r['probability']:<10.4f}"
                  f"{r['crystal_system']:<16}{sg_str:<30}")

    print(f"\n[步骤 8] (EG, SG) 全局排序: {len(result['global_ranking'])} 个组合")

    if result['global_ranking']:
        print("\n全局 Top3 候选（按 GOF 排序）:")
        print(f"{'Rank':<5}{'EG':<8}{'SG':<8}{'SG Name':<12}{'GOF':<10}{'R-factor':<12}{'Converged'}")
        for i, item in enumerate(result['global_ranking'][:3]):
            print(f"#{i+1:<4}{item['eg_label']:<8}{item['sg_num']:<8}{item['sg_name']:<12}"
                  f"{item['gof']:<10.4f}{item['r_factor']:<12.4f}{item['converged']}")

    if result['best_candidate']:
        bc = result['best_candidate']
        print("\n[最佳候选]")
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


def _print_batch_summary(batch_result: dict):
    """打印批处理汇总。"""
    print()
    print("=" * 70)
    print("批处理结果汇总")
    print("=" * 70)
    print(f"总文件数:   {batch_result['total_count']}")
    print(f"成功数:     {batch_result['success_count']}")
    print(f"失败数:     {batch_result['failed_count']}")

    if batch_result['results']:
        print(f"\n--- 成功列表 ({len(batch_result['results'])}) ---")
        print(f"{'#':<4}{'Filename':<30}{'Peaks':<8}{'Best EG':<10}{'Best SG':<10}{'GOF':<10}")
        for i, r in enumerate(batch_result['results'], 1):
            bc = r.get('best_candidate')
            fname = os.path.basename(r.get('xyd_path', ''))
            n_peaks = len(r.get('peaks_df', []))
            eg = bc.get('eg_label', '-') if bc else '-'
            sg = f"{bc.get('sg_num', '-')}" if bc else '-'
            gof = f"{bc.get('gof', 0):.4f}" if bc else '-'
            print(f"{i:<4}{fname:<30}{n_peaks:<8}{eg:<10}{sg:<10}{gof:<10}")

    if batch_result['failed']:
        print(f"\n--- 失败列表 ({len(batch_result['failed'])}) ---")
        print(f"{'#':<4}{'Filename':<30}{'Error Step':<18}{'Message':<40}")
        for i, fl in enumerate(batch_result['failed'], 1):
            fname = os.path.basename(fl.get('xyd_path', ''))
            step = fl.get('error_step', '-') or '-'
            msg = (fl.get('error_message', '') or '')[:40]
            print(f"{i:<4}{fname:<30}{step:<18}{msg:<40}")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description='XRD 指标化推理 CLI（支持单文件/多文件/目录批处理）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  # 单文件
  python examples/demo_pipeline.py sample.xyd --output_dir outputs

  # 多文件
  python examples/demo_pipeline.py f1.xyd f2.xyd --output_dir outputs

  # 目录批量（递归）
  python examples/demo_pipeline.py xyd_dir/ --output_dir out --summary_csv summary.csv
        """,
    )
    parser.add_argument('xyd_paths', nargs='+', type=str,
                        help='xyd 文件路径（可多个）或目录路径（递归查找）')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='输出目录（默认 inference/outputs）；批处理时每文件一个子目录')
    parser.add_argument('--generate_html', action='store_true',
                        help='生成可视化 HTML')
    parser.add_argument('--wavelength', type=float, default=1.54056,
                        help='X 射线波长（Å），默认 Cu Ka1')
    parser.add_argument('--min_prob', type=float, default=0.5,
                        help='EG 概率筛选阈值，默认 0.5')
    parser.add_argument('--summary_csv', type=str, default=None,
                        help='批处理汇总 CSV 输出路径（仅批处理模式生效）')
    parser.add_argument('--stop_on_error', action='store_true',
                        help='单文件失败时立即终止批处理（默认继续）')
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = os.path.join(INFERENCE_DIR, 'outputs')

    # 展开输入路径为 xyd 文件列表
    xyd_files = []
    for p in args.xyd_paths:
        if os.path.isfile(p):
            xyd_files.append(os.path.abspath(p))
        elif os.path.isdir(p):
            discovered = InferencePipeline.discover_xyd_files(p)
            xyd_files.extend(discovered)
        else:
            print(f"[WARN] 路径不存在，跳过: {p}")

    if not xyd_files:
        print("[ERROR] 未发现任何 xyd 文件")
        sys.exit(1)

    print("=" * 70)
    print("XRD 指标化推理 CLI")
    print("=" * 70)
    print(f"输入文件数: {len(xyd_files)}")
    print(f"输出目录:   {args.output_dir}")
    print(f"波长:       {args.wavelength} Å")
    print(f"概率阈值:   {args.min_prob}")
    print(f"生成 HTML:  {args.generate_html}")
    print(f"批处理模式: {'是' if len(xyd_files) > 1 else '否'}")
    print("=" * 70)

    pipeline = InferencePipeline(
        wavelength=args.wavelength,
        min_probability=args.min_prob,
    )

    if len(xyd_files) == 1:
        # 单文件模式：走原 run()，输出目录直接用 args.output_dir
        result = pipeline.run(xyd_files[0], args.output_dir, args.generate_html)
        _print_single_result(result)
        if args.summary_csv:
            # 单文件也支持 summary_csv 输出
            _write_summary_csv(args.summary_csv, {
                'results': [result] if result.get('status') != 'error' else [],
                'failed': [result] if result.get('status') == 'error' else [],
                'success_count': 1 if result.get('status') != 'error' else 0,
                'failed_count': 0 if result.get('status') != 'error' else 1,
                'total_count': 1,
            })
            print(f"\n汇总 CSV: {args.summary_csv}")
    else:
        # 批处理模式
        batch_result = pipeline.run_batch(
            xyd_files,
            output_root=args.output_dir,
            generate_html=args.generate_html,
            continue_on_error=not args.stop_on_error,
        )
        _print_batch_summary(batch_result)
        if args.summary_csv:
            _write_summary_csv(args.summary_csv, batch_result)
            print(f"\n汇总 CSV: {args.summary_csv}")

    print("\n=== 完成 ===")


if __name__ == '__main__':
    main()
