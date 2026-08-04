# -*- coding: utf-8 -*-
"""
流水线异常类型与错误结果结构。

错误分级（参考 inference_plan.md §10.1）：
    - 致命(recoverable=False): 文件无法解析、模型权重缺失、零峰
    - 可恢复(recoverable=True): 无SG候选、精修不收敛、单候选失败

错误结果 dict 与正常 pipeline.run() 返回结构兼容，新增 'status' 字段：
    - status='success': 正常完成
    - status='error':   流水线异常终止
"""


class PipelineError(Exception):
    """流水线基础异常"""
    def __init__(self, step: str, message: str, recoverable: bool = False):
        self.step = step
        self.message = message
        self.recoverable = recoverable
        super().__init__(f"[{step}] {message}")


class FileParseError(PipelineError):
    """文件解析失败"""
    def __init__(self, step: str, message: str):
        super().__init__(step, message, recoverable=False)


class NoPeaksError(PipelineError):
    """寻峰结果为空"""
    def __init__(self, step: str, message: str):
        super().__init__(step, message, recoverable=True)


class ModelLoadError(PipelineError):
    """模型加载失败"""
    def __init__(self, step: str, message: str):
        super().__init__(step, message, recoverable=False)


class NoSGCandidateError(PipelineError):
    """无 SG 候选"""
    def __init__(self, step: str, message: str):
        super().__init__(step, message, recoverable=True)


class RefinementError(PipelineError):
    """精修失败"""
    def __init__(self, step: str, message: str):
        super().__init__(step, message, recoverable=True)


def make_error_result(xyd_path: str,
                       step: str,
                       message: str,
                       recoverable: bool = False,
                       **extra) -> dict:
    """
    生成统一结构的错误结果 dict（与 pipeline.run 正常返回兼容）。

    Args:
        xyd_path: 输入文件路径
        step: 失败步骤名（如 'load_xyd', 'extract_peaks', 'predict'）
        message: 错误消息
        recoverable: 是否可恢复（影响 HTTP 状态码）
        **extra: 附加字段（如 raw_data, peaks_df 等已计算的中间结果）

    Returns:
        dict: 结构化错误结果，与正常返回具有相同键集合
    """
    result = {
        'xyd_path': xyd_path,
        'raw_data': None,
        'peaks_df': None,
        'intermediate': {},
        'top5': [],
        'top5_with_hkl': [],
        'top5_with_refinement': [],
        'global_ranking': [],
        'best_candidate': None,
        'html_path': None,
        'status': 'error',
        'error_step': step,
        'error_message': message,
        'recoverable': recoverable,
    }
    # 合并附加字段（覆盖默认 None）
    result.update(extra)
    return result
