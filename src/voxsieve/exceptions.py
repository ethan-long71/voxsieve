"""VoxSieve 的异常类型。

集中定义方便调用方按类别捕获，也让错误信息保持一致的中文风格。
"""

from __future__ import annotations


class VoxSieveError(Exception):
    """VoxSieve 所有自定义异常的基类。"""


class ConfigError(VoxSieveError):
    """配置参数非法（如帧长非正、hop 大于窗长等）。"""


class AudioShapeError(VoxSieveError):
    """输入音频的形状 / 采样率不符合预期。"""


class EnrollmentError(VoxSieveError):
    """参考音注册失败，例如有效语音过短。"""


class ConvergenceWarning(VoxSieveError):
    """NMF 未在给定迭代内收敛时抛出（可按需降级为警告）。"""
