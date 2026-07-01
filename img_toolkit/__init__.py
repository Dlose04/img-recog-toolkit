"""
Image Recognition Toolkit — 图像识别简易测试工具
"""

from img_toolkit.core.classifier import ImageClassifier
from img_toolkit.core.detector import ObjectDetector
from img_toolkit.core.metrics import ModelEvaluator, EvalMetrics

__version__ = "1.0.0"
__all__ = [
    "ImageClassifier",
    "ObjectDetector",
    "ModelEvaluator",
    "EvalMetrics",
]
