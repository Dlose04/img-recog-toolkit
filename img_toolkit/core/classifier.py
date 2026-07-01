"""
图像分类器 —— 加载模型，批量推理，输出 Top-K 预测与置信度
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import joblib


@dataclass
class SinglePrediction:
    """单张图片预测结果"""
    image_path: str
    top_label: str
    top_confidence: float
    top_k: List[Tuple[str, float]] = field(default_factory=list)  # [(label, confidence), ...]
    features: Optional[np.ndarray] = None


@dataclass
class BatchPredictionResult:
    """批量预测结果"""
    predictions: List[SinglePrediction] = field(default_factory=list)
    image_paths: List[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"🏷️ 批量分类结果 ({len(self.predictions)} 张图像)",
            "=" * 60,
        ]
        for p in self.predictions:
            fname = os.path.basename(p.image_path)
            lines.append(f"  {fname:<30s} → {p.top_label} ({p.top_confidence:.2%})")
        return "\n".join(lines)

    def get_labels(self) -> List[str]:
        return [p.top_label for p in self.predictions]

    def get_top1_confidences(self) -> List[float]:
        return [p.top_confidence for p in self.predictions]


class ImageClassifier:
    """图像分类器

    支持两种模式:
    1. 直接加载 sklearn 模型（需配合 feature_extractor）
    2. 自定义 predict 函数

    用法:
        # 模式1: sklearn 模型 + 特征提取
        clf = ImageClassifier(
            model_path="model.pkl",
            label_names=["cat", "dog", "bird"],
            feature_extractor=my_extract_fn,
        )
        results = clf.predict_batch("test_images/")

        # 模式2: 自定义预测函数
        clf = ImageClassifier(
            predict_fn=my_model_predict,
            label_names=["cat", "dog", "bird"],
        )
    """

    SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

    def __init__(
        self,
        model_path: Optional[str] = None,
        label_names: Optional[List[str]] = None,
        feature_extractor: Optional[Callable[[str], np.ndarray]] = None,
        predict_fn: Optional[Callable] = None,
        top_k: int = 5,
        image_size: Tuple[int, int] = (224, 224),
    ):
        """
        Args:
            model_path: sklearn/pytorch 模型路径 (.pkl)
            label_names: 类别名称列表
            feature_extractor: 图像→特征向量的提取函数
            predict_fn: 自定义预测函数，输入图像路径，输出概率分布
            top_k: 返回 Top-K 预测
            image_size: 图像缩放尺寸
        """
        if model_path is None and predict_fn is None:
            raise ValueError("必须提供 model_path 或 predict_fn")

        self.model = joblib.load(model_path) if model_path else None
        self.label_names = label_names or []
        self.feature_extractor = feature_extractor or self._default_extractor
        self._custom_predict_fn = predict_fn
        self.top_k = top_k
        self.image_size = image_size

    def _default_extractor(self, image_path: str) -> np.ndarray:
        """默认特征提取：缩放 + 展平 + 归一化"""
        img = Image.open(image_path).convert("RGB")
        img = img.resize(self.image_size)
        arr = np.array(img, dtype=np.float32) / 255.0
        return arr.flatten().reshape(1, -1)

    def predict_single(self, image_path: str) -> SinglePrediction:
        """预测单张图像"""
        if self._custom_predict_fn:
            probs = self._custom_predict_fn(image_path)
        else:
            features = self.feature_extractor(image_path)
            probs = self.model.predict_proba(features)[0]

        # Top-K 排序
        top_indices = np.argsort(probs)[::-1][: self.top_k]
        top_k = []
        for idx in top_indices:
            label = self.label_names[idx] if self.label_names and idx < len(self.label_names) else str(idx)
            top_k.append((label, float(probs[idx])))

        return SinglePrediction(
            image_path=image_path,
            top_label=top_k[0][0],
            top_confidence=top_k[0][1],
            top_k=top_k,
        )

    def predict_batch(self, image_dir: str) -> BatchPredictionResult:
        """
        批量预测目录下所有图片

        Args:
            image_dir: 图片目录路径

        Returns:
            BatchPredictionResult
        """
        image_dir = Path(image_dir)
        if not image_dir.is_dir():
            raise FileNotFoundError(f"目录不存在: {image_dir}")

        # 收集图片
        image_paths = sorted(
            str(p) for p in image_dir.iterdir()
            if p.suffix.lower() in self.SUPPORTED_EXTENSIONS
        )

        if not image_paths:
            raise ValueError(f"目录中没有找到支持的图片: {image_dir}")

        predictions = []
        for path in image_paths:
            pred = self.predict_single(path)
            predictions.append(pred)

        return BatchPredictionResult(
            predictions=predictions,
            image_paths=image_paths,
        )
