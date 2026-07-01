"""
评估指标 —— 准确率、混淆矩阵、分类报告、IoU
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
)


@dataclass
class EvalMetrics:
    """评估指标结果"""

    accuracy: float = 0.0
    precision_macro: float = 0.0
    recall_macro: float = 0.0
    f1_macro: float = 0.0
    per_class_precision: Dict[str, float] = field(default_factory=dict)
    per_class_recall: Dict[str, float] = field(default_factory=dict)
    per_class_f1: Dict[str, float] = field(default_factory=dict)
    confusion_matrix: Optional[np.ndarray] = None
    classification_report_str: str = ""

    def summary(self) -> str:
        lines = [
            "📊 评估指标",
            "=" * 40,
            f"  准确率 (Accuracy):      {self.accuracy:.4f}",
            f"  精确率 (Precision):     {self.precision_macro:.4f}",
            f"  召回率 (Recall):        {self.recall_macro:.4f}",
            f"  F1 (Macro):             {self.f1_macro:.4f}",
        ]
        if self.per_class_f1:
            lines.append("-" * 40)
            lines.append("  各类别 F1:")
            for label, f1 in self.per_class_f1.items():
                lines.append(f"    {label:<20s} {f1:.4f}")
        if self.classification_report_str:
            lines.append("-" * 40)
            lines.append(self.classification_report_str)
        return "\n".join(lines)


class ModelEvaluator:
    """模型评估器

    用法:
        evaluator = ModelEvaluator(label_names=["cat", "dog", "bird"])
        metrics = evaluator.evaluate(y_true, y_pred)
        print(metrics.summary())
    """

    def __init__(self, label_names: Optional[List[str]] = None):
        self.label_names = label_names or []

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> EvalMetrics:
        """
        计算完整评估指标

        Args:
            y_true: 真实标签
            y_pred: 预测标签

        Returns:
            EvalMetrics
        """
        labels = self.label_names if self.label_names else None

        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
        recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
        f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

        # 各类别指标
        per_precision = dict(zip(
            self.label_names or range(len(precision_score(y_true, y_pred, average=None, zero_division=0))),
            precision_score(y_true, y_pred, average=None, zero_division=0),
        ))
        per_recall = dict(zip(
            self.label_names or range(len(recall_score(y_true, y_pred, average=None, zero_division=0))),
            recall_score(y_true, y_pred, average=None, zero_division=0),
        ))
        per_f1 = dict(zip(
            self.label_names or range(len(f1_score(y_true, y_pred, average=None, zero_division=0))),
            f1_score(y_true, y_pred, average=None, zero_division=0),
        ))

        cm = confusion_matrix(y_true, y_pred)
        report = classification_report(y_true, y_pred, target_names=self.label_names or None, zero_division=0)

        return EvalMetrics(
            accuracy=accuracy,
            precision_macro=precision,
            recall_macro=recall,
            f1_macro=f1,
            per_class_precision=per_precision,
            per_class_recall=per_recall,
            per_class_f1=per_f1,
            confusion_matrix=cm,
            classification_report_str=report,
        )

    @staticmethod
    def compute_iou(box_a: tuple, box_b: tuple) -> float:
        """
        计算 IoU (Intersection over Union)

        Args:
            box_a: (x1, y1, x2, y2)
            box_b: (x1, y1, x2, y2)

        Returns:
            IoU 值
        """
        ix1 = max(box_a[0], box_b[0])
        iy1 = max(box_a[1], box_b[1])
        ix2 = min(box_a[2], box_b[2])
        iy2 = min(box_a[3], box_b[3])

        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
        area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
        union = area_a + area_b - inter

        return inter / union if union > 0 else 0.0
