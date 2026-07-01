"""
目标检测器 —— 支持 YOLO 格式，计算 mAP、IoU
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class BBox:
    """边界框 (x1, y1, x2, y2) 格式"""
    x1: float
    y1: float
    x2: float
    y2: float
    label: str = ""
    confidence: float = 1.0

    @property
    def area(self) -> float:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)

    def to_xywh(self) -> Tuple[float, float, float, float]:
        return self.x1, self.y1, self.x2 - self.x1, self.y2 - self.y1

    def iou(self, other: "BBox") -> float:
        """计算与另一个框的 IoU"""
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)

        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0


@dataclass
class DetectionResult:
    """单张图片检测结果"""
    image_path: str
    boxes: List[BBox] = field(default_factory=list)


@dataclass
class BatchDetectionResult:
    """批量检测结果"""
    results: List[DetectionResult] = field(default_factory=list)

    def summary(self) -> str:
        total_boxes = sum(len(r.boxes) for r in self.results)
        lines = [
            f"🎯 批量检测结果 ({len(self.results)} 张图像, {total_boxes} 个检测框)",
            "=" * 60,
        ]
        for r in self.results:
            fname = os.path.basename(r.image_path)
            labels = [b.label for b in r.boxes]
            lines.append(f"  {fname:<30s} → {len(r.boxes)} 框: {', '.join(labels)}")
        return "\n".join(lines)


class ObjectDetector:
    """目标检测器

    支持:
    - 自定义检测函数
    - YOLO 格式标注读取
    - mAP 计算
    - IoU 评估

    用法:
        detector = ObjectDetector(
            detect_fn=my_yolo_detect,
            label_names=["person", "car", "dog"],
        )
        results = detector.detect_batch("test_images/")
        map_score = detector.compute_map(results, ground_truths)
    """

    SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

    def __init__(
        self,
        detect_fn: Optional[callable] = None,
        label_names: Optional[List[str]] = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.5,
    ):
        """
        Args:
            detect_fn: 检测函数，输入图像路径，输出 List[BBox]
            label_names: 类别名称列表
            conf_threshold: 置信度阈值
            iou_threshold: IoU 阈值（用于 mAP 计算）
        """
        self.detect_fn = detect_fn
        self.label_names = label_names or []
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

    def detect_single(self, image_path: str) -> DetectionResult:
        """检测单张图像"""
        if self.detect_fn is None:
            raise RuntimeError("未提供 detect_fn，请初始化时传入检测函数")
        boxes = self.detect_fn(image_path)
        # 过滤低置信度
        boxes = [b for b in boxes if b.confidence >= self.conf_threshold]
        return DetectionResult(image_path=image_path, boxes=boxes)

    def detect_batch(self, image_dir: str) -> BatchDetectionResult:
        """批量检测目录下所有图片"""
        image_dir = Path(image_dir)
        if not image_dir.is_dir():
            raise FileNotFoundError(f"目录不存在: {image_dir}")

        image_paths = sorted(
            str(p) for p in image_dir.iterdir()
            if p.suffix.lower() in self.SUPPORTED_EXTENSIONS
        )

        results = []
        for path in image_paths:
            result = self.detect_single(path)
            results.append(result)

        return BatchDetectionResult(results=results)

    def compute_ap(
        self,
        predictions: List[BBox],
        ground_truths: List[BBox],
    ) -> float:
        """
        计算单个类别的 AP (Average Precision)

        Args:
            predictions: 预测框列表
            ground_truths: 真实框列表

        Returns:
            AP 值
        """
        if not ground_truths:
            return 0.0 if predictions else 1.0

        # 按置信度排序
        sorted_preds = sorted(predictions, key=lambda b: b.confidence, reverse=True)

        tp = np.zeros(len(sorted_preds))
        fp = np.zeros(len(sorted_preds))
        matched_gt = set()

        for i, pred in enumerate(sorted_preds):
            best_iou = 0.0
            best_gt_idx = -1

            for j, gt in enumerate(ground_truths):
                if j in matched_gt:
                    continue
                iou = pred.iou(gt)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = j

            if best_iou >= self.iou_threshold and best_gt_idx >= 0:
                tp[i] = 1
                matched_gt.add(best_gt_idx)
            else:
                fp[i] = 1

        # 计算 Precision-Recall 曲线
        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        precision = cum_tp / (cum_tp + cum_fp)
        recall = cum_tp / len(ground_truths)

        # 计算 AP (11点插值)
        ap = 0.0
        for t in np.linspace(0, 1, 11):
            mask = recall >= t
            ap += np.max(precision[mask]) if np.any(mask) else 0
        ap /= 11

        return float(ap)

    def compute_map(
        self,
        batch_result: BatchDetectionResult,
        ground_truths: Dict[str, List[BBox]],
    ) -> Dict[str, float]:
        """
        计算 mAP

        Args:
            batch_result: 批量检测结果
            ground_truths: {image_path: [BBox, ...]}

        Returns:
            {"mAP": float, "AP_类名": float, ...}
        """
        aps = {}
        for label in self.label_names:
            # 收集该类别的所有预测和真实框
            all_preds = []
            all_gts = []
            for det_result in batch_result.results:
                preds = [b for b in det_result.boxes if b.label == label]
                gts = [b for b in ground_truths.get(det_result.image_path, []) if b.label == label]
                all_preds.extend(preds)
                all_gts.extend(gts)
            ap = self.compute_ap(all_preds, all_gts)
            aps[f"AP_{label}"] = ap

        mAP = np.mean(list(aps.values())) if aps else 0.0
        aps["mAP"] = float(mAP)
        return aps

    @staticmethod
    def load_yolo_labels(
        label_path: str,
        image_width: int = 640,
        image_height: int = 640,
        label_names: Optional[List[str]] = None,
    ) -> List[BBox]:
        """
        读取 YOLO 格式标注文件

        YOLO 格式: class_id center_x center_y width height (归一化坐标)

        Args:
            label_path: .txt 标注文件路径
            image_width: 图像宽度
            image_height: 图像高度
            label_names: 类别名称列表

        Returns:
            BBox 列表
        """
        boxes = []
        with open(label_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                class_id = int(parts[0])
                cx, cy, w, h = map(float, parts[1:5])

                # 转为绝对坐标
                x1 = (cx - w / 2) * image_width
                y1 = (cy - h / 2) * image_height
                x2 = (cx + w / 2) * image_width
                y2 = (cy + h / 2) * image_height

                label = label_names[class_id] if label_names and class_id < len(label_names) else str(class_id)

                boxes.append(BBox(x1=x1, y1=y1, x2=x2, y2=y2, label=label))

        return boxes
