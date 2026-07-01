"""
图像标注工具 —— 在图像上绘制预测框/标签，保存标注结果
"""

import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from img_toolkit.core.classifier import BatchPredictionResult, SinglePrediction
from img_toolkit.core.detector import BBox, DetectionResult


# 默认颜色表
COLORS = [
    "#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4",
    "#FFEAA7", "#DDA0DD", "#98D8C8", "#F7DC6F",
    "#BB8FCE", "#85C1E9", "#F1948A", "#82E0AA",
]


def _get_font(size: int = 16) -> ImageFont.FreeTypeFont:
    """尝试加载中文字体，失败则用默认字体"""
    font_names = ["simhei.ttc", "msyh.ttc", "simsun.ttc", "arial.ttf"]
    for name in font_names:
        try:
            return ImageFont.truetype(name, size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))


def annotate_classification(
    image_path: str,
    prediction: SinglePrediction,
    output_path: Optional[str] = None,
    show_confidence: bool = True,
    font_size: int = 18,
) -> str:
    """
    在图像上标注分类结果

    Args:
        image_path: 原图路径
        prediction: 预测结果
        output_path: 输出路径（默认在原目录下创建 annotated 子目录）
        show_confidence: 是否显示置信度
        font_size: 字体大小

    Returns:
        标注后图片保存路径
    """
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = _get_font(font_size)

    # 构建标注文本
    text = prediction.top_label
    if show_confidence:
        text += f" ({prediction.top_confidence:.1%})"

    # 绘制背景条
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    padding = 6
    draw.rectangle(
        [(10, 10), (10 + text_w + padding * 2, 10 + text_h + padding * 2)],
        fill=(0, 0, 0, 180),
    )
    draw.text((10 + padding, 10 + padding), text, fill="white", font=font)

    # Top-K 列表
    if len(prediction.top_k) > 1:
        y_offset = 10 + text_h + padding * 2 + 8
        for i, (label, conf) in enumerate(prediction.top_k[:5]):
            line = f"  {label}: {conf:.1%}"
            draw.text((10, y_offset + i * (font_size + 4)), line, fill="yellow", font=_get_font(font_size - 4))

    # 保存
    if output_path is None:
        out_dir = Path(image_path).parent / "annotated"
        out_dir.mkdir(exist_ok=True)
        output_path = str(out_dir / f"annotated_{Path(image_path).name}")

    img.save(output_path, quality=95)
    return output_path


def annotate_detection(
    image_path: str,
    detection: DetectionResult,
    output_path: Optional[str] = None,
    line_width: int = 3,
    font_size: int = 14,
) -> str:
    """
    在图像上绘制检测框

    Args:
        image_path: 原图路径
        detection: 检测结果
        output_path: 输出路径
        line_width: 框线宽度
        font_size: 字体大小

    Returns:
        标注后图片保存路径
    """
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = _get_font(font_size)

    for i, box in enumerate(detection.boxes):
        color = COLORS[i % len(COLORS)]
        rgb = _hex_to_rgb(color)

        # 绘制框
        draw.rectangle(
            [(box.x1, box.y1), (box.x2, box.y2)],
            outline=rgb,
            width=line_width,
        )

        # 绘制标签背景
        label_text = f"{box.label} {box.confidence:.1%}"
        bbox = draw.textbbox((0, 0), label_text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        draw.rectangle(
            [(box.x1, box.y1 - text_h - 8), (box.x1 + text_w + 8, box.y1)],
            fill=rgb,
        )
        draw.text((box.x1 + 4, box.y1 - text_h - 6), label_text, fill="white", font=font)

    # 保存
    if output_path is None:
        out_dir = Path(image_path).parent / "annotated"
        out_dir.mkdir(exist_ok=True)
        output_path = str(out_dir / f"annotated_{Path(image_path).name}")

    img.save(output_path, quality=95)
    return output_path


def annotate_images(
    image_dir: str,
    results,
    output_dir: Optional[str] = None,
    task: str = "classification",
) -> List[str]:
    """
    批量标注图像

    Args:
        image_dir: 图片目录
        results: BatchPredictionResult 或 BatchDetectionResult
        output_dir: 输出目录
        task: "classification" 或 "detection"

    Returns:
        标注后图片路径列表
    """
    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    saved_paths = []

    if task == "classification" and isinstance(results, BatchPredictionResult):
        for pred in results.predictions:
            out = str(Path(output_dir) / f"annotated_{Path(pred.image_path).name}") if output_dir else None
            path = annotate_classification(pred.image_path, pred, output_path=out)
            saved_paths.append(path)

    elif task == "detection" and isinstance(results, type(results)):
        for det in results.results:
            out = str(Path(output_dir) / f"annotated_{Path(det.image_path).name}") if output_dir else None
            path = annotate_detection(det.image_path, det, output_path=out)
            saved_paths.append(path)

    print(f"✅ 已标注 {len(saved_paths)} 张图像")
    return saved_paths
