"""
绘图工具 —— 混淆矩阵、指标对比图
"""

from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # 无头模式，不弹出窗口
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

# 中文字体支持
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_confusion_matrix(
    y_true,
    y_pred,
    labels: Optional[List[str]] = None,
    title: str = "混淆矩阵",
    save_path: str = "confusion_matrix.png",
    figsize: tuple = (8, 6),
    normalize: bool = False,
):
    """
    绘制混淆矩阵

    Args:
        y_true: 真实标签
        y_pred: 预测标签
        labels: 类别名称列表
        title: 图表标题
        save_path: 保存路径
        figsize: 图表尺寸
        normalize: 是否归一化
    """
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
        cm = np.nan_to_num(cm)

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    n_classes = cm.shape[0]
    tick_labels = labels if labels else range(n_classes)
    ax.set(
        xticks=np.arange(n_classes),
        yticks=np.arange(n_classes),
        xticklabels=tick_labels,
        yticklabels=tick_labels,
        title=title,
        ylabel="真实标签",
        xlabel="预测标签",
    )

    # 旋转 x 标签
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # 在每个格子上写数字
    fmt = ".2f" if normalize else "d"
    thresh = cm.max() / 2.0
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(
                j, i, format(cm[i, j], fmt),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=10,
            )

    fig.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ 混淆矩阵已保存: {save_path}")


def plot_metric_comparison(
    model_metrics: Dict[str, Dict[str, float]],
    metric_name: str = "accuracy",
    title: Optional[str] = None,
    save_path: str = "metric_comparison.png",
    figsize: tuple = (10, 6),
):
    """
    绘制多模型指标对比柱状图

    Args:
        model_metrics: {"ModelA": {"accuracy": 0.95, ...}, "ModelB": {...}}
        metric_name: 要对比的指标名
        title: 图表标题
        save_path: 保存路径
        figsize: 图表尺寸
    """
    models = list(model_metrics.keys())
    values = [model_metrics[m].get(metric_name, 0) for m in models]

    fig, ax = plt.subplots(figsize=figsize)
    colors = plt.cm.Set2(np.linspace(0, 1, len(models)))

    bars = ax.bar(models, values, color=colors, edgecolor="gray", linewidth=0.5)

    # 在柱子上方标注数值
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{val:.4f}",
            ha="center", va="bottom", fontsize=10, fontweight="bold",
        )

    ax.set_ylabel(metric_name)
    ax.set_title(title or f"模型 {metric_name} 对比")
    ax.set_ylim(0, max(values) * 1.15)

    # 添加平均线
    avg = np.mean(values)
    ax.axhline(y=avg, color="red", linestyle="--", alpha=0.7, label=f"平均: {avg:.4f}")
    ax.legend()

    fig.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ 对比图已保存: {save_path}")
