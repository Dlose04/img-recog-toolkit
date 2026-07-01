"""
命令行接口
"""

import click
import json
import numpy as np
from pathlib import Path


@click.group()
@click.version_option(version="1.0.0")
def cli():
    """🖼️ Image Recognition Toolkit — 图像识别简易测试工具"""
    pass


@cli.command()
@click.option("--model", required=True, help="模型文件路径 (.pkl)")
@click.option("--images", required=True, help="图片目录路径")
@click.option("--labels", required=True, help="类别名称，逗号分隔 (如 cat,dog,bird)")
@click.option("--output", default="predictions.json", help="输出结果路径")
def predict(model, images, labels, output):
    """🏷️ 批量推理预测"""
    from img_toolkit import ImageClassifier

    label_names = [l.strip() for l in labels.split(",")]
    clf = ImageClassifier(model_path=model, label_names=label_names)
    results = clf.predict_batch(images)
    click.echo(results.summary())

    # 保存 JSON
    data = []
    for p in results.predictions:
        data.append({
            "image": p.image_path,
            "label": p.top_label,
            "confidence": p.top_confidence,
            "top_k": [(lbl, float(conf)) for lbl, conf in p.top_k],
        })
    Path(output).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    click.echo(f"✅ 结果已保存: {output}")


@cli.command()
@click.option("--model", required=True, help="模型文件路径 (.pkl)")
@click.option("--images", required=True, help="图片目录路径")
@click.option("--ground-truth", required=True, help="真实标签 CSV (image,label)")
@click.option("--labels", required=True, help="类别名称，逗号分隔")
def evaluate(model, images, ground_truth, labels):
    """📊 评估模型指标"""
    import pandas as pd
    from img_toolkit import ImageClassifier, ModelEvaluator
    from img_toolkit.visualization import plot_confusion_matrix

    label_names = [l.strip() for l in labels.split(",")]
    clf = ImageClassifier(model_path=model, label_names=label_names)
    results = clf.predict_batch(images)

    # 读取真实标签
    gt_df = pd.read_csv(ground_truth)
    image_to_label = dict(zip(gt_df["image"], gt_df["label"]))

    y_true = []
    y_pred = []
    for p in results.predictions:
        fname = Path(p.image_path).name
        if fname in image_to_label:
            y_true.append(image_to_label[fname])
            y_pred.append(p.top_label)

    evaluator = ModelEvaluator(label_names=label_names)
    metrics = evaluator.evaluate(np.array(y_true), np.array(y_pred))
    click.echo(metrics.summary())

    # 绘制混淆矩阵
    plot_confusion_matrix(np.array(y_true), np.array(y_pred), labels=label_names)


@cli.command()
@click.option("--model", required=True, help="模型文件路径 (.pkl)")
@click.option("--images", required=True, help="图片目录路径")
@click.option("--labels", required=True, help="类别名称，逗号分隔")
@click.option("--output", default="annotated/", help="标注图片输出目录")
def annotate(model, images, labels, output):
    """🖍️ 可视化标注"""
    from img_toolkit import ImageClassifier
    from img_toolkit.visualization import annotate_images

    label_names = [l.strip() for l in labels.split(",")]
    clf = ImageClassifier(model_path=model, label_names=label_names)
    results = clf.predict_batch(images)
    annotate_images(images, results, output_dir=output, task="classification")


@cli.command()
@click.option("--model", required=True, help="模型文件路径 (.pkl)")
@click.option("--labels", required=True, help="类别名称，逗号分隔")
@click.option("--port", default=7860, type=int, help="服务端口")
@click.option("--share", is_flag=True, help="创建公开链接")
def web(model, labels, port, share):
    """🌐 启动 Web 界面"""
    from img_toolkit.web import launch_app

    label_names = [l.strip() for l in labels.split(",")]
    launch_app(model_path=model, label_names=label_names, share=share, server_port=port)


if __name__ == "__main__":
    cli()
