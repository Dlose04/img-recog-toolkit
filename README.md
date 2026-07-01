# 🖼️ Image Recognition Toolkit

> 图像识别简易测试工具 —— 批量推理、指标评估、可视化标注、模型对比、一键 Web 界面

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## ✨ 功能特性

| 功能 | 说明 |
|------|------|
| 🏷️ **图像分类测试** | 加载模型，批量推理，输出 Top-K 预测与置信度 |
| 🎯 **目标检测测试** | 支持 YOLO 格式，计算 mAP、Precision、Recall |
| 📊 **评估指标** | 准确率、混淆矩阵、分类报告、mAP、IoU |
| 🖍️ **可视化标注** | 自动在图像上绘制预测框/标签，保存标注结果 |
| ⚔️ **模型对比** | 多模型横向对比，生成对比图表 |
| 🌐 **Web 界面** | 基于 Gradio 的交互式测试界面，拖拽即测 |
| 🖥️ **CLI 支持** | 命令行直接调用，方便批量处理 |

## 🚀 快速开始

### 安装

```bash
git clone https://github.com/shaoyixiang/img-recog-toolkit.git
cd img-recog-toolkit
pip install -e .
```

### 5 分钟上手

```python
from img_toolkit import ImageClassifier, ModelEvaluator
from img_toolkit.visualization import plot_confusion_matrix, annotate_images

# 🏷️ 图像分类测试
clf = ImageClassifier(model_path="model.pkl", label_names=["cat", "dog", "bird"])
results = clf.predict_batch("test_images/")
print(results.summary())

# 📊 评估指标
evaluator = ModelEvaluator(label_names=["cat", "dog", "bird"])
metrics = evaluator.evaluate(y_true, y_pred)
print(metrics.classification_report())

# 📊 混淆矩阵
plot_confusion_matrix(y_true, y_pred, labels=["cat", "dog", "bird"], save_path="cm.png")

# 🖍️ 可视化标注
annotate_images("test_images/", results, output_dir="annotated/")
```

### 🌐 启动 Web 界面

```bash
img-toolkit web --model model.pkl --labels cat,dog,bird
```

或 Python 代码：

```python
from img_toolkit.web import launch_app
launch_app(model_path="model.pkl", label_names=["cat", "dog", "bird"])
```

### CLI 用法

```bash
# 批量推理
img-toolkit predict --model model.pkl --images test_images/ --labels cat,dog,bird

# 评估指标
img-toolkit evaluate --model model.pkl --images test_images/ --ground-truth labels.csv

# 可视化标注
img-toolkit annotate --model model.pkl --images test_images/ --output annotated/
```

## 📁 项目结构

```
img-recog-toolkit/
├── img_toolkit/               # 核心包
│   ├── core/
│   │   ├── classifier.py      # 图像分类器
│   │   ├── detector.py        # 目标检测器
│   │   └── metrics.py         # 评估指标
│   ├── visualization/
│   │   ├── plot.py            # 绘图工具
│   │   └── annotator.py       # 图像标注
│   ├── web/
│   │   └── app.py             # Gradio Web 界面
│   └── cli.py                 # 命令行接口
├── examples/
│   └── demo.py                # 完整示例
├── tests/
│   └── test_core.py           # 单元测试
└── README.md
```

## 🧪 测试

```bash
pytest tests/ -v
```

## 📄 License

MIT License
