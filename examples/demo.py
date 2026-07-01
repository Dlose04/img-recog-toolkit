"""
完整示例 —— 演示 img-recog-toolkit 所有功能
"""

import os
import tempfile
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_digits
import joblib

from img_toolkit import ImageClassifier, ModelEvaluator
from img_toolkit.visualization import plot_confusion_matrix, annotate_images


def create_demo_data():
    """创建演示数据（使用 sklearn digits 数据集模拟）"""
    digits = load_digits()
    X = digits.data       # (1797, 64)
    y = digits.target     # 0-9

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # 训练一个简单的随机森林分类器
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    print(f"模型训练完成，测试集准确率: {model.score(X_test, y_test):.4f}")

    # 保存模型
    model_path = os.path.join(tempfile.gettempdir(), "demo_model.pkl")
    joblib.dump(model, model_path)

    # 生成测试图片
    image_dir = os.path.join(tempfile.gettempdir(), "demo_images")
    os.makedirs(image_dir, exist_ok=True)

    for i in range(20):
        img_data = X_test[i].reshape(8, 8)
        img = Image.fromarray((img_data * 16).astype(np.uint8), mode="L")
        img = img.resize((64, 64), Image.NEAREST)
        img.save(os.path.join(image_dir, f"digit_{i}_label{y_test[i]}.png"))

    return model_path, image_dir, y_test[:20]


def demo_classification():
    """🏷️ 图像分类测试"""
    print("\n" + "=" * 60)
    print("🏷️ 图像分类测试 Demo")
    print("=" * 60)

    model_path, image_dir, y_true = create_demo_data()
    label_names = [str(i) for i in range(10)]

    # 特征提取函数（与训练时一致：8x8 -> 64维展平）
    def extract_features(image_path):
        img = Image.open(image_path).convert("L")
        img = img.resize((8, 8), Image.LANCZOS)
        arr = np.array(img, dtype=np.float64) / 16.0
        return arr.flatten().reshape(1, -1)

    clf = ImageClassifier(
        model_path=model_path,
        label_names=label_names,
        feature_extractor=extract_features,
    )

    results = clf.predict_batch(image_dir)
    print(results.summary())


def demo_evaluation():
    """📊 评估指标"""
    print("\n" + "=" * 60)
    print("📊 评估指标 Demo")
    print("=" * 60)

    model_path, image_dir, y_true = create_demo_data()
    label_names = [str(i) for i in range(10)]

    def extract_features(image_path):
        img = Image.open(image_path).convert("L")
        img = img.resize((8, 8), Image.LANCZOS)
        arr = np.array(img, dtype=np.float64) / 16.0
        return arr.flatten().reshape(1, -1)

    clf = ImageClassifier(
        model_path=model_path,
        label_names=label_names,
        feature_extractor=extract_features,
    )

    results = clf.predict_batch(image_dir)
    y_pred = [int(p.top_label) for p in results.predictions]

    evaluator = ModelEvaluator(label_names=label_names)
    metrics = evaluator.evaluate(np.array(y_true[:len(y_pred)]), np.array(y_pred))
    print(metrics.summary())

    # 绘制混淆矩阵
    plot_confusion_matrix(
        np.array(y_true[:len(y_pred)]),
        np.array(y_pred),
        labels=label_names,
        save_path="demo_confusion_matrix.png",
    )


def demo_annotate():
    """🖍️ 可视化标注"""
    print("\n" + "=" * 60)
    print("🖍️ 可视化标注 Demo")
    print("=" * 60)

    model_path, image_dir, _ = create_demo_data()
    label_names = [str(i) for i in range(10)]

    def extract_features(image_path):
        img = Image.open(image_path).convert("L")
        img = img.resize((8, 8), Image.LANCZOS)
        arr = np.array(img, dtype=np.float64) / 16.0
        return arr.flatten().reshape(1, -1)

    clf = ImageClassifier(
        model_path=model_path,
        label_names=label_names,
        feature_extractor=extract_features,
    )

    results = clf.predict_batch(image_dir)
    output_dir = os.path.join(tempfile.gettempdir(), "demo_annotated")
    annotate_images(image_dir, results, output_dir=output_dir, task="classification")
    print(f"标注图片已保存至: {output_dir}")


def demo_detection():
    """🎯 目标检测测试（模拟）"""
    print("\n" + "=" * 60)
    print("🎯 目标检测测试 Demo (模拟)")
    print("=" * 60)

    from img_toolkit import ObjectDetector
    from img_toolkit.core.detector import BBox

    # 模拟检测函数
    def mock_detect(image_path):
        img = Image.open(image_path)
        w, h = img.size
        return [
            BBox(x1=w*0.1, y1=h*0.1, x2=w*0.5, y2=h*0.5, label="object_a", confidence=0.92),
            BBox(x1=w*0.4, y1=h*0.3, x2=w*0.9, y2=h*0.8, label="object_b", confidence=0.78),
        ]

    detector = ObjectDetector(
        detect_fn=mock_detect,
        label_names=["object_a", "object_b"],
        conf_threshold=0.5,
    )

    _, image_dir, _ = create_demo_data()
    results = detector.detect_batch(image_dir)
    print(results.summary())

    # 计算 mAP（模拟真实标注）
    ground_truths = {}
    for r in results.results:
        ground_truths[r.image_path] = [
            BBox(x1=0, y1=0, x2=32, y2=32, label="object_a"),
            BBox(x1=16, y1=16, x2=60, y2=60, label="object_b"),
        ]

    map_result = detector.compute_map(results, ground_truths)
    print("\nmAP 结果:")
    for k, v in map_result.items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    demo_classification()
    demo_evaluation()
    demo_annotate()
    demo_detection()
    print("\n✅ 所有 Demo 运行完成！")
