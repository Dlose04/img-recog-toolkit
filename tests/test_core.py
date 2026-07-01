"""
单元测试 —— 覆盖核心功能模块
"""

import os
import tempfile
import numpy as np
import pytest
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import joblib

from img_toolkit import ImageClassifier, ModelEvaluator
from img_toolkit.core.detector import ObjectDetector, BBox


# ---- Fixtures ----

@pytest.fixture
def digits_model_and_images():
    """创建 digits 模型和测试图片"""
    digits = load_digits()
    X, y = digits.data, digits.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)

    # 保存模型
    model_path = os.path.join(tempfile.gettempdir(), "test_model.pkl")
    joblib.dump(model, model_path)

    # 创建测试图片
    image_dir = os.path.join(tempfile.gettempdir(), "test_images")
    os.makedirs(image_dir, exist_ok=True)

    for i in range(10):
        img_data = X_test[i].reshape(8, 8)
        img = Image.fromarray((img_data * 16).astype(np.uint8), mode="L")
        img = img.resize((64, 64), Image.NEAREST)
        img.save(os.path.join(image_dir, f"test_{i}.png"))

    label_names = [str(i) for i in range(10)]

    def extract_features(image_path):
        img = Image.open(image_path).convert("L")
        img = img.resize((8, 8), Image.LANCZOS)
        arr = np.array(img, dtype=np.float64) / 16.0
        return arr.flatten().reshape(1, -1)

    return model_path, image_dir, label_names, extract_features, y_test[:10]


# ---- Classifier Tests ----

class TestClassifier:
    def test_predict_single(self, digits_model_and_images):
        model_path, image_dir, label_names, extract_fn, _ = digits_model_and_images
        clf = ImageClassifier(
            model_path=model_path,
            label_names=label_names,
            feature_extractor=extract_fn,
        )
        img_path = os.path.join(image_dir, "test_0.png")
        result = clf.predict_single(img_path)
        assert result.top_label in label_names
        assert 0 <= result.top_confidence <= 1
        assert len(result.top_k) > 0

    def test_predict_batch(self, digits_model_and_images):
        model_path, image_dir, label_names, extract_fn, _ = digits_model_and_images
        clf = ImageClassifier(
            model_path=model_path,
            label_names=label_names,
            feature_extractor=extract_fn,
        )
        results = clf.predict_batch(image_dir)
        assert len(results.predictions) == 10
        assert len(results.get_labels()) == 10

    def test_custom_predict_fn(self):
        """测试自定义预测函数"""
        def mock_predict(image_path):
            probs = np.array([0.1, 0.7, 0.2])
            return probs

        clf = ImageClassifier(
            predict_fn=mock_predict,
            label_names=["cat", "dog", "bird"],
        )
        # 创建临时图片
        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        img = Image.new("RGB", (64, 64), "red")
        img.save(tmp.name)
        try:
            result = clf.predict_single(tmp.name)
            assert result.top_label == "dog"
            assert abs(result.top_confidence - 0.7) < 1e-6
        finally:
            os.unlink(tmp.name)

    def test_no_model_or_fn_raises(self):
        with pytest.raises(ValueError):
            ImageClassifier()

    def test_nonexistent_dir_raises(self):
        clf = ImageClassifier(predict_fn=lambda x: np.array([0.5, 0.5]))
        with pytest.raises(FileNotFoundError):
            clf.predict_batch("/nonexistent/path")


# ---- Metrics Tests ----

class TestMetrics:
    def test_evaluation(self):
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 1, 0, 1, 2])
        evaluator = ModelEvaluator(label_names=["a", "b", "c"])
        metrics = evaluator.evaluate(y_true, y_pred)
        assert metrics.accuracy > 0
        assert 0 <= metrics.f1_macro <= 1
        assert metrics.confusion_matrix is not None
        assert len(metrics.per_class_f1) == 3

    def test_iou(self):
        box_a = (0, 0, 10, 10)
        box_b = (5, 5, 15, 15)
        iou = ModelEvaluator.compute_iou(box_a, box_b)
        assert 0 < iou < 1

    def test_iou_no_overlap(self):
        box_a = (0, 0, 5, 5)
        box_b = (10, 10, 15, 15)
        iou = ModelEvaluator.compute_iou(box_a, box_b)
        assert iou == 0.0

    def test_iou_perfect(self):
        box = (0, 0, 10, 10)
        iou = ModelEvaluator.compute_iou(box, box)
        assert abs(iou - 1.0) < 1e-9


# ---- Detector Tests ----

class TestDetector:
    def test_bbox_iou(self):
        a = BBox(x1=0, y1=0, x2=10, y2=10)
        b = BBox(x1=5, y1=5, x2=15, y2=15)
        iou = a.iou(b)
        assert 0 < iou < 1

    def test_bbox_area(self):
        box = BBox(x1=0, y1=0, x2=10, y2=20)
        assert box.area == 200.0

    def test_detect_single(self):
        def mock_detect(path):
            return [BBox(x1=10, y1=10, x2=50, y2=50, label="cat", confidence=0.9)]

        detector = ObjectDetector(detect_fn=mock_detect, label_names=["cat"])
        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        Image.new("RGB", (100, 100)).save(tmp.name)
        try:
            result = detector.detect_single(tmp.name)
            assert len(result.boxes) == 1
            assert result.boxes[0].label == "cat"
        finally:
            os.unlink(tmp.name)

    def test_conf_threshold(self):
        def mock_detect(path):
            return [
                BBox(x1=0, y1=0, x2=10, y2=10, label="a", confidence=0.9),
                BBox(x1=0, y1=0, x2=10, y2=10, label="b", confidence=0.1),
            ]

        detector = ObjectDetector(detect_fn=mock_detect, conf_threshold=0.5)
        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        Image.new("RGB", (100, 100)).save(tmp.name)
        try:
            result = detector.detect_single(tmp.name)
            assert len(result.boxes) == 1  # 只保留 0.9 的
        finally:
            os.unlink(tmp.name)

    def test_compute_ap(self):
        preds = [BBox(x1=0, y1=0, x2=10, y2=10, label="a", confidence=0.9)]
        gts = [BBox(x1=1, y1=1, x2=11, y2=11, label="a")]
        detector = ObjectDetector(detect_fn=lambda x: [], iou_threshold=0.3)
        ap = detector.compute_ap(preds, gts)
        assert 0 <= ap <= 1

    def test_no_detect_fn_raises(self):
        detector = ObjectDetector()
        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        Image.new("RGB", (100, 100)).save(tmp.name)
        try:
            with pytest.raises(RuntimeError):
                detector.detect_single(tmp.name)
        finally:
            os.unlink(tmp.name)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
