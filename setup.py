from setuptools import setup, find_packages

setup(
    name="img-recog-toolkit",
    version="1.0.0",
    author="Shaoyixiang",
    description="图像识别简易测试工具 —— 批量推理、指标评估、可视化标注、模型对比",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.21.0",
        "scikit-learn>=1.0.0",
        "Pillow>=9.0.0",
        "matplotlib>=3.5.0",
        "gradio>=4.0.0",
        "click>=8.0.0",
        "joblib>=1.0.0",
    ],
    entry_points={
        "console_scripts": [
            "img-toolkit=img_toolkit.cli:cli",
        ],
    },
)
