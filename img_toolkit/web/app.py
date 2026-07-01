"""
Gradio Web 界面 —— 拖拽图片即可测试
"""

import os
from typing import List, Optional

import numpy as np
from PIL import Image

try:
    import gradio as gr
except ImportError:
    gr = None


def _check_gradio():
    if gr is None:
        raise ImportError("请先安装 gradio: pip install gradio")


def launch_app(
    model_path: Optional[str] = None,
    label_names: Optional[List[str]] = None,
    predict_fn=None,
    share: bool = False,
    server_port: int = 7860,
):
    """
    启动 Gradio Web 界面

    Args:
        model_path: sklearn 模型路径
        label_names: 类别名称列表
        predict_fn: 自定义预测函数
        share: 是否创建公开链接
        server_port: 服务端口
    """
    _check_gradio()

    from img_toolkit.core.classifier import ImageClassifier
    from img_toolkit.core.metrics import ModelEvaluator

    # 初始化分类器
    clf = ImageClassifier(
        model_path=model_path,
        label_names=label_names,
        predict_fn=predict_fn,
    )

    def predict_image(image):
        """处理单张图片预测"""
        if image is None:
            return "请上传图片", {}

        # 保存临时文件
        temp_path = "_temp_upload.jpg"
        Image.fromarray(image).save(temp_path)

        try:
            result = clf.predict_single(temp_path)
            # 返回 Top-K 结果
            top_k_dict = {label: float(conf) for label, conf in result.top_k}
            summary = f"预测: {result.top_label} (置信度: {result.top_confidence:.2%})"
            return summary, top_k_dict
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def batch_predict(files):
        """批量预测"""
        if not files:
            return "请上传图片文件"
        results = []
        for f in files:
            result = clf.predict_single(f.name)
            fname = os.path.basename(f.name)
            results.append(f"{fname} → {result.top_label} ({result.top_confidence:.2%})")
        return "\n".join(results)

    # 构建界面
    with gr.Blocks(title="🖼️ 图像识别测试工具", theme=gr.themes.Soft()) as app:
        gr.Markdown("# 🖼️ 图像识别测试工具")
        gr.Markdown("上传图片即可获取分类预测结果")

        with gr.Tab("单图预测"):
            with gr.Row():
                with gr.Column():
                    input_img = gr.Image(type="numpy", label="上传图片")
                    predict_btn = gr.Button("🔮 开始预测", variant="primary")
                with gr.Column():
                    output_text = gr.Textbox(label="预测结果")
                    output_labels = gr.Label(label="Top-K 置信度")

            predict_btn.click(
                fn=predict_image,
                inputs=input_img,
                outputs=[output_text, output_labels],
            )

        with gr.Tab("批量预测"):
            batch_files = gr.File(file_count="multiple", label="上传多张图片")
            batch_btn = gr.Button("🔮 批量预测", variant="primary")
            batch_output = gr.Textbox(label="批量预测结果", lines=10)
            batch_btn.click(fn=batch_predict, inputs=batch_files, outputs=batch_output)

        gr.Markdown("---")
        gr.Markdown("💡 Powered by [img-recog-toolkit](https://github.com/shaoyixiang/img-recog-toolkit)")

    app.launch(share=share, server_port=server_port)
