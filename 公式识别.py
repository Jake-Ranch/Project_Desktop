import time
import re
from PIL import Image
import cv2
import matplotlib

matplotlib.use('TkAgg')  # 如果是Tkinter
import matplotlib.pyplot as plt
from matplotlib import mathtext
import numpy as np
from io import BytesIO
from PIL import Image
from transformers import TrOCRProcessor
from optimum.onnxruntime import ORTModelForVision2Seq
import os


# 设置本地模型路径
def load_model(LOCAL_MODEL_PATH="./models/pix2text-mfr"):
    # 检查模型是否存在
    if not os.path.exists(LOCAL_MODEL_PATH):
        raise FileNotFoundError(f"模型路径不存在: {LOCAL_MODEL_PATH}。请先下载模型。")

    # 从本地加载处理器和模型
    print("正在从本地加载模型...")
    pix2text_processor = TrOCRProcessor.from_pretrained(LOCAL_MODEL_PATH)
    pix2text_model = ORTModelForVision2Seq.from_pretrained(LOCAL_MODEL_PATH, use_cache=False)
    return pix2text_processor, pix2text_model


pix2text_processor, pix2text_model = load_model(LOCAL_MODEL_PATH="./models/pix2text-mfr")


def reco_fun_from_pic(image_name_list=['fun9.png', 'fun2.png', 'fun1.png'], pix2text_processor=pix2text_processor,
                      pix2text_model=pix2text_model):
    # 检查图片是否存在
    for fp in image_name_list:
        if not os.path.exists(fp):
            print(f"警告: 图片文件不存在: {fp}")
            image_name_list = [f for f in image_name_list if os.path.exists(f)]

    if not image_name_list:
        print("错误: 没有找到任何图片文件")
        exit(1)

    if 1:
        images = []
        for fp in image_name_list:
            img = np.array(Image.open(fp).convert('RGB'))
            img = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            lower_1 = np.array([0, 100, 100])  # 低色调范围（接近0°）[3,8](@ref)
            upper_1 = np.array([50, 255, 255])
            lower_2 = np.array([130, 100, 100])  # 高色调范围（接近180°）[3,8](@ref)
            upper_2 = np.array([180, 255, 255])

            # 3. 根据两个范围分别创建掩膜，然后合并[3,6,8](@ref)
            mask1 = cv2.inRange(img, lower_1, upper_1)
            mask2 = cv2.inRange(img, lower_2, upper_2)
            merged_mask = cv2.bitwise_or(mask1, mask2)  # 合并两个掩膜[3](@ref)
            img = cv2.bitwise_and(img, img, mask=merged_mask)
            images.append(Image.fromarray(img))
    else:
        # 加载图片
        images = [Image.open(fp).convert('RGB') for fp in image_name_list]
    # print(images)
    # 处理并识别
    pixel_values = pix2text_processor(images=images, return_tensors="pt").pixel_values
    generated_ids = pix2text_model.generate(pixel_values)
    generated_text = pix2text_processor.batch_decode(generated_ids, skip_special_tokens=True)

    print(f'生成的文本: {generated_text}', type(generated_text), len(generated_text))

    # for ei, ele in enumerate(generated_text):
    #     print(ei, 'text', ele)
    return generated_text


def cut_tool_bar(load_name='formula_pic.png', save_name='formula_pic.png', cut_per=0.2):
    # 读取图片
    img = Image.open(load_name)

    # 获取图片尺寸
    width, height = img.size

    # 计算新的高度（原高度的80%）
    new_height = int(height * (1 - cut_per))

    # 定义裁剪区域：从左上角(0,0)到右下角(宽度, 新高度)
    # 这样就删除了底部20%的像素
    crop_area = (0, 0, width, new_height)

    # 执行裁剪
    cropped_img = img.crop(crop_area)

    # 保存图片，覆盖原文件
    cropped_img.save(save_name)

    print(f"图片处理完成！原高度：{height}，新高度：{new_height}")


# def fix_matrix_latex(latex_str):
#     """修复矩阵格式的 LaTeX 字符串"""
#
#     # 去除多余的反斜杠
#     latex_str = re.sub(r'\\\\+', r'\\\\', latex_str)
#
#     # 检查是否是矩阵环境
#     if r'\begin{matrix}' in latex_str or r'\begin{pmatrix}' in latex_str or r'\begin{bmatrix}' in latex_str:
#         # 修复矩阵格式
#         # 1. 确保矩阵环境正确闭合
#         if r'\begin{matrix}' in latex_str and r'\end{matrix}' not in latex_str:
#             latex_str = latex_str + r'\end{matrix}'
#
#         # 2. 修复矩阵内容 - 假设用户想要显示矩阵乘法
#         # 将 "5 2 0 + 1 3 / 1 4" 转换为矩阵格式
#         # 这需要根据实际需求调整
#         pass
#
#     return latex_str
#
#
# def latex_to_image_advanced(latex_str, output_path=None, dpi=300, fontsize=14, use_latex=True):
#     """
#     改进的 LaTeX 转图片函数，支持矩阵环境
#
#     Args:
#         latex_str: LaTeX 公式字符串
#         output_path: 输出图片路径（可选）
#         dpi: 图片分辨率
#         fontsize: 字体大小
#         use_latex: 是否使用系统 LaTeX 引擎（需要安装 LaTeX）
#     """
#     # 修复 LaTeX 字符串
#     fixed_latex = fix_matrix_latex(latex_str)
#
#     # 如果使用系统 LaTeX 引擎
#     if use_latex:
#         plt.rcParams['text.usetex'] = True
#         plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath}'
#     else:
#         plt.rcParams['text.usetex'] = False
#
#     # 创建图形
#     fig = plt.figure(figsize=(8, 3))
#     plt.axis('off')
#
#     try:
#         # 尝试渲染
#         if use_latex:
#             # 使用 LaTeX 引擎
#             plt.text(0.5, 0.5, f"${fixed_latex}$",
#                      fontsize=fontsize,
#                      ha='center',
#                      va='center')
#         else:
#             # 使用 mathtext
#             plt.text(0.5, 0.5, f"${fixed_latex}$",
#                      fontsize=fontsize,
#                      ha='center',
#                      va='center',
#                      usetex=False)
#
#         plt.tight_layout(pad=1.0)
#
#         # 保存或显示
#         if output_path:
#             plt.savefig(output_path, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
#             print(f"图片已保存到: {output_path}")
#         else:
#             # 转换为 PIL 图像
#             buf = BytesIO()
#             plt.savefig(buf, format='png', dpi=dpi, bbox_inches='tight', pad_inches=0.1)
#             buf.seek(0)
#             img = Image.open(buf)
#             plt.show()
#             return img
#
#     except Exception as e:
#         print(f"渲染失败: {e}")
#
#         # 如果使用 LaTeX 引擎失败，尝试回退到 mathtext
#         if use_latex:
#             print("尝试回退到 mathtext 渲染...")
#             plt.close()
#             return latex_to_image_advanced(latex_str, output_path, dpi, fontsize, use_latex=False)
#         else:
#             return None
#     finally:
#         plt.close()
#
#
# def test_and_fix_matrix_strings():
#     """测试和修复各种矩阵字符串"""
#
#     # 测试字符串
#     test_cases = [
#         r"\begin{matrix} 5 2 0 + 1 3 / 1 4 \\ \div 9 9 \end{matrix}",
#         r"5 2 0 + 1 3 / 1 4 \div 9 9",
#         r"\frac{5}{2} \times 0 + \frac{13}{14} \div 99",
#     ]
#
#     for i, latex_str in enumerate(test_cases):
#         print(f"\n测试用例 {i + 1}: {latex_str}")
#         print("-" * 50)
#
#         try:
#             img = latex_to_image_advanced(latex_str, f"matrix_test_{i + 1}.png")
#             if img:
#                 print(f"✅ 渲染成功: matrix_test_{i + 1}.png")
#             else:
#                 print("❌ 渲染失败")
#         except Exception as e:
#             print(f"❌ 错误: {e}")


# 使用示例
# if __name__ == "__main__":
#     # 测试原始字符串
#     original_latex = r"\begin{matrix} 5 2 0 + 1 3 / 1 4 \\ \div 9 9 \end{matrix}"
#
#     print("原始字符串:", original_latex)
#     result = latex_to_image_advanced(original_latex, "test_original.png", use_latex=False)
if __name__ == "__main__":
    if 0:
        from paddleocr import PaddleOCR

        # ocr = PaddleOCR(
        #     use_doc_orientation_classify=False,
        #     use_doc_unwarping=False,
        #     use_textline_orientation=False)  # 文本检测+文本识别
        ocr = PaddleOCR(use_doc_orientation_classify=True, use_doc_unwarping=True)  # 文本图像预处理+文本检测+方向分类+文本识别
        # ocr = PaddleOCR(use_doc_orientation_classify=False, use_doc_unwarping=False) # 文本检测+文本行方向分类+文本识别
        # ocr = PaddleOCR(
        #     text_detection_model_name="PP-OCRv5_mobile_det",
        #     text_recognition_model_name="PP-OCRv5_mobile_rec",
        #     use_doc_orientation_classify=False,
        #     use_doc_unwarping=False,
        #     use_textline_orientation=False) # 更换 PP-OCRv5_mobile 模型
        # result = ocr.predict("handwrite.png")
        # result = ocr.predict("handwrite_func.png")
        # result = ocr.predict("fun1.png")
        # result = ocr.predict("fun2.png")
        # result = ocr.predict("fun3.png")
        result = ocr.predict("fun6.png")
        # result = ocr.predict("fun7.png")
        # result = ocr.predict("fun5.png")
        # result = ocr.predict("R-C.jpg")
        for res in result:
            res.print()
            res.save_to_img("output")
            res.save_to_json("output")
    elif 0:
        from paddleocr import TextDetection

        pix2text_model = TextDetection()
        output = pix2text_model.predict("handwrite_func.png")
        for res in output:
            res.print()
            res.save_to_img(save_path="./output/")
            res.save_to_json(save_path="./output/res.json")
    elif 0:
        from paddleocr import PPStructureV3

        pipeline = PPStructureV3(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False)
        output = pipeline.predict(input="fun7.png", )
        for res in output:
            res.print()
            res.save_to_json(save_path="output")
            res.save_to_markdown(save_path="output")
    elif 0:
        from easyocr import Reader

        readeren = Reader(['en'])  # 使用英语语言包进行OCR识别
        readerch = Reader(['ch_sim'])  # 使用英语语言包进行OCR识别
        # result = reader.readtext('fun6.png')
        resultch = readerch.readtext('fun7.png')
        # resultch = readerch.readtext('fun4.png')
        # resulten = readeren.readtext('fun4.png')
        resulten = readeren.readtext('fun7.png')
        print(resultch)  # 输出识别的文本和位置信息，需要手动处理转换为LaTeX格式
        print(resulten)  # 输出识别的文本和位置信息，需要手动处理转换为LaTeX格式
        # print(result[0])  # 输出识别的文本和位置信息，需要手动处理转换为LaTeX格式
        for i in resulten:
            print(i[-2])  # 输出识别的文本和位置信息，需要手动处理转换为LaTeX格式
        for i in resultch:
            print(i[-2])  # 输出识别的文本和位置信息，需要手动处理转换为LaTeX格式
    elif 0:
        from PIL import Image
        import pytesseract

        # 加载图像
        image = Image.open('fun4.png')
        # 预处理（示例：二值化）
        image = image.convert('L').point(lambda x: 0 if x < 128 else 255, '1')
        # 使用 Tesseract 识别
        text = pytesseract.image_to_string(image, lang='eng')
        print(text)  # 注意：这里可能无法直接得到 LaTeX 格式
    elif 0:

        # Use a pipeline as a high-level helper
        # from transformers import pipeline
        #
        # pipe = pipeline("image-to-text", pix2text_model="breezedeus/pix2text-mfr-1.5")

        from pix2text import Pix2Text, merge_line_texts

        img_fp = 'fun4.jpg'

        p2t = Pix2Text()
        outs = p2t(img_fp)  # 也可以使用 `p2t.recognize(img_fp)` 获得相同的结果
        print(outs)
        # 如果只需要识别出的文字和Latex表示，可以使用下面行的代码合并所有结果
        only_text = merge_line_texts(outs, auto_line_break=True)
    elif 0:
        import os
        from pix2text import Pix2Text
        import time

        # model_path=os.path.expanduser('~/.pix2text/1.1/mfd-onnx/mfd-v20240618.onnx')
        # model_dir = os.path.expanduser('~/.pix2text/1.1/mfr-pro-onnx')  # 注：修改成你的模型文件所存储的路径
        # rec_model_fp=os.path.expanduser('~/.cnocr/2.3/doc-densenet_lite_666-gru_large/cnocr-v2.3-doc-densenet_lite_666-gru_large-epoch=005-ft-pix2text_model.onnx')  # 注：修改成你的模型文件所存储的路径
        model_path = 'mfd-onnx/mfd-v20240618.onnx'
        rec_model_fp = os.path.expanduser(
            '~/AppData/Roaming/cnocr/2.3/densenet_lite_136-gru/cnocr-v2.3-densenet_lite_136-gru-epoch=004-ft-pix2text_model.onnx')  # 注：修改成你的模型文件所存储的路径
        model_dir = 'mfr-pro-onnx'
        text_formula_config = dict(
            languages=('en', 'ch_sim'),  # 设置识别的语言
            mfd=dict(  # 声明 MFD 的初始化参数
                model_path=model_path,  # 注：修改成你的模型文件所存储的路径
            ),
            formula=dict(
                model_name='mfr-pro',
                model_backend='onnx',
                model_dir=model_dir,
                use_fast=False,
            ),
            text=dict(
                rec_model_name='doc-densenet_lite_666-gru_large',  # doc-densenet_lite_136-gru_large
                rec_model_backend='onnx',
                rec_model_fp=rec_model_fp,
            ),
        )
        total_config = {
            'layout': {'scores_thresh': 0.45},
            'text_formula': text_formula_config,
        }

        # MODEL_DIR = os.path.expanduser("~/.pix2text/models/pix2text-mfr-1.5")
        # total_config = {
        #     'formula': {
        #         'model_name_or_path': MODEL_DIR,
        #         'file_name': ['encoder_model.onnx', 'decoder_model.onnx'],
        #         'device': 'cpu',  # 使用 CPU
        #         'use_fast': True,  # 启用快速图像处理器
        #         'max_seq_length': 512,
        #         'temperature': 0.1
        #     },
        #     'text_formula': {
        #         'device': 'cpu'
        #     },
        # }
        p2t = Pix2Text.from_config(total_configs=total_config)

        # p2t = Pix2Text()
        img = 'fun3.png'
        img = 'fun2.png'
        img = 'fun7.png'
        img = 'fun1.png'
        img = 'fun9.png'
        img = 'fun10.png'
        # img='fun8.png'
        # img='fun6.png'

        st = time.time()
        out = p2t(img)
        print(time.time() - st, 's')
        print(out)
        print(type(out))
        elements = out.elements
        # print(len(elements))
        for ei, ele in enumerate(elements):
            print(ei, 'text', ele.text)
            # elements[0].total_img.show()
            image = latex_to_image(ele.text, f"{ei}.png")  # 保存图片
    elif 1:
        if 0:
            from huggingface_hub import snapshot_download
            import os

            # 创建模型保存目录
            os.makedirs("./models/pix2text-mfr", exist_ok=True)

            # 下载整个模型仓库
            snapshot_download(
                repo_id="breezedeus/pix2text-mfr",
                local_dir="./models/pix2text-mfr",
                local_dir_use_symlinks=False,
                ignore_patterns=["*.md", "*.git*"]
            )

            print("模型已下载到: ./models/pix2text-mfr/")

        # generated_text = reco_fun_from_pic(image_name_list=['fun9.png', 'fun2.png', 'fun1.png'])
        generated_text = reco_fun_from_pic(image_name_list=['fun99.png', 'fun2.png', 'fun1.png'])
        # generated_text = reco_fun_from_pic(image_name_list=['formula_pic.png', 'fun2.png', 'fun1.png'])
    elif 0:
        # ! pip install pix2text>=1.1

        from pix2text import Pix2Text, merge_line_texts

        image_name_list = [
            'fun6.png',
            'fun10.png',
        ]
        p2t = Pix2Text.from_config()
        outs = p2t.recognize_formula(image_name_list)  # recognize pure formula images

        outs2 = p2t.recognize('fun3.png', file_type='text_formula', return_text=True,
                              save_analysis_res='mixed-out.jpg')  # recognize mixed images
        print(outs2)
