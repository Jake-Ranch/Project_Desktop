import matplotlib
matplotlib.use('TkAgg')  # 如果是Tkinter
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams
from io import BytesIO
from PIL import Image
import re

plt.rcParams['text.usetex'] = True  # 启用完整LaTeX

replacements = {
    # r'\begin{matrix}': r'\begin{array}',
    # r'\end{matrix}': r'\end{array}',
    r'\begin{cases}': r'\begin{matrix}',
    r'\end{cases}': r'\end{matrix}',
    r'\hline': '',  # 移除水平线
    r'\!': '',  # 移除负间距
    r'\chi': 'x',  # 用x代替chi符号
    # r' ': '',#去掉多余空格
    # r'\div': '/',  # 用/代替除号
}

def latex_str2plt(latex_formula=r'$\sum_{n=1}^{\infty} \frac{1}{n^2} = \frac{\pi^2}{6}$',png_name='fun.png'):
    try:
        print(latex_formula)
        for old, new in replacements.items():
            latex_formula = latex_formula.replace(old, new)
        print('修正后',latex_formula)
        fig, ax = plt.subplots(figsize=(5, 3), dpi=200)
        ax.text(0.5, 0.5, f'${latex_formula}$',
                fontsize=20,
                horizontalalignment='center',
                verticalalignment='center',
                transform=ax.transAxes)  # 使用相对坐标
        ax.axis('off')
        plt.savefig(png_name,bbox_inches='tight', dpi=200)
        plt.show()
    except Exception as e:
        print(f"公式渲染错误: {e}")

if __name__ == "__main__":
    test_formulas = [
            r'$Y = \frac{3x^{2}}{2} + \sqrt{x}$',
            r'$520+13/14 \div 99$',  # 简化的矩阵表示
            r'$y = x^{2} - 3$',
            r'$\begin{cases} 5 2 0 + 1 3 / 1 4 \\ x \div 9 9 \end{cases}$',
            r'$\begin{matrix} x+2y=7\\3x-y=1 \end{matrix}$',
            r'$\int_{-\infty}^{\infty} e^{-x^2} dx = \sqrt{\pi}$',
            r'$\sum_{n=1}^{\infty} \frac{1}{n^2} = \frac{\pi^2}{6}$',
            r'$f(x) = \begin{matrix} x + 2y = 7 \\ 3x - y = 1 \end{matrix}$',
            r'$\lim_{x \to 0} \frac{\sin x}{x} = 1$',
            r'$\alpha + \beta = \gamma$',
            r'$\sqrt[3]{x^{2} + y^{2}}$'
        ]
    for tefo in test_formulas:
        latex_str2plt(tefo)


# def latex_to_image_simple(latex_str, dpi=150, fontsize=16, return_type='pil'):
#     """
#     简化的LaTeX公式渲染函数，使用Matplotlib的MathText引擎
#     适用于不需要完整LaTeX环境的情况
#     """
#     # try:
#     # 使用MathText而不是完整LaTeX
#     rcParams['mathtext.fontset'] = 'stix'  # 使用STIX字体，支持更好[6](@ref)
#
#     fig = plt.figure(figsize=(6, 2), dpi=dpi)
#     ax = fig.add_subplot(111)
#     ax.axis('off')
#
#     # 预处理LaTeX字符串，移除MathText不支持的命令
#     cleaned_latex = preprocess_latex_for_mathtext(latex_str)
#
#     # 渲染公式
#     ax.text(0.5, 0.5, f'{cleaned_latex}', ha='center', va='center',
#             fontsize=fontsize, transform=ax.transAxes)
#
#     # 保存到内存缓冲区
#     buf = BytesIO()
#     plt.savefig(buf, format='png', dpi=dpi, bbox_inches='tight',
#                 pad_inches=0.1, transparent=True)
#     plt.close(fig)
#     buf.seek(0)
#
#     if return_type == 'pil':
#         return Image.open(buf)
#     elif return_type == 'array':
#         return np.array(Image.open(buf))
#     elif return_type == 'bytes':
#         return buf.getvalue()
#
#     # except Exception as e:
#     #     print(f"公式渲染错误: {e}")
#     #     return create_error_image(str(e))
#
#
# def preprocess_latex_for_mathtext(latex_str):
#     """
#     预处理LaTeX字符串，使其兼容MathText引擎
#     """
#     # 移除多余的空白
#     cleaned = re.sub(r'\s+', ' ', latex_str.strip())
#
#     # MathText不支持的命令替换
#     replacements = {
#         # r'\begin{matrix}': r'\begin{array}',
#         # r'\end{matrix}': r'\end{array}',
#         r'\hline': '',  # 移除水平线
#         r'\!': '',  # 移除负间距
#         r'\chi': 'x',  # 用x代替chi符号
#         # r'\div': '/',  # 用/代替除号
#     }
#
#     for old, new in replacements.items():
#         cleaned = cleaned.replace(old, new)
#
#     return cleaned
#
#
# def latex_to_image_advanced(latex_str, dpi=150, fontsize=16, return_type='pil'):
#     """
#     高级LaTeX渲染函数，尝试使用完整LaTeX引擎
#     需要系统安装LaTeX发行版（MiKTeX或TeX Live）
#     """
#     try:
#         # 检查系统是否安装LaTeX
#         if not check_latex_installation():
#             print("警告: 系统未安装LaTeX，回退到MathText模式")
#             return latex_to_image_simple(latex_str, dpi, fontsize, return_type)
#
#         # 配置LaTeX渲染
#         rcParams.update({
#             'text.usetex': True,
#             'font.family': 'serif',
#             'font.serif': ['Computer Modern Roman'],
#             'text.latex.preamble': r'\usepackage{amsmath, amsfonts, amssymb}'
#         })
#
#         fig = plt.figure(figsize=(6, 2), dpi=dpi)
#         ax = fig.add_subplot(111)
#         ax.axis('off')
#
#         latex_str = preprocess_latex_for_mathtext(latex_str)
#         print('latex_str',latex_str)
#         # 确保公式在数学环境中
#         # if not (latex_str.startswith('$') and latex_str.endswith('$')):
#         #     if not any(latex_str.startswith(env) for env in ['\\begin{', '\\[', '\\(']):
#         #         latex_str = f'${latex_str}$'
#
#         ax.text(0.5, 0.5, latex_str, ha='center', va='center',
#                 fontsize=fontsize, transform=ax.transAxes)
#
#         buf = BytesIO()
#         plt.savefig(buf, format='png', dpi=dpi, bbox_inches='tight',
#                     pad_inches=0.1, transparent=True)
#         plt.close(fig)
#         buf.seek(0)
#
#         if return_type == 'pil':
#             return Image.open(buf)
#         elif return_type == 'array':
#             return np.array(Image.open(buf))
#         elif return_type == 'bytes':
#             return buf.getvalue()
#
#     except Exception as e:
#         print(f"LaTeX渲染错误: {e}")
#         print("回退到MathText模式")
#         return latex_to_image_simple(latex_str, dpi, fontsize, return_type)
#
#
# def check_latex_installation():
#     """
#     检查系统是否安装LaTeX
#     """
#     import subprocess
#     try:
#         # 尝试运行latex命令
#         subprocess.run(['latex', '--version'], capture_output=True, check=True)
#         return True
#     except (subprocess.CalledProcessError, FileNotFoundError):
#         return False
#
#
# # def create_error_image(error_msg):
# #     """创建错误信息图像"""
# #     fig = plt.figure(figsize=(6, 2), dpi=100)
# #     ax = fig.add_subplot(111)
# #     ax.text(0.5, 0.5, f"渲染错误:\n{error_msg[:50]}...",
# #             ha='center', va='center', fontsize=10, color='red', wrap=True)
# #     ax.axis('off')
# #
# #     buf = BytesIO()
# #     plt.savefig(buf, format='png', bbox_inches='tight')
# #     plt.close(fig)
# #     buf.seek(0)
# #     return Image.open(buf)
#
#
# # def display_safe_examples():
# #     """安全显示示例，避免使用复杂LaTeX环境"""
# #     # 使用MathText支持的简单示例
# #     examples = [
# #         r'Y = \frac{3x^{2}}{2} + \sqrt{x}',
# #         r'y = x^{2} - 3',
# #         r'\int_{-\infty}^{\infty} e^{-x^2} dx = \sqrt{\pi}',
# #         r'\sum_{n=1}^{\infty} \frac{1}{n^2} = \frac{\pi^2}{6}',
# #         r'f(x) = \begin{matrix} x + 2y = 7 \\ 3x - y = 1 \end{matrix}',
# #         r'\lim_{x \to 0} \frac{\sin x}{x} = 1',
# #         r'\alpha + \beta = \gamma',
# #         r'\sqrt[3]{x^{2} + y^{2}}'
# #     ]
# #
# #     n_examples = len(examples)
# #     cols = 2
# #     rows = (n_examples + cols - 1) // cols
# #
# #     fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
# #     fig.suptitle('MathText Formula Examples (兼容模式)', fontsize=14)
# #
# #     # 平整axes数组
# #     if rows == 1 and cols == 1:
# #         axes = np.array([[axes]])
# #     elif rows == 1:
# #         axes = axes.reshape(1, -1)
# #     elif cols == 1:
# #         axes = axes.reshape(-1, 1)
# #     else:
# #         axes = axes.reshape(rows, cols)
# #
# #     for i, latex_str in enumerate(examples):
# #         row = i // cols
# #         col = i % cols
# #
# #         ax = axes[row, col]
# #         ax.axis('off')
# #         ax.text(0.5, 0.5, f'${latex_str}$', ha='center', va='center',
# #                 fontsize=12, transform=ax.transAxes)
# #         ax.text(0.02, 0.95, f'[{i + 1}]', transform=ax.transAxes,
# #                 fontsize=8, fontweight='bold', alpha=0.5)
# #
# #     # 隐藏多余的子图
# #     for i in range(n_examples, rows * cols):
# #         row = i // cols
# #         col = i % cols
# #         axes[row, col].axis('off')
# #
# #     plt.tight_layout()
# #     plt.subplots_adjust(top=0.9)
# #     plt.show()
#
#
# def save_formula_image(latex_str, filename, use_latex=False, **kwargs):
#     """
#     保存公式图像到文件
#
#     参数:
#     latex_str: LaTeX公式字符串
#     filename: 保存的文件名
#     use_latex: 是否尝试使用完整LaTeX引擎
#     """
#     if use_latex and check_latex_installation():
#         print('高级模式')
#         img = latex_to_image_advanced(latex_str, **kwargs)
#     else:
#         print('简单模式')
#         img = latex_to_image_simple(latex_str, **kwargs)
#
#     img.save(filename)
#     print(f"公式已保存到: {filename}")
#
#
# # 使用示例
# if __name__ == "__main__":
#     plt.rcParams['text.usetex'] = True  # 启用完整LaTeX
#     # 之后就可以正常使用各种环境了
#
#     # plt.title(r'$\begin{array}{ccc} 520 +  13 \\  \div  99 \end{array}$')
#     # plt.title(r'$y = x^{2} - 3$')
#     # plt.title(r'$Y = \frac{3x^{2}}{2} + \sqrt{x}$')
#     # plt.title(r'$\int_{-\infty}^{\infty} e^{-x^2} dx = \sqrt{\pi}$')
#     # plt.title(r'$\sum_{n=1}^{\infty} \frac{1}{n^2} = \frac{\pi^2}{6}$')
#     latex_formula=r'$\sum_{n=1}^{\infty} \frac{1}{n^2} = \frac{\pi^2}{6}$'
#     fig, ax = plt.subplots(figsize=(8, 3), dpi=300)
#     ax.text(0.5, 0.5, f'${latex_formula}$',
#             fontsize=20,
#             horizontalalignment='center',
#             verticalalignment='center',
#             transform=ax.transAxes)  # 使用相对坐标
#     ax.axis('off')
#     plt.savefig('fun.png',
#                 bbox_inches='tight', dpi=300)
#     plt.show()
#
#
#     # # 测试原始公式（使用兼容模式）
#     # test_formulas = [
#     #     # r'$Y = \frac{3x^{2}}{2} + \sqrt{x}$',
#     #     # r'$520+13/14 \div 99$',  # 简化的矩阵表示
#     #     # r'$y = x^{2} - 3$',
#     #     r'$\begin{cases} 5 2 0 + 1 3 / 1 4 \\ x \div 9 9 \end{cases}$',
#     #     r'$\begin{matrix} x+2y=7\\3x-y=1 \end{matrix}$',
#     #     r'\int_{-\infty}^{\infty} e^{-x^2} dx = \sqrt{\pi}',
#     #     r'\sum_{n=1}^{\infty} \frac{1}{n^2} = \frac{\pi^2}{6}',
#     #     r'f(x) = \begin{matrix} x + 2y = 7 \\ 3x - y = 1 \end{matrix}',
#     #     r'\lim_{x \to 0} \frac{\sin x}{x} = 1',
#     #     r'\alpha + \beta = \gamma',
#     #     r'\sqrt[3]{x^{2} + y^{2}}'
#     # ]
#     #
#     # for i, formula in enumerate(test_formulas):
#     #     # img = latex_to_image_simple(formula, fontsize=16, dpi=150)
#     #     img = latex_to_image_advanced(formula, fontsize=16, dpi=150)
#     #     plt.figure(figsize=(8, 2))
#     #     plt.imshow(img)
#     #     plt.axis('off')
#     #     plt.title(f'Formula {i + 1}: {formula[:30]}...', fontsize=10)
#     #     plt.show()
#     #     # 保存图像
#     #     save_formula_image(formula, use_latex=True, filename=f'formula_{i + 1}.png')
#
