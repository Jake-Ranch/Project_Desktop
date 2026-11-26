import numpy as np
import cv2
from scipy import ndimage,signal
from typing import Union, Tuple, Optional, List
from numba import jit

def find_fingertip_from_mask(mask):
    """
    从手部mask中检测指尖位置
    输入: mask - 二值图像，手=0，背景=1
    输出: (x, y)指尖坐标，如果未找到返回None
    """
    # 反转mask，使手=255，背景=0（OpenCV标准）
    hand_mask = 255 - mask

    # 1. 找到轮廓
    contours, _ = cv2.findContours(hand_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    # 找到最大轮廓（手部）
    hand_contour = max(contours, key=cv2.contourArea)

    # 2. 计算凸包
    hull = cv2.convexHull(hand_contour, returnPoints=False)

    if len(hull) < 3:
        return None

    # 3. 计算凸缺陷
    defects = cv2.convexityDefects(hand_contour, hull)

    if defects is None:
        # 如果没有凸缺陷，使用轮廓最高点
        topmost = tuple(hand_contour[hand_contour[:, :, 1].argmin()][0])
        return topmost

    # 4. 从凸缺陷中找到指尖
    fingertips = []

    for i in range(defects.shape[0]):
        s, e, f, d = defects[i, 0]

        # 起点、终点、最远点
        start = tuple(hand_contour[s][0])
        end = tuple(hand_contour[e][0])
        far = tuple(hand_contour[f][0])

        # 计算角度
        a = np.sqrt((end[0] - start[0]) ** 2 + (end[1] - start[1]) ** 2)
        b = np.sqrt((far[0] - start[0]) ** 2 + (far[1] - start[1]) ** 2)
        c = np.sqrt((end[0] - far[0]) ** 2 + (end[1] - far[1]) ** 2)

        # 计算角度
        if b != 0 and c != 0:
            angle = np.arccos((b ** 2 + c ** 2 - a ** 2) / (2 * b * c)) * 180 / np.pi

            # 如果角度小于90度，可能是指尖
            if angle < 90:
                # 起点和终点中较高的点（y值较小）可能是指尖
                if start[1] < end[1]:
                    fingertips.append(start)
                else:
                    fingertips.append(end)

    if fingertips:
        # 如果有多个指尖，选择最上面的一个
        fingertips = sorted(fingertips, key=lambda p: p[1])
        return fingertips[0]
    else:
        # 回退方案：使用轮廓最高点
        topmost = tuple(hand_contour[hand_contour[:, :, 1].argmin()][0])
        return topmost


def convolution_interpolation(matrix):
    """基于卷积的插值 - 极速"""
    mat = matrix.copy().astype(np.float32)

    # 创建零值掩码
    zero_mask = mat == 0

    if not zero_mask.any():
        return mat

    # 使用均值滤波器
    kernel = np.array([[0.25, 0.5, 0.25],
                       [0.5, 1.0, 0.5],
                       [0.25, 0.5, 0.25]], dtype=np.float32)
    kernel = kernel / kernel.sum()

    # 应用多次滤波
    for _ in range(2):  # 迭代2次
        filtered = np.zeros_like(mat)

        # 手动卷积（更快，避免scipy依赖）
        padded = np.pad(mat, 1, mode='edge')
        h, w = mat.shape

        for i in range(h):
            for j in range(w):
                filtered[i, j] = np.sum(padded[i:i + 3, j:j + 3] * kernel)

        # 只在零值位置更新
        mat[zero_mask] = filtered[zero_mask]

    return mat


import numpy as np
from scipy import signal
from numba import jit


def convolution_interpolation_fast(matrix):
    """基于卷积的插值 - 优化版本"""
    mat = matrix.copy().astype(np.float32)

    # 创建零值掩码
    zero_mask = mat == 0

    if not zero_mask.any():
        return mat

    # 优化的卷积核
    kernel = np.array([[0.0625, 0.125, 0.0625],
                       [0.125, 0.25, 0.125],
                       [0.0625, 0.125, 0.0625]], dtype=np.float32)

    # 使用scipy的快速卷积
    for _ in range(2):
        filtered = signal.convolve2d(mat, kernel, mode='same', boundary='symm')
        mat[zero_mask] = filtered[zero_mask]

    return mat


# 使用Numba JIT进一步加速的版本
@jit(nopython=True, fastmath=True)
def convolution_interpolation_numba(matrix):
    """基于Numba JIT加速的卷积插值"""
    mat = matrix.copy().astype(np.float32)
    h, w = mat.shape

    # 创建零值掩码
    zero_mask = np.zeros((h, w), dtype=np.bool_)
    for i in range(h):
        for j in range(w):
            if mat[i, j] == 0:
                zero_mask[i, j] = True

    if not np.any(zero_mask):
        return mat

    # 卷积核
    kernel = np.array([[0.0625, 0.125, 0.0625],
                       [0.125, 0.25, 0.125],
                       [0.0625, 0.125, 0.0625]], dtype=np.float32)

    for _ in range(2):
        filtered = np.zeros_like(mat)
        # 手动卷积优化
        for i in range(1, h - 1):
            for j in range(1, w - 1):
                total = 0.0
                for ki in range(3):
                    for kj in range(3):
                        total += mat[i + ki - 1, j + kj - 1] * kernel[ki, kj]
                filtered[i, j] = total

        # 边界处理
        for i in range(h):
            for j in range(w):
                if zero_mask[i, j]:
                    if 0 < i < h - 1 and 0 < j < w - 1:
                        mat[i, j] = filtered[i, j]
                    else:
                        # 边界使用最近邻插值
                        neighbors = []
                        for di in [-1, 0, 1]:
                            for dj in [-1, 0, 1]:
                                ni, nj = i + di, j + dj
                                if 0 <= ni < h and 0 <= nj < w and not zero_mask[ni, nj]:
                                    neighbors.append(mat[ni, nj])
                        if neighbors:
                            mat[i, j] = np.mean(neighbors)

    return mat


# 纯NumPy向量化版本（最快）
def convolution_interpolation_vectorized(matrix,time=2):
    """纯NumPy向量化加速版本"""
    mat = matrix.copy().astype(np.float32)
    h, w = mat.shape

    zero_mask = mat == 0
    if not zero_mask.any():
        return mat

    # 优化的卷积核
    kernel = np.array([[0.0625, 0.125, 0.0625],
                       [0.125, 0.25, 0.125],
                       [0.0625, 0.125, 0.0625]], dtype=np.float32)

    for _ in range(time):
        # 使用NumPy的as_strided创建滑动窗口视图
        from numpy.lib.stride_tricks import sliding_window_view

        # 填充边界
        padded = np.pad(mat, 1, mode='symmetric')
        windows = sliding_window_view(padded, (3, 3))

        # 向量化卷积计算
        filtered = np.sum(windows * kernel, axis=(-2, -1))

        # 只更新零值位置
        mat[zero_mask] = filtered[zero_mask]

    return mat


# 如果只需要基本加速，使用这个简化版本
def convolution_interpolation_simple_fast(matrix):
    """简化快速版本"""
    mat = matrix.copy().astype(np.float32)
    zero_mask = mat == 0

    if not zero_mask.any():
        return mat

    # 使用分离卷积加速（水平+垂直分离）
    kernel_1d = np.array([0.25, 0.5, 0.25])

    for _ in range(2):
        # 水平方向卷积
        temp = np.apply_along_axis(
            lambda x: np.convolve(x, kernel_1d, mode='same'), 1, mat
        )
        # 垂直方向卷积
        filtered = np.apply_along_axis(
            lambda x: np.convolve(x, kernel_1d, mode='same'), 0, temp
        )

        mat[zero_mask] = filtered[zero_mask]

    return mat
