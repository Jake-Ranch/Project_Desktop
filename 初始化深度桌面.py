import cv2
import numpy as np
# from 边缘获取中心位置 import *
import json
from 深度图读取 import *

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


def init_dpt_and_A4(dpt_w=640, dpt_h=480,dpt_num=100):  # 深度校准和A4长宽校准，后续尺子要用，保存为json

    data_dict = {'mean_dpt': 630, 'pixel_width': 1, 'projector_width': 2}
    # cap = cv2.VideoCapture(1)  # 俯视角
    # cap.set(cv2.CAP_PROP_FRAME_WIDTH, dpt_w)
    # cap.set(cv2.CAP_PROP_FRAME_HEIGHT, dpt_h)
    # ret, frame = cap.read()
    # cam_h, cam_w = frame.shape[:2]
    # src_pts, _, _ = simple_trapezoid_transform(frame)  # 镜头不变的话，这个只需要运行一次,src_pts可以一直用
    # len_x_top = np.linalg.norm(src_pts[0] - src_pts[1])
    # len_x_bottom = np.linalg.norm(src_pts[2] - src_pts[3])
    # len_y_left = np.linalg.norm(src_pts[0] - src_pts[3])
    # len_y_right = np.linalg.norm(src_pts[1] - src_pts[2])
    #
    # pixel_width = 2 * A4_w / (len_x_top + len_x_bottom)  # 单位是mm
    # pixel_height = 2 * A4_h / (len_y_left + len_y_right)
    # data_dict['pixel_width'] = (pixel_width + pixel_height) / 2


    # ret, frame = cap.read()
    # src_pts, dst_pts, M_stretch = simple_trapezoid_transform(frame)  # 镜头不变的话，这个只需要运行一次,src_pts可以一直用
    # len_x_top = np.linalg.norm(src_pts[0] - src_pts[1])
    # len_x_bottom = np.linalg.norm(src_pts[2] - src_pts[3])
    # len_y_left = np.linalg.norm(src_pts[0] - src_pts[3])
    # len_y_right = np.linalg.norm(src_pts[1] - src_pts[2])
    # data_dict['projector_width'] = ((len_x_top + len_x_bottom) / 2 / pixel_width + (
    #             len_y_left + len_y_right) / 2 / pixel_height)/2
    # projector_width是投影出来的白屏幕的像素长度，单位就是mm，意思是每投影一个像素，在现实的桌子上能获得多宽的像素
    dpt_list=[]
    kernel = np.ones((2, 2), np.uint8)  # 腐蚀膨胀去噪的卷积核大小
    # if need_dpt:
    for nd in range(dpt_num):
        if 1:
            dpt = get_dpt()
        else:#调试用随机矩阵
            dpt = np.random.randint(0,5,(dpt_w,dpt_h), dtype=np.uint8)
        if 0:
        # dpt = cv2.warpAffine(dpt, M_move, dpt_size)
        # dpt = trans_img(dpt, M_stretch, w=dpt_w, h=dpt_h)# 拉伸后的深度图像，用来检测平均
        # dpt = cv2.dilate(dpt, kernel, iterations=2)  # 腐蚀膨胀去除噪声
        # dpt = cv2.erode(dpt, kernel, iterations=2)

            dpt = convolution_interpolation_vectorized(dpt, time=30)  # 卷积0点插值
            dpt = cv2.dilate(dpt, kernel, iterations=2)  # 腐蚀膨胀去除噪声
            dpt = cv2.erode(dpt, kernel, iterations=2)
        dpt_list.append(dpt.copy())
    dpt_array=np.stack(dpt_list)

    print('dpt_array',dpt_array.shape)
    dpt=np.zeros([dpt_w,dpt_h])
    for dx in range(dpt_w):
        for dy in range(dpt_h):
            point = dpt_array[:, dx, dy]#取出某个点的100个重复采样点，求平均
            # print('point',point)
            dpt[dx,dy]=np.mean(point[point > 0.5])#非0点才能求平均，0代表没有深度
            # print(np.mean(point[point > 0.5]))
        # mean_dpt=np.mean(dpt_array,axis=0)#求各个点的平均值
    # print(dpt[dpt<1.1])
    dpt = convolution_interpolation_vectorized(dpt, time=30)  # 卷积0点插值，去除采样到的黑斑
    mean_dpt=dpt.tolist()
    print('mean_dpt',dpt)
    data_dict['mean_dpt']=mean_dpt
    with open("config_table.json", "w", encoding="utf-8") as f:
        json.dump(data_dict, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    init_dpt_and_A4(dpt_w=640, dpt_h=480)
