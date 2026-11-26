import sys
from openni import openni2
import numpy as np
import cv2

openni2.initialize()  # openni初始化
dev = openni2.Device.open_any()  # 打开相机设备
print(dev.get_device_info())
depth_stream = dev.create_depth_stream()  # 创建深度图数据流
depth_stream.start()  # 开始获取数据流


def get_dpt(y_flip=True):
    frame = depth_stream.read_frame()  # 获取一帧深度图
    dframe_data = np.array(frame.get_buffer_as_triplet()).reshape([480, 640, 2])
    dpt1 = np.asarray(dframe_data[:, :, 0], dtype='float32')
    dpt2 = np.asarray(dframe_data[:, :, 1], dtype='float32')
    # 获取深度图
    dpt2 *= 255
    dpt = dpt1 + dpt2

    # dpt_normalized = cv2.normalize(dpt, None, 0, 255, cv2.NORM_MINMAX)
    # dpt = dpt_normalized.astype(np.uint8)
    if y_flip:  # 上下颠倒
        return np.flipud(dpt)
    else:
        return dpt


def get_dpt_point(x, y):
    return get_dpt()[y, x]


# def find_min_four_average(matrix,dpt_mean_point=4):
#     flattened = matrix.flatten()
#     # 过滤掉值<=510的元素
#     filtered_values = flattened[flattened > 510]
#     # 检查是否有足够的有效数据
#     if len(filtered_values) < dpt_mean_point:
#         raise ValueError(f"有效数据不足4个。过滤后只剩下{len(filtered_values)}个值")
#
#     # 找出最小的4个值
#     min_four_values = np.partition(filtered_values, 4)[:4]
#
#     # 计算平均值
#     average = np.mean(min_four_values)
#
#     return average

if __name__ == "__main__":

    # 您提供的相机内参矩阵
    K_left = np.array([
        [594.77988089, 0, 327.60264856],
        [0, 595.78803385, 246.59027278],
        [0, 0, 1]
    ])

    # 您提供的其他参数
    baseline_mm = 25.0  # 基线 25mm
    mean_dpt = 623.0  # 物体距离 623mm

    # print(f"左相机图像点: ({left_point_x:.2f}, {left_point_y:.2f})")
    # print(f"右相机图像点: ({right_point_x:.2f}, {right_point_y:.2f})")
    # print(f"计算出的视差 d: {left_point_x - right_point_x:.2f} 像素")


    # 鼠标双击，打印深度消息
    def mousecallback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDBLCLK:
            print(x, y, dpt[y, x])


    cap = cv2.VideoCapture(1)  # 视频抽帧，视频图像化，“1”即astra摄像头
    cv2.namedWindow('depth')
    cv2.setMouseCallback('depth', mousecallback)

    while True:
        dpt = get_dpt()
        # 展示深度图和RGB图
        cv2.imshow('depth', dpt)
        # ret, frame = cap.read()
        # frame=cv2.flip(frame,1)
        # frame=frame*dpt[:, :, np.newaxis]
        # cv2.imshow('color', frame)

        key = cv2.waitKey(1)
        if int(key) == ord('q'):
            break
    # 最后记得结束，并关闭
    depth_stream.stop()
    dev.close()
