import cv2
import numpy as np


# #红色有0-30和150-180，分开成两个mask
# def detect_red_circle(frame,draw=False):
#     """
#     检测视频帧中的红色圆形并返回圆心坐标
#
#     参数:
#         frame: 输入的视频帧（BGR格式）
#
#     返回:
#         (x, y): 圆心坐标，如果未检测到则返回(None, None)
#     """
#     try:
#         # 1. 将BGR图像转换为HSV颜色空间
#         hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
#
#         # 2. 定义红色的HSV范围（两个区间）
#         # 红色在HSV空间中跨越0°（180°）两侧
#         lower_red1 = np.array([0, 100, 100])  # 低色调范围（接近0°）[3,8](@ref)
#         upper_red1 = np.array([10, 255, 255])
#         lower_red2 = np.array([160, 100, 100])  # 高色调范围（接近180°）[3,8](@ref)
#         upper_red2 = np.array([180, 255, 255])
#
#         # 3. 根据两个范围分别创建掩膜，然后合并[3,6,8](@ref)
#         mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
#         mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
#         red_mask = cv2.bitwise_or(mask1, mask2)  # 合并两个掩膜[3](@ref)
#
#         # 4. 形态学操作（可选，用于去除噪声、连接区域）[2](@ref)
#         kernel = np.ones((5, 5), np.uint8)
#         red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)  # 开运算去噪
#         red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)  # 闭运算填充空洞
#
#         # 5. 高斯模糊以减少噪声[4,6](@ref)
#         blurred = cv2.GaussianBlur(red_mask, (9, 9), 2)
#
#         # 6. 使用霍夫变换检测圆形
#         circles = cv2.HoughCircles(
#             blurred,
#             cv2.HOUGH_GRADIENT,
#             dp=1.2,  # 累加器分辨率与图像分辨率的反比
#             minDist=50,  # 检测到的圆之间的最小距离
#             param1=50,  # 边缘检测的高阈值
#             param2=30,  # 累加器阈值，值越小检测到的圆越多
#             minRadius=10,  # 最小半径
#             maxRadius=200  # 最大半径
#         )
#
#         # 7. 如果检测到圆形
#         if circles is not None:
#             circles = np.uint16(np.around(circles))
#             # 选择第一个检测到的圆（通常是最大的或最明显的）
#             x, y, radius = circles[0][0]
#
#             if draw:
#                 # （可选）在图像上绘制圆形和圆心，用于可视化调试
#                 cv2.circle(frame, (x, y), radius, (0, 255, 0), 2)  # 绘制圆形轮廓
#                 cv2.circle(frame, (x, y), 2, (0, 0, 255), 3)      # 绘制圆心
#
#             return (x, y)
#         else:
#             return None
#
#     except Exception as e:
#         print(f"红色圆形检测过程中出现错误: {e}")
#         return None

def detect_circle(frame,draw=False,single=False,blue=True):
    """
    检测视频帧中的绿色圆形并返回圆心坐标

    参数:
        frame: 输入的视频帧（BGR格式）

    返回:
        (x, y): 圆心坐标，如果未检测到则返回(None, None)
    """
    try:
        # 将BGR图像转换为HSV颜色空间
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        if single:
            if not blue:
                # lower_ = np.array([30, 20, 20])
                # upper_ = np.array([120, 255, 255])
                # lower_ = np.array([30, 20, 60])
                # upper_ = np.array([90, 80, 180])
                lower_ = np.array([30, 30, 90])
                upper_ = np.array([90, 80, 180])
            else:
                lower_ = np.array([202//2, 50, 50])
                upper_ = np.array([266//2, 255, 255])#蓝色
            # 创建绿色掩膜
            mask = cv2.inRange(hsv, lower_, upper_)
        else:
            # 定义红色的HSV范围（两个区间）
            # 红色在HSV空间中跨越0°（180°）两侧
            lower_1 = np.array([0, 100, 100])  # 低色调范围（接近0°）[3,8](@ref)
            upper_1 = np.array([50, 255, 255])
            lower_2 = np.array([130, 100, 100])  # 高色调范围（接近180°）[3,8](@ref)
            upper_2 = np.array([180, 255, 255])

            # 3. 根据两个范围分别创建掩膜，然后合并[3,6,8](@ref)
            mask1 = cv2.inRange(hsv, lower_1, upper_1)
            mask2 = cv2.inRange(hsv, lower_2, upper_2)
            mask = cv2.bitwise_or(mask1, mask2)  # 合并两个掩膜[3](@ref)



        # 形态学操作去除噪声
        # kernel = np.ones((5, 5), np.uint8)
        kernel = np.ones((8, 8), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # 高斯模糊以减少噪声
        blurred = cv2.GaussianBlur(mask, (9, 9), 2)

        # 使用霍夫变换检测圆形[1,3](@ref)
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,  # 累加器分辨率与图像分辨率的反比
            minDist=50,  # 检测到的圆之间的最小距离
            param1=50,  # 边缘检测的高阈值
            param2=30,  # 累加器阈值，值越小检测到的圆越多
            minRadius=10,  # 最小半径
            maxRadius=200  # 最大半径
        )

        # 如果检测到圆形
        if circles is not None:
            # 将坐标转换为整数
            circles = np.uint16(np.around(circles))

            # 选择第一个检测到的圆（通常是最大的或最明显的）
            x, y, radius = circles[0, 0]

            if draw:
                # 在图像上绘制圆形和圆心（可选，用于可视化）
                cv2.circle(frame, (x, y), radius, (0, 255, 0), 2)  # 绘制圆形
                cv2.circle(frame, (x, y), 2, (0, 0, 255), 3)  # 绘制圆心

            return (x, y),mask
        else:
            return None,None

    except Exception as e:
        print(f"检测过程中出现错误: {e}")
        return None,None

# # 使用示例
# def process_video_stream():
#     """
#     处理视频流的完整示例
#     """
#     # 打开摄像头（0表示默认摄像头）
#     cap = cv2.VideoCapture(1)
#
#     if not cap.isOpened():
#         print("无法打开摄像头")
#         return
#
#     while True:
#         # 读取帧
#         ret, frame = cap.read()
#         if not ret:
#             print("无法读取帧")
#             break
#
#         # 检测绿色圆形
#         xy,mask = detect_circle(frame,draw=True,single=True)
#         if xy is not None:
#             x, y=xy
#
#         # if x is not None and y is not None:
#             print(f"检测到圆心坐标: ({x}, {y})")
#             # 在图像上显示坐标
#             cv2.putText(frame, f"Center: ({x}, {y})", (10, 30),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
#         else:
#             print("未检测到圆形")
#
#         # 显示结果
#         cv2.imshow('Green Circle Detection', frame)
#
#         # 按'q'键退出
#         if cv2.waitKey(1) & 0xFF == ord('q'):
#             break
#
#     # 释放资源
#     cap.release()
#     cv2.destroyAllWindows()


# # 如果要从视频文件而不是摄像头读取，可以使用：
# def process_video_file(video_path):
#     """
#     处理视频文件的示例
#     """
#     cap = cv2.VideoCapture(video_path)
#
#     if not cap.isOpened():
#         print("无法打开视频文件")
#         return
#
#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break
#
#         x, y = detect_green_circle(frame)
#
#         if x is not None and y is not None:
#             print(f"检测到圆心坐标: ({x}, {y})")
#
#         cv2.imshow('Video Detection', frame)
#
#         if cv2.waitKey(25) & 0xFF == ord('q'):
#             break
#
#     cap.release()
#     cv2.destroyAllWindows()


# 参数调优函数（可选）
# def tune_parameters():
#     """
#     用于调整HSV阈值和霍夫变换参数的辅助函数
#     """
#
#     def nothing(x):
#         pass
#
#     # 创建调整窗口
#     cv2.namedWindow('Trackbars')
#
#     # 创建滑动条用于调整参数
#     cv2.createTrackbar('H_min', 'Trackbars', 35, 179, nothing)
#     cv2.createTrackbar('H_max', 'Trackbars', 85, 179, nothing)
#     cv2.createTrackbar('S_min', 'Trackbars', 50, 255, nothing)
#     cv2.createTrackbar('S_max', 'Trackbars', 255, 255, nothing)
#     cv2.createTrackbar('V_min', 'Trackbars', 50, 255, nothing)
#     cv2.createTrackbar('V_max', 'Trackbars', 255, 255, nothing)
#
#     cap = cv2.VideoCapture(0)
#
#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break
#
#         # 获取滑动条位置
#         h_min = cv2.getTrackbarPos('H_min', 'Trackbars')
#         h_max = cv2.getTrackbarPos('H_max', 'Trackbars')
#         s_min = cv2.getTrackbarPos('S_min', 'Trackbars')
#         s_max = cv2.getTrackbarPos('S_max', 'Trackbars')
#         v_min = cv2.getTrackbarPos('V_min', 'Trackbars')
#         v_max = cv2.getTrackbarPos('V_max', 'Trackbars')
#
#         # 更新HSV范围
#         lower_green = np.array([h_min, s_min, v_min])
#         upper_green = np.array([h_max, s_max, v_max])
#
#         # 应用颜色检测
#         hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
#         mask = cv2.inRange(hsv, lower_green, upper_green)
#
#         cv2.imshow('Mask', mask)
#         cv2.imshow('Original', frame)
#
#         if cv2.waitKey(1) & 0xFF == ord('q'):
#             break
#
#     cap.release()
#     cv2.destroyAllWindows()


if __name__ == "__main__":
    cap = cv2.VideoCapture(1)

    if not cap.isOpened():
        print("无法打开摄像头")

    while True:
        # 读取帧
        ret, frame = cap.read()
        if not ret:
            print("无法读取帧")
            break

        # 检测绿色圆形
        xy, mask = detect_circle(frame, draw=True, single=True)
        if xy is not None:
            x, y = xy

            # if x is not None and y is not None:
            print(f"检测到圆心坐标: ({x}, {y})")
            # 在图像上显示坐标
            cv2.putText(frame, f"Center: ({x}, {y})", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        else:
            print("未检测到圆形")

        # 显示结果
        cv2.imshow('Green Circle Detection', frame)

        # 按'q'键退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 释放资源
    cap.release()
    cv2.destroyAllWindows()
