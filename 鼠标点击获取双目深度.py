import numpy as np
import cv2
import time
import glob
import os
width=640
height=400
# 全局变量存储深度图
global_depth_map = None
click_point = None


def mouse_callback(event, x, y, flags, param):
    """鼠标点击回调函数"""
    global click_point, global_depth_map
    # x=width-x
    # y=height-y

    if event == cv2.EVENT_LBUTTONDOWN:
        click_point = (x, y)
        print(f"鼠标点击位置: ({x}, {y})")

        if global_depth_map is not None and global_depth_map.shape[0] > y and global_depth_map.shape[1] > x:
            depth_value = global_depth_map[y, x]
            if depth_value > 0:
                print(f"深度值: {depth_value:.2f} mm")
            else:
                print(f"深度值: 无效 (视差为0或深度计算失败)")


# 加载最新的标定文件
npz_files = glob.glob("stereo_calibration_*.npz")
if not npz_files:
    print("未找到标定文件！")
    exit()

latest_file = max(npz_files, key=os.path.getctime)
print(f"加载标定文件: {latest_file}")
data = np.load(latest_file, allow_pickle=True)

# 获取标定参数
K1 = data['K1']
D1 = data['D1']
K2 = data['K2']
D2 = data['D2']
R = data['R']
T = data['T']
Q = data['Q']
image_size = tuple(data['image_size'])

# 计算基线长度和焦距
baseline = np.linalg.norm(T) * 1000  # 转换为毫米
avg_focal_length = (K1[0, 0] + K1[1, 1] + K2[0, 0] + K2[1, 1]) / 4.0
print(f"标定信息:")
print(f"图像尺寸: {image_size}")
print(f"基线: {baseline:.2f} mm")
print(f"平均焦距: {avg_focal_length:.2f} 像素")

# 立体校正
R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K1, D1, K2, D2, image_size, R, T, alpha=0)

# 计算映射表
map_left_x, map_left_y = cv2.initUndistortRectifyMap(K1, D1, R1, P1, image_size, cv2.CV_16SC2)
map_right_x, map_right_y = cv2.initUndistortRectifyMap(K2, D2, R2, P2, image_size, cv2.CV_16SC2)

# 初始化相机
cap = cv2.VideoCapture(1)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, image_size[0] * 2)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, image_size[1])

# 创建SGBM对象
# stereo = cv2.StereoSGBM_create(
#     minDisparity=0,
#     numDisparities=64,
#     blockSize=11,
#     P1=8 * 3 * 11 * 11,
#     P2=32 * 3 * 11 * 11,
#     disp12MaxDiff=1,
#     uniquenessRatio=10,
#     speckleWindowSize=100,
#     speckleRange=32,
#     mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
# )

# SGBM参数配置（重点调整这几个参数！）
window_size = 5
min_disp = 0
num_disp = 64
stereo = cv2.StereoSGBM_create(
    minDisparity=min_disp,
    numDisparities=num_disp,
    blockSize=window_size,
    P1=8*3*window_size**2,
    P2=32*3*window_size**2)

# WLS滤波
# wls_filter = cv2.ximgproc.createDisparityWLSFilterGeneric(stereo)

# 创建窗口并设置鼠标回调
cv2.namedWindow("Disparity")
cv2.setMouseCallback("Disparity", mouse_callback)
cv2.namedWindow("Depth")
cv2.setMouseCallback("Depth", mouse_callback)

# 添加参数调节功能
print("\n操作说明:")
print("1. 鼠标点击深度图可获取该点深度值")
print("2. 按 'q' 退出")
print("3. 按 's' 保存当前帧")
print("4. 按 '1'/'2' 调整视差范围")
print("5. 按 '3'/'4' 调整块大小")
print("6. 按 '+'/'-' 调整最小视差")

frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # 分割左右图像
    h, w = frame.shape[:2]
    left_img = frame[0:h, w // 2:]
    # left_img = frame[0:h, :w // 2]
    # right_img = frame[0:h, w // 2:]
    right_img = frame[0:h, :w // 2]

    # 转换为灰度
    left_gray = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)

    # 校正
    left_rect = cv2.remap(left_gray, map_left_x, map_left_y, cv2.INTER_LINEAR)
    right_rect = cv2.remap(right_gray, map_right_x, map_right_y, cv2.INTER_LINEAR)

    right_rect,left_rect=left_rect,right_rect
    # 计算视差
    disparity = stereo.compute(left_rect, right_rect)

    # 将视差转换为浮点数并除以16（SGBM输出是16倍的）
    disparity_float = disparity.astype(np.float32) / 16.0


    # disparity_float = wls_filter.filter(disparity_float, left_rect)#WLS滤波


    # 计算深度图
    # 公式: 深度 = (焦距 * 基线) / 视差
    valid_disparity = disparity_float.copy()
    valid_disparity[valid_disparity <= 0] = 0.1  # 避免除零

    # 计算深度（单位：毫米）
    depth_map = (avg_focal_length * baseline) / valid_disparity

    # 过滤无效深度值
    depth_map[depth_map > 2000] = 0  # 限制最大深度为10米
    depth_map[depth_map < 0] = 0

    # 保存深度图到全局变量
    global_depth_map = depth_map.copy()

    # 归一化视差图用于显示
    disparity_norm = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    disparity_color = cv2.applyColorMap(disparity_norm, cv2.COLORMAP_JET)

    # 归一化深度图用于显示
    depth_display = np.clip(depth_map, 0, 2000)  # 限制显示范围0-2000mm
    depth_norm = cv2.normalize(depth_display, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    depth_color = cv2.applyColorMap(depth_norm, cv2.COLORMAP_JET)

    # 显示
    left_rect = cv2.flip(cv2.flip(left_rect, 1), 0)
    right_rect = cv2.flip(cv2.flip(right_rect, 1), 0)
    disparity_color = cv2.flip(cv2.flip(disparity_color, 1), 0)
    depth_color = cv2.flip(cv2.flip(depth_color, 1), 0)

    # 显示点击位置和深度值
    if click_point:
        x, y = click_point
        cv2.circle(depth_color, (x, y), 5, (0, 0, 255), -1)
        cv2.line(depth_color, (x - 10, y), (x + 10, y), (0, 0, 255), 2)
        cv2.line(depth_color, (x, y - 10), (x, y + 10), (0, 0, 255), 2)

        if global_depth_map is not None and global_depth_map.shape[0] > y and global_depth_map.shape[1] > x:
            depth_value = global_depth_map[y, x]
            if depth_value > 0:
                cv2.putText(depth_color, f"Depth: {depth_value:.0f} mm", (x + 10, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)



    # 在深度图上添加信息
    cv2.putText(depth_color, f"Frame: {frame_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(depth_color, "Click on image to get depth", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imshow("Left", left_rect)
    cv2.imshow("Right", right_rect)
    cv2.imshow("Disparity", disparity_color)
    cv2.imshow("Depth", depth_color)

    # 按键处理
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        # 保存当前帧
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        cv2.imwrite(f"capture_{timestamp}_left.png", left_img)
        cv2.imwrite(f"capture_{timestamp}_right.png", right_img)
        cv2.imwrite(f"capture_{timestamp}_disparity.png", disparity_color)
        cv2.imwrite(f"capture_{timestamp}_depth.png", depth_color)

        # 保存深度数据
        if global_depth_map is not None:
            np.save(f"depth_map_{timestamp}.npy", global_depth_map)
            print(f"已保存第 {frame_count} 帧和深度数据")
    elif key == ord('1'):
        # 减少视差范围
        num_disp = stereo.getNumDisparities()
        num_disp = max(num_disp - 16, 16)
        stereo.setNumDisparities(num_disp)
        print(f"减少视差范围: {num_disp}")
    elif key == ord('2'):
        # 增加视差范围
        num_disp = stereo.getNumDisparities()
        num_disp = min(num_disp + 16, 256)
        stereo.setNumDisparities(num_disp)
        print(f"增加视差范围: {num_disp}")
    elif key == ord('3'):
        # 减少块大小
        block_size = stereo.getBlockSize()
        block_size = max(block_size - 2, 3)
        stereo.setBlockSize(block_size)
        print(f"减少块大小: {block_size}")
    elif key == ord('4'):
        # 增加块大小
        block_size = stereo.getBlockSize()
        block_size = min(block_size + 2, 25)
        stereo.setBlockSize(block_size)
        print(f"增加块大小: {block_size}")
    elif key == ord('+'):
        # 增加最小视差
        min_disp = stereo.getMinDisparity()
        min_disp = min(min_disp + 1, 16)
        stereo.setMinDisparity(min_disp)
        print(f"增加最小视差: {min_disp}")
    elif key == ord('-'):
        # 减少最小视差
        min_disp = stereo.getMinDisparity()
        min_disp = max(min_disp - 1, 0)
        stereo.setMinDisparity(min_disp)
        print(f"减少最小视差: {min_disp}")
    elif key == ord('r'):
        # 重新加载标定文件
        npz_files = glob.glob("stereo_calibration_*.npz")
        if npz_files:
            latest_file = max(npz_files, key=os.path.getctime)
            data = np.load(latest_file, allow_pickle=True)
            K1 = data['K1']
            D1 = data['D1']
            K2 = data['K2']
            D2 = data['D2']
            R = data['R']
            T = data['T']
            image_size = tuple(data['image_size'])
            baseline = np.linalg.norm(T) * 1000
            avg_focal_length = (K1[0, 0] + K1[1, 1] + K2[0, 0] + K2[1, 1]) / 4.0
            print(f"重新加载标定文件: {latest_file}")

cap.release()
cv2.destroyAllWindows()

print(f"程序结束，共处理 {frame_count} 帧")