import numpy as np
import cv2
import glob
import os
from datetime import datetime


def stereo_calibration_fixed_baseline():
    """
    双目标定函数，针对4mm方格、65mm基线优化的版本
    """
    # 参数设置
    # pattern_size = (11, 13)  # 11x13 内角点
    pattern_size = (8, 9)  # 11x13 内角点
    # square_size = 0.004  # 每个方格4mm = 0.004米
    square_size = 0.016  # 每个方格4mm = 0.004米
    expected_baseline = 0.065  # 基线65mm = 0.065米

    print("=" * 60)
    print("双目标定开始")
    print(f"标定板: {pattern_size[0]}x{pattern_size[1]} 内角点")
    print(f"方格尺寸: {square_size * 1000}mm")
    print(f"预期基线: {expected_baseline * 1000}mm")
    print("=" * 60)

    # 1. 准备标定板的世界坐标点
    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
    objp = objp * square_size  # 转换为物理尺寸

    # 2. 读取图片
    left_images = sorted(glob.glob('left/left*.png'))
    right_images = sorted(glob.glob('right/right*.png'))

    if len(left_images) != len(right_images):
        print(f"警告: 左右图片数量不匹配！左: {len(left_images)}, 右: {len(right_images)}")
        min_count = min(len(left_images), len(right_images))
        left_images = left_images[:min_count]
        right_images = right_images[:min_count]

    print(f"找到 {len(left_images)} 对图片")

    # 3. 检测角点
    objpoints = []  # 3D点
    left_imgpoints = []  # 左相机2D点
    right_imgpoints = []  # 右相机2D点

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    valid_pairs = 0

    for i, (left_path, right_path) in enumerate(zip(left_images, right_images)):
        print(f"处理第 {i + 1:2d}/{len(left_images)} 对: "
              f"{os.path.basename(left_path):15s} 和 {os.path.basename(right_path):15s}", end="")

        img_left = cv2.imread(left_path)
        img_right = cv2.imread(right_path)

        if img_left is None or img_right is None:
            print(" -> 读取失败")
            continue

        gray_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
        gray_right = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)

        # 检测角点
        ret_left, corners_left = cv2.findChessboardCorners(gray_left, pattern_size, None)
        ret_right, corners_right = cv2.findChessboardCorners(gray_right, pattern_size, None)

        if ret_left and ret_right:
            # 亚像素级优化
            corners_left_refined = cv2.cornerSubPix(gray_left, corners_left, (11, 11), (-1, -1), criteria)
            corners_right_refined = cv2.cornerSubPix(gray_right, corners_right, (11, 11), (-1, -1), criteria)

            objpoints.append(objp)
            left_imgpoints.append(corners_left_refined)
            right_imgpoints.append(corners_right_refined)
            valid_pairs += 1
            print(" -> 成功")

            # 显示检测到的角点
            img_left_draw = cv2.drawChessboardCorners(img_left.copy(), pattern_size, corners_left_refined, ret_left)
            img_right_draw = cv2.drawChessboardCorners(img_right.copy(), pattern_size, corners_right_refined, ret_right)

            # 并排显示
            combined = cv2.hconcat([img_left_draw, img_right_draw])
            cv2.putText(combined, f"Pair {i + 1}: Chessboard detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow("Chessboard Detection", combined)
            cv2.waitKey(300)  # 显示300ms

        else:
            print(" -> 失败")
            if not ret_left:
                print(f"   左图角点检测失败")
            if not ret_right:
                print(f"   右图角点检测失败")

    cv2.destroyAllWindows()

    if valid_pairs < 5:
        print(f"\n错误: 只有 {valid_pairs} 对图片检测成功，至少需要5对！")
        return None

    print(f"\n成功检测到 {valid_pairs} 对有效图片")
    image_size = gray_left.shape[::-1]  # (宽度, 高度)
    print(f"图像尺寸: {image_size}")

    # 4. 单目标定
    print("\n" + "-" * 40)
    print("单目标定...")

    # 左相机标定
    print("左相机标定中...")
    ret_left, K1, D1, rvecs_left, tvecs_left = cv2.calibrateCamera(
        objpoints, left_imgpoints, image_size, None, None)

    # 右相机标定
    print("右相机标定中...")
    ret_right, K2, D2, rvecs_right, tvecs_right = cv2.calibrateCamera(
        objpoints, right_imgpoints, image_size, None, None)

    # 5. 双目标定
    print("\n双目标定中...")
    flags = cv2.CALIB_FIX_INTRINSIC
    criteria_stereo = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100, 1e-5)

    ret, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        objpoints, left_imgpoints, right_imgpoints,
        K1, D1, K2, D2, image_size,
        criteria=criteria_stereo, flags=flags
    )

    # 6. 立体校正
    print("\n立体校正计算中...")
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, image_size, R, T, alpha=0
    )

    # 7. 计算校正映射
    print("计算校正映射表...")
    map_left_x, map_left_y = cv2.initUndistortRectifyMap(K1, D1, R1, P1, image_size, cv2.CV_16SC2)
    map_right_x, map_right_y = cv2.initUndistortRectifyMap(K2, D2, R2, P2, image_size, cv2.CV_16SC2)

    # 8. 计算重投影误差
    mean_error_left = calculate_reprojection_error(objpoints, left_imgpoints, rvecs_left, tvecs_left, K1, D1)
    mean_error_right = calculate_reprojection_error(objpoints, right_imgpoints, rvecs_right, tvecs_right, K2, D2)

    # 9. 保存标定结果
    calibration_file = save_calibration_results(K1, D1, K2, D2, R, T, E, F, R1, R2, P1, P2, Q,
                                                map_left_x, map_left_y, map_right_x, map_right_y,
                                                image_size, pattern_size, square_size, expected_baseline,
                                                mean_error_left, mean_error_right, ret)

    # 10. 显示结果
    display_results(K1, D1, K2, D2, R, T, expected_baseline,
                    mean_error_left, mean_error_right, ret)

    # 11. 验证校正效果
    if valid_pairs > 0:
        verify_rectification(left_images[0], right_images[0],
                             map_left_x, map_left_y, map_right_x, map_right_y)

    # 12. 直接测试标定结果
    test_calibration_directly(calibration_file)

    return True


def calculate_reprojection_error(objpoints, imgpoints, rvecs, tvecs, camera_matrix, dist_coeffs):
    """计算重投影误差"""
    total_error = 0
    for i in range(len(objpoints)):
        imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i],
                                          camera_matrix, dist_coeffs)
        error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
        total_error += error
    return total_error / len(objpoints)


def save_calibration_results(K1, D1, K2, D2, R, T, E, F, R1, R2, P1, P2, Q,
                             map_left_x, map_left_y, map_right_x, map_right_y,
                             image_size, pattern_size, square_size, expected_baseline,
                             error_left, error_right, stereo_error):
    """保存标定结果为npz文件"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"stereo_calibration_{timestamp}.npz"

    # 计算实际基线
    actual_baseline = np.linalg.norm(T)
    baseline_error = abs(actual_baseline - expected_baseline) * 1000  # mm

    # 保存所有参数
    np.savez(
        filename,
        # 基本参数
        K1=K1,  # 左相机内参矩阵
        D1=D1,  # 左相机畸变系数
        K2=K2,  # 右相机内参矩阵
        D2=D2,  # 右相机畸变系数
        R=R,  # 旋转矩阵
        T=T,  # 平移向量
        E=E,  # 本质矩阵
        F=F,  # 基础矩阵

        # 校正参数
        R1=R1,  # 左相机校正旋转矩阵
        R2=R2,  # 右相机校正旋转矩阵
        P1=P1,  # 左相机投影矩阵
        P2=P2,  # 右相机投影矩阵
        Q=Q,  # 视差到深度映射矩阵

        # 映射表
        map_left_x=map_left_x,
        map_left_y=map_left_y,
        map_right_x=map_right_x,
        map_right_y=map_right_y,

        # 其他信息
        image_size=image_size,
        pattern_size=pattern_size,
        square_size=square_size,
        expected_baseline=expected_baseline,

        # 误差信息
        reprojection_error_left=error_left,
        reprojection_error_right=error_right,
        stereo_reprojection_error=stereo_error,
        actual_baseline=actual_baseline,
        baseline_error_mm=baseline_error,

        # 元数据
        calibration_date=timestamp,
        opencv_version=cv2.__version__
    )

    print(f"\n标定结果已保存为: {filename}")
    return filename


def display_results(K1, D1, K2, D2, R, T, expected_baseline,
                    error_left, error_right, stereo_error):
    """显示标定结果"""
    print("\n" + "=" * 60)
    print("标定结果汇总")
    print("=" * 60)

    # 计算实际基线
    actual_baseline = np.linalg.norm(T)
    baseline_error_mm = abs(actual_baseline - expected_baseline) * 1000

    print(f"\n1. 误差统计:")
    print(f"   左相机重投影误差: {error_left:.4f} 像素")
    print(f"   右相机重投影误差: {error_right:.4f} 像素")
    print(f"   立体重投影误差:   {stereo_error:.4f} 像素")
    print(f"   实际基线:         {actual_baseline * 1000:.2f} mm")
    print(f"   预期基线:         {expected_baseline * 1000:.2f} mm")
    print(f"   基线误差:         {baseline_error_mm:.2f} mm")

    print(f"\n2. 左相机内参矩阵 K1:")
    print(f"   fx={K1[0, 0]:.2f}, fy={K1[1, 1]:.2f}")
    print(f"   cx={K1[0, 2]:.2f}, cy={K1[1, 2]:.2f}")
    print(K1)

    print(f"\n3. 左相机畸变系数 D1 (k1, k2, p1, p2, k3):")
    print(D1.ravel())

    print(f"\n4. 右相机内参矩阵 K2:")
    print(f"   fx={K2[0, 0]:.2f}, fy={K2[1, 1]:.2f}")
    print(f"   cx={K2[0, 2]:.2f}, cy={K2[1, 2]:.2f}")
    print(K2)

    print(f"\n5. 右相机畸变系数 D2:")
    print(D2.ravel())

    print(f"\n6. 旋转矩阵 R (右相机相对于左相机):")
    print(R)

    print(f"\n7. 平移向量 T (右相机相对于左相机, 单位:米):")
    print(f"   Tx = {T[0, 0]:.6f} m ({T[0, 0] * 1000:.2f} mm)")
    print(f"   Ty = {T[1, 0]:.6f} m ({T[1, 0] * 1000:.2f} mm)")
    print(f"   Tz = {T[2, 0]:.6f} m ({T[2, 0] * 1000:.2f} mm)")
    print(f"   基线长度 = {actual_baseline:.6f} m ({actual_baseline * 1000:.2f} mm)")

    # 计算欧拉角
    euler_angles = rotation_matrix_to_euler_angles(R)
    print(f"\n8. 欧拉角 (ZYX顺序, 单位:度):")
    print(f"   偏航(Yaw)   (Z): {euler_angles[0]:.2f}°")
    print(f"   俯仰(Pitch) (Y): {euler_angles[1]:.2f}°")
    print(f"   滚转(Roll)  (X): {euler_angles[2]:.2f}°")

    print("\n" + "-" * 60)


def rotation_matrix_to_euler_angles(R):
    """将旋转矩阵转换为欧拉角 (ZYX顺序)"""
    sy = np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])

    singular = sy < 1e-6

    if not singular:
        x = np.arctan2(R[2, 1], R[2, 2])
        y = np.arctan2(-R[2, 0], sy)
        z = np.arctan2(R[1, 0], R[0, 0])
    else:
        x = np.arctan2(-R[1, 2], R[1, 1])
        y = np.arctan2(-R[2, 0], sy)
        z = 0

    # 转换为角度
    x = np.degrees(x)
    y = np.degrees(y)
    z = np.degrees(z)

    return np.array([z, y, x])  # 返回ZYX顺序


def verify_rectification(left_img_path, right_img_path, map_left_x, map_left_y, map_right_x, map_right_y):
    """验证校正效果"""
    print("\n" + "-" * 40)
    print("验证校正效果...")

    img_left = cv2.imread(left_img_path)
    img_right = cv2.imread(right_img_path)

    if img_left is None or img_right is None:
        print("无法读取测试图片")
        return

    # 应用校正
    img_left_rect = cv2.remap(img_left, map_left_x, map_left_y, cv2.INTER_LINEAR)
    img_right_rect = cv2.remap(img_right, map_right_x, map_right_y, cv2.INTER_LINEAR)

    # 创建并排显示
    height = max(img_left_rect.shape[0], img_right_rect.shape[0])
    width = img_left_rect.shape[1] + img_right_rect.shape[1]

    combined = np.zeros((height, width, 3), dtype=np.uint8)
    print('shape',img_left_rect.shape)
    combined[0:img_left_rect.shape[0], :img_left_rect.shape[1]] = img_left_rect
    combined[0:img_right_rect.shape[0], img_left_rect.shape[1]:] = img_right_rect
    # combined[0:img_left_rect.shape[0], img_left_rect.shape[1]:] = img_left_rect
    # combined[0:img_right_rect.shape[0], :img_left_rect.shape[1]] = img_right_rect

    # 画水平线检查校正效果
    line_color = (0, 255, 0)  # 绿色
    for i in range(0, height, 30):
        cv2.line(combined, (0, i), (width, i), line_color, 1)

    # 添加文本
    cv2.putText(combined, "Left Camera", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(combined, "Right Camera", (img_left_rect.shape[1] + 10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(combined, "Green lines should be aligned", (10, height - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # 显示
    cv2.imshow("Stereo Rectification Check", combined)
    print("按任意键继续...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # 保存验证图片
    cv2.imwrite("rectification_check.jpg", combined)
    print("校正验证图片已保存为: rectification_check.jpg")


def test_calibration_directly(calibration_file):
    """直接测试标定结果"""
    print("\n" + "=" * 60)
    print("直接测试标定结果")
    print("=" * 60)

    # 加载标定文件
    data = np.load(calibration_file, allow_pickle=True)

    # 获取参数
    K1 = data['K1']
    D1 = data['D1']
    K2 = data['K2']
    D2 = data['D2']
    R = data['R']
    T = data['T']
    image_size = tuple(data['image_size'])

    print(f"图像尺寸: {image_size}")
    print(f"基线: {np.linalg.norm(T) * 1000:.2f}mm")

    # 加载测试图片
    left_images = sorted(glob.glob('left/left*.png'))[:3]
    right_images = sorted(glob.glob('right/right*.png'))[:3]

    for i, (left_path, right_path) in enumerate(zip(left_images, right_images)):
        print(f"\n测试图片 {i + 1}:")
        print(f"左: {os.path.basename(left_path)}")
        print(f"右: {os.path.basename(right_path)}")

        # 加载图片
        img_left = cv2.imread(left_path)
        img_right = cv2.imread(right_path)

        if img_left is None or img_right is None:
            print("  无法加载图片")
            continue

        # 转换为灰度
        gray_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
        gray_right = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)

        # 获取映射表
        map_left_x = data['map_left_x']
        map_left_y = data['map_left_y']
        map_right_x = data['map_right_x']
        map_right_y = data['map_right_y']

        # 应用校正
        rect_left = cv2.remap(gray_left, map_left_x, map_left_y, cv2.INTER_LINEAR)
        rect_right = cv2.remap(gray_right, map_right_x, map_right_y, cv2.INTER_LINEAR)

        # 检查结果
        print(f"  原始左图: 尺寸{gray_left.shape}, 均值{np.mean(gray_left):.1f}")
        print(f"  校正左图: 尺寸{rect_left.shape}, 均值{np.mean(rect_left):.1f}")
        print(f"  原始右图: 尺寸{gray_right.shape}, 均值{np.mean(gray_right):.1f}")
        print(f"  校正右图: 尺寸{rect_right.shape}, 均值{np.mean(rect_right):.1f}")

        # 转换为彩色用于显示
        gray_left_color = cv2.cvtColor(gray_left, cv2.COLOR_GRAY2BGR)
        gray_right_color = cv2.cvtColor(gray_right, cv2.COLOR_GRAY2BGR)
        rect_left_color = cv2.cvtColor(rect_left, cv2.COLOR_GRAY2BGR)
        rect_right_color = cv2.cvtColor(rect_right, cv2.COLOR_GRAY2BGR)

        # 添加水平线
        for y in range(0, image_size[1], 30):
            cv2.line(rect_left_color, (0, y), (image_size[0], y), (0, 255, 0), 1)
            cv2.line(rect_right_color, (0, y), (image_size[0], y), (0, 255, 0), 1)

        # 并排显示
        top_row = cv2.hconcat([gray_left_color, gray_right_color])
        bottom_row = cv2.hconcat([rect_left_color, rect_right_color])
        combined = cv2.vconcat([top_row, bottom_row])

        # 添加文本
        cv2.putText(combined, f"Test {i + 1}: {os.path.basename(left_path)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(combined, "Top: Original, Bottom: Rectified (Green lines should align)",
                    (10, combined.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow(f"Calibration Test {i + 1}", combined)
        cv2.waitKey(1000)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    print("双目相机标定程序")
    print("=" * 60)
    print("请确保:")
    print("1. 左相机图片在 'left' 文件夹，命名为 left1.png, left2.png, ...")
    print("2. 右相机图片在 'right' 文件夹，命名为 right1.png, right2.png, ...")
    print("3. 标定板: 11x13 内角点")
    print("4. 每个方格尺寸: 4mm")
    print("5. 相机基线: 65mm")
    print("=" * 60)

    # 检查文件夹
    if not os.path.exists("left") or not os.path.exists("right"):
        print("错误: 未找到 'left' 或 'right' 文件夹！")
        print("请创建文件夹并放入标定图片。")
        exit(1)

    # 检查图片
    left_images = glob.glob("left/left*.png")
    right_images = glob.glob("right/right*.png")

    if len(left_images) == 0 or len(right_images) == 0:
        print("错误: 未找到标定图片！")
        print(f"左相机图片: {len(left_images)} 张")
        print(f"右相机图片: {len(right_images)} 张")
        exit(1)

    print(f"找到左相机图片: {len(left_images)} 张")
    print(f"找到右相机图片: {len(right_images)} 张")

    # 开始标定
    response = 'y'
    if response.lower() == 'y':
        result = stereo_calibration_fixed_baseline()

        if result:
            print("\n标定完成！")
    else:
        print("取消标定")