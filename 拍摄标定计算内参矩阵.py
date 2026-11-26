import cv2
import numpy as np
import glob
import os
import matplotlib.pyplot as plt
from datetime import datetime


class CameraCalibrator:
    def __init__(self, images_path="calibration_images", pattern_size=(9, 6), square_size=0.0162):
        """
        初始化相机标定器

        参数:
        images_path: 标定板图像保存路径
        pattern_size: 棋盘格内角点数量 (宽度, 高度)
        square_size: 棋盘格小格的实际边长(米)
        """
        self.images_path = images_path
        self.pattern_size = pattern_size
        self.square_size = square_size

        # 创建保存图像的文件夹
        if not os.path.exists(self.images_path):
            os.makedirs(self.images_path)
            print(f"创建图像保存目录: {self.images_path}")

    def capture_calibration_images(self, camera_id=1, max_images=20):
        """
        通过摄像头捕获标定板图像

        参数:
        camera_id: 摄像头ID (默认0)
        max_images: 最大捕获图像数量
        """
        cap = cv2.VideoCapture(camera_id)

        if not cap.isOpened():
            print("错误: 无法打开摄像头!")
            return []

        captured_count = 0
        saved_files = []

        print("摄像头已启动!")
        print("按 'C' 键: 捕获并保存当前帧")
        print("按 'ESC' 键: 退出捕获并开始标定")
        print(f"目标捕获图像数量: {max_images}")

        while True:
            ret, frame = cap.read()
            if not ret:
                print("错误: 无法读取摄像头画面!")
                break

            # 显示实时画面
            display_frame = frame.copy()
            cv2.putText(display_frame, f"Captured: {captured_count}/{max_images}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(display_frame, "Press 'C' to Capture, 'ESC' to Exit",
                        (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow('Camera Capture - Press C to Capture, ESC to Exit', display_frame)

            key = cv2.waitKey(1) & 0xFF

            # 按C键捕获图像
            if key == ord('c') or key == ord('C'):
                # 生成文件名
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                filename = f"calibration_{captured_count:02d}_{timestamp}.jpg"
                filepath = os.path.join(self.images_path, filename)

                # 保存图像
                cv2.imwrite(filepath, frame)
                saved_files.append(filepath)
                captured_count += 1

                print(f"✓ 已保存: {filename}")

                # 在画面上显示捕获成功提示
                cv2.putText(display_frame, "CAPTURED!", (10, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imshow('Camera Capture - Press C to Capture, ESC to Exit', display_frame)
                cv2.waitKey(500)  # 显示500ms提示

            # 按ESC键退出
            elif key == 27:  # ESC键
                print(f"\n捕获完成! 共保存 {captured_count} 张图像")
                break

        cap.release()
        cv2.destroyAllWindows()

        return saved_files

    def calibrate_camera(self):
        """
        相机标定函数 - 从本地图像文件进行标定
        """

        # ==================== 步骤1: 准备世界坐标系中的3D点 ====================
        """
        原理: 我们需要一组已知的3D点(在世界坐标系中)和它们在图像中的对应2D点，
             来建立从3D到2D的映射关系，从而求解相机参数。

        世界坐标系: 我们定义棋盘格所在的平面为世界坐标系的Z=0平面。
             第一个角点为原点(0,0,0)，第二个角点为(square_size, 0, 0)，
             以此类推，形成网格状排列的3D点。
        """
        # 生成3D世界坐标点
        objp = np.zeros((self.pattern_size[0] * self.pattern_size[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:self.pattern_size[0], 0:self.pattern_size[1]].T.reshape(-1, 2) * self.square_size

        # 存储所有图像的世界坐标点和图像坐标点
        objpoints = []  # 3D点 (世界坐标系)
        imgpoints = []  # 2D点 (图像坐标系)

        # 获取所有图像文件
        images = glob.glob(os.path.join(self.images_path, '*.jpg')) + \
                 glob.glob(os.path.join(self.images_path, '*.png')) + \
                 glob.glob(os.path.join(self.images_path, '*.bmp'))

        if len(images) == 0:
            raise ValueError(f"在指定路径 '{self.images_path}' 下未找到任何图像文件！")

        print(f"找到 {len(images)} 张图像，开始处理...")

        # ==================== 步骤2: 检测每张图像中的棋盘格角点 ====================
        successful_detections = 0

        for i, fname in enumerate(images):
            # 读取图像
            img = cv2.imread(fname)
            if img is None:
                print(f"警告: 无法读取图像 {fname}，跳过")
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # 查找棋盘格角点
            ret, corners = cv2.findChessboardCorners(gray, self.pattern_size, None)

            # 如果找到角点
            if ret:
                print(f"图像 {i + 1}: 成功检测到角点")
                successful_detections += 1

                # 提高角点检测的精度
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

                # 存储3D点和对应的2D点
                objpoints.append(objp)
                imgpoints.append(corners_refined)

                # 在图像上绘制并显示角点
                cv2.drawChessboardCorners(img, self.pattern_size, corners_refined, ret)
                cv2.imshow('Detected Chessboard Corners', img)
                cv2.waitKey(500)  # 显示500毫秒
            else:
                print(f"图像 {i + 1}: 未检测到角点")

        cv2.destroyAllWindows()

        if successful_detections < 3:
            raise ValueError(f"成功检测角点的图像数量不足({successful_detections})，至少需要3张！")

        print(f"\n成功检测角点的图像数量: {successful_detections}/{len(images)}")

        # ==================== 步骤3: 执行相机标定 ====================
        """
        原理: 使用calibrateCamera函数，通过最小化重投影误差来求解相机参数。
             重投影误差: 将3D点通过当前估计的相机参数投影到图像上，
             计算投影点与检测到的2D点之间的欧氏距离。
        """
        print("正在进行相机标定计算...")

        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
            objpoints, imgpoints, gray.shape[::-1], None, None
        )

        return ret, mtx, dist, rvecs, tvecs, images, objpoints, imgpoints, successful_detections

    def calculate_reprojection_error(self, objpoints, imgpoints, rvecs, tvecs, mtx, dist):
        """
        计算重投影误差
        """
        total_error = 0
        total_points = 0

        for i in range(len(objpoints)):
            # 将3D点投影到图像平面
            imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)

            # 计算重投影误差
            error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
            total_error += error
            total_points += 1

        mean_error = total_error / total_points
        return mean_error

    def undistort_sample_image(self, image_path, mtx, dist, output_path="undistorted.jpg"):
        """
        使用标定结果对样本图像进行去畸变
        """
        img = cv2.imread(image_path)
        if img is None:
            print(f"错误: 无法读取图像 {image_path}")
            return None, None

        h, w = img.shape[:2]

        # 获取最优新相机矩阵
        newcameramtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))

        # 去畸变
        dst = cv2.undistort(img, mtx, dist, None, newcameramtx)

        # 裁剪图像
        x, y, w, h = roi
        dst = dst[y:y + h, x:x + w]

        # 保存结果
        cv2.imwrite(output_path, dst)
        print(f"去畸变后的图像已保存为: {output_path}")

        return img, dst

    def save_calibration_results(self, mtx, dist, reprojection_error, image_size, successful_detections):
        """
        保存标定结果到文件
        """
        # 保存为npz格式（便于Python加载）
        calibration_data = {
            'camera_matrix': mtx,
            'distortion_coefficients': dist,
            'reprojection_error': reprojection_error,
            'image_size': image_size,
            'pattern_size': self.pattern_size,
            'square_size': self.square_size,
            'successful_detections': successful_detections
        }

        np.savez('camera_calibration.npz', **calibration_data)
        print(f"\n标定结果已保存到 'camera_calibration.npz'")

        # 保存为文本文件（便于查看）
        with open('camera_parameters.txt', 'w', encoding='utf-8') as f:
            f.write("=" * 50 + "\n")
            f.write("相机标定结果报告\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"标定板规格: {self.pattern_size[0]}x{self.pattern_size[1]} 内角点\n")
            f.write(f"方格尺寸: {self.square_size * 1000:.1f} mm\n")
            f.write(f"成功检测图像: {successful_detections} 张\n")
            f.write(f"平均重投影误差: {reprojection_error:.6f} 像素\n\n")

            f.write("相机内参矩阵 (K):\n")
            f.write("| fx  0  cx |\n")
            f.write("| 0  fy cy |\n")
            f.write("| 0  0  1  |\n")
            f.write(str(mtx))
            f.write("\n\n")

            # 解析内参参数
            fx = mtx[0, 0]  # x轴焦距
            fy = mtx[1, 1]  # y轴焦距
            cx = mtx[0, 2]  # 主点x坐标
            cy = mtx[1, 2]  # 主点y坐标

            f.write("内参参数解析:\n")
            f.write(f"fx (x轴焦距): {fx:.2f} 像素\n")
            f.write(f"fy (y轴焦距): {fy:.2f} 像素\n")
            f.write(f"cx (主点x): {cx:.2f} 像素\n")
            f.write(f"cy (主点y): {cy:.2f} 像素\n")
            f.write(f"焦距比 (fx/fy): {fx / fy:.4f}\n\n")

            f.write("畸变系数 (k1, k2, p1, p2, k3):\n")
            f.write(str(dist[0]))
            f.write("\n\n")

            f.write("=" * 50 + "\n")
            f.write("标定质量评估:\n")
            f.write("=" * 50 + "\n")
            if reprojection_error < 0.3:
                f.write("优秀: 重投影误差 < 0.3 像素\n")
            elif reprojection_error < 0.5:
                f.write("良好: 重投影误差 < 0.5 像素\n")
            elif reprojection_error < 1.0:
                f.write("合格: 重投影误差 < 1.0 像素\n")
            else:
                f.write("警告: 重投影误差较大，建议重新标定\n")

        print("相机参数已保存到 'camera_parameters.txt'")

    def run_full_calibration(self, camera_id=0, max_capture_images=20):
        """
        完整的标定流程：采集图像 -> 计算标定参数
        """
        print("=" * 60)
        print("相机标定系统")
        print("=" * 60)

        # 步骤1: 采集标定图像
        print("\n步骤1: 通过摄像头采集标定板图像")
        print("-" * 40)
        self.capture_calibration_images(camera_id, max_capture_images)

        # 检查是否有足够的图像
        images = glob.glob(os.path.join(self.images_path, '*.*'))
        if len(images) < 3:
            print("错误: 图像数量不足，无法进行标定！")
            return False

        # 步骤2: 进行相机标定
        print("\n步骤2: 计算相机标定参数")
        print("-" * 40)

        try:
            ret, mtx, dist, rvecs, tvecs, image_list, objpoints, imgpoints, successful_detections = self.calibrate_camera()

            # 计算重投影误差
            reprojection_error = self.calculate_reprojection_error(objpoints, imgpoints, rvecs, tvecs, mtx, dist)

            # 输出标定结果
            print("\n" + "=" * 50)
            print("标定结果:")
            print("=" * 50)
            print(f"平均重投影误差: {reprojection_error:.6f} 像素")

            # 解析内参参数
            fx = mtx[0, 0]  # x轴焦距
            fy = mtx[1, 1]  # y轴焦距
            cx = mtx[0, 2]  # 主点x坐标
            cy = mtx[1, 2]  # 主点y坐标

            print(f"\n相机内参矩阵 (K):")
            print("| fx  0  cx |")
            print("| 0  fy cy |")
            print("| 0  0  1  |")
            print(mtx)

            print(f"\n内参参数解析:")
            print(f"fx (x轴焦距): {fx:.2f} 像素")
            print(f"fy (y轴焦距): {fy:.2f} 像素")
            print(f"cx (主点x): {cx:.2f} 像素")
            print(f"cy (主点y): {cy:.2f} 像素")

            print(f"\n畸变系数 (k1, k2, p1, p2, k3):")
            print(dist[0])

            # 验证标定结果
            if successful_detections > 0:
                # 对第一张成功检测的图像进行去畸变验证
                for i, fname in enumerate(image_list):
                    img = cv2.imread(fname)
                    if img is not None:
                        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                        ret_check, corners = cv2.findChessboardCorners(gray, self.pattern_size, None)
                        if ret_check:
                            self.undistort_sample_image(fname, mtx, dist, f"undistorted_{os.path.basename(fname)}")
                            break

            # 保存标定结果
            self.save_calibration_results(mtx, dist, reprojection_error, gray.shape[::-1], successful_detections)

            print("\n" + "=" * 50)
            print("标定完成！")
            print("=" * 50)

            return True

        except Exception as e:
            print(f"标定过程中出现错误: {e}")
            return False


def main():
    """
    主函数 - 运行完整的标定流程
    """
    # 配置参数
    IMAGES_PATH = "calibration_images"  # 存放标定板图像的文件夹路径
    PATTERN_SIZE = (9, 8)  # 棋盘格内角点数量 (宽度, 高度)
    SQUARE_SIZE = 0.0162  # 棋盘格小格的实际边长(米) 16.2mm = 0.0162m
    CAMERA_ID = 1  # 摄像头ID
    MAX_CAPTURE_IMAGES = 20  # 最大捕获图像数量

    # 创建标定器实例
    calibrator = CameraCalibrator(IMAGES_PATH, PATTERN_SIZE, SQUARE_SIZE)

    # 运行完整标定流程
    success = calibrator.run_full_calibration(CAMERA_ID, MAX_CAPTURE_IMAGES)

    if success:
        print("\n标定成功！可以使用保存的参数进行图像去畸变等操作。")
    else:
        print("\n标定失败，请检查图像质量和数量。")


if __name__ == "__main__":
    main()