import cv2
import numpy as np
import json
A4_w, A4_h = 297, 280  # mm


def simple_trapezoid_transform(img):
    h, w = img.shape[:2]

    # 二值化
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

    # 寻找轮廓
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(contours, key=cv2.contourArea)

    # 找到四个顶点
    epsilon = 0.02 * cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, epsilon, True)

    # 确保是4个点
    if len(approx) != 4:
        # 使用凸包近似
        hull = cv2.convexHull(cnt)
        approx = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
        if len(approx) != 4:
            # 强制取4个点
            rect = cv2.minAreaRect(cnt)
            approx = cv2.boxPoints(rect)

    # 对点进行排序：左上、右上、右下、左下
    points = approx.reshape(-1, 2)

    # 简单排序：按y坐标分上下，再按x坐标分左右
    sorted_by_y = points[np.argsort(points[:, 1])]
    top = sorted_by_y[:2]
    bottom = sorted_by_y[2:]

    # 对顶部和底部分别按x坐标排序
    top = top[np.argsort(top[:, 0])]
    bottom = bottom[np.argsort(bottom[:, 0])]

    src_pts = np.float32([top[0], top[1], bottom[1], bottom[0]])
    dst_pts = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])  # 转变后图像目标大小

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    return src_pts,dst_pts,M

# def get_M(src_pts,dst_pts):
#     M = cv2.getPerspectiveTransform(src_pts, dst_pts)
#     return M

def trans_img(img,M_stretch,w=640,h=480):
    # 透视变换
    result = cv2.warpPerspective(img, M_stretch, (w, h))
    return result

# def trans_point(img,src_pts,dst_pts,w=640,h=480):
#     # 透视变换
#     M_stretch = cv2.getPerspectiveTransform(src_pts, dst_pts)
#     result = cv2.warpPerspective(img, M_stretch, (w, h))
#     return result


def transform_points(src_points, M_stretch):#输入np.linalg.inv(M_stretch)就可以反向变换回去
    src_points_homo = np.hstack([src_points, np.ones((src_points.shape[0], 1))])
    # 应用变换矩阵
    dst_points_homo = src_points_homo @ M_stretch.T

    # 转换为非齐次坐标
    dst_points = dst_points_homo[:, :2] / dst_points_homo[:, 2:]

    return dst_points



if __name__ == "__main__":
    # 使用
    if 1:
        dpt_w,dpt_h=640,480
        cap = cv2.VideoCapture(1)  # 俯视角
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, dpt_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, dpt_h)
        ret, frame = cap.read()
        cam_h, cam_w = frame.shape[:2]
    else:
        frame=cv2.imread("frame.jpg")
        cam_h, cam_w = 640,480
    src_pts, dst_pts,M_stretch = simple_trapezoid_transform(frame)#镜头不变的话，这个只需要运行一次,src_pts可以一直用

    cv2.imwrite("frame.jpg", frame)
    print(src_pts, dst_pts,M_stretch)
    result=trans_img(frame, M_stretch,w=cam_w,h=cam_h)#拉伸
    cv2.imwrite("result.jpg", result)

    src_points=np.array([[439, 185], [58,201],[16,165],[420, 182], [148, 247]])
    dst_points=transform_points(src_points, M_stretch)/np.array([640,480])
    print(dst_points)
