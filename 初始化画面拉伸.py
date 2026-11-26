from base_data import *
from 设置桌面背景色 import *

def scatch_trans():
    cap = cv2.VideoCapture(1)  # 俯视角
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, dpt_w)
    # cap.set(cv2.CAP_PROP_FRAME_WIDTH, dpt_w*2)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, dpt_h)
    cap.set(cv2.CAP_PROP_FPS, 25)
    # cap.set(cv2.CAP_PROP_BRIGHTNESS, 130)  # 亮度 130
    # cap.set(cv2.CAP_PROP_CONTRAST, 32)  # 对比度 32
    cap.set(cv2.CAP_PROP_SATURATION, 64)  # 饱和度 64
    # cap.set(cv2.CAP_PROP_HUE, 0)  # 色调 0
    cap.set(cv2.CAP_PROP_BRIGHTNESS, 0.5)
    cap.set(cv2.CAP_PROP_CONTRAST, 0.8)
    # cap.set(cv2.CAP_PROP_AUTO_WB, 100)
    # cap.set(cv2.CAP_PROP_AUTO_WB, 60)
    # 自动曝光设置为“手动模式”或关闭，具体值因驱动而异
    # cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.033)  # 通常0.25表示手动模式，1.0表示自动模式
    cap.set(cv2.CAP_PROP_EXPOSURE, 3)  # 曝光 -4
    set_white_desktop_background(color=(255, 255, 255))  # 设置纯白背景桌面，用来矫正
    time.sleep(1)  # 等待相机稳定
    ret, frame = cap.read()

    frame = cv2.flip(cv2.flip(frame, 0), 1)
    if double_eye:
        frame = frame[0:dpt_h, 0:dpt_w, :]
        frame = cv2.resize(frame, [dpt_h * 2, dpt_h])

    src_pts, dst_pts, M_stretch = simple_trapezoid_transform(frame)  # 镜头不变的话，这个只需要运行一次,src_pts可以一直用
    cv2.imwrite('original_frame.jpg', frame)#原始图像
    frame = trans_img(frame, M_stretch)
    cv2.imwrite('trans_frame.jpg', frame)#拉伸后的图像
    set_white_desktop_background(color=(0, 0, 0))#变回黑色
    cv2.waitKey(0)
    np.save('M_stretch.npy', M_stretch)
    np.save('src_pts.npy', src_pts)
    np.save('dst_pts.npy', dst_pts)
    frame = trans_img(frame, M_stretch, w=cam_w, h=cam_h)  # 拉伸
    return frame



if __name__ == "__main__":
    scatch_trans()
    cv2.imshow('trans_frame',frame)
    cv2.waitKey(0)