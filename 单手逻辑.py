import cv2
import keyboard
from 骨架识别并转指令 import *
from 执行指令 import *
from 设置桌面背景色 import *
from base_data import *

if __name__ == "__main__":
    tk_cursor.update_position(-side_table_w, 0)
    # 使用
    init_take_photo_all_white=0
    if init_take_photo_all_white:#如果需要初始化
        from 初始化画面拉伸 import *
        from 初始化手指对齐 import *
        scatch_trans()
        circle_pos = cul_circle_xy_and_cam_xy(3, 3)
        kxmxkymy = cul_kxmxkymy(circle_pos)
        # set_white_desktop_background(color=(255, 255, 255))#设置纯白背景桌面，用来矫正
        # time.sleep(1)#等待相机稳定
        # ret, frame = cap.read()
        # frame=cv2.flip(cv2.flip(frame,0),1)
        # if double_eye:
        #     frame = frame[0:dpt_h, 0:dpt_w, :]
        #     frame = cv2.resize(frame,[dpt_h*2,dpt_h])
        #
        # src_pts, dst_pts, M_stretch = simple_trapezoid_transform(frame)  # 镜头不变的话，这个只需要运行一次,src_pts可以一直用
        # cv2.imwrite('original_frame.jpg',frame)
        # frame=trans_img(frame,M_stretch)
        # cv2.imwrite('trans_frame.jpg',frame)
        # set_white_desktop_background(color=(0, 0, 0))
        # np.save('M_stretch.npy', M_stretch)
        # np.save('src_pts.npy', src_pts)
        # np.save('dst_pts.npy', dst_pts)
        # frame = trans_img(frame, M_stretch, w=cam_w, h=cam_h)  # 拉伸
    # else:# 镜头不变的话，这个只需要运行一次,src_pts可以一直用
    # M_stretch = np.load('M_stretch.npy')
    # src_pts = np.load('src_pts.npy')
    # dst_pts = np.load('dst_pts.npy')

    recognizer.M_stretch = M_stretch  # 更新变换矩阵
    # print('源角点和目标角点', src_pts, dst_pts, M_stretch)

    # if 0:
    #     # for y in [10, 1080 // 2, 1000,1500]:
    #     for y in [10, 1080 // 2,1500]:
    #         # for x in range(0,2560,20):
    #         # for x in range(0, 2880, 80):
    #         # for x in range(0, 2880+1920, 80):
    #         for x in range(0, 2880+2880, 80):
    #             # if y > 1600:
    #             #     y = int((y - table_h) / table_h * main_table_h + main_table_h)
    #             #     x = int(x / table_w * 1700)
    #             tk_cursor.draw_png('eraser', x, y)  # 在窗口内的(50,50)位置显示图片
    #             tk_cursor.draw_png('pan', x + 20, y)  # 在窗口内的(50,50)位置显示图片
    #             tk_cursor.draw_png('ruler', x + 40, y)  # 在窗口内的(50,50)位置显示图片
    #             tk_cursor.draw_png('rub', x + 60, y)  # 在窗口内的(50,50)位置显示图片
    #             tk_cursor.draw_png('keyboard', x + 80, y)  # 在窗口内的(50,50)位置显示图片
    #             print((x, y), (x, y))
    #             tk_cursor.draw_circle(x, y)
    #             # set_mouse_pos(x, y+1600)
    #             set_mouse_pos(x-2880, y)
    #             time.sleep(0.05)


    while cap.isOpened():
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or keyboard.is_pressed('esc'):  # ESC键
            print("ESC pressed, exiting...")
            break

        if now_cam == 'top':
            ret, frame = cap.read()
            # frame = frame[0:dpt_h, 0:dpt_w, :]
            # frame = cv2.flip(cv2.flip(frame, 0), 1)
            if need_dpt:
                if double_eye:
                    imgL=frame[:,:dpt_w,:]
                    imgR=frame[:,dpt_w:,:]
                    img1_rectified = cv2.remap(imgL, left_map1, left_map2, cv2.INTER_LINEAR)
                    img2_rectified = cv2.remap(imgR, right_map1, right_map2, cv2.INTER_LINEAR)
                    disparity = stereo.compute(img1_rectified, img2_rectified)#深度矩阵
                    disp = cv2.normalize(disparity, disparity, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX,
                                         dtype=cv2.CV_8U)# 归一化函数算法，生成深度图（灰度图）
                else:
                    dpt=get_dpt()
                    dpt=cv2.flip(cv2.flip(dpt, 1), 0)
                    recognizer.dpt = dpt  # 读取深度图

            frame = cv2.flip(cv2.flip(frame, 0), 1)
            if double_eye:
                frame = frame[0:dpt_h, 0:dpt_w, :]  # 左眼当主眼
                frame = cv2.resize(frame, [dpt_h * 2, dpt_h])

        else:
            ret, frame = cap_f.read()
            frame = cv2.flip(frame, 1)
        if not ret:
            break

        gesture, hand_type = recognizer.process_frame(frame)  # 处理帧
        order = recognizer.reco2order()
        # print(recognizer.M_stretch_frame.shape)

        if recognizer.need_action:#需要执行识别结果
            M_stretch_frame,ori_frame,now_cam = order_class.do_order(order, stretch_frame=recognizer.M_stretch_frame,ori_frame=recognizer.frame)
        else:
            M_stretch_frame = recognizer.M_stretch_frame
            ori_frame = recognizer.frame
        recognizer.update_cam(now_cam)#更新相机名称
        # 显示结果
        if show_pic:
            cv2.imshow('Gesture Recognition',ori_frame)
            cv2.imshow('M Stretch Frame', M_stretch_frame)
            if show_dpt_pic and need_dpt:
                if not double_eye:
                    cv2.imshow('Dpt', recognizer.dpt_show)
                else:
                    cv2.imshow('Dpt', disp)

    cap.release()
    cv2.destroyAllWindows()
