import cv2
import numpy as np
from 边缘获取中心位置 import *

from base_data import *

if need_dpt:
    from 深度图读取 import *


class GestureRecognizer:
    def __init__(self, mode_type, M_stretch):
        """初始化手势识别器"""
        # 初始化MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        # 手势识别参数
        self.gesture_history = {'Left': deque(maxlen=histroy_time), 'Right': deque(maxlen=histroy_time)}
        # 手势历史记录,超出10的部分会自动pop
        self.current_gesture = {'Left': HandGesture.NO_HAND, 'Right': HandGesture.NO_HAND}  # 最终结果，经过积累后的手势
        self.gesture_count = {'Left': 0, 'Right': 0}  # 计数，只有到一定的数量后才会改变手势
        self.gesture = {'Left': HandGesture.NO_HAND, 'Right': HandGesture.NO_HAND}  # 记录临时手势（用来积累）
        self.old_landmarks_list = {'Left': np.zeros([21, 2]), 'Right': np.zeros([21, 2])}  # 旧的手坐标

        # self.old_landmarks = np.zeros([42, 1])
        # 关键点索引（MediaPipe标准21点模型）
        # self.LANDMARK_INDEX = {
        #     'WRIST': 0,
        #     'THUMB_CMC': 1,  # 大拇指掌根
        #     'THUMB_MCP': 2,  # 大拇指第一关节
        #     'THUMB_IP': 3,  # 大拇指第二关节
        #     'THUMB_TIP': 4,  # 大拇指指尖
        #     'INDEX_FINGER_MCP': 5,  # 食指掌根
        #     'INDEX_FINGER_PIP': 6,  # 食指第一关节
        #     'INDEX_FINGER_DIP': 7,  # 食指第二关节
        #     'INDEX_FINGER_TIP': 8,  # 食指指尖
        #     'MIDDLE_FINGER_MCP': 9,  # 中指掌根
        #     'MIDDLE_FINGER_PIP': 10,  # 中指第一关节
        #     'MIDDLE_FINGER_DIP': 11,  # 中指第二关节
        #     'MIDDLE_FINGER_TIP': 12,  # 中指指尖
        #     'RING_FINGER_MCP': 13,  # 无名指掌根
        #     'RING_FINGER_PIP': 14,  # 无名指第一关节
        #     'RING_FINGER_DIP': 15,  # 无名指第二关节
        #     'RING_FINGER_TIP': 16,  # 无名指指尖
        #     'PINKY_MCP': 17,  # 小指掌根
        #     'PINKY_PIP': 18,  # 小指第一关节
        #     'PINKY_DIP': 19,  # 小指第二关节
        #     'PINKY_TIP': 20  # 小指指尖
        # }
        # if now_cam == 'top':
        #     # self.table_size = table_size
        #     self.move2next_table = move2next_table
        # else:
        #     # self.table_size = main_table_size
        #     self.move2next_table = np.array([0, 0])  # 不需要向下移动
        # self.move2next_table=move2next_table
        self.now_cam = now_cam
        self.two_hands_too_close = 0  # 判断两只手是否太近了
        self.frame = frame
        self.M_stretch = M_stretch
        if 0: self.M_stretch_inv = np.linalg.inv(M_stretch)  # 反变换，能够将白框上的点反向变换回原来的原图，
        self.state = {'Left': deepcopy(mode_type), 'Right': deepcopy(mode_type)}
        self.need_action = need_action
        self.hand_change_action = False
        # self.table_size = main_table_size


        if need_dpt:
            self.sum_mask_point = {'Left': dpt_read_range ** 2 * 4, 'Right': dpt_read_range ** 2 * 4}
            self.dpt_value = {'Left': dpt_gate - 1, 'Right': dpt_gate - 1}
            self.have_dpt = False
            self.old_dpt_value = 0
            self.dpt = get_dpt()
            self.dpt_show = self.dpt
            self.dpt_normalized = cv2.normalize(self.dpt, None, 0, 255, cv2.NORM_MINMAX)
            self.TIP_dpt_f_list = {'Left': [100, 100], 'Right': [100, 100]}
            self.TIP_range_list = {'Left': [100, 100, 100, 100], 'Right': [100, 100, 100, 100]}

    def update_cam(self, now_cam):
        if self.now_cam != now_cam:
            # if now_cam == 'top':
            #     self.table_size = side_table_size
            #     # self.move2next_table = move2next_table
            # else:
            #     self.table_size = main_table_size
                # self.move2next_table = np.array([0, 0])  # 不需要向下移动
            # self.table_size=main_table_size
            self.now_cam = now_cam

    def v2v_angle(self, v1, v2):
        if len(v1.shape) == 1:
            dot_products = dot(v1, v2)
            norms_v1 = linalg.norm(v1)
            norms_v2 = linalg.norm(v2)
        else:
            dot_products = np.sum(v1 * v2, axis=1)  # 批量模长: sqrt(sum(v^2, axis=1))
            norms_v1 = linalg.norm(v1, axis=1)
            norms_v2 = linalg.norm(v2, axis=1)

        cos_angles = dot_products / (norms_v1 * norms_v2 + 1e-9)  # 计算余弦值
        cos_angles = clip(cos_angles, -1.0, 1.0)  # 裁剪到有效范围
        angles = degrees(arccos(cos_angles))  # 计算夹角
        return angles

    def is_finger_straight_angle(self, TIP_array, PIP_array, MIP_array):
        v1 = TIP_array - PIP_array
        v2 = MIP_array - PIP_array
        angles = self.v2v_angle(v1, v2)
        return angles

    def process_frame(self, frame):
        self.frame = frame
        if self.now_cam=='top':
            if double_eye:
                self.M_stretch_frame = trans_img(frame, self.M_stretch, w=dpt_h*2, h=dpt_h)#拉伸
            else:
                self.M_stretch_frame = trans_img(frame, self.M_stretch, w=dpt_w, h=dpt_h)  # 拉伸
        else:
            self.M_stretch_frame=frame#前摄不需要拉伸
        """处理一帧图像"""

        if double_eye:
            image_rgb = cv2.cvtColor(self.M_stretch_frame , cv2.COLOR_BGR2RGB)# 转换颜色空间
        else:
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # 转换颜色空间
        image_rgb.flags.writeable = False
        image_rgb = image_rgb.astype(np.uint8)
        results = self.hands.process(image_rgb)# 手部检测

        landmarks_list = None
        self.hand_type = 'None'
        hand_num_count = 0
        if results.multi_hand_landmarks:  # 如果有手
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                hand_num_count += 1
                no_draw = False

                # 提取关键点坐标
                landmarks = []
                for lm in hand_landmarks.landmark:
                    x, y = lm.x, lm.y
                    landmarks.append((x, y))
                landmarks = np.array(landmarks)
                # 获取手部类型（左手/右手）
                # hand_type_reco = handedness.classification[0].label#这个获取的是反的（镜头旋转导致的，而且不稳定，手弯曲容易识别反）
                if landmarks[1][0] - landmarks[0][0] > 0:  # 中指根部和手腕判断
                    hand_type_reco = 'Left'
                else:
                    hand_type_reco = 'Right'

                if landmarks_list is None:  # 之前没手，说明这个是第一只手
                    landmarks_list = landmarks
                    self.hand_type = hand_type_reco
                else:  # 第二只手
                    self.two_hands_too_close = linalg.norm(landmarks_list[2] - landmarks_list[0])
                    if np.abs(
                            np.mean(landmarks_list - landmarks)) > self.two_hands_too_close:  # 两只手相距不能太近，否则认为是识别错误，重叠了
                        self.hand_type = 'Both'
                        if hand_type_reco == 'Left':
                            landmarks_list = np.vstack([landmarks_list, landmarks])
                        else:
                            landmarks_list = np.vstack([landmarks, landmarks_list])
                    else:
                        no_draw = True  # 重叠的那个手就不画骨骼点了
                if not no_draw:
                    # 绘制手部关键点和连接线
                    self.mp_drawing.draw_landmarks(
                        self.frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing_styles.get_default_hand_landmarks_style(),
                        self.mp_drawing_styles.get_default_hand_connections_style()
                    )
                if hand_num_count == 2:  # 只检测两只手
                    break

        # 手势识别
        self.gesture = {'Left': HandGesture.NO_HAND, 'Right': HandGesture.NO_HAND}
        self.TIP_dpt_f_list = {'Left': [100, 100], 'Right': [100, 100]}
        self.TIP_range_list = {'Left': [100, 100, 100, 100], 'Right': [100, 100, 100, 100]}
        if self.hand_type != 'None':
            # print('拉伸前',landmarks_list[4])

            landmarks_list = transform_points(landmarks_list * cam_size, self.M_stretch) / cam_size
            # ll4 = transform_points(landmarks_list [4]* cam_size, self.M_stretch) / cam_size
            # ll4 = transform_points([1000,600], self.M_stretch) / cam_size
            # print('拉伸后', landmarks_list[4])
            # 将手指坐标变为640*480后拉伸位置，最后再映射到新幕布上的0~1坐标
            if self.hand_type == 'Both':  # 双手
                self.gesture['Right'] = self.recognize_gesture(landmarks_list[:hand_point_num], 'Right',
                                                               hand_num=2)  # 右手放在第一位
                landmarks_list[:hand_point_num] = smooth_landmark * landmarks_list[:hand_point_num] + (
                        1 - smooth_landmark) * self.old_landmarks_list['Right']
                self.old_landmarks_list['Right'] = landmarks_list[:hand_point_num]

                self.gesture['Left'] = self.recognize_gesture(landmarks_list[hand_point_num:], 'Left',
                                                              hand_num=2)  # 左手放在第二位
                landmarks_list[hand_point_num:] = smooth_landmark * landmarks_list[hand_point_num:] + (
                        1 - smooth_landmark) * self.old_landmarks_list['Left']
                self.old_landmarks_list['Left'] = landmarks_list[hand_point_num:]
            else:  # 单手
                self.gesture[self.hand_type] = self.recognize_gesture(landmarks_list, self.hand_type, hand_num=1)
                landmarks_list = smooth_landmark * landmarks_list + (
                        1 - smooth_landmark) * self.old_landmarks_list[self.hand_type]
                self.old_landmarks_list[self.hand_type] = landmarks_list
        else:
            self.old_landmarks_list[self.hand_type] = np.zeros([21, 2])  # 没手，清空旧手坐标
        self.have_dpt = False
        # 更新手势历史
        for ha in ['Left', 'Right']:
            self.gesture_history[ha].append(self.gesture[ha])
            # 确定最终手势（需要连续多帧相同）
            if len(self.gesture_history[ha]) >= histroy_time:
                most_common = max(set(self.gesture_history[ha]), key=self.gesture_history[ha].count)
                if most_common != self.current_gesture[ha]:
                    self.current_gesture[ha] = most_common
                    self.gesture_count[ha] = 0  # 开始改变
                else:
                    self.gesture_count[ha] += 1  # 该动作类型+1
            # 在图像上显示手势
            gesture_text = f"Gesture: {self.current_gesture[ha].name}"
            self.state[ha]['mode'] = self.current_gesture[ha].name
            if self.state[ha]['mode'] != 'NO_HAND':
                self.state[ha]['enable'] = True
                self.state[ha]['old_mode'] = self.state[ha]['mode']
            else:
                self.state[ha]['enable'] = False
            if show_pic:
                cv2.putText(self.frame, gesture_text, (10, 30) if ha == 'Left' else (250, 400),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0, 255, 0), 2)
        return self.current_gesture, self.hand_type

    def recognize_gesture(self, landmarks, hand_type, hand_num=1):
        TIP_xy = landmarks[8]  # 鼠标位置，也是食指尖
        MCP_xy = landmarks[5]
        WRIST_xy = landmarks[0]
        THUMB_xy = landmarks[4]
        """识别手势（按从难到易的顺序）"""
        TIP_array = landmarks[range(8, 21, 4)]  # 所有指尖
        PIP_array = landmarks[range(6, 21, 4)]  # 所有中间
        MIP_array = landmarks[range(5, 21, 4)]  # 所有末端
        WRIST_array = np.empty((4, 2))
        WRIST_array[:] = WRIST_xy
        fingers_angle = self.is_finger_straight_angle(TIP_array, PIP_array, MIP_array)
        hand_angle_straight = np.linalg.norm(MIP_array - WRIST_array, axis=1) * 1.3 < np.linalg.norm(
            TIP_array - WRIST_array, axis=1)  # 指尖距离足够远,就算做手掌伸直

        fingers_straight = fingers_angle > 120  # 大于120认为是伸直
        figners_bent = fingers_angle < 110  # 是否合拢
        # print(linalg.norm(MCP_xy - landmarks[17]) / linalg.norm(MCP_xy - WRIST_xy))
        side_fist = linalg.norm(MCP_xy - landmarks[17]) / linalg.norm(
            MCP_xy - WRIST_xy) < 0.3  # 手掌是否侧过来，如果比例太小可以认为手已经完全侧过来了
        # self.state[hand_type]['tip_xy'] = (TIP_xy * cam_size).astype(int)  # cv2窗口，不需要向下移动
        # self.state[hand_type]['tip_xy'] = (TIP_xy * self.table_size).astype(int)
        # self.state[hand_type]['thumb_xy'] = (THUMB_xy * self.table_size).astype(int)
        # self.state[hand_type]['wrist_xy'] = (WRIST_xy * self.table_size).astype(int)
        # self.state[hand_type]['tip_xy'] = TIP_xy
        self.state[hand_type]['tip_xy'] = TIP_xy
        self.state[hand_type]['mcp_xy'] = MCP_xy
        self.state[hand_type]['thumb_xy'] = THUMB_xy
        self.state[hand_type]['wrist_xy'] = WRIST_xy
        # print('THUMB_xy',hand_type,THUMB_xy)

        if not side_fist:  # 不是侧面，正面
            # 手枪手势（最难识别）- 食指和大拇指呈90度左右
            if fingers_straight[0] and figners_bent[1:].all():
                index_line = TIP_xy - MCP_xy
                thumb_line = THUMB_xy - landmarks[3]
                if 70 < self.v2v_angle(index_line, np.array([0, 1])) < 120:  # 平行于相机
                    index_thumb = self.v2v_angle(index_line, thumb_line)
                    if 70 < index_thumb < 110:  # 两指直角，待机状态
                        return HandGesture.PISTOL
                    elif index_thumb <= 70:
                        return HandGesture.PISTOL_OVER  # 拍完了

            # 食指中指并拢（较难）
            # thumb_out = linalg.norm(landmarks[3] - MCP_xy) > linalg.norm(landmarks[9] - MCP_xy)  # 大拇指伸出去了，大拇指和食指根部距离，比食指根部和中指远（只能正面用）
            thumb_out = self.is_finger_straight_angle(THUMB_xy, landmarks[2], MCP_xy) > 70
            # 并拢：距离小于手指长度的20%，且两个手指都伸直
            if not thumb_out and fingers_straight[0] and fingers_straight[1] and figners_bent[2] and figners_bent[3]:
                if self.is_finger_straight_angle(TIP_xy, MCP_xy, landmarks[12]) < 15:
                    return HandGesture.TWO_FINGERS
                else:
                    return HandGesture.TWO_FINGERS_SPLIT

            # 大拇指横向划动
            if thumb_out and figners_bent.all():  # 大拇指张开，和手骨背后平行
                # if self.is_finger_straight_angle(THUMB_xy, landmarks[3], landmarks[17]) >160 and figners_bent.all():
                return HandGesture.GOOD

            # 合拢成拳（中等）
            # 检查所有手指是否弯曲
            if figners_bent.all():
                return HandGesture.HAND_CLOSED  # 全部合上

            # 五指张开（中等）
            if fingers_straight.all():  # 全是true，全伸直了
                return HandGesture.HAND_OPEN

            # 食指点击（较易）- 食指伸直，其他手指弯曲
            if fingers_straight[0] and (figners_bent[1:]).all() and self.now_cam == 'top' and need_dpt:  # 不是俯视角相机，没有深度
                TIP_dpt = (TIP_xy * dpt_size).astype(int)
                TIP_dpt = np.array([np.clip(TIP_dpt[0], dpt_read_range, dpt_w - 1 - dpt_read_range),
                                    np.clip(TIP_dpt[1], dpt_read_range, dpt_h - 1 - dpt_read_range)])  # 防止超出范围
                TIP_range = [TIP_dpt[1] - dpt_read_range, TIP_dpt[1] + dpt_read_range, TIP_dpt[0] - dpt_read_range,
                             TIP_dpt[0] + dpt_read_range]
                if not self.have_dpt:  # 左右手都有的时候，只需要获取一次
                    if 1:
                        self.dpt = cv2.warpAffine(self.dpt, M_move, dpt_size)  # 应用仿射变换，平移深度图
                    self.dpt = trans_img(self.dpt, self.M_stretch, w=dpt_w, h=dpt_h)  # 拉伸深度图，使得手势点能够直接取到深度点
                    if 1:
                        self.dpt = convolution_interpolation_vectorized(self.dpt)  # 卷积0点插值
                        self.dpt = cv2.dilate(self.dpt, kernel, iterations=2)  # 腐蚀膨胀去除噪声
                        self.dpt = cv2.erode(self.dpt, kernel, iterations=1)
                dpt_reco_range = self.dpt[TIP_range[0]:TIP_range[1], TIP_range[2]:TIP_range[3]]  # 取出识别区域
                if 0:
                    dpt_reco_range = convolution_interpolation_vectorized(dpt_reco_range)  # 卷积0点插值
                    dpt_reco_range = cv2.dilate(dpt_reco_range, kernel, iterations=3)  # 腐蚀膨胀去除噪声
                    dpt_reco_range = cv2.erode(dpt_reco_range, kernel, iterations=2)
                self.dpt[TIP_range[0]:TIP_range[1], TIP_range[2]:TIP_range[3]] = dpt_reco_range  # 将去噪后的部分加入原来的图像

                self.TIP_range_list[hand_type] = TIP_range
                if 0:
                    if (hand_num == 2 and self.have_dpt) or hand_num == 1 or (
                            self.gesture['Right'].name.split('_')[0] != 'POINT'):
                        self.dpt_normalized = cv2.normalize(self.dpt, None, 0, 255, cv2.NORM_MINMAX)
                        self.dpt_show = self.dpt_normalized.astype(
                            np.uint8)  # 要显示的深度图，由于opencv限制，只能显示归一化后的深度图（0-255），不是真正的深度数值
                    dpt_reco_range_hand = (dpt_reco_range > hand_dpt_gate).astype(np.uint8)  # 识别区域判断深浅(获取手部轮廓)
                    dpt_reco_range_hand = cv2.normalize(dpt_reco_range_hand, None, 0, 255, cv2.NORM_MINMAX)  # 归一化
                    xyf = find_fingertip_from_mask(dpt_reco_range_hand)  # 找出手指尖轮廓最尖端
                    if xyf is not None:
                        xf, yf = xyf
                    else:  # 没找到手指尖端，只能用旧的了
                        xf, yf = TIP_dpt

                    TIP_dpt_f = [TIP_dpt[0] + xf - dpt_read_range, TIP_dpt[1] + yf - dpt_read_range + 20]  # 计算原来的位置
                    if hand_type == "Left":
                        TIP_dpt_f[0] -= 20
                    else:
                        TIP_dpt_f[0] += 20

                    self.TIP_dpt_f_list[hand_type] = TIP_dpt_f

                    if show_dpt_pic:
                        if hand_num == 2:  # 双手，要记得把旧的也画了
                            for TIP_dpt_f, TIP_range in zip(self.TIP_dpt_f_list.values(), self.TIP_range_list.values()):
                                cv2.circle(self.dpt_show, TIP_dpt_f, dpt_read_range, 1, 2)  # 识别区域圈圈（实际识别区是方形的）
                                cv2.rectangle(self.dpt_show, (TIP_range[2], TIP_range[0]), (TIP_range[3], TIP_range[1]),
                                              1,
                                              2)  # 识别区域圈圈（实际识别区是方形的）
                        else:
                            cv2.circle(self.dpt_show, TIP_dpt_f, dpt_read_range, 1, 2)  # 识别区域圈圈（实际识别区是方形的）
                            cv2.rectangle(self.dpt_show, (TIP_range[2], TIP_range[0]), (TIP_range[3], TIP_range[1]), 1,
                                          2)  # 识别区域圈圈（实际识别区是方形的）
                else:
                    if (hand_num == 2 and self.have_dpt) or hand_num == 1 or (
                            self.gesture['Right'].name.split('_')[0] != 'POINT'):

                        if show_dpt_pic:
                            if 1:
                                dpt_normalize = (self.dpt < hand_dpt_gate).astype(np.uint8)
                            else:
                                dpt_normalize = self.dpt
                            self.dpt_normalized = cv2.normalize(dpt_normalize, None, 0, 255, cv2.NORM_MINMAX)
                            self.dpt_show = self.dpt_normalized.astype(np.uint8)
                        # 要显示的深度图，由于opencv限制，只能显示归一化后的深度图（0-255），不是真正的深度数值
                    dpt_reco_range_hand = (dpt_reco_range < hand_dpt_gate).astype(np.uint8)
                    # 识别区域判断深浅(获取手部轮廓，比某个深度浅的话就认为是手部)
                    if show_dpt_pic:
                        if hand_num == 2:  # 双手，要记得把旧的也画了
                            for TIP_range in self.TIP_range_list.values():  # 识别区域圈圈（实际识别区是方形的）
                                cv2.rectangle(self.dpt_show, (TIP_range[2], TIP_range[0]), (TIP_range[3], TIP_range[1]),
                                              1, 2)
                        else:
                            cv2.rectangle(self.dpt_show, (TIP_range[2], TIP_range[0]), (TIP_range[3], TIP_range[1]), 1,
                                          2)
                self.have_dpt = True  # 左右手都有的时候，只需要获取一次
                sum_mask_point = np.sum(dpt_reco_range_hand)
                sum_hand_point = np.sum(dpt_reco_range * dpt_reco_range_hand)

                if sum_mask_point < 1:  # 说明mask为0，没手的mask点，可以调整手部深度阈值，这里就使用旧的mask手部，否则除0错误
                    sum_mask_point = self.sum_mask_point[hand_type]  # 用老的
                else:
                    self.sum_mask_point[hand_type] = sum_mask_point  # 更新
                dpt_value = sum_hand_point / sum_mask_point

                if dpt_value < 510:
                    dpt_value = self.dpt_value[hand_type]  # 非法的数值，用旧的
                else:
                    self.dpt_value[hand_type] = dpt_value  # 合法的，记录一下
                # print(hand_type, sum_mask_point, dpt_value)
                if dpt_value > dpt_gate:  # 深度点足够多
                    return HandGesture.POINT_DOWN
                else:
                    return HandGesture.POINT_UP

        else:  # 侧面
            # print('侧面')
            # 暂停执行，T型手势（交叉手,除了手指并拢，还要求）
            # print(hand_angle_straight,hand_angle_bent,fingers_straight)
            if hand_angle_straight.all() and fingers_straight.all():  # 全伸直了
                return HandGesture.THAND

            # 食指大拇指捏起
            # 捏起：距离小且角度小
            if self.is_finger_straight_angle(TIP_xy, MCP_xy, WRIST_xy) > 160:  # 食指伸直
                # 中指捏在一起
                if np.linalg.norm(landmarks[12] - THUMB_xy) < np.linalg.norm(landmarks[12] - landmarks[11]):
                    # self.is_finger_straight_angle(landmarks[12], landmarks[9], THUMB_xy) <= 30:
                    return HandGesture.PINCHR
                else:
                    return HandGesture.PINCHR_OUT

            else:
                if np.linalg.norm(TIP_xy - THUMB_xy) < np.linalg.norm(TIP_xy - landmarks[7]):
                    # if self.is_finger_straight_angle(TIP_xy, MCP_xy, THUMB_xy) <= 30:  # 食指拇指尖端捏在一起
                    return HandGesture.PINCH
                else:
                    return HandGesture.PINCH_OUT

        return HandGesture.UNKNOWN  # 啥都没检测出来

    def reco2order(self):
        cv2.putText(self.frame, f'Action:{self.need_action}', (10, 400),cv2.FONT_HERSHEY_SIMPLEX,1, (0, 255, 0), 2)
        if self.hand_type == 'None':
            return []
        order = []
        right_hand = self.state['Right']
        left_hand = self.state['Left']
        one_hand = True
        if right_hand['enable']:
            single_hand = right_hand  # 双手的话，默认右手
        else:
            single_hand = left_hand
        if self.hand_type == 'Both':
            left_split_mode = left_hand['mode'].split('_')[0]
            right_split_mode = right_hand['mode'].split('_')[0]
            if right_split_mode == left_split_mode:  # 双手相同
                if left_split_mode == 'THAND':
                    if linalg.norm(right_hand['mcp_xy'] - left_hand['tip_xy']) < self.two_hands_too_close*2.7  \
                            or linalg.norm(
                        right_hand['tip_xy'] - left_hand['mcp_xy']) < self.two_hands_too_close*2.7 :  # 足够近
                        if not self.hand_change_action:
                            self.need_action = 1 - self.need_action  # 反转
                            self.hand_change_action = True
                            print('反转命令是否执行状态，现在的状态是',self.need_action)
                    else:
                        self.hand_change_action = False
                elif left_split_mode == 'PISTOL':  # 相同的动作，要么拍照，要么是缩放窗口
                    xy_array = np.vstack([right_hand['mcp_xy'], left_hand['mcp_xy']])
                    xymaxmin = np.hstack([np.max(xy_array, axis=0) + np.array([-0.05, -0.15]),  # 右下角
                                          np.min(xy_array, axis=0) + np.array([0.05, 0.15])])  # 左上角 xmax,ymax,xmin,ymin
                    # xymaxmin_table = (xymaxmin.reshape(2, 2) / cam_size * self.table_size + move2next_table).astype(int)  # 拍照只能在副屏幕，所以一定要+move2next_table
                    # xymaxmin_table = (xymaxmin.reshape(2, 2) / cam_size * self.table_size).astype(int)
                    # xymaxmin_table = xymaxmin.reshape(2, 2) / cam_size
                    # xymaxmin_table = xymaxmin_table.flatten()
                    if left_hand['mode'] == right_hand['mode'] == 'PISTOL_OVER':  # 如果是都拍照结束
                        order.append(['photo', xymaxmin])  # 可以拍了
                    else:
                        order.append(['ready_photo', xymaxmin])  # 还有一只手没放下，不能拍
                    one_hand = False
                elif left_split_mode == 'PINCH':
                    xy_array = np.vstack([right_hand['thumb_xy'], left_hand['thumb_xy']])
                    # print('xy_array',xy_array)
                    xymaxmin = np.hstack([np.max(xy_array, axis=0) ,
                                          np.min(xy_array, axis=0)])  # xmax,ymax,xmin,ymin
                    # xymaxmin_table = xymaxmin / cam_size * table_size + move2next_table
                    # xy_array_table = (xy_array).astype(int)  # 可以在主屏幕上缩放，也能在副屏幕上缩放，因此要加上平移
                    # print('PINCH',xy_array_table)
                    # xy_array_table = xy_array_table.flatten()
                    if left_hand['mode'] == right_hand['mode'] == 'PINCH':  # 放开，先不捏
                        order.append(['resize', xymaxmin,right_hand['thumb_xy']])  # 可以改变窗口大小了
                    else:
                        order.append(['ready_resize', xymaxmin,right_hand['thumb_xy']])  # 准备改变大小,还有一个手没合起来
                    one_hand = False

        # 两个手不同，那就默认取右手的动作进行单手识别
        if one_hand:
            # print('single_hand',single_hand)
            # single_hand['wrist_xy'] = single_hand['wrist_xy'] + self.move2next_table  # 如果是top相机，那么鼠标之类的要跨页
            # single_hand['tip_xy'] = single_hand['tip_xy'] + self.move2next_table  # 如果是top相机，那么鼠标之类的要跨页
            # single_hand['thumb_xy'] = single_hand['thumb_xy'] + self.move2next_table  # 如果是top相机，那么鼠标之类的要跨页
            if single_hand['mode'] == 'HAND_OPEN':
                order.append(['ready_grasp', single_hand['wrist_xy'], single_hand['thumb_xy']])
            elif single_hand['mode'] == 'HAND_CLOSED':  # 之前是张开的，现在变成合拢了，
                order.append(['grasp', single_hand['wrist_xy'], single_hand['thumb_xy']])
            elif single_hand['mode'] == 'TWO_FINGERS':  # 两指滑动
                order.append(['roll', single_hand['wrist_xy']])
            elif single_hand['mode'] == 'TWO_FINGERS_SPLIT':  # 两指滑动
                order.append(['ready_roll', single_hand['wrist_xy']])
            elif single_hand['mode'] == 'POINT_DOWN':  # 点击
                order.append(['down_mouse', single_hand['tip_xy']])
            elif single_hand['mode'] == 'POINT_UP':  # 抬手
                order.append(['up_mouse', single_hand['tip_xy']])
            elif single_hand['mode'] == 'PINCH':  # 点击
                order.append(['down_mouse', single_hand['thumb_xy']])
            elif single_hand['mode'] == 'PINCH_OUT':  # 抬手
                order.append(['up_mouse', single_hand['thumb_xy']])
            elif single_hand['mode'] == 'PINCHR':  # 捏起(中指)
                order.append(['down_mouseR', single_hand['thumb_xy']])
            elif single_hand['mode'] == 'PINCHR_OUT':  # 放开(中指)
                order.append(['up_mouseR', single_hand['thumb_xy']])
            elif single_hand['mode'] == 'GOOD':  # 呼出工具箱（要判断方向）
                order.append(['tool', single_hand['wrist_xy']])

        if order == []:  # 没手
            order = [['None']]
        return order


M_stretch = np.array([[2.21067005e+00, -3.19965608e-01, -2.70079878e+02],
                      [3.39738467e-01, 2.34728248e+00, -3.50054015e+02],
                      [1.42181734e-19, -4.65633370e-19, 1.00000000e+00]])
recognizer = GestureRecognizer(mode_type, M_stretch)
# 使用示例
# if __name__ == "__main__":
#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret:
#             break
#         if need_dpt:
#             recognizer.dpt = get_dpt()  # 读取深度图
#         key = cv2.waitKey(1) & 0xFF
#         if key == 27:  # ESC键
#             print("ESC pressed, exiting...")
#             break
#         frame = cv2.flip(cv2.flip(frame, 1), 0)
#         # 处理帧
#         gesture, hand_type = recognizer.process_frame(frame)
#         recognizer.reco2order()
#         output_frame = recognizer.frame
#         # 显示结果
#         cv2.imshow('Gesture Recognition', output_frame)
#         cv2.imshow('Dpt', recognizer.dpt_show)
#     cap.release()
#     cv2.destroyAllWindows()
