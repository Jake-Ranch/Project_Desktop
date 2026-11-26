import cv2
from 额外透明桌面 import *
from 屏幕显示和鼠标控制函数 import *
from 音量和亮度控制 import *
import numpy as np
from numpy import linalg, clip, arccos, degrees, dot, arctan2
from Latex公式合成 import *
from 公式识别 import *
from 初始化手指对齐 import *

class ORDER():
    def __init__(self):
        self.windows = []
        self.now_window = []
        self.cross_over_time = time.time()
        self.hand_photo = self.have_window = self.have_roll = self.have_down = self.have_downR = self.have_cancel = self.have_tool = self.have_cross = self.cross_time_enough = self.have_pan_down = False  # 初始化
        self.have_down_time = time.time()
        self.down_count = 0
        self.now_tool = None  # 记录现在的工具，不呼出工具箱都是None,关闭工具箱后要返回None
        self.have_tool_xy = [100, 100]
        self.have_window_xy = [100, 100]
        self.have_roll_xy = [100, 100]
        self.now_cam = now_cam
        self.cross_time = time.time()
        self.cross_mode = ''
        self.old_long_push_xy = [100, 100]

        self.color_disk=False
    # def trans_tk_xy(self, x, y):
    #     # if y >= table_h:
    #     #     y = int((y - table_h) / table_h * main_table_h + main_table_h)
    #     #     x = int(x / table_w * 1700)
    #     return x, y

    def get_mouse_pianyi(self, x, y):
        if self.now_cam == 'top':
            x = int(x + pianyi[0])
            y = int(y + pianyi[1])
        return x, y

    def angle_between_vectors_2d(self, v1, v2, degree=True):
        """
        专用于二维向量的夹角计算
        可以返回0-360°的有向夹角
        """
        angle1 = arctan2(v1[1], v1[0])  # v1的角度
        angle2 = arctan2(v2[1], v2[0])  # v2的角度
        # 计算差值并归一化到[0, 2π)
        angle_diff = (angle1 - angle2) % (2 * pi)
        # if angle_diff < 0:
        #     angle_diff += 2 * pi
        if degree:
            return degrees(angle_diff)
        else:
            return angle_diff

    def angle_between_vectors(self, v1, v2, degree=True):  # 两个向量求余弦夹角（度）
        dot_product = dot(v1, v2)
        # 计算向量的模
        norm_v1 = linalg.norm(v1)
        norm_v2 = linalg.norm(v2)
        # 避免除零错误
        if norm_v1 == 0 or norm_v2 == 0:
            raise 0  # ValueError("向量不能为零向量")
        # 计算余弦值，并限制在[-1, 1]范围内（防止浮点误差）
        cos_theta = dot_product / (norm_v1 * norm_v2)
        cos_theta = clip(cos_theta, -1.0, 1.0)
        # 计算夹角
        angle_rad = arccos(cos_theta)
        if degree:
            return degrees(angle_rad)
        else:
            return angle_rad

    def do_order(self, order, stretch_frame, ori_frame):
        delta_time = time.time() - self.have_down_time
        long_push = False  # 长按
        for ord in order:
            ord_name = ord[0].split('_')
            if len(ord_name) >= 2:
                ord_type, ord_name = ord_name
            else:
                ord_name = ord_name[0]
            # 解析完毕
            if ord_name in four_xy_mode:#双手模式，有四个坐标
                ord_xy = ((fix_xy(ord[1].reshape(2, 2), kxmxkymy)* side_table_size).flatten()).astype(int)
                # ord_xy = ((ord[1].reshape(2, 2) * side_table_size).flatten()).astype(int)
            elif ord_name != 'None':
                ord_xy2kxky=fix_xy(ord[1],kxmxkymy)
                ord_xy = ((np.clip(ord_xy2kxky, -0.001, 0.999) * side_table_size).astype(int))
                ox, oy = map(int, ord_xy)
            # 分析是否能跨页
            if ord_name in allow_cross_window_order:  # 发现是允许跨屏幕的模式，给一个标志位，如果坐标为(x,0)持续一段时间，就可以跨屏幕
                cx, cy = ord[1]
                # cross_per=0.05
                cross_per = 0
                can_cross1 = can_cross2 = False
                if cy < cross_per and self.now_cam == 'top':  # 往上跨页
                    can_cross1 = True
                elif cy > (1 - cross_per) and self.now_cam == 'front':  # 往下跨页
                    can_cross2 = True
                else:
                    tk_cursor.draw_rect(3000, 0, 3010, 10, color='limegreen')  # 移除投影
                if can_cross1 or can_cross2:

                    tk_cursor.draw_rect(0, 10, side_table_w, 50, color='limegreen')  # 投影一个矩形
                    if not self.have_cross:
                        self.cross_time = time.time()
                        self.cross_mode = ord_name
                        self.have_cross = True
                    if time.time() - self.cross_time > 1:  # 时间够了
                        self.cross_time_enough = True  # 时间足够跨页了
                        if can_cross1:
                            self.now_cam = 'front'
                        elif can_cross2:
                            self.now_cam = 'top'
                        self.have_cross = False
            else:  # 不是跨页，不存储mode名字
                self.cross_mode = ''  # 没有可以跨越的模式
                self.have_cross = False  # 初始化
                self.cross_time_enough = False  # 初始化
            if self.cross_time_enough:  # 这段时间内处于换相机的间隙，要等待一段时间，并保持旧的ord_name直到换相机完成
                self.cross_over_time = time.time()  # 开始计时
                self.cross_time_enough = False  # 只能开始一次
            if time.time() - self.cross_over_time > 1:  # 时间到，不再保持旧mode，该咋样就咋样
                self.cross_time_enough = False  # 跨页完毕，不能再继续改变ord_name了
            else:
                ord_name = self.cross_mode  # 等一秒，观察是否还是原来的手势（其实这一秒干等就是，这一秒内ord_name始终是cross_mode）

            # 正式开始判断并执行
            if ord_name == 'photo':
                xmax, ymax, xmin, ymin = ((ord[1].reshape(2, 2) * cam_size).flatten()).astype(int)  # 用来在cv2上画画用的
                xmax_table, ymax_table, xmin_table, ymin_table = ord_xy  # 用来投影的方框
                if ord[0] == 'ready_photo':
                    cv2.rectangle(stretch_frame, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)  # 绿色边框矩形
                    tk_cursor.draw_rect(xmin_table, ymin_table, xmax_table, ymax_table, color='white',
                                        outline='limegreen', width=5)  # 投影一个矩形
                    self.hand_photo = False
                elif ord[0] == 'photo' and not self.hand_photo:
                    cv2.imwrite('shot.png', stretch_frame[ymin:ymax, xmin:xmax])
                    open_local_image('shot.png')
                    self.hand_photo = True  # 防止一直拍



            elif ord_name == 'resize':
                xmax, ymax, xmin, ymin = ord_xy
                x, y = int((xmax + xmin) / 2), int((ymax + ymin) / 2)  # 中点就是瞄准点
                mx, my = self.get_mouse_pianyi(x, y)
                if self.now_cam == 'top':
                    # x, y = fix_xy((x, y), kxmxkymy)
                    tk_cursor.draw_circle(x, y)

                set_mouse_pos(mx, my)  # 移动鼠标到想要的位置，重新开始滚动
                if ord[0] == 'ready_resize':
                    self.have_window = False
                elif ord[0] == 'resize':
                    if self.now_tool == 'ruler':
                        self.ruler_side_xy = (ord[2] * side_table_size).astype(int)  # 右手是尺子的右端
                        self.ruler_mid_xy = np.array([x, y])
                        r_x = np.linalg.norm(self.ruler_side_xy - self.ruler_mid_xy)
                        # print('r_x / side_table_w',r_x / side_table_w,r_x)
                        if r_x / side_table_w > 0.1:
                            rotate = self.angle_between_vectors_2d(self.ruler_side_xy - self.ruler_mid_xy,
                                                                   np.array([-1, 0]), degree=False)
                            tk_cursor.draw_ruler_by_line(x, y, r_x=r_x, r_y=100, rotate=rotate)
                        else:  # 小于屏幕的5%，不显示，认为是收起来了
                            # print('尺子太短')
                            tk_cursor.draw_ruler_by_line(-1000, 0, r_x=100, r_y=100, rotate=0)
                    else:
                        if not self.have_window:
                            _, self.windows = list_all_windows()
                            self.now_window = get_window_under_mouse(self.windows, mx, my)
                            self.have_window = True
                            self.have_window_xy = [self.now_window.left - xmin, self.now_window.top - ymin,
                                                   self.now_window.width - (xmax - xmin),
                                                   self.now_window.height - (ymax - ymin)]
                        move_window(self.now_window, int(self.have_window_xy[0] + xmin),
                                    int(ymin + self.have_window_xy[1]))
                        resize_window(self.now_window, int(self.have_window_xy[2] + (xmax - xmin)),
                                      int(self.have_window_xy[3] + (ymax - ymin)), delta=False)


            elif ord_name == 'grasp':
                x, y = ox, oy
                if self.now_tool == 'pan' and not self.color_disk:#切换色盘
                    tk_cursor.draw_color_palette(x, y, 500)
                    self.color_disk=True
                mx, my = self.get_mouse_pianyi(x, y)
                tk_cursor.draw_circle(x, y)
                if ord[0] == 'ready_grasp':
                    if self.now_tool == 'pan':#切换色盘
                        # 根据大拇指和手腕计算角度
                        angle=self.angle_between_vectors(ord[1]-ord[2],np.array([0,1]))
                        color = tk_cursor.select_color_by_angle(angle)
                        tk_cursor.brush_color=color
                        # print(f"角度 {angle}° -> 颜色 {color}")
                    else:
                        if self.have_window:  # 之前是有窗口的
                            # print('之前有窗口！！',x,y,self.now_window.title)
                            if discard_area[0][0] < x < discard_area[1][0] and discard_area[0][1] < y < discard_area[1][
                                1]:
                                # 到达丢弃位置
                                self.now_window.close()  # 删掉这个窗口
                        self.have_window = False
                        set_mouse_pos(mx, my)

                elif ord[0] == 'grasp':
                    if not self.have_window:
                        _, self.windows = list_all_windows()
                        self.now_window = get_window_under_mouse(self.windows, mx, my)
                        if self.now_window is not None:  # 鼠标下有窗口的话（是None代表鼠标下是桌面，啥都没有）
                            self.have_window = True
                            print('now_window是', (x, y), self.get_mouse_pianyi(x, y), self.now_window,
                                  self.now_window.title)
                            self.have_window_xy = [self.now_window.left - mx, self.now_window.top - my]
                    if self.have_window:
                        move_window(self.now_window, int(self.have_window_xy[0] + mx), int(my + self.have_window_xy[1]))
                    if discard_area[0][0] < mx < discard_area[1][0] and discard_area[0][1] < my < discard_area[1][1]:
                        # 到达丢弃位置，疑似要丢东西
                        tk_cursor.draw_png('rub', discard_area[0][0], discard_area[0][1])  # 垃圾桶贴图（平时要去掉）
                    else:
                        tk_cursor.move_out_png('rub')  # 垃圾桶贴图（平时要去掉）

            elif ord_name == 'roll':
                ord_xy = ord[1]  # 滚轮比较特殊，需要计算，不能map
                if ord[0] == 'roll':  # 双指分开，准备识别
                    if not self.have_roll:  # 第一次滚动，要先记录下初始鼠标点
                        self.have_roll_xy = ord_xy
                        self.have_roll = True
                    ultra_fast_scroll(int((self.have_roll_xy - ord_xy)[1]), num=10)  # 滚动滚轮
                    self.have_roll_xy = ord_xy
                elif ord[0] == 'ready_roll':
                    self.have_roll = False
                    mx, my = self.get_mouse_pianyi(ox, oy)
                    set_mouse_pos(mx, my)  # 移动鼠标到想要的位置，重新开始滚动

            elif ord_name == 'mouseR':  # 点击右键，直接单点，右键没有双击
                # print('右键？？？？')
                x, y = ox, oy
                if ord[0] == 'down_mouseR':
                    if not self.have_downR:
                        mouse_down(x, y, 'R')
                        mouse_up(x, y, 'R')
                        self.have_downR = True
                elif ord[0] == 'up_mouseR':
                    self.have_downR = False  #
                    mx, my = self.get_mouse_pianyi(ox, oy)
                    set_mouse_pos(mx, my)

            elif ord_name == 'mouse':  # 点击
                x, y = ox, oy
                # mx, my = self.get_mouse_pianyi(ox, oy)
                # print((x, y), (mx, my), '????????????', side_table_size)
                if ord[0] == 'down_mouse':
                    if not self.have_down:
                        self.have_down = True
                        if self.down_count == 0:
                            self.have_down_time = time.time()
                            delta_time = time.time() - self.have_down_time
                    if delta_time > 2 * click_time and self.down_count == 0:  # 长按
                        if self.now_tool is not None:  # 有工具选择，
                            # (由于手抖，下笔时需要强力消抖)
                            if not self.have_pan_down:  # 第一次下笔
                                self.have_pan_down = True
                                self.old_long_push_xy = [x, y]
                                if self.now_tool == 'pan':
                                    tk_cursor.start_drawing(x, y)
                            x = 0.7 * x + 0.3 * self.old_long_push_xy[0]
                            y = 0.7 * y + 0.3 * self.old_long_push_xy[1]
                            self.old_long_push_xy = [x, y]
                            if self.now_tool == 'pan':
                                long_push = True  # 开始长按
                                # 画笔模式
                                tk_cursor.draw_to(x, y)
                                tk_cursor.draw_png('single_pan', x, y - 30)
                                time.sleep(0.01)
                            elif self.now_tool == 'eraser':
                                tk_cursor.erase_at(x, y)
                                tk_cursor.draw_png('single_eraser', x - 20, y - 20)
                                time.sleep(0.05)
                            else:  # 选的工具不是这两个
                                # x, y = fix_xy((x, y), kxmxkymy)
                                tk_cursor.draw_circle(x, y)
                        else:
                            mouse_down(x, y, 'L')
                            mx, my = self.get_mouse_pianyi(ox, oy)
                            # x, y = fix_xy((x, y), kxmxkymy)
                            tk_cursor.draw_circle(x, y)
                            set_mouse_pos(mx, my)


                        # print('长按===============================')
                elif ord[0] == 'up_mouse':
                    # print((x, y))
                    # x, y = map(int,fix_xy((x, y), kxmxkymy))
                    # print((x, y),kxmxkymy)
                    tk_cursor.draw_circle(x, y)
                    if self.have_down:
                        self.down_count += 1
                        self.have_cancel = False
                        single_click = delta_time <= click_time and self.down_count == 1  # 单击
                        double_click = delta_time < 2 * click_time and self.down_count >= 2  # 双击
                        if single_click or double_click:  # 单击
                            normal_click = True
                            if self.have_tool:  # 开了工具箱
                                for now_tool, txy in tool_kit_pos.items():
                                    if txy[0] < x <= txy[0] + icon_width and txy[1] < y <= txy[
                                        1] + icon_width:  # 点击了某个模式
                                        normal_click = False  # 不能进行正常的鼠标点击
                                        if now_tool == self.now_tool:  # 相同的模式，又被点击了一次，那就关闭这个模式
                                            self.now_tool = None
                                        else:
                                            self.now_tool = now_tool  # 之前是别的模式，现在要切换了
                                            print('now_tool', self.now_tool)
                                        if now_tool == 'keyboard':  # 键盘打开
                                            get_soft_keyboard()
                                        if now_tool == 'reco_fun':
                                            tk_cursor.save_canvas_as_image(filename="formula_pic.png")
                                            cut_tool_bar(load_name='formula_pic.png', save_name='formula_pic.png',
                                                         cut_per=0.2)#底下有工具栏，要切掉20%
                                            generated_text = reco_fun_from_pic(image_name_list=['formula_pic.png', ],
                                                                               pix2text_processor=pix2text_processor,
                                                                               pix2text_model=pix2text_model)
                                            print(generated_text)
                                            for gt in generated_text:  # 依次读取识别出来的公式
                                                latex_str2plt(gt)  # 显示出公式
                                                pyperclip.copy(gt)#公式结果字符串存进剪切板

                            if normal_click:  # 正常按就行,没有呼出工具箱
                                mouse_down(x, y, 'L')
                                mouse_up(x, y, 'L')
                            if double_click:  # 双击后，不可能三击，所以清空
                                self.down_count = 0
                        self.have_down = False
                    if self.down_count != 1:  # 单击不能移动鼠标，万一要连着双击呢
                        mx, my = self.get_mouse_pianyi(ox, oy)
                        set_mouse_pos(mx, my)
            elif ord_name == 'tool':
                x, y = ox, oy
                if not self.have_tool:
                    self.have_tool = True
                    self.have_tool_xy = [x, y]  # 记录坐标，以判断是呼出工具箱还是收回
                if x - self.have_tool_xy[0] > tool_out_gate:  # 移动距离足够，呼出工具箱
                    for toolk, toolv in tool_kit_pos.items():
                        tx, ty = toolv
                        tk_cursor.draw_png(toolk, tx, ty)
                elif self.have_tool_xy[0] - x > tool_out_gate:  # 收回工具箱（同时取消之前画的东西和尺子）
                    for toolk in tool_kit_pos.keys():
                        tk_cursor.move_out_png(toolk)  # 把图标移到屏幕外
                    if self.now_tool == 'keyboard':  # 如果之前是开着键盘
                        get_soft_keyboard()
                    tk_cursor.clear_all_brush()  # 擦掉所有的画笔
                    self.now_tool = None
                    self.have_tool = False

            #######################################
            #######################################
            #######################################
            #######################################
            if not long_push:
                tk_cursor.stop_drawing()  # 不长按了，取消画笔
                self.have_pan_down = False
            if self.now_tool is not None:
                cv2.putText(ori_frame, self.now_tool, (400, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            if ord_name != 'grasp' and ord_name != 'resize':
                self.have_window = False  # 重新找窗口
            if self.color_disk and (ord_name != 'grasp' or self.now_tool!='pan'):
                tk_cursor.clear_color_palette()
                self.color_disk=False#关闭了调色盘

            if ord_name != 'mouseR':
                self.have_downR = False  # 不是右键了，恢复一下
            if delta_time >= click_time * 2:
                if ord_name != 'mouse' or (ord_name == 'mouse' and self.down_count >= 1):  # 不管何时，超时了就结束点击状态(除了长按)
                    self.have_down = False
                    self.down_count = 0
                    if not self.have_cancel:
                        cancel_left_mouse()  # 不能反复抬起，不然也有问题
                        self.have_cancel = True
        return stretch_frame, ori_frame, self.now_cam


order_class = ORDER()
