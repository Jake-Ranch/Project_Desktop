import tkinter as tk
import threading
import time
import queue
from math import pi, cos, sin
from PIL import Image, ImageTk  # 需要安装 Pillow: pip install Pillow
import numpy as np
from base_data import *
from PIL import ImageGrab

cursor_color = 'lightgreen'
cursor_size = 15
rect_color = 'darkgreen'
rect_width = 5
brush_color = 'red'  # 画笔颜色
brush_width = 4  # 画笔宽度
eraser_radius = 20  # 橡皮擦半径
eraser_color = 'white'  # 橡皮擦颜色,白色是透明


class SafeFloatingCursor:
    def __init__(self):
        # 创建队列用于线程间通信
        self.position_queue = queue.Queue()  # 整个窗口的位置
        self.rect_queue = queue.Queue()
        self.line_queue = queue.Queue()  # 新增：线段队列
        self.circle_queue = queue.Queue()  # 新增：圆形队列
        self.brush_queue = queue.Queue()  # 新增：画笔队列
        self.erase_queue = queue.Queue()  # 新增：橡皮擦队列
        self.clear_brush_queue = queue.Queue()  # 新增：清空画笔队列

        # 光标相关属性
        self.cursor_id = None  # 光标图形的ID
        self.current_rect_id = None
        self.current_line_id = []  # 新增：当前线段ID
        self.current_circle_id = None  # 新增：当前圆形ID

        # 画笔相关属性
        self.brush_lines = []  # 存储所有画笔线条的ID
        self.brush_points = []  # 存储画笔点，用于连续绘制
        self.is_drawing = False  # 是否正在绘制
        self.last_brush_point = None  # 上一个画笔点
        self.brush_color = brush_color

        # 橡皮擦相关属性
        self.eraser_visible = False
        self.current_eraser_id = None
        self.eraser_circle_id = None  # 橡皮擦圆圈的ID

        # 调色板相关属性
        self.palette_queue = queue.Queue()
        self.palette_circle_ids = []  # 存储调色板圆形的ID
        self.palette_radius = 20  # 每个颜色圆的半径
        self.palette_colors = ['red', 'orange', 'yellow', 'green', 'cyan', 'blue', 'purple',  'black']
        self.current_highlight_id = None  # 当前高亮的颜色圆ID
        self.color_angles = {}  # 存储每个颜色对应的角度

        # 启动GUI线程
        self.thread = threading.Thread(target=self._create_gui)
        self.thread.daemon = True
        self.thread.start()



        # 等待GUI初始化完成
        time.sleep(0.5)
        self.pixel_width = 24  # 30个像素投影出来是10mm(1cm)
        # 这一步需要根据A4进行校准，A4=297mm，
        # 拍照得到的A4照片是280像素，然后投影一个100*100像素的正方形，拍照得到的是53像素，那么1mm投影需要的像素是100/53*297/280,
        # 这里需要1cm=10mm，因此结果x10(不需要取整，先计算完再取整)

    # def save_canvas_as_image(self):
    #     # 确保窗口更新
    #     # self.root.update()
    #     # self.root.lift()  # 将窗口置于顶层
    #     # self.root.focus_force()  # 强制获取焦点（谨慎使用）
    #
    #     # 获取窗口在屏幕上的绝对位置和大小
    #     x = self.root.winfo_rootx()
    #     y = self.root.winfo_rooty()
    #     width = self.root.winfo_width()
    #     height = self.root.winfo_height()
    #
    #     # 截取整个屏幕
    #     window_screenshot = ImageGrab.grab()  # 不传入bbox参数
    #     # 从全屏截图中裁剪出窗口区域
    #     # window_screenshot = window_screenshot.crop((x, y, x + width, y + height))
    #     print('window_screenshot',(x, y, x + width, y + height))
    #     print(window_screenshot.size)
    #     # 保存图片
    #     window_screenshot.save("window_screenshot_fixed.png")

    def save_canvas_as_image(self, filename="fun.png"):
        ps_filename = "temp_canvas.ps"
        # 1. 使用Canvas的内置方法将内容导出为PostScript文件
        self.canvas.postscript(file=ps_filename, colormode='color')
        # 2. 使用PIL打开PostScript文件并转换为PNG
        img = Image.open(ps_filename)
        img.save(filename)
        print(f"画布内容已成功保存为：{filename}")

    def _create_gui(self):
        """在GUI线程中创建Tkinter界面"""
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes('-topmost', True)
        self.root.attributes('-alpha', 0.9)  # 设置整体透明度
        self.root.attributes('-transparentcolor', 'white')
        self.root.configure(bg='white')  # 确保根窗口背景是白色

        # 尝试加载图片并缩小
        try:
            self.single_pan_photo = ImageTk.PhotoImage(
                Image.open("single_pan.png").resize((30, 30), Image.Resampling.LANCZOS))

            self.single_eraser_photo = ImageTk.PhotoImage(
                Image.open("single_eraser.png").resize((40, 40), Image.Resampling.LANCZOS))

            self.rub_photo = ImageTk.PhotoImage(
                Image.open("rub.png").resize((icon_width, int(icon_width * 1.25)), Image.Resampling.LANCZOS))

            self.ruler_photo = ImageTk.PhotoImage(
                Image.open("ruler.png").resize((icon_width, icon_width), Image.Resampling.LANCZOS))

            self.eraser_photo = ImageTk.PhotoImage(
                Image.open("eraser.png").resize((icon_width, icon_width), Image.Resampling.LANCZOS))

            self.pan_photo = ImageTk.PhotoImage(
                Image.open("pan.png").resize((icon_width, icon_width), Image.Resampling.LANCZOS))

            self.keyboard_photo = ImageTk.PhotoImage(
                Image.open("keyboard.png").resize((int(icon_width * 1.5), int(icon_width * 0.6)),
                                                  Image.Resampling.LANCZOS))

            self.reco_fun_photo = ImageTk.PhotoImage(
                Image.open("reco_fun.png").resize((int(icon_width * 1.5), int(icon_width * 0.6)),
                                                  Image.Resampling.LANCZOS))

            print("png图标图片加载成功")
        except Exception as e:
            print(f"加载图片失败: {e}")  # 不设置 rub_img_width, rub_img_height，因为图片加载失败
            return

        # 创建画布（使用图片尺寸或默认尺寸）
        # canvas_width = 2880#side_table_w  # 确保画布足够大
        # canvas_height = 1620#side_table_h #
        canvas_width = side_table_w  # 确保画布足够大
        canvas_height = side_table_h  #
        self.canvas = tk.Canvas(
            self.root,
            width=canvas_width,
            height=canvas_height,
            bg='white',
            highlightthickness=0
        )
        self.canvas.pack()

        # # 如果图片加载成功，在画布上显示图片

        for image_name in all_pic_name:
            image_item_attr = f"{image_name}_image_item"  # 例如: "rub_image_item"
            photo_attr = f"{image_name}_photo"  # 例如: "rub_photo"
            photo = getattr(self, photo_attr)  # 获取self中的photo_attr名字的变量

            image_item_temp = self.canvas.create_image(
                -1000, 1000,  # 图片位置，可以调整
                anchor='nw',  # 左上角对齐
                image=photo
            )
            setattr(self, image_item_attr, image_item_temp)  # 赋值，将image_item_temp赋予self中的image_item_attr变量

            # 在画布上创建图片，可以精确定位
            # self.rub_image_item = self.canvas.create_image(
            #     2000, 1000,  # 图片位置，可以调整
            #     anchor='nw',  # 左上角对齐
            #     image=self.rub_photo
            # )

        # 初始位置
        self.root.geometry("+0+0")

        # 设置定期检查队列的定时器
        self._check_queues()

        # 运行主循环
        self.root.mainloop()

    def _check_queues(self):
        """定期检查队列并处理命令"""
        try:
            # 处理位置更新
            while True:
                x, y = self.position_queue.get_nowait()
                self.root.geometry(f"+{x}+{y}")
        except queue.Empty:
            pass

        try:
            # 处理矩形绘制命令
            while True:
                rect_data = self.rect_queue.get_nowait()
                self._draw_rect(rect_data)
        except queue.Empty:
            pass

        try:
            # 新增：处理线段绘制命令
            while True:
                line_data = self.line_queue.get_nowait()
                self._draw_line(line_data)
        except queue.Empty:
            pass

        try:
            # 新增：处理圆形绘制命令
            while True:
                circle_data = self.circle_queue.get_nowait()
                self._draw_circle(circle_data)
        except queue.Empty:
            pass

        # 新增：处理画笔命令
        try:
            while True:
                brush_data = self.brush_queue.get_nowait()
                self._draw_brush(brush_data)
        except queue.Empty:
            pass

        # 新增：处理橡皮擦命令
        try:
            while True:
                erase_data = self.erase_queue.get_nowait()
                self._erase_at_position(erase_data)
        except queue.Empty:
            pass

        # 新增：处理清空画笔命令
        try:
            while True:
                self.clear_brush_queue.get_nowait()
                self._clear_all_brush()
        except queue.Empty:
            pass

        try:
            # 新增：处理调色板绘制命令
            while True:
                palette_data = self.palette_queue.get_nowait()
                self._draw_color_palette(palette_data)
        except queue.Empty:
            pass

        # 继续定期检查
        self.root.after(50, self._check_queues)

    def _draw_color_palette(self, palette_data):
        """绘制颜色调色板（150度到30度分布）"""
        center_x, center_y, distribution_radius = palette_data

        # 清除之前的调色板
        self._clear_color_palette()

        color_count = len(self.palette_colors)
        self.color_angles = {}
        self.palette_circle_info = []  # 新增：存储每个颜色圆的原始信息

        # 计算每个颜色的角度位置（150度到30度，逆时针）
        start_angle = 30
        end_angle = 150

        if end_angle < start_angle:
            end_angle += 360

        for i, color in enumerate(self.palette_colors):
            # 计算当前颜色在弧线上的角度
            if color_count > 1:
                angle_degree = start_angle + (end_angle - start_angle) * i / (color_count - 1)
            else:
                angle_degree = start_angle

            angle_degree = angle_degree % 360
            self.color_angles[angle_degree] = color

            angle_rad = angle_degree * pi / 180

            # 计算圆形位置
            circle_x = center_x + distribution_radius * cos(angle_rad)
            circle_y = center_y - distribution_radius * sin(angle_rad)

            # 保存原始信息（用于恢复大小）
            self.palette_circle_info.append((circle_x, circle_y, color))

            # 绘制颜色圆（无边框）
            circle_id = self.canvas.create_oval(
                circle_x - self.palette_radius,
                circle_y - self.palette_radius,
                circle_x + self.palette_radius,
                circle_y + self.palette_radius,
                fill=color,
                outline="",
                width=0
            )
            self.palette_circle_ids.append(circle_id)

    def _clear_color_palette(self):
        """清除颜色调色板"""
        # 清除所有颜色圆
        for circle_id in self.palette_circle_ids:
            try:
                self.canvas.delete(circle_id)
            except:
                pass
        self.palette_circle_ids.clear()

        # 清除高亮显示
        if hasattr(self, 'current_highlight_index') and self.current_highlight_index is not None:
            self.current_highlight_index = None

        # 清空角度信息和缓存
        self.color_angles.clear()
        if hasattr(self, 'palette_circle_info'):
            self.palette_circle_info.clear()

    def is_palette_ready(self):
        """检查调色板是否已准备就绪"""
        return (bool(self.color_angles) and
                hasattr(self, 'palette_circle_info') and
                len(self.palette_circle_info) == len(self.palette_colors) and
                len(self.palette_circle_ids) == len(self.palette_colors))

    def wait_for_palette_ready(self, timeout=2.0):
        """等待调色板准备就绪"""
        import time
        start_time = time.time()
        while time.time() - start_time < timeout:
            if self.is_palette_ready():
                return True
            time.sleep(0.01)
        return False

    # def reset_palette_sizes(self):
    #     """恢复所有颜色圆的原始大小"""
    #     if not hasattr(self, 'palette_circle_info'):
    #         return
    #
    #     # 恢复每个颜色圆的原始大小
    #     for i, circle_info in enumerate(self.palette_circle_info):
    #         if i < len(self.palette_circle_ids):
    #             # 删除当前圆形
    #             try:
    #                 self.canvas.delete(self.palette_circle_ids[i])
    #             except:
    #                 pass
    #
    #             # 重新绘制原始大小的圆形
    #             center_x, center_y, color = circle_info
    #             new_circle_id = self.canvas.create_oval(
    #                 center_x - self.palette_radius,
    #                 center_y - self.palette_radius,
    #                 center_x + self.palette_radius,
    #                 center_y + self.palette_radius,
    #                 fill=color,
    #                 outline="",
    #                 width=0
    #             )
    #
    #             # 更新ID引用
    #             self.palette_circle_ids[i] = new_circle_id
    #
    #     # 清除高亮标记
    #     self.current_highlight_id = None

    def _draw_brush(self, brush_data):
        """绘制画笔轨迹"""
        x, y, is_new_stroke = brush_data

        if is_new_stroke:
            # 开始新的笔画
            self.last_brush_point = (x, y)
            return

        if self.last_brush_point is not None:
            # 绘制从上一点到当前点的线段
            x1, y1 = self.last_brush_point
            line_id = self.canvas.create_line(
                x1, y1, x, y,
                fill=self.brush_color,
                width=brush_width,
                capstyle=tk.ROUND,
                joinstyle=tk.ROUND
            )
            self.brush_lines.append(line_id)

        self.last_brush_point = (x, y)

    def _erase_at_position(self, erase_data):
        """在指定位置擦除画笔内容"""
        x, y, erase_all = erase_data

        if erase_all:
            # 擦除所有画笔内容
            self._clear_all_brush()
            return

        # 在指定半径内擦除画笔线条
        erase_radius_sq = eraser_radius * eraser_radius

        # 检查每条画笔线条是否在橡皮擦范围内
        lines_to_remove = []
        for line_id in self.brush_lines[:]:  # 使用切片创建副本
            try:
                coords = self.canvas.coords(line_id)
                if len(coords) >= 4:  # 确保是线段
                    x1, y1, x2, y2 = coords[:4]

                    # 计算点到线段的最小距离
                    dist_sq = self._point_to_line_distance_sq(x, y, x1, y1, x2, y2)

                    if dist_sq <= erase_radius_sq:
                        # 在线条范围内，删除该线条
                        self.canvas.delete(line_id)
                        lines_to_remove.append(line_id)
            except:
                pass

        # 从列表中移除已删除的线条
        for line_id in lines_to_remove:
            if line_id in self.brush_lines:
                self.brush_lines.remove(line_id)

        # 绘制橡皮擦圆圈（可选，用于可视化橡皮擦位置）
        if self.eraser_circle_id is not None:
            self.canvas.delete(self.eraser_circle_id)

        self.eraser_circle_id = self.canvas.create_oval(
            x - eraser_radius, y - eraser_radius,
            x + eraser_radius, y + eraser_radius,
            outline='red', width=2, dash=(4, 4)
        )

    def _point_to_line_distance_sq(self, px, py, x1, y1, x2, y2):
        """计算点到线段距离的平方"""
        # 计算线段长度的平方
        l2 = (x2 - x1) ** 2 + (y2 - y1) ** 2
        if l2 == 0:
            # 线段退化为点
            return (px - x1) ** 2 + (py - y1) ** 2

        # 计算投影参数
        t = max(0, min(1, ((px - x1) * (x2 - x1) + (py - y1) * (y2 - y1)) / l2))

        # 计算投影点
        proj_x = x1 + t * (x2 - x1)
        proj_y = y1 + t * (y2 - y1)

        # 返回距离的平方
        return (px - proj_x) ** 2 + (py - proj_y) ** 2

    def _clear_all_brush(self):
        """清除所有画笔内容"""
        for line_id in self.brush_lines:
            try:
                self.canvas.delete(line_id)
            except:
                pass
        self.brush_lines.clear()
        self.last_brush_point = None
        self.is_drawing = False

        # 清除橡皮擦圆圈
        if self.eraser_circle_id is not None:
            self.canvas.delete(self.eraser_circle_id)
            self.eraser_circle_id = None

    def draw_png(self, image_name, x=0, y=0):
        """在指定位置绘制PNG图片"""
        # 构造属性名
        image_item_attr = f"{image_name}_image_item"  # 例如: "rub_image_item"
        photo_attr = f"{image_name}_photo"  # 例如: "rub_photo"
        # 检查是否存在图片项
        if hasattr(self, image_item_attr) and getattr(self, image_item_attr) is not None:
            # 如果存在，移动图片到新位置
            image_item = getattr(self, image_item_attr)
            self.canvas.coords(image_item, x, y)
        else:
            # 如果不存在，创建新的图片项
            photo = getattr(self, photo_attr, None)
            if photo is not None:
                # 创建图片项
                image_item = self.canvas.create_image(x, y, anchor='nw', image=photo)
                # 保存到属性中
                setattr(self, image_item_attr, image_item)
            else:
                print(f"图片 {image_name} 未加载")

    def move_out_png(self, image_name):
        self.draw_png(image_name, x=-2000, y=2000)

    def _draw_rect(self, rect_data):
        """绘制矩形（修复残影版本）"""
        if len(rect_data) < 4:
            return

        lx, ty, rx, by, color, outline, width, alpha = rect_data

        # 检查矩形尺寸是否有效
        if rx <= lx or by <= ty:
            return

        # 处理可选参数
        color = rect_data[4] if len(rect_data) > 4 else 'blue'
        outline = rect_data[5] if len(rect_data) > 5 else 'black'
        width = rect_data[6] if len(rect_data) > 6 else 2

        # 如果之前已经存在一个矩形，先删除它
        if self.current_rect_id is not None:
            self.canvas.delete(self.current_rect_id)
            self.current_rect_id = None

        self.current_rect_id = self.canvas.create_rectangle(
            lx, ty, rx, by,
            fill=color, outline=outline, width=width
        )

    def draw_rect(self, lx, ty, rx, by, color='blue', outline='black', width=2, alpha=1.0):
        self.rect_queue.put((lx, ty, rx, by, color, outline, width, alpha))

    def _draw_line(self, line_data):
        x1, y1, x2, y2, color, width, alpha = line_data
        if alpha == 1:
            for ci in self.current_line_id:
                self.canvas.delete(ci)
            self.current_line_id = []

        self.current_line_id.append(self.canvas.create_line(
            x1, y1, x2, y2,
            fill=color, width=width
        ))

    def draw_line(self, x1, y1, x2, y2, color='black', width=rect_width, alpha=0):
        self.line_queue.put((x1, y1, x2, y2, color, width, alpha))

    def draw_rect_by_line(self, lx, ty, rx, by, color=rect_color, width=rect_width):
        self.draw_line(lx, ty, rx, ty, color, width, alpha=1)
        self.draw_line(lx, by, rx, by, color, width)
        self.draw_line(lx, ty, lx, by, color, width)
        self.draw_line(rx, ty, rx, by, color, width)

    def draw_ruler_by_line(self, mid_x, mid_y, r_x, r_y, rotate, scale_len=30, color=rect_color, width=rect_width):
        cos_rotate = cos(rotate)
        sin_rotate = sin(rotate)
        cs = np.array([
            [cos_rotate, -sin_rotate],
            [cos_rotate, sin_rotate],
            [-cos_rotate, sin_rotate],
            [-cos_rotate, -sin_rotate],
            [sin_rotate, cos_rotate],
            [sin_rotate, -cos_rotate],
            [-sin_rotate, -cos_rotate],
            [-sin_rotate, cos_rotate],
        ])
        lenr = np.array([
            [r_x],
            [r_y],
        ])
        len_move = np.array([
            [mid_x],
            [mid_x],
            [mid_x],
            [mid_x],
            [mid_y],
            [mid_y],
            [mid_y],
            [mid_y],
        ])

        point_xy = np.squeeze(cs.dot(lenr) + len_move).astype(int)
        self.draw_line(point_xy[3], point_xy[7], point_xy[0], point_xy[4], color, width, alpha=1)
        for ppi in range(3):
            self.draw_line(point_xy[ppi], point_xy[ppi + 4], point_xy[ppi + 1], point_xy[ppi + 5], color, width)

        cs_scale = np.array([
            [cos_rotate, -sin_rotate],  # x1
            [sin_rotate, cos_rotate],  # y1
            [cos_rotate, -sin_rotate],  # x1_s
            [sin_rotate, cos_rotate],  # y1_s
        ])

        # num=round(r_x/self.pixel_width)#要划分的刻度（取整），其中12像素投影出来是10mm=1cm，那么就是12

        r_x_list = np.hstack([np.arange(-self.pixel_width, -r_x, -self.pixel_width, dtype=None),
                              np.arange(0, r_x, self.pixel_width, dtype=None)])

        num = r_x_list.shape[0]
        lenr_scale = np.array([
            r_x_list,
            [r_y] * num,
        ])
        # d_x=sin_rotate*scale_len
        # d_y=-cos_rotate*scale_len
        len_move_scale = np.array([
            [mid_x],
            [mid_y],
            [mid_x + sin_rotate * scale_len],
            [mid_y - cos_rotate * scale_len],
        ])
        point_xy = np.squeeze(cs_scale.dot(lenr_scale) + len_move_scale).astype(int)

        for ppi in range(num):
            self.draw_line(point_xy[0][ppi], point_xy[1][ppi], point_xy[2][ppi], point_xy[3][ppi], color, width)

    def _draw_circle(self, circle_data):
        """绘制圆形"""
        # 解包参数
        cx, cy, radius, color, outline, width ,keep_old= circle_data

        # 计算圆形边界框
        lx, ty = cx - radius, cy - radius
        rx, by = cx + radius, cy + radius

        # print('keep_old',keep_old)
        # 删除旧圆形
        if self.current_circle_id is not None and not keep_old:
            self.canvas.delete(self.current_circle_id)
            self.current_circle_id = None

        self.current_circle_id = self.canvas.create_oval(
            lx, ty, rx, by,
            fill=color, outline=outline, width=width
        )

    def draw_circle(self, cx, cy, radius=cursor_size, color=cursor_color, outline='black', width=3,keep_old=False):
        self.circle_queue.put((cx, cy, radius, color, outline, width,keep_old))

    def update_position(self, x, y):  # 移动整个窗口
        self.position_queue.put((int(x), int(y)))

    def select_color_by_angle(self, angle, max_retries=3, retry_interval=0.5):
        """根据角度选择颜色，支持重试机制，选中颜色放大2倍"""
        for attempt in range(max_retries):
            if self.color_angles and hasattr(self, 'palette_circle_info') and len(self.palette_circle_info) > 0:
                # 正常处理逻辑
                normalized_angle = angle % 360
                closest_angle = min(self.color_angles.keys(),
                                    key=lambda x: min(abs(x - normalized_angle),
                                                      360 - abs(x - normalized_angle)),
                                    default=None)
                if closest_angle is not None:
                    closest_color = self.color_angles[closest_angle]

                    # 清除之前的高亮
                    self._clear_highlight()

                    # 找到对应颜色的索引
                    color_index = list(self.color_angles.values()).index(closest_color)
                    if color_index < len(self.palette_circle_info):
                        # 直接从缓存信息获取位置，不依赖画布坐标
                        center_x, center_y, color = self.palette_circle_info[color_index]

                        # 删除当前圆形（如果存在）
                        if color_index < len(self.palette_circle_ids):
                            try:
                                self.canvas.delete(self.palette_circle_ids[color_index])
                            except:
                                pass

                        # 绘制放大2倍的新圆形
                        new_radius = self.palette_radius * 2
                        new_circle_id = self.canvas.create_oval(
                            center_x - new_radius,
                            center_y - new_radius,
                            center_x + new_radius,
                            center_y + new_radius,
                            fill=closest_color,
                            outline="",
                            width=0
                        )

                        # 更新圆形ID引用
                        self.palette_circle_ids[color_index] = new_circle_id
                        self.current_highlight_index = color_index  # 记录当前高亮索引

                        return closest_color

            # 如果调色板未就绪，等待后重试
            if attempt < max_retries - 1:
                time.sleep(retry_interval)

        print(f"警告：经过 {max_retries} 次重试后仍无法选择颜色（角度: {angle}°）")
        return None

    def _clear_highlight(self):
        """清除高亮显示"""
        if hasattr(self, 'current_highlight_index') and self.current_highlight_index is not None:
            if self.current_highlight_index < len(self.palette_circle_ids):
                try:
                    self.canvas.delete(self.palette_circle_ids[self.current_highlight_index])
                except:
                    pass

                # 恢复原始大小的圆形
                if self.current_highlight_index < len(self.palette_circle_info):
                    center_x, center_y, color = self.palette_circle_info[self.current_highlight_index]
                    new_circle_id = self.canvas.create_oval(
                        center_x - self.palette_radius,
                        center_y - self.palette_radius,
                        center_x + self.palette_radius,
                        center_y + self.palette_radius,
                        fill=color,
                        outline="",
                        width=0
                    )
                    self.palette_circle_ids[self.current_highlight_index] = new_circle_id

            self.current_highlight_index = None

    def draw_color_palette(self, center_x, center_y, distribution_radius=100):
        """绘制颜色调色板（外部调用方法）"""
        self.palette_queue.put((center_x, center_y, distribution_radius))



    # def set_color(self, color, command_queue):
    #     """从任何线程安全地设置颜色"""
    #     command_queue.put(color)

    # 新增：画笔功能
    def start_drawing(self, x, y):
        """开始绘制新笔画"""
        self.brush_queue.put((x, y, True))  # True 表示新笔画
        self.is_drawing = True

    def draw_to(self, x, y):
        """绘制到指定点（连续绘制）"""
        if not self.is_drawing:
            self.start_drawing(x, y)
        else:
            self.brush_queue.put((x, y, False))  # False 表示继续当前笔画

    def stop_drawing(self):
        """停止绘制当前笔画"""
        self.is_drawing = False
        self.last_brush_point = None

    def erase_at(self, x, y):
        """在指定位置擦除画笔内容"""
        self.erase_queue.put((x, y, False))

    def erase_all_brush(self):
        """擦除所有画笔内容"""
        self.erase_queue.put((0, 0, True))

    def clear_color_palette(self):
        """清除颜色调色板"""
        self._clear_color_palette()

    def clear_all_brush(self):
        """清除所有画笔内容（从外部调用）"""
        self.clear_brush_queue.put(True)

    def clear_line(self):
        """清除线段"""
        for ci in self.current_line_id:
            self.canvas.delete(ci)
        self.current_line_id = []

    def clear_rect(self):
        """清除矩形"""
        if self.current_rect_id is not None:
            self.canvas.delete(self.current_rect_id)
            self.current_rect_id = None

    def clear_circle(self):
        """清除圆形"""
        if self.current_circle_id is not None:
            self.canvas.delete(self.current_circle_id)
            self.current_circle_id = None

    def destroy(self):  # 关闭整个窗口
        if hasattr(self, 'root'):
            self.root.after(0, self.root.quit)


tk_cursor = SafeFloatingCursor()
# 将窗口移动到指定位置
# tk_cursor.update_position(0, 1600)#整个窗口的左上角位置
# 在指定位置绘制PNG图片

# 使用示例
if __name__ == '__main__':
    tk_cursor.update_position(-side_table_w, 0)
    # if 1:
    # tk_cursor = SafeFloatingCursor()
    # # 将窗口移动到指定位置
    # tk_cursor.update_position(0, 0)  # 整个窗口的左上角位置
    # # 在指定位置绘制PNG图片
    from 屏幕显示和鼠标控制函数 import *

    r_x, r_y = 200, 50
    rotate = 0

    # 示例2：使用画笔绘制一条曲线
    print("开始绘制画笔轨迹...")
    tk_cursor.start_drawing(400, 300)
    for i in range(50):
        x = 400 + i * 3
        y = 300 + 20 * sin(i * 0.3)
        tk_cursor.draw_to(x, y)
        time.sleep(0.01)
    tk_cursor.stop_drawing()

    # 示例3：使用橡皮擦擦除部分内容
    # print("使用橡皮擦...")
    # for i in range(50):
    #     x = 450 + i * 3
    #     y = 300
    #     tk_cursor.erase_at(x, y)
    #     time.sleep(0.05)
    #     if i == 20:
    #         tk_cursor.save_canvas_as_image()

    tk_cursor.clear_all_brush()



    # 绘制调色板（在x=500, y=300位置，分布半径150像素）
    tk_cursor.draw_color_palette(500, 600, 500)


    # 测试不同角度
    test_angles = list(range(0,350,10))#[1, 45, 90, 135, 180, 225, 270, 315]
    for angle in test_angles:
        color = tk_cursor.select_color_by_angle(angle)
        print(f"角度 {angle}° -> 颜色 {color}")
        time.sleep(0.2)

    # 清除调色板
    tk_cursor.clear_color_palette()
    time.sleep(10)

    # for i in range(100):
    # for dy in [0,1600]:
    #     for i in [[10,10],[1900,10],[2500,10],[1900,1500],[2500,1500],[10,1500]]:#[2500,10],
    # for y in range(0,3600,30):
    # for y in [10,1060,1700,1600+1060]:
    # for y in [1700,1600+1060,1600+1080//2]:
    # for y in [2469,1600+1080//2]:
    if 0:
        for y in [10, 1080 // 2, 1000]:
            # for x in range(0,2560,20):
            for x in range(0, 1920, 80):
                # x,y=i
                # y=y+dy
                # x=1500

                # x = 500 + i * 5
                # y = 200 + i * 2
                # y = 1600 + i * 5
                # rotate=i/100*2*pi

                # tk_cursor.draw_rect_by_line(x, y, x + 100, y + 50)

                # tk_cursor.draw_ruler_by_line(x,y, r_x, r_y,rotate,color=rect_color,width=3)
                # tk_cursor.draw_ruler_by_line(x,y, r_x, r_y,rotate)
                # r_x+=1
                # tk_cursor.draw_ruler_by_line(x,y, r_x, r_y,0)

                # tk_cursor.draw_png('eraser', x, y)  # 在窗口内的(50,50)位置显示图片
                # tk_cursor.draw_png('pan', x+500, y)  # 在窗口内的(50,50)位置显示图片
                # tk_cursor.draw_png('ruler', x+160, y+160)  # 在窗口内的(50,50)位置显示图片
                # tk_cursor.draw_png('rub', x, y+500)  # 在窗口内的(50,50)位置显示图片
                # tk_cursor.draw_png('keyboard', x+500, y+500)  # 在窗口内的(50,50)位置显示图片
                # tk_cursor.draw_rect(
                #     x - 40, y - 30,
                #     x + 40, y + 30,
                #     color='purple',
                #     outline='darkviolet',
                #     width=1
                # )

                #  x   0~1920
                #  y   0~1080,1600~2680#都是正常的

                # if y>1600:
                #     y=int((y-table_h)/table_h*main_table_h+main_table_h)
                #     x=int(x/table_w*1700)
                tk_cursor.draw_png('eraser', x, y)  # 在窗口内的(50,50)位置显示图片
                tk_cursor.draw_png('pan', x + 20, y)  # 在窗口内的(50,50)位置显示图片
                tk_cursor.draw_png('ruler', x + 40, y)  # 在窗口内的(50,50)位置显示图片
                tk_cursor.draw_png('rub', x + 60, y)  # 在窗口内的(50,50)位置显示图片
                tk_cursor.draw_png('keyboard', x + 80, y)  # 在窗口内的(50,50)位置显示图片
                print((x, y), (x, y))
                tk_cursor.draw_circle(x, y)
                set_mouse_pos(x, y + 1600)
                time.sleep(0.2)



    # finally:
    tk_cursor.destroy()
