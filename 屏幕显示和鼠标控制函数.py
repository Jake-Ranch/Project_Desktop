import win32api
import ctypes
import win32con
import numpy as np
import pygetwindow as gw
import time
import win32gui
import win32ui

# def close_window_by_title(window_title):
#     """
#     通过窗口标题关闭窗口
#     """
#     try:
#         # 查找窗口句柄
#         hwnd = win32gui.FindWindow(None, window_title)
#
#         if hwnd != 0:
#             # 方法1：发送关闭消息
#             win32gui.SendMessage(hwnd, win32con.WM_CLOSE, 0, 0)
#             print(f"已发送关闭消息到窗口: {window_title}")
#             return True
#         else:
#             print(f"未找到标题为 '{window_title}' 的窗口")
#             return False
#     except Exception as e:
#         print(f"关闭窗口时出错: {e}")
#         return False

def find_window_by_name(window_title):
    windows = gw.getWindowsWithTitle(window_title)

    if not windows:
        print(f"未找到标题包含 '{window_title}' 的窗口")
        return False

    # 移动第一个匹配的窗口
    window = windows[0]
    return window

def get_window_under_mouse(windows, x, y):
    for window in windows:
        if window.visible and window.title.strip():
            if (window.left <= x <= window.left + window.width and
                    window.top <= y <= window.top + window.height):
                return window

def list_all_windows():
    """列出所有可见窗口"""
    windows = gw.getAllWindows()
    visible_windows = []
    for window in windows:
        if window.visible and window.title.strip():
            if window.title not in  ['tk','']:#透明的tk窗口和空窗口不加入
                visible_windows.append(window)
    return windows, visible_windows

def resize_window(window, new_width, new_height, delta=False):
    if not delta:#输入的xy是差值还是最终结果，如果是差值则不需要计算，因为resize是直接在原基础上变大/变小
        bigger_width, bigger_height = new_width - window.width, new_height - window.height
    else:
        bigger_width, bigger_height = new_width, new_height
    try:
        window.resize(bigger_width, bigger_height)
    except Exception as e:
        print(f"移动窗口时出错: {e}")

def move_window(window, new_x, new_y):
    try:
        window.moveTo(new_x, new_y)
    except Exception as e:
        print(f"移动窗口时出错: {e}")

# def get_all_monitors_info():
#     """获取所有显示器的信息"""
#     monitors = []
#     # 枚举所有显示器
#     monitor_handles = win32api.EnumDisplayMonitors()
#     for i, monitor_handle in enumerate(monitor_handles):
#         monitor_info = win32api.GetMonitorInfo(monitor_handle[0])
#         # 获取显示器工作区域（排除任务栏）
#         work_area = monitor_info.get("Work", monitor_info["Monitor"])
#         # print(monitor_info.get("Flags", 0))
#         monitor_data = {
#             "index": i,
#             "is_primary": monitor_info.get("Flags", 0) == 0,  # 主显示器
#             "monitor_rect": monitor_info["Monitor"],  # 整个显示器区域
#             "work_area": work_area,  # 工作区域
#             "width": monitor_info["Monitor"][2] - monitor_info["Monitor"][0],
#             "height": monitor_info["Monitor"][3] - monitor_info["Monitor"][1],
#             "work_width": work_area[2] - work_area[0],
#             "work_height": work_area[3] - work_area[1]
#         }
#         monitors.append(monitor_data)
#
#     return monitors

def ultra_fast_scroll(steps,num=10):
    """超快速鼠标滚轮滚动（Windows API）"""
    direction = 1 if steps > 0 else -1
    steps = abs(steps)
    for _ in range(steps):
        ctypes.windll.user32.mouse_event(
            0x0800,
            0, 0,
            direction * num,  # 滚动量
            0
        )

def mouse_down(x, y, button):
    if button == 'L':
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, x, y, 0, 0)
    elif button == 'R':
        win32api.mouse_event(win32con.MOUSEEVENTF_RIGHTDOWN, x, y, 0, 0)
        # win32api.mouse_event(win32con.MOUSEEVENTF_RIGHTUP, x, y, 0, 0)#右键通常没有长按事件，可以直接抬起

def mouse_up(x, y, button):
    if button == 'L':
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, x, y, 0, 0)
    elif button == 'R':
        win32api.mouse_event(win32con.MOUSEEVENTF_RIGHTUP, x, y, 0, 0)

# 设置鼠标位置
def set_mouse_pos(x, y):
    ctypes.windll.user32.SetCursorPos(x, y)

# def vector_angle(v1, v2, degrees=True):  # 计算弯曲度
#     # 计算点积
#     dot_product = np.dot(v1, v2)
#     # 计算模长
#     norm1 = np.linalg.norm(v1)
#     norm2 = np.linalg.norm(v2)
#     # 处理零向量
#     if norm1 == 0 or norm2 == 0:
#         return 0.0
#     # 计算夹角
#     cos_angle = dot_product / (norm1 * norm2)
#     cos_angle = np.clip(cos_angle, -1.0, 1.0)  # 防止数值误差
#     angle_rad = np.arccos(cos_angle)
#     return np.degrees(angle_rad) if degrees else angle_rad

def cancel_mouse_buttons_win32():
    """使用win32api取消鼠标按下状态"""
    win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, 0, 0)
    win32api.mouse_event(win32con.MOUSEEVENTF_RIGHTUP, 0, 0)
    win32api.mouse_event(win32con.MOUSEEVENTF_MIDDLEUP, 0, 0)

def cancel_left_mouse():
    win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, 0, 0)






if __name__ == '__main__':
    visable_windows=list_all_windows()[1]
    # for window in visable_windows:
    #     print(window.title.strip())

    # close_window_by_title('计算器')
    # print(visable_windows[2].title.strip())
    # visable_windows[2].close()

    # monitors = get_all_monitors_info()
    move=1600
    set_mouse_pos(5, 5+move)
    time.sleep(1)
    set_mouse_pos(1919, 5+move)
    time.sleep(1)
    set_mouse_pos(1919, 1065+move)
    time.sleep(1)
    set_mouse_pos(5, 1065+move)
    time.sleep(1)

