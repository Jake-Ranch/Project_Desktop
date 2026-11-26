from PIL import Image, ImageDraw
import ctypes
import os
import tempfile
#设置 Windows 桌面壁纸为纯白色（最直观，肉眼可见）
# 这是最常用的场景，将桌面壁纸替换为纯白色图片。实现思路：先在内存中生成纯白色图片，再通过 Python 设置为桌面壁纸，无需额外创建本地文件。
def set_white_desktop_background(color=(0, 0, 0)):
    # 1. 定义Windows API相关常量（适配32/64位系统）
    SPI_SETDESKWALLPAPER = 20
    SPIF_UPDATEINIFILE = 0x01
    SPIF_SENDCHANGE = 0x02

    # 2. 生成纯白色图片（分辨率匹配当前屏幕，避免拉伸）
    # 获取屏幕分辨率
    user32 = ctypes.windll.user32
    screen_width = user32.GetSystemMetrics(0)
    screen_height = user32.GetSystemMetrics(1)

    # 创建内存中的纯白色图片
    white_image = Image.new("RGB", (screen_width, screen_height), color)  # (255,255,255) = 纯白色

    # 3. 临时保存图片（Windows设置壁纸需要本地文件路径，临时文件执行后可自动清理）
    with tempfile.NamedTemporaryFile(suffix=".bmp", delete=False) as temp_file:
        temp_image_path = temp_file.name
        white_image.save(temp_image_path, format="BMP")  # 优先保存为BMP格式，兼容性更好

    # 4. 调用Windows API设置桌面壁纸
    try:
        # 转换路径为Windows可识别的Unicode格式
        result = ctypes.windll.user32.SystemParametersInfoW(
            SPI_SETDESKWALLPAPER,
            0,
            temp_image_path,
            SPIF_UPDATEINIFILE | SPIF_SENDCHANGE
        )

        # if result:
        #     print("桌面背景已成功设置为纯白色！")
        # else:
        #     print("错误：设置桌面背景失败（权限不足或系统不支持）")
    finally:
        # 5. 清理临时文件
        os.unlink(temp_image_path)

if __name__ == "__main__":
    set_white_desktop_background(color=(0,0,0))