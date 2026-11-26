import subprocess
from pathlib import Path

def open_local_image(filepath):
    """
    用系统默认图片查看器打开图片文件
    """
    filepath = Path(filepath)
    # 确保文件存在
    if not filepath.exists():
        print(f"错误: 文件 {filepath} 不存在")
        return False
    # system = platform.system()
    subprocess.run(["start", "", str(filepath)], shell=True, check=True)


if __name__ == "__main__":
    open_local_image('手势点.png')