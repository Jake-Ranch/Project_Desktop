from PIL import Image

# 读取图片
img = Image.open('formula_pic.png')

# 获取图片尺寸
width, height = img.size

# 计算新的高度（原高度的80%）
new_height = int(height * 0.8)

# 定义裁剪区域：从左上角(0,0)到右下角(宽度, 新高度)
# 这样就删除了底部20%的像素
crop_area = (0, 0, width, new_height)

# 执行裁剪
cropped_img = img.crop(crop_area)

# 保存图片，覆盖原文件
cropped_img.save('formula_pic.png')

print(f"图片处理完成！原高度：{height}，新高度：{new_height}")