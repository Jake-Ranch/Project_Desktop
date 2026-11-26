import easyocr

# 初始化（可指定多种语言）
reader = easyocr.Reader(['ch_sim', 'en'])  # 简体中文和英文

# 识别
# result = reader.readtext('R-C.jpg')
result = reader.readtext('handwrite.png')

# 处理结果
for detection in result:
    bbox = detection[0]  # 边框坐标
    text = detection[1]  # 文本
    confidence = detection[2]  # 置信度
    print(f'文字: {text}, 置信度: {confidence:.2f}')

# 获取所有文本
all_text = ' '.join([detection[1] for detection in result])
print(f"所有文本: {all_text}")