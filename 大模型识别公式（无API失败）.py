# -*- coding: utf-8 -*-
# 实验性脚本：调用多模态大模型（DeepSeek）识别手写公式。
# ⚠️ 已废弃：实测该路线不稳定，项目最终采用本地 ONNX 模型（见 公式识别.py）。
# API Key 从环境变量读取，切勿把真实 Key 写进代码：
#   PowerShell:  $env:DEEPSEEK_API_KEY="你的key"
#   CMD:         set DEEPSEEK_API_KEY=你的key
# 若拿不到 Key，直接跑下面任意一个 if 0: 分支即可跳过。
if 0:
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage
    import base64
    import httpx
    import os
    import json
    import cv2

    image_data=base64.b64encode(cv2.imread('fun6.png').tobytes()).decode("utf-8")
    # image_data=base64.b64encode(cv2.imread('fun6.png')).decode("utf-8")

    # 配置DeepSeek模型
    model = ChatOpenAI(
       model_name="deepseek-chat",
       openai_api_key=os.environ.get('DEEPSEEK_API_KEY', ''),
       openai_api_base="https://api.deepseek.com/v1"
    )
    # 构建多模态消息
    message = HumanMessage(
       content=json.dumps([
           {"type": "text", "text": "你是非常精准的手写公式图片OCR图片识别，不会识别有误，我只需要一行Latex代码作为识别结果，除此之外不要有任何文字或多余公式"},
           {"type": "image", "image": {"data": image_data, "format": "base64"}}
       ])
    )
    #
    # message = HumanMessage(
    #    content=json.dumps([
    #        {"type": "text", "text": "你是非常精准的ocr识别图片，不会识别有误.只给公式和文字识别结果(所有公式必须用$md格式)，不用管图片内容"},
    #        {"type": "image", "image": {"data": image_data, "format": "base64"}}
    #    ])
    # )
    # 调用API
    response = model.invoke([message])
    print(response.content)
elif 0:
    from openai import OpenAI
    import base64
    import os

    # 初始化 OpenAI 客户端（指向 DeepSeek）
    client = OpenAI(
        api_key=os.environ.get('DEEPSEEK_API_KEY', ''),
        base_url="https://api.deepseek.com/v1"
    )


    def encode_image_to_base64(image_path):
        """将图片编码为 base64 字符串"""
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')


    # 检查图片是否存在
    if not os.path.exists('fun6.png'):
        print("错误: fun6.png 文件不存在")
        exit(1)

    # 编码图片
    image_data = encode_image_to_base64('fun6.png')

    # 构建消息
    response = client.chat.completions.create(
        model="deepseek-chat",  # 或 "deepseek-v2"
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "请识别这张图片中的数学公式，只输出 LaTeX 格式的公式，用 $$...$$ 包裹，不要任何额外文字。"
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_data}"
                        }
                    }
                ]
            }
        ],
        max_tokens=500,
        temperature=0.1
    )

    print("识别结果:", response.choices[0].message.content)
elif 1:
    import base64
    import os
    import sys
    import requests
    import json
    from typing import Optional, Dict, Any


    class DeepSeekImageAnalyzer:
        def __init__(self, api_key: str, base_url: str = "https://api.deepseek.com/v1"):
            """
            初始化 DeepSeek 图片分析器

            Args:
                api_key: DeepSeek API 密钥
                base_url: API 基础 URL
            """
            self.api_key = api_key
            self.base_url = base_url
            self.headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}"
            }

        def validate_image_file(self, image_path: str) -> bool:
            """验证图片文件"""
            if not os.path.exists(image_path):
                print(f"错误: 文件不存在 {image_path}")
                return False

            if not os.path.isfile(image_path):
                print(f"错误: 不是文件 {image_path}")
                return False

            # 检查文件扩展名
            valid_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.gif', '.webp'}
            ext = os.path.splitext(image_path)[1].lower()

            if ext not in valid_extensions:
                print(f"错误: 不支持的图片格式 {ext}")
                return False

            # 检查文件大小（建议不超过 20MB）
            file_size = os.path.getsize(image_path)
            if file_size > 20 * 1024 * 1024:  # 20MB
                print(f"警告: 图片文件较大 ({file_size / 1024 / 1024:.2f}MB)，可能影响处理速度")

            return True

        def encode_image(self, image_path: str) -> Optional[str]:
            """编码图片为 base64"""
            try:
                with open(image_path, "rb") as image_file:
                    image_data = image_file.read()
                    return base64.b64encode(image_data).decode('utf-8')
            except Exception as e:
                print(f"图片编码失败: {e}")
                return None

        def analyze_image(self, image_path: str, prompt: str, model: str = "deepseek-chat") -> Optional[str]:
            """
            分析图片

            Args:
                image_path: 图片路径
                prompt: 提示词
                model: 模型名称

            Returns:
                识别结果
            """
            # 验证文件
            if not self.validate_image_file(image_path):
                return None

            # 编码图片
            image_base64 = self.encode_image(image_path)
            if not image_base64:
                return None

            # 构建请求
            payload = {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{image_base64}"
                                }
                            }
                        ]
                    }
                ],
                "max_tokens": 1000,
                "temperature": 0.1
            }

            # 发送请求
            try:
                print("正在调用 DeepSeek API...")
                response = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers=self.headers,
                    json=payload,
                    timeout=60
                )

                # 检查响应
                if response.status_code == 200:
                    data = response.json()
                    return data['choices'][0]['message']['content']
                else:
                    print(f"API 错误: {response.status_code}")
                    print(f"响应: {response.text}")
                    return None

            except requests.exceptions.Timeout:
                print("请求超时")
                return None
            except requests.exceptions.ConnectionError:
                print("网络连接错误")
                return None
            except Exception as e:
                print(f"未知错误: {e}")
                return None

        def analyze_formula(self, image_path: str) -> Optional[str]:
            """
            专门分析数学公式

            Args:
                image_path: 图片路径

            Returns:
                LaTeX 公式
            """
            prompt = """请识别这张图片中的数学公式。请严格遵守以下要求：

    1. 只输出 LaTeX 格式的数学公式
    2. 公式用双美元符号 $$...$$ 包裹
    3. 不要输出任何解释、说明或其他文字
    4. 确保公式准确无误
    5. 保持公式的完整结构

    如果没有识别到公式，输出：NO_FORMULA

    请现在识别："""

            result = self.analyze_image(image_path, prompt)

            if result and "NO_FORMULA" not in result:
                # 确保结果有 $$ 包裹
                if "$$" not in result and "$" in result:
                    result = f"$${result.strip('$')}$$"
                elif "$$" not in result:
                    result = f"$${result}$$"

            return result


    # 配置
    API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
    IMAGE_PATH = "fun6.png"

    # 检查文件是否存在
    if not os.path.exists(IMAGE_PATH):
        print(f"错误: 图片文件 {IMAGE_PATH} 不存在")


    print(f"正在分析图片: {IMAGE_PATH}")
    print("-" * 50)

    # 创建分析器
    analyzer = DeepSeekImageAnalyzer(api_key=API_KEY)

    # 分析公式
    result = analyzer.analyze_formula(IMAGE_PATH)

    if result:
        print("✅ 识别成功:")
        print(result)

        # 保存结果
        with open("result.txt", "w", encoding="utf-8") as f:
            f.write(result)
        print("结果已保存到 result.txt")
    else:
        print("❌ 识别失败")

