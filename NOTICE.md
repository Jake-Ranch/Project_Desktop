# 第三方组件与许可证说明 / Third-Party Notices

本仓库的**自有代码**以 [MIT](LICENSE) 许可发布。
下列第三方组件由本项目调用，其版权与许可归各自作者所有，**本仓库不再分发它们的源码或二进制**。
实际许可条款以各上游官方仓库为准，此处仅作版本收录，方便使用者合规复用。

---

## 1. 运行时依赖（通过 pip 安装，不随仓库分发）

| 组件 | 用途 | 上游许可 |
|---|---|---|
| [OpenCV](https://github.com/opencv/opencv-python) | 图像处理、标定、立体匹配、透视变换 | Apache-2.0 |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) | 手部 21 关键点检测 | Apache-2.0 |
| [NumPy](https://github.com/numpy/numpy) | 数值计算 | BSD-3-Clause |
| [SciPy](https://github.com/scipy/scipy) | 二维卷积（深度补洞） | BSD-3-Clause |
| [scikit-learn](https://github.com/scikit-learn/scikit-learn) | KMeans / DBSCAN 坐标聚类 | BSD-3-Clause |
| [Numba](https://github.com/numba/numba) | 卷积核 JIT 加速（备用实现） | BSD-2-Clause |
| [Pillow](https://github.com/python-pillow/Pillow) | 生成壁纸位图、画面缩放 | MIT-CMU (HPND) |
| [Matplotlib](https://github.com/matplotlib/matplotlib) | LaTeX 公式渲染成 PNG | PSF-based |
| [pywin32](https://github.com/mhammond/pywin32) | Win32 窗口/鼠标 API | PSF-2.0 |
| [comtypes](https://github.com/enthought/comtypes) | Core Audio COM 接口（调音量） | MIT |
| [WMI](https://github.com/tjguk/wmi) | 显示器亮度控制（root\WMI） | MIT |
| [PyGetWindow](https://github.com/asweigart/PyGetWindow) | 枚举/移动窗口 | BSD-3-Clause |
| [PyAutoGUI](https://github.com/asweigart/pyautogui) | 键鼠事件发送 | BSD-3-Clause |
| [screeninfo](https://github.com/rr-/screeninfo) | 多显示器布局检测 | MIT |
| [pyperclip](https://github.com/asweigart/pyperclip) | 剪贴板写入（LaTeX 结果） | BSD-3-Clause |
| [keyboard](https://github.com/boppreh/keyboard) | 全局热键（退出/调试） | MIT |
| [EasyOCR](https://github.com/JaidedAI/EasyOCR) | 手写体 OCR 备选引擎 | Apache-2.0 |
| [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) | 公式/文字 OCR 备选引擎 | Apache-2.0 |
| [Pix2Text](https://github.com/breezedeus/pix2text) | 公式识别备选引擎（本仓库只用其 ONNX 直推路径） | 见上游仓库 LICENSE |
| [pytesseract](https://github.com/madmaze/pytesseract) + [Tesseract](https://github.com/tesseract-ocr/tesseract) | 文字 OCR 备选引擎 | Apache-2.0 |
| [Transformers](https://github.com/huggingface/transformers) · [Optimum](https://github.com/huggingface/optimum) · [ONNX Runtime](https://github.com/microsoft/onnxruntime) | 加载并运行公式识别 ONNX 模型 | Apache-2.0 · Apache-2.0 · MIT |
| [LangChain](https://github.com/langchain-ai/langchain) / OpenAI SDK | 实验性 VLM 调用（已废弃） | MIT · Apache-2.0 |

## 2. 硬件 SDK（闭源，需自行从厂商官网获取）

**Orbbec SDK / OpenNI2 运行时**：`OrbbecSDK.dll`、`*.pyd` Python 绑定、`SensorDriver_*.exe`、`OrbbecViewer` 及配套
`avcodec` / `libssl` 等动态库，均属 **Orbbec 公司的专有软件**，受其 EULA 约束，**本仓库不提供、不再分发**。
请前往 [Orbbec 开发者中心](https://developer.orbbec.com.cn/) 按型号下载对应版本 SDK 与驱动，并遵守其许可协议。

> 说明：如果你的相机是 Astra / Gemini 系列且已安装官方 OpenNI2 驱动，本仓库代码通过 `openni2` 包访问设备；
> 若使用新版 Orbbec SDK（`pyorbbecsdk`），需要按 `深度图读取.py` 的接口自行替换 20 行左右的取流代码。

## 3. 模型权重（版权归上游，本仓库不分发）

| 模型 | 来源 | 说明 |
|---|---|---|
| `models/pix2text-mfr/`（DeiT-384 + TrOCR，vocab 1200） | [breezedeus/pix2text-mfr](https://huggingface.co/breezedeus/pix2text-mfr) | **代码实际加载的就是这个**，用于「图片 → LaTeX」 |
| `mfd-onnx/mfd-v20240618.onnx`（44.6 MB） | Pix2Text 官方发布的 MFD 公式检测模型 | 已被 `if 0:` 关闭，仅作历史记录 |
| `mfr-pro-onnx/`（encoder 87.5 MB + decoder 32.0 MB，vocab 1868） | Pix2Text 的 MFR-pro 版本 | 同上，未启用；与 pix2text-mfr 的 tokenizer **不可互换** |

模型权重遵循其 Hugging Face 模型页 / 上游仓库声明的许可。请自行下载后按 README 第 4 节放到对应目录。

## 4. 明确未收录的依赖

- **Ultralytics YOLOv8**（`yolov8找手部位置.py` 原型）：上游为 **AGPL-3.0**。为避免 AGPL 传染性影响到本仓库的 MIT 许可，
  该原型**未包含在本仓库中**。如你需要它，请单独获取并遵守 AGPL-3.0。
- **DeepSeek API**（`大模型识别公式（无API失败）.py`）：属商业云服务，以 DeepSeek 服务条款为准；脚本中的 Key 一律从
  环境变量 `DEEPSEEK_API_KEY` 读取，**仓库内不含任何真实密钥**。

## 5. 字体与图片素材

- `OrbbecViewer` 自带的 `msyh.ttf`、`DroidSans.ttf` 等字体未收录（属微软/上游字体授权）。
- 仓库内 `fun*.png`、`formula*.png`、`*.jpg` 等图片为本项目自制的测试样例与演示截图，随本项目以 MIT 发布。
