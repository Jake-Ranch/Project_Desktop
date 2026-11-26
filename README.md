# 低成本多功能投影灯 · Project_Desktop

> 把 Windows 桌面直接投影到白纸一样的桌面上，然后用**手指**去点它、画它、擦它。
> 一台上千元的「投影键盘」只能固定几颗按键；这套方案把**整个桌面**投出来，并且真的可以被触摸操作。

<p align="left">
  <img alt="platform" src="https://img.shields.io/badge/platform-Windows%2010%20%2F%2011-0078D4">
  <img alt="python" src="https://img.shields.io/badge/python-3.8%20%7C%203.10-3776AB">
  <img alt="opencv" src="https://img.shields.io/badge/OpenCV-4.x-5C3EE8">
  <img alt="mediapipe" src="https://img.shields.io/badge/MediaPipe-Hands-0097A7">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-green">
</p>

![桌面投影操作演示](docs/images/hero-tabletop-desktop.jpg)

**▶ 完整演示视频（2 分 07 秒 · 1280×720）：[点此播放 / 下载](https://github.com/Jake-Ranch/Project_Desktop/releases/download/v1.0.0/demo-720p.mp4)**

![手势绘制动画预览](docs/images/teaser.webp)

---

## 目录

- [1. 这是什么](#1-这是什么)
- [2. 硬件构成](#2-硬件构成)
- [3. 功能特性](#3-功能特性)
- [4. 系统架构](#4-系统架构)
- [5. 代码地图](#5-代码地图)
- [6. 手势与指令](#6-手势与指令)
- [7. 快速开始](#7-快速开始)
- [8. 标定流程](#8-标定流程)
- [9. 公式识别方案](#9-公式识别方案)
- [10. 设计取舍与已知限制](#10-设计取舍与已知限制)
- [11. Roadmap](#11-roadmap)
- [12. 常见问题](#12-常见问题)
- [13. 许可证与第三方声明](#13-许可证与第三方声明)
- [English Overview](#english-overview)

---

## 1. 这是什么

一台「投影仪 + 深度相机」吊装在桌面上方，向下把 Windows 的第二个屏幕投射到桌面的白纸上。
相机同时看清两件事：**投影出来的画面** 和 **手指在桌面上的位置**。

于是屏幕上的所有交互都被搬到了桌面上：

- 手指移动到哪，投影里的光标就跟到哪；
- 食指往桌面按下去，就是一次「鼠标左键单击」——判据不是手势，而是**深度**（指尖真的压到桌面了）；
- 用「手枪」手势待机，掐住扳机做单击/双击/长按；长按 0.8 s 进入画笔，直接在纸上写字；
- 双手一框 = 拍照取景框；双手一捏 = 拖拽缩放窗口；
- 纸上手写的公式，识别成 LaTeX 存进剪贴板，还能渲染成图片投影回来。

它同时是一个**桌面白板**：一个全屏、置顶、白底透明的 Tkinter 浮层，把光标、笔迹、尺子、橡皮擦、调色盘直接画在投影画面上，而鼠标事件穿透它落到真正的 Windows 桌面上。

整个项目 **5,806 行 Python**（31 个模块），没有训练任何模型，全部由几何标定 + MediaPipe 关键点 + OpenCV 拼出来。

<p align="center"><img src="docs/images/hardware-setup.jpg" width="620" alt="硬件吊装实拍"></p>

---

## 2. 硬件构成

| 部件 | 型号 / 参数 | 在项目里的作用 |
|---|---|---|
| 深度相机 | Orbbec（奥比中光）深度相机，640×480，**基线 25 mm**（`base_data.py: baseline_mm=25`） | 取桌面深度，判断「手指有没有真的按下去」；也能走双目自算深度（65 mm 基线分支） |
| 俯视彩色相机 | 普通 USB 摄像头 / 相机彩色通道，640×480 | 手势识别的主视角（`cv2.VideoCapture(1)`） |
| 投影仪 | 任意支持 1280×720 及以上的短焦投影仪 | 作为 Windows 的**第二块屏幕**（扩展屏），把桌面投到台面 |
| 台面 | A4 白纸或白色亚克力 | 投影面 + 触摸面 |
| 支架 | 相机与投影仪共轴吊装，距台面约 60 cm（`mean_dpt ≈ 630 mm`） | 保证相机视场与投影视场大致同心 |
| 主机 | 带独显/核显的 Windows 笔记本即可 | 推理 MediaPipe + ONNX 公式模型 |

> **关键前提**：投影仪在 Windows 里必须是一块**独立的扩展屏**，而且要在「显示设置」里被摆到主屏的**左侧**。
> 代码里 `pianyi = [-side_table_w, 0]`（`base_data.py:198`）就是这个假设；副屏在右边会让所有光标坐标整体偏移一个屏宽。

<p align="center"><img src="docs/images/gesture-drawing.jpg" width="700" alt="在桌面上长按落笔"></p>

---

## 3. 功能特性

| 能力 | 实现要点 | 代码位置 |
|---|---|---|
| 光标跟随 | MediaPipe 21 关键点 → 手腕/食指坐标，EMA 平滑（`0.95*新 + 0.05*旧`），三帧多数票去抖 | `骨架识别并转指令.py` |
| 单指点击 | 指尖邻域深度均值 vs 桌面基准深度；`dpt_gate` 判「按下/抬起」 | `骨架识别并转指令.py` + `深度图读取.py` |
| 单击 / 双击 / 长按 | `click_time=0.4s` 为界：<0.4 s 单击，<0.8 s 双击，>0.8 s 长按进画笔 | `执行指令.py` |
| 双手操作 | 双手同势 + 间距判定 → 取景拍照 / 拖拽缩放 / 暂停执行 | `骨架识别并转指令.py` `reco2order()` |
| 透明白板浮层 | Tkinter `overrideredirect` + `-topmost` + `-alpha 0.9` + `-transparentcolor white`，色键透明 | `额外透明桌面.py` |
| 画笔 / 橡皮 | 笔迹点按 `0.7/0.3` 指数平滑后连线；橡皮 = 用白色重绘（等于色键「擦掉」） | `额外透明桌面.py` |
| 尺子 | 旋转矩阵算刻度端点，`pixel_width=24` 像素 ≈ 1 cm（按投影尺寸标定） | `额外透明桌面.py:67` |
| 调色盘 | 以手腕为圆心按角度分布 8 种颜色，拇指-食指夹角选色 | `select_color_by_angle()` |
| 窗口抓取 / 拖拽 / 关闭 | `pygetwindow` 枚举窗口，`MoveWindow`/`resize`，拖到右下角「垃圾桶」区域松手即关闭 | `执行指令.py` + `屏幕显示和鼠标控制函数.py` |
| 滚轮 | 双指上下滑动 → `mouse_event(MOUSEEVENTF_WHEEL)` 连续注入 | `ultra_fast_scroll()` |
| 手写公式 → LaTeX | 裁剪笔迹 → ONNX 模型（DeiT + TrOCR）推理 → 写剪贴板 | `公式识别.py` |
| LaTeX 渲染回投影 | matplotlib mathtext → PNG → 作为图片画在浮层上 | `Latex公式合成.py` |
| 亮度 / 音量 | WMI `root\WMI` 调背光；Core Audio COM 接口调主音量 | `音量和亮度控制.py` |
| 跨屏 | 手势拖到屏幕边缘持续 1 s，自动在「俯视相机」和「前置相机」之间切换 | `执行指令.py` |

<p align="center"><img src="docs/images/formula-recognition.jpg" width="700" alt="手写公式识别为 LaTeX"></p>

---

## 4. 系统架构

```
                 ┌── Orbbec 深度相机（吊装，向下看桌面）
                 │        └─ 640×480 深度 → "手指按到桌面了吗"
   投影仪 ────────┤
   （第二屏）      └── 彩色相机
        │                 └─ 640×480 彩色 → MediaPipe 21 关键点 → 手势
        ▼
  ┌───────────────┐        ┌──────────────────────────────────────────┐
  │ Windows 桌面   │        │  Tkinter 透明浮层（副屏全屏）             │
  │ （扩展屏 = 桌面）│  ←──  │  光标 / 笔迹 / 尺子 / 调色盘 / 工具箱图标  │
  └───────────────┘        └──────────────────────────────────────────┘
        ▲                                  ▲
        │ Win32 鼠标 / 窗口操作              │ Queue（7 个队列，20 Hz 轮询）
        └────────────── ORDER ──────────────┘
                          ▲
               手势识别 → 指令序列 order
```

核心数据流（`单手逻辑.py` 主循环）：

```mermaid
flowchart TD
    A["Orbbec 深度流<br/>get_dpt()"] --> B["深度图 640×480<br/>零值补洞 + 形态学去噪"]
    C["彩色帧<br/>VideoCapture(1)"] --> D["梯形校正<br/>warpPerspective"]
    D --> E["MediaPipe Hands<br/>21 关键点 × 1~2 只手"]
    E --> F["坐标反向映射<br/>transform_points"]
    B --> G["深度点击判定"]
    F --> G
    G --> H["手势状态机<br/>16 种手势 + 三帧多数票"]
    H --> I["order 序列<br/>reco2order()"]
    I --> J["ORDER.do_order()<br/>坐标 fix_xy → 裁剪 → 屏幕坐标"]
    J --> K["Win32 鼠标注入<br/>SetCursorPos / mouse_event"]
    J --> L["浮层绘制<br/>Queue → Tk Canvas"]
    J --> M["公式识别 / LaTeX 渲染<br/>剪贴板"]
    L --> N["投影仪（第二屏）"]
```

---

## 5. 代码地图

> 所有模块名保持中文原名，**不要重命名**——项目内大量使用 `from 模块名 import *`，改名会直接断掉全部 import。
> 所有脚本必须**在仓库根目录运行**：`base_data.py` 用相对路径读取 `kxmxkymy.npz`、`M_stretch.npy`、`config_table.json` 和一批 PNG 图标。

### 5.1 配置与运行时

| 文件 | 职责 |
|---|---|
| `base_data.py` | **全局配置中心**。开关（`double_eye`/`need_top`/`need_dpt`/`need_action`）、时序阈值（`click_time=0.4`、`smooth_landmark=0.95`、`histroy_time=3`）、深度参数（`dpt_gate`、`hand_thick=13`、`dpt_read_range=50`）、双屏布局检测、`HandGesture` 16 枚枚举、`tool_kit_pos` 工具箱坐标。**import 即打开两个摄像头并读取 4 个标定文件**，所以缺文件会直接启动失败。 |

### 5.2 感知层

| 文件 | 职责 |
|---|---|
| `骨架识别并转指令.py` | **项目心脏（546 行）**。`GestureRecognizer`：MediaPipe → 左右手判定（用 `landmarks[1].x - landmarks[0].x` 而非 handedness，因为镜像取景）/ 双手重叠过滤 / 指节夹角判指伸直与弯曲 / 16 种手势 / 深度点击 / 三帧多数票 / `reco2order()` 输出指令序列。 |
| `深度图读取.py` | Orbbec 深度流（OpenNI2）。`get_dpt()` 返回 480×640 的 mm 矩阵，默认上下翻转以对齐彩色图。 |
| `边缘获取中心位置.py` | 从深度 mask 找指尖（凸包 + convexityDefects），以及**5 种深度补洞实现**的演进史：双重 for → scipy 卷积 → numba JIT → `sliding_window_view` 向量化（最终采用，`time=2` 迭代）。 |
| `圆形圆心检测.py` | HSV 阈值 + 形态学 + `HoughCircles` 找投影出来的标定圆点，用于手指-投影对齐。 |
| `聚类降噪.py` | 一维坐标聚类取主簇均值（KMeans / DBSCAN / 简单断簇三选一），抑制抖动。 |

### 5.3 交互与呈现层

| 文件 | 职责 |
|---|---|
| `额外透明桌面.py` | **全屏透明画布（901 行）**。`SafeFloatingCursor` 独占一个 daemon 线程跑 Tk 主循环；识别线程只往 7 个 `Queue` 里 `put`，GUI 线程用 `root.after(50)`（约 20 Hz）取出后绘制。提供 `draw_png/draw_rect/draw_line/draw_ruler_by_line/draw_circle/draw_color_palette/start_drawing/draw_to/erase_at/update_position` 等接口，模块级单例 `tk_cursor`。 |
| `执行指令.py` | **指令状态机（386 行）**。`ORDER.do_order()` 把 `order` 列表翻译成动作：坐标 `fix_xy()` 校正 → 裁剪到 `[0,1)` → 乘副屏尺寸 → 加 `pianyi` 得屏幕绝对坐标；处理单击/双击/长按、画笔、橡皮、调色盘、工具箱呼出（手腕横移 > 320 px）、窗口拖拽、滚轮、跨屏切换。 |
| `屏幕显示和鼠标控制函数.py` | Win32 鼠标注入（`SetCursorPos` / `mouse_event`）、窗口枚举与移动缩放（`pygetwindow` / `win32gui`）。 |
| `音量和亮度控制.py` | WMI 调屏幕背光；手写 COM 接口（`IMMDeviceEnumerator` → `IAudioEndpointVolume`）调主音量；`get_soft_keyboard()` 发软键盘热键。 |
| `设置桌面背景色.py` | 生成纯色 BMP 并 `SystemParametersInfoW` 设为壁纸——标定时需要铺成纯白/纯黑。 |

### 5.4 标定与几何

| 文件 | 职责 |
|---|---|
| `拍摄棋盘格并存到本地.py` | 采集 9×8 内角点棋盘格图到 `left/`、`right/`。 |
| `拍摄标定计算内参矩阵.py` | 单目相机标定（`CameraCalibrator`），输出 `camera_calibration.npz` + `camera_parameters.txt`。实测重投影误差 **0.019 px**。 |
| `标定得到内参矩阵.py` | 双目标定：`calibrateCamera ×2` → `stereoCalibrate(CALIB_FIX_INTRINSIC)` → `stereoRectify` → 生成 `stereo_calibration_<时间戳>.npz`（含 `K1 D1 K2 D2 R T E F R1 R2 P1 P2 Q map_*` 与误差）。 |
| `捕获四角并拉伸.py` | **梯形（透视）校正**：阈值 → `findContours` → `approxPolyDP` → `getPerspectiveTransform` → `warpPerspective`，得到 `M_stretch.npy`；`transform_points()` 支持用 `inv(M)` 把点反向投回原图。 |
| `初始化画面拉伸.py` | 把桌面铺成白屏、拍一张、自动找投影矩形四角，落盘 `M_stretch.npy / src_pts.npy / dst_pts.npy`。 |
| `初始化深度桌面.py` | 对 100 帧深层图逐像素取非零均值，生成 `config_table.json`（640 条基线深度），作为「手指按下」的参考平面。 |
| `初始化手指对齐.py` | 在副屏画 3×3 共 9 个圆点，让相机看到它们，拟合「相机归一化坐标 ↔ 桌面归一化坐标」的逐轴线性映射 `kx, mx, ky, my`（存 `kxmxkymy.npz`）。`fix_xy()` 就是这套映射的运行时版本。 |
| `黑白双目读取图像并实时矫正.py` | 立体校正 + SGBM 视差 → 深度，标定结果的可视化验证。 |
| `鼠标点击获取双目深度.py` | 鼠标点一下，打印该点视差/深度，方便现场调 `SGBM` 参数。 |

### 5.5 公式识别与渲染

| 文件 | 职责 |
|---|---|
| `公式识别.py` | **多引擎试验场**，最终启用的是最下面 `elif 1:` 分支：`models/pix2text-mfr` 的 DeiT + TrOCR ONNX 直推（`TrOCRProcessor + ORTModelForVision2Seq`）。其余 Pix2Text / PaddleOCR / EasyOCR / Tesseract 分支均被 `if 0:` 关闭。 |
| `Latex公式合成.py` | LaTeX → PNG（matplotlib `usetex` 渲染），供投影回桌面。 |
| `大模型识别公式（无API失败）.py` | 早期尝试用 DeepSeek 多模态 API 识别手写公式，实测不稳定后放弃。**API Key 一律从环境变量 `DEEPSEEK_API_KEY` 读取，仓库内不含任何真实密钥。** |
| `easyocr识别汉字英文数字.py`、`test.py`、`字符串存到剪切板.py`、`本地软件打开图片.py`、`鼠标抓取框并拖动.py`、`双手操作逻辑main.py` | 零散的实验片段与工具函数。其中 `双手操作逻辑main.py` 是**未完成的早期草稿**（没有任何 import，依赖外部注入全局变量），不能独立运行，仅作历史参考。 |

---

## 6. 手势与指令

### 6.1 16 种手势（`HandGesture`，`base_data.py:271`）

| 值 | 枚举 | 含义 | 判定条件（节选） |
|---|---|---|---|
| 0 | UNKNOWN | 有手但无法归类 | 所有分支未命中 |
| 1 | PISTOL | 手枪（待机态） | 食指直、其余弯；食指轴与竖直方向夹角 70°–120° |
| 2 | PISTOL_OVER | 扣扳机（触发单击） | 同上，且食指-拇指夹角 ≤70° |
| 3 | TWO_FINGERS | 食中二指并拢 | 两指均直、无名指小指弯，指尖夹角 <15° |
| 4 | TWO_FINGERS_SPLIT | 食中二指分开 | 同上，夹角 ≥15° |
| 5 | HAND_CLOSED | 握拳 | 五指全弯（<110°） |
| 6 | HAND_OPEN | 五指张开 | 五指全直（>120°） |
| 7 | GOOD | 拇指横划（呼出工具箱） | 拇指张开（>70°）且其余四指全弯 |
| 8 | POINT_DOWN | 食指点击（按下） | 仅食指直 + 俯视相机 + 指尖处深度均值 > `dpt_gate` |
| 9 | POINT_UP | 抬起 | 同 8，深度均值 ≤ `dpt_gate` |
| 10 | PINCHR | 中指点击（右键按下） | 食指伸直 >160°，`‖tip12-thumb‖ < ‖tip12-pip12‖` |
| 11 | PINCHR_OUT | 右键抬起 | 同上，距离关系反转 |
| 12 | PINCH | 拇指食指捏合 | 食指不直，`‖tip8-thumb‖ < ‖tip8-dip8‖` |
| 13 | PINCH_OUT | 松开 | 同上，距离关系反转 |
| 14 | NO_HAND | 视野内无手 | MediaPipe 无输出 |
| 15 | THAND | T 型手势（暂停执行） | 食指与中指伸直成 T 形；双手同时出现并靠近时切换 `need_action` |

### 6.2 指令表（`ORDER.do_order`）

| order | 动作 | 关键调用 |
|---|---|---|
| `ready_photo` / `photo` | 双手取景 → 截取框内画面存 `shot.png` 并打开 | `cv2.rectangle`、`tk_cursor.draw_rect`、`open_local_image` |
| `ready_resize` / `resize` | 双手缩放窗口；尺子工具下改为画旋转尺子 | `move_window`、`resize_window`、`draw_ruler_by_line` |
| `ready_grasp` / `grasp` | 抓取窗口跟随手腕移动；拖到右下角垃圾桶区域松手即关闭窗口 | `list_all_windows`、`get_window_under_mouse`、`move_window` |
| `roll` / `ready_roll` | 双指滑动驱动滚轮 | `ultra_fast_scroll` |
| `down_mouse` / `up_mouse` | 左键按下 / 抬起，并区分单击、双击、长按（画笔）、图标命中 | `mouse_down('L')`、`start_drawing`、`draw_to`、`save_canvas_as_image` |
| `down_mouseR` / `up_mouseR` | 右键单击 | `mouse_down('R')`、`mouse_up('R')` |
| `tool` | 手腕横移超过 `tool_out_gate`（320 px）呼出/收回底部工具箱 | `draw_png`、`move_out_png` |
| `None` | 无手，仅执行复位与超时兜底 | `cancel_left_mouse` |

---

## 7. 快速开始

### 7.1 环境要求

- Windows 10 / 11（项目重度依赖 `pywin32`、`comtypes`、`wmi`、`pygetwindow`，**不支持 Linux / macOS**）
- Python **3.8 – 3.10**
- 两块屏幕：主屏工作，副屏（投影仪）**摆在主屏左侧**

```bash
git clone https://github.com/Jake-Ranch/Project_Desktop.git
cd Project_Desktop

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

只跑主交互流程，`requirements.txt` 就够了。
`公式识别.py` 的顶部把四家 OCR 引擎全 import 了，想用公式识别请再装：

```bash
pip install -r requirements-optional.txt
```

### 7.2 相机 SDK（必须自己下载）

本仓库**不包含**奥比中光的任何二进制（`OrbbecSDK.dll`、`*.pyd`、`SensorDriver_*.exe` 属闭源软件，见 [NOTICE.md](NOTICE.md)）。
请到 [Orbbec 开发者中心](https://developer.orbbec.com.cn/) 下载与你相机型号匹配的：

1. **设备驱动**（安装后 `设备管理器` 里能看到相机）
2. **OrbbecSDK Python 绑定**：把 `*.pyd` 与 `OrbbecSDK.dll`、`OpenNI2.dll` 放到**本仓库根目录**
3. **OpenNI2 驱动**（`OpenNI2/Drivers/orbbec.dll`），供 `深度图读取.py` 的 `openni2` 使用

放好后自检：

```bash
python 深度图读取.py     # 应弹出一个深度图窗口
```

### 7.3 公式识别模型（必须自己下载）

```bash
pip install huggingface_hub
huggingface-cli download breezedeus/pix2text-mfr --local-dir models/pix2text-mfr
```

目录里需要有 `encoder_model.onnx`、`decoder_model.onnx`、`tokenizer.json`、`preprocessor_config.json` 等文件。
（`mfd-onnx/`、`mfr-pro-onnx/` 是历史遗留、代码里已被 `if 0:` 关闭，不必下载。）

### 7.4 首次标定（做一次，之后复用）

```bash
# 1) 梯形校正：投影白屏 → 相机自动找四角 → 生成 M_stretch.npy / src_pts.npy / dst_pts.npy
python 初始化画面拉伸.py

# 2) 桌面基准深度：100 帧深度取均值 → 生成 config_table.json
python 初始化深度桌面.py

# 3) 手指-投影对齐：投影 3×3 圆点 → 拟合线性映射 → 生成 kxmxkymy.npz
python 初始化手指对齐.py
```

也可以让 `单手逻辑.py` 一键跑完整套：把第 11 行的 `init_take_photo_all_white` 改成 `1`。

### 7.5 运行

```bash
python 单手逻辑.py
```

- `ESC` 退出（同时监听 `cv2.waitKey` 与 `keyboard` 全局热键）
- 会弹出 3 个调试窗口：`Gesture Recognition`（原始帧）、`M Stretch Frame`（校正后的帧）、`Dpt`（深度图）
- 不想看就把 `base_data.py` 里的 `show_pic` / `show_dpt_pic` 置 0

`base_data.py` 里最常改的 4 个开关：

| 变量 | 默认 | 说明 |
|---|---|---|
| `double_eye` | `0` | `0` = 深度相机（IR+RGB，25 mm 基线）；`1` = 双目自算深度（65 mm 基线） |
| `need_top` | `True` | 用吊装俯视相机（`VideoCapture(1)`）；`False` 用前置摄像头 |
| `need_dpt` | `0` | 是否启用深度（关掉就没有「单指下压点击」） |
| `need_action` | `1` | 只识别不执行（调试用，设为 `0` 时不动鼠标） |

---

## 8. 标定流程

三条链路彼此独立，**谁缺失谁报错**，建议按顺序做：

```
① 几何：投影矩形 → 透视矩阵
   初始化画面拉伸.py ──► M_stretch.npy / src_pts.npy / dst_pts.npy
        │
        └─ 供 骨架识别并转指令.py 把相机画面「掰正」成桌面坐标系

② 深度：桌面参考平面
   初始化深度桌面.py ──► config_table.json（640 条基线深度）
        │
        └─ 供 base_data.py 计算 dpt_gate，判定手指是否按下

③ 手眼：相机坐标 → 投影坐标
   初始化手指对齐.py ──► circle_pos.npz ──► kxmxkymy.npz (kx, mx, ky, my)
        │
        └─ 供 执行指令.fix_xy() 把指尖坐标映射到屏幕像素

（可选）相机内参 / 双目立体校正
   拍摄棋盘格并存到本地.py → 拍摄标定计算内参矩阵.py → camera_calibration.npz + camera_parameters.txt
                            标定得到内参矩阵.py     → stereo_calibration_*.npz
```

几个容易踩的点：

- **棋盘格参数有两套**：单目标定 `main()` 里实际生效的是 `(9,8)` / `16.2 mm`；双目标定是 `(8,9)` / `16 mm`。文件头的「11×13 / 4 mm」是残留文案，别信。
- 双目标定至少需要 **5 对**有效棋盘图，且 `stereoRectify` 之后窗口会 `waitKey(0)` 阻塞，无 GUI 环境会卡住。
- `初始化画面拉伸.py` 里相机索引硬编码为 `1`，与 `base_data.py` 里的 `cap` 是同一个设备，**不要同时开两个进程**。
- 手臂/相机动过之后，③ 必须重做；只挪投影仪则 ① 重做。

---

## 9. 公式识别方案

演进过程（`公式识别.py` 里 8 个互斥分支就是这段历史的化石）：

| 方案 | 结论 | 原因 |
|---|---|---|
| DeepSeek 多模态 API | ❌ 放弃 | `deepseek-chat` 是纯文本模型不收图；且联网延迟不可接受 |
| PaddleOCR / PP-StructureV3 | ❌ 关闭 | 环境重、对**手写**公式识别率差 |
| EasyOCR + Tesseract | ❌ 关闭 | 只能认印刷体，公式结构全丢 |
| Pix2Text 包（MFD + MFR-pro） | ❌ 关闭 | 依赖链长，检测+识别两段式对单行公式过重 |
| **pix2text-mfr ONNX 直推** | ✅ **最终采用** | 一个 DeiT-384 编码器 + TrOCR 解码器，单次前向直接出 LaTeX，无需装 Pix2Text |

最终管线：

```
浮层笔迹 → 保存 PNG → HSV 掩膜裁掉背景 → TrOCRProcessor 预处理
        → ORTModelForVision2Seq.generate() → batch_decode → 文本清理 → LaTeX
        → pyperclip 写入剪贴板 → （可选）matplotlib 渲染成 PNG 投回桌面
```

<p align="center"><img src="fun5.png" width="420" alt="手写公式样例"></p>

> 仓库里的 `fun*.png` 就是这套流程的回归测试样本，`fun.png` 是渲染输出的默认文件名。

---

## 10. 设计取舍与已知限制

**做的很「土」但有效的地方**

- 不用模型判断点击，而用**深度**：这是整套方案里最可靠的一环，比任何手势分类器都稳。
- 不自己做投影内容，而是**直接投 Windows 桌面**：等于白嫖了操作系统上所有软件。
- 超层用 Tkinter 而不是 OpenGL/DirectX 叠加层：写完就能跑，代价见下。

**已知问题（欢迎 PR）**

1. **`base_data.py` 在 import 阶段就产生副作用**：打开两个摄像头、读取 4 个标定文件、初始化 Tk 窗口。缺任何一个文件直接崩，也无法单元测试。
2. **`深度图读取.py` 的 16 位拆包用 `*255` 而非 `*256`**，深度值有 `-dpt2` 量级的误差（约 1 mm 内，实际影响不大但确实不对）。
3. **`dpt_gate` 的符号**：`base_data.py:41` 是 `-30`，导致 `dpt_value > dpt_gate` 恒为真，点击判定实际退化成「只要手在俯视相机里就算按下」。本意应是 `mean_dpt - 30`（代码里残留的注释 `# dpt_gate = mean_dpt-30` 印证了这一点）。
4. **鼠标注入缺 `MOUSEEVENTF_ABSOLUTE`**：`mouse_event` 的 x/y 实参无效，位置完全靠 `SetCursorPos`，在高 DPI 缩放下会漂。
5. **浮层线程不安全**：`clear_line / clear_rect / select_color_by_angle` 由识别线程直接操作 Canvas，偶发 Tk 崩栈。
6. **`音量和亮度控制.py` 在 import 时就取 `WmiMonitorBrightnessMethods()[0]`**：外接显示器/台式机会 `IndexError`。这条 import 链挂在 `执行指令.py` 上，等于没有笔记本内屏就起不来。
7. **`双手操作逻辑main.py` 是未完成草稿**，无 import、变量全靠外部注入，不要当入口用。
8. **`鼠标抓取框并拖动bug.py` 是一个损坏的 PNG 文件**（扩展名是 .py，内容不是源码），已从仓库移除。
9. **`聚类降噪.py` 是死代码**：`初始化手指对齐.py` 复制了一份同样的实现而没有 import 它，两份已开始漂移。

---

## 11. Roadmap

- [ ] 把 `base_data.py` 拆成 `config.py`（纯数据）+ `runtime.py`（延迟初始化摄像头）
- [ ] 所有标定文件缺失时给出可操作的报错，而不是 import 崩栈
- [ ] `公式识别.py` 的 OCR 引擎改成按需 lazy import，`requirements.txt` 瘦身到 12 个包
- [ ] 用 `SendInput` + `MOUSEEVENTF_ABSOLUTE` 替换 `mouse_event`，并声明 DPI 感知
- [ ] 浮层改为单一渲染线程 + 双缓冲，消除跨线程 Canvas 操作
- [ ] 提供 `pyorbbecsdk` 版取流实现（新版 Orbbec SDK 已不再走 OpenNI2）
- [ ] 打包成 PyInstaller 单文件 exe

---

## 12. 常见问题

**Q：能不能不用深度相机，只用普通摄像头？**
可以。把 `need_dpt` 设为 `0`，但会失去「单指下压点击」——只能靠手势（PISTOL_OVER）触发单击。

**Q：投影仪必须放左边吗？**
代码里是这么假设的。如果放右边，把 `base_data.py` 的 `pianyi = np.array([-side_table_w, 0])` 改成 `np.array([main_table_w, 0])`。

**Q：为什么 `python 单手逻辑.py` 一启动就报 `FileNotFoundError: kxmxkymy.npz`？**
标定文件没生成。先按 [7.4](#74-首次标定做一次之后复用) 跑一遍标定，或把 `init_take_photo_all_white` 设为 `1`。

**Q：公式识别报 `模型路径不存在`？**
按 [7.3](#73-公式识别模型必须自己下载) 下载模型到 `models/pix2text-mfr/`。

**Q：会不会偷偷上传我的画面？**
不会。除 `大模型识别公式（无API失败）.py` 这个已废弃脚本外，**全流程本地推理、零网络请求**；该脚本也只有在你主动填 `DEEPSEEK_API_KEY` 并运行时才会联网。

---

## 13. 许可证与第三方声明

- 本仓库**自有代码**：[MIT](LICENSE) © 2026 Jake-Ranch
- 第三方组件（OpenCV / MediaPipe / ONNX Runtime / pywin32 等）的许可证、**未收录的闭源 Orbbec SDK**、**未分发的模型权重**、
  以及被刻意排除的 **AGPL-3.0 组件（Ultralytics YOLOv8）**，全部列在 [NOTICE.md](NOTICE.md)。
- 仓库内**不含任何 API Key、账号、个人路径**。所有密钥类配置一律走环境变量：
  ```powershell
  $env:DEEPSEEK_API_KEY = "你的 key"
  ```
- 如果你要基于本项目做商业产品，注意：`NOTICE.md` 里的 Apache-2.0 组件需要保留版权声明；Orbbec SDK 需另行获得厂商授权。

---

## English Overview

**Project_Desktop** is a low-cost interactive tabletop projector: an Orbbec depth camera and a pico projector are
mounted above a desk, projecting a real Windows desktop onto a sheet of paper. The camera watches the projected image
and the user's hand at the same time, so the whole desktop becomes touchable with bare fingers.

Highlights:

- **Depth-based click** instead of gesture classification — the fingertip actually has to reach the table surface.
- **16 hand gestures** from MediaPipe landmarks (pistol, pinch, T-pose, two-finger scroll…), debounced by a 3-frame majority vote.
- **Keystone correction** by detecting the projected quadrilateral and warping the camera image into table coordinates.
- **Transparent Tkinter overlay** (colour-key + topmost + 0.9 alpha) draws the cursor, brush strokes, ruler and colour
  palette on top of the projection, while mouse events pass through to the real desktop.
- **Handwritten formula → LaTeX** with a local DeiT + TrOCR ONNX model, straight into the clipboard.

5,806 lines of Python across 31 modules, no trained models of its own — pure geometry, OpenCV and MediaPipe.
Windows-only. Licensed MIT. Third-party notices in [NOTICE.md](NOTICE.md).

**[▶ Watch the 2-minute demo](https://github.com/Jake-Ranch/Project_Desktop/releases/download/v1.0.0/demo-720p.mp4)**
