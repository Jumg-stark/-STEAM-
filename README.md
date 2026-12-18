# 德州扑克卡牌识别 + 实时胜率助手（完整工作包）

## 快速开始（网页版）

```bash
# 方式 1：一键启动
./start_web.sh

# 方式 2：手动
cd web
python3 -m http.server 8080
```

浏览器打开：**http://localhost:8080**

### 网页功能
- 屏幕捕捉 / 图片上传
- 手牌 + 公共牌选择（支持快捷按钮）
- 设置对手人数（1~9）
- **双引擎胜率计算**：
  - 转牌/河牌或组合少时 → **精确枚举**
  - 其他情况 → **蒙特卡洛 25000 次**
- 显示胜率、平局率、计算方法

---

## 目录结构

```
poker_card_project/
├── start_web.sh                 # 一键启动网页
├── README.md
├── web/                         # 网页前端（纯静态，可直接部署）
│   ├── index.html
│   ├── app.js
│   ├── equity.js                # 精确枚举 + 蒙特卡洛权益引擎
│   └── models/                  # 放训练好的 ONNX 模型
├── train/                       # 训练脚本
│   ├── train_card_detector.py   # YOLO 52 类检测 → 导出 ONNX
│   ├── train_rank_suit_cnn.py   # 轻量点数+花色分类 CNN
│   └── equity_python.py         # Python 高精度权益（py-poker-equity / eval7）
└── models/
    └── classes.txt              # 52 类名称（与 YOLO 输出对应）
```

---

## 训练自己的 ONNX 模型

### A. YOLO 目标检测（推荐，整图识别多张牌）

```bash
cd train
pip install ultralytics roboflow onnx onnxruntime opencv-python

# 1. 编辑 train_card_detector.py，填入 Roboflow API Key
# 2. 运行
python train_card_detector.py
```

完成后会生成 `models/poker_cards.onnx`。

### B. 轻量分类 CNN（已裁切单张牌）

```bash
# 准备数据：datasets/card_crops/AS/xxx.jpg 等 52 个文件夹
python train_rank_suit_cnn.py
# 输出 models/rank_suit_cnn.onnx
```

---

## Python 高精度权益计算（可选）

```bash
pip install py-poker-equity eval7
python train/equity_python.py
```

- `py-poker-equity`：翻前查表 + 翻后精确枚举（heads-up 首选）
- `eval7`：快速评估 + 多人蒙特卡洛

---

## 部署网页

整个 `web/` 目录是纯静态文件，可直接放到：

- Nginx / Apache / Caddy
- GitHub Pages / Cloudflare Pages / Vercel
- 任意静态托管

如需自动识别卡牌，把训练好的 `.onnx` 放到 `web/models/`，再接入 `onnxruntime-web` 即可。

---

## 注意事项

- 屏幕捕捉需要浏览器授权，且受同源策略限制。
- 不同扑克客户端牌面 UI 差异大，建议针对常用客户端采集数据微调模型。
- 本项目仅供学习研究使用。
