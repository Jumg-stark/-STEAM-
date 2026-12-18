#!/usr/bin/env python3
"""
德州扑克卡牌识别 - YOLO 训练 + 导出 ONNX 完整脚本
支持 52 类（点数 + 花色）目标检测

使用方法:
1. 安装依赖: pip install ultralytics roboflow onnx onnxruntime opencv-python
2. 获取 Roboflow API Key (免费注册 https://roboflow.com)
3. 修改下方 DATASET 配置，或使用本地 YOLO 格式数据
4. python train_card_detector.py
"""

import os
from pathlib import Path

# ==================== 配置 ====================
EPOCHS = 50
IMGSZ = 640
BATCH = 16
MODEL_SIZE = "yolo11s.pt"   # yolo11n.pt / yolo11s.pt / yolov8s.pt 等
PROJECT_NAME = "poker_cards"
OUTPUT_DIR = Path(__file__).parent / "runs"

# Roboflow 数据集（推荐）
# 搜索 "playing cards" 或 "poker cards" 找到 52 类数据集
# 示例: augmented-startups/playing-cards-ow27d
ROBOFLOW_API_KEY = "YOUR_ROBOFLOW_API_KEY"   # 替换为你的 key
ROBOFLOW_WORKSPACE = "augmented-startups"
ROBOFLOW_PROJECT = "playing-cards-ow27d"
ROBOFLOW_VERSION = 4

# 或者使用本地数据（YOLO 格式）
LOCAL_DATA_YAML = None  # 例如 "datasets/playing-cards/data.yaml"

# ==================== 主流程 ====================
def download_roboflow_dataset():
    """从 Roboflow 下载数据集"""
    from roboflow import Roboflow
    rf = Roboflow(api_key=ROBOFLOW_API_KEY)
    project = rf.workspace(ROBOFLOW_WORKSPACE).project(ROBOFLOW_PROJECT)
    dataset = project.version(ROBOFLOW_VERSION).download("yolov8")
    print(f"数据集已下载到: {dataset.location}")
    return Path(dataset.location) / "data.yaml"


def train_and_export():
    from ultralytics import YOLO

    # 1. 准备数据
    if LOCAL_DATA_YAML:
        data_yaml = LOCAL_DATA_YAML
    else:
        if ROBOFLOW_API_KEY == "YOUR_ROBOFLOW_API_KEY":
            raise ValueError(
                "请设置 ROBOFLOW_API_KEY，或提供 LOCAL_DATA_YAML 本地数据集路径。\n"
                "免费注册: https://roboflow.com  → 创建 API Key"
            )
        data_yaml = download_roboflow_dataset()

    print(f"使用数据配置: {data_yaml}")

    # 2. 加载预训练模型
    model = YOLO(MODEL_SIZE)
    print(f"加载模型: {MODEL_SIZE}")

    # 3. 训练
    results = model.train(
        data=str(data_yaml),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        project=str(OUTPUT_DIR),
        name=PROJECT_NAME,
        exist_ok=True,
        patience=15,
        save=True,
        plots=True,
        device=0 if __import__("torch").cuda.is_available() else "cpu",
    )

    # 4. 验证
    metrics = model.val()
    print(f"mAP50: {metrics.box.map50:.4f}  mAP50-95: {metrics.box.map:.4f}")

    # 5. 导出 ONNX
    best_pt = OUTPUT_DIR / PROJECT_NAME / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = Path(results.save_dir) / "weights" / "best.pt"

    export_model = YOLO(str(best_pt))
    onnx_path = export_model.export(
        format="onnx",
        dynamic=True,          # 支持动态 batch
        simplify=True,         # 简化图
        opset=12,
        imgsz=IMGSZ,
    )
    print(f"\n✅ ONNX 模型已导出: {onnx_path}")

    # 6. 复制到 models 目录方便使用
    import shutil
    models_dir = Path(__file__).parent.parent / "models"
    models_dir.mkdir(exist_ok=True)
    target = models_dir / "poker_cards.onnx"
    shutil.copy(onnx_path, target)
    print(f"✅ 已复制到: {target}")

    # 同时导出类别名
    names = export_model.names
    with open(models_dir / "classes.txt", "w", encoding="utf-8") as f:
        for i in range(len(names)):
            f.write(f"{names[i]}\n")
    print(f"✅ 类别文件: {models_dir / 'classes.txt'}")

    return target


if __name__ == "__main__":
    train_and_export()
