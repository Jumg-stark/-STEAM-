#!/usr/bin/env python3
"""
轻量级扑克牌点数 + 花色分类 CNN
输入: 裁切后的单张牌图像 (建议 64x64 或 96x96)
输出: rank_logits (13) + suit_logits (4)

适合已检测到牌位置后的细分类，模型体积小，可在浏览器运行。
"""

import os
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np

# ==================== 配置 ====================
IMG_SIZE = 64
BATCH_SIZE = 64
EPOCHS = 30
LR = 1e-3
DATA_ROOT = Path("datasets/card_crops")   # 结构: rank/suit/xxx.jpg 或 自定义
OUTPUT_ONNX = Path(__file__).parent.parent / "models" / "rank_suit_cnn.onnx"

RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
SUITS = ["S", "H", "D", "C"]   # Spades Hearts Diamonds Clubs

# ==================== 模型 ====================
class RankSuitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.rank_head = nn.Linear(256, 13)
        self.suit_head = nn.Linear(256, 4)

    def forward(self, x):
        feat = self.backbone(x).flatten(1)
        return self.rank_head(feat), self.suit_head(feat)


# ==================== 数据集示例（请替换为真实数据） ====================
class DummyCardDataset(Dataset):
    """演示用随机数据。实际请用真实牌面图片。"""
    def __init__(self, n=2000, transform=None):
        self.n = n
        self.transform = transform

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        # 随机彩色图模拟
        img = Image.fromarray(np.random.randint(0, 255, (IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8))
        if self.transform:
            img = self.transform(img)
        rank = random.randint(0, 12)
        suit = random.randint(0, 3)
        return img, rank, suit


def get_real_dataset(root: Path, transform):
    """假设目录结构: root/rank_suit/img.jpg  例如 AS/001.jpg, 10H/xxx.jpg"""
    samples = []
    for folder in root.iterdir():
        if not folder.is_dir():
            continue
        name = folder.name.upper()
        # 解析 rank + suit
        if len(name) >= 2:
            suit = name[-1]
            rank = name[:-1]
            if rank in RANKS and suit in SUITS:
                r_idx = RANKS.index(rank)
                s_idx = SUITS.index(suit)
                for img_path in folder.glob("*.*"):
                    samples.append((img_path, r_idx, s_idx))
    return samples


class CardCropDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, rank, suit = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, rank, suit


# ==================== 训练 ====================
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    # 使用真实数据或 dummy
    if DATA_ROOT.exists():
        samples = get_real_dataset(DATA_ROOT, transform)
        random.shuffle(samples)
        split = int(0.8 * len(samples))
        train_ds = CardCropDataset(samples[:split], transform)
        val_ds = CardCropDataset(samples[split:], transform)
        print(f"真实数据: train={len(train_ds)} val={len(val_ds)}")
    else:
        print("警告: 未找到真实数据，使用 Dummy 数据仅作演示（精度无意义）")
        train_ds = DummyCardDataset(3000, transform)
        val_ds = DummyCardDataset(500, transform)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = RankSuitCNN().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        for imgs, ranks, suits in train_loader:
            imgs = imgs.to(device)
            ranks = ranks.to(device)
            suits = suits.to(device)
            optimizer.zero_grad()
            r_logits, s_logits = model(imgs)
            loss = criterion(r_logits, ranks) + criterion(s_logits, suits)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # 验证
        model.eval()
        correct_r = correct_s = total = 0
        with torch.no_grad():
            for imgs, ranks, suits in val_loader:
                imgs = imgs.to(device)
                r_logits, s_logits = model(imgs)
                pred_r = r_logits.argmax(1).cpu()
                pred_s = s_logits.argmax(1).cpu()
                correct_r += (pred_r == ranks).sum().item()
                correct_s += (pred_s == suits).sum().item()
                total += ranks.size(0)

        rank_acc = correct_r / total
        suit_acc = correct_s / total
        print(f"Epoch {epoch:02d}  loss={total_loss/len(train_loader):.4f}  "
              f"rank_acc={rank_acc:.3f}  suit_acc={suit_acc:.3f}")

        if rank_acc * suit_acc > best_acc:
            best_acc = rank_acc * suit_acc
            torch.save(model.state_dict(), "best_rank_suit.pt")

    # 导出 ONNX
    model.load_state_dict(torch.load("best_rank_suit.pt", map_location=device))
    model.eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    OUTPUT_ONNX.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(OUTPUT_ONNX),
        input_names=["images"],
        output_names=["rank_logits", "suit_logits"],
        dynamic_axes={"images": {0: "batch"}, "rank_logits": {0: "batch"}, "suit_logits": {0: "batch"}},
        opset_version=12,
    )
    print(f"\n✅ ONNX 已导出: {OUTPUT_ONNX}")
    print(f"Rank 顺序: {RANKS}")
    print(f"Suit 顺序: {SUITS}")


if __name__ == "__main__":
    train()
