# export_poker.py
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parent
H, W = 1268, 1940

# 根据这组截图目测得到的公共牌左边缘和顶部；不是通用坐标。
XS = (810, 875, 940, 1005, 1070)
Y = 581

RANKS = ("2", "4", "5", "6", "9", "A", "K")
SUITS = ("♣", "♦", "♠")

# 只用这些截图建立模板；牌位从左到右。
SEEDS = {
    "tu.png":   ("K♦", "A♣", "2♣", "4♠", "A♠"),
    "4张.png":  ("4♣", "2♣", "6♦", "5♠"),
    "5张.png":  ("4♣", "2♣", "6♦", "5♠", "9♣"),
}


def load_png(name):
    raw = np.frombuffer((ROOT / name).read_bytes(), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    if img is None or img.shape != (H, W):
        raise ValueError(f"{name} 必须是 {W}×{H} 的原始截图")
    return torch.from_numpy(img).reshape(1, 1, H, W)


def slot_features(image):
    # 图像输入为 uint8，形状 [1, 1, 1268, 1940]。
    gray = image[0, 0].float() / 255.0
    cards = torch.stack([gray[Y:Y + 78, x:x + 58] for x in XS])

    def normalize(patches):
        v = patches.flatten(1)
        v = v - v.mean(dim=1, keepdim=True)
        return v / (v.square().sum(dim=1, keepdim=True) + 1e-8).sqrt()

    # 取牌面内部，避开金色边框。右侧白底用于判断是否有正面牌。
    rank = normalize(cards[:, 5:39, 5:43])
    suit = normalize(cards[:, 42:74, 4:39])
    white = (cards[:, 9:69, 44:53] > 0.72).float().mean((1, 2))
    return rank, suit, white


def make_bank(examples, labels):
    rows = []
    for label in labels:
        row = torch.stack(examples[label]).mean(0)
        rows.append(row / row.norm().clamp_min(1e-6))
    return torch.stack(rows)


class PokerBoard(torch.nn.Module):
    def __init__(self):
        super().__init__()
        ranks = {label: [] for label in RANKS}
        suits = {label: [] for label in SUITS}

        for filename, cards in SEEDS.items():
            rank, suit, _ = slot_features(load_png(filename))
            for i, card in enumerate(cards):
                ranks[card[:-1]].append(rank[i])
                suits[card[-1]].append(suit[i])

        self.register_buffer("rank_bank", make_bank(ranks, RANKS))
        self.register_buffer("suit_bank", make_bank(suits, SUITS))

    def forward(self, image):
        rank, suit, white = slot_features(image)
        rank_scores = rank @ self.rank_bank.T  # [5, 7]
        suit_scores = suit @ self.suit_bank.T  # [5, 3]

        r, ri = rank_scores.topk(2, dim=1)
        s, si = suit_scores.topk(2, dim=1)
        present = white >= 0.70

        # 起始阈值；用另一局的截图校准，不是概率。
        known = (
            present
            & (r[:, 0] >= 0.84) & (r[:, 0] - r[:, 1] >= 0.06)
            & (s[:, 0] >= 0.84) & (s[:, 0] - s[:, 1] >= 0.06)
        )
        # -2 = 未识别到正面牌，-1 = 有疑似正面牌但不能确认牌面。
        status = torch.where(present, -1, -2)
        rank_id = torch.where(known, ri[:, 0], status)
        suit_id = torch.where(known, si[:, 0], status)
        return rank_id, suit_id, rank_scores, suit_scores, white


def main():
    path = ROOT / "poker_board.onnx"
    torch.onnx.export(
        PokerBoard().eval(),
        (load_png("tu.png"),),
        str(path),
        input_names=["image"],
        output_names=[
            "rank_id", "suit_id", "rank_scores", "suit_scores", "white_fraction"
        ],
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(str(path))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    for name, expected in [
        ("fanpai.png", ["空位"] * 5),
        ("3张.png", ["4♣", "2♣", "6♦", "空位", "空位"]),
    ]:
        rank, suit = session.run(
            ["rank_id", "suit_id"], {"image": load_png(name).numpy()}
        )
        cards = [
            "空位" if r == -2 else "未知" if r == -1 else RANKS[r] + SUITS[s]
            for r, s in zip(rank, suit)
        ]
        print(name, cards, "通过" if cards == expected else f"需检查，预期 {expected}")

    print("ONNX 已保存：", path)


if __name__ == "__main__":
    main()
