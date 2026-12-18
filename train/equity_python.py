#!/usr/bin/env python3
"""
更精确的德州扑克权益计算（Python 版）
推荐库：
  - py-poker-equity  : 翻前查表 + 翻后精确枚举（heads-up 极快）
  - eval7            : 快速评估 + 手牌 vs range
  - treys            : 经典手牌评估器

安装：
  pip install py-poker-equity eval7 treys
"""

from typing import List, Optional, Dict

def equity_with_py_poker_equity(hero: List[str], villain: List[str], board: Optional[List[str]] = None) -> Dict:
    """
    heads-up 精确权益（推荐）
    hero/villain 例: ["Ah", "Kh"]
    board 例: ["7h", "4h", "2c"] 或 None（翻前）
    """
    from py_poker_equity import get_equity
    result = get_equity(hero, villain, board=board)
    # {'a_win': 46.15, 'b_win': 53.15, 'tie': 0.70}
    equity = result["a_win"] + result["tie"] * 0.5
    return {
        "equity": round(equity, 2),
        "win": result["a_win"],
        "tie": result["tie"],
        "method": "py-poker-equity (exact/table)",
    }


def equity_with_eval7(hero: List[str], board: List[str], num_opponents: int = 1, iterations: int = 50000) -> Dict:
    """
    使用 eval7 做蒙特卡洛（支持多人）
    手牌字符串格式: 'As', 'Kd' 等
    """
    import eval7
    import random

    hero_cards = [eval7.Card(c) for c in hero]
    board_cards = [eval7.Card(c) for c in board]
    used = set(hero_cards + board_cards)

    deck = [c for c in eval7.Deck().cards if c not in used]
    wins = ties = 0

    for _ in range(iterations):
        random.shuffle(deck)
        idx = 0
        villains = []
        for _ in range(num_opponents):
            villains.append([deck[idx], deck[idx + 1]])
            idx += 2
        full_board = board_cards[:]
        while len(full_board) < 5:
            full_board.append(deck[idx])
            idx += 1

        hero_score = eval7.evaluate(hero_cards + full_board)
        best = True
        tied = False
        for v in villains:
            v_score = eval7.evaluate(v + full_board)
            if v_score > hero_score:
                best = False
                break
            if v_score == hero_score:
                tied = True
        if best:
            if tied:
                ties += 1
            else:
                wins += 1

    equity = (wins + ties * 0.5) / iterations * 100
    return {
        "equity": round(equity, 2),
        "win": round(wins / iterations * 100, 2),
        "tie": round(ties / iterations * 100, 2),
        "method": f"eval7 montecarlo ({iterations})",
    }


if __name__ == "__main__":
    # 示例
    print("=== Heads-up 精确 (py-poker-equity) ===")
    try:
        r = equity_with_py_poker_equity(["Ah", "Kh"], ["Qd", "Qs"])
        print("AKs vs QQ 翻前:", r)
        r = equity_with_py_poker_equity(["Ah", "Kh"], ["Qd", "Qs"], board=["7h", "4h", "2c"])
        print("AKs vs QQ 翻牌 7h4h2c:", r)
    except ImportError:
        print("请先 pip install py-poker-equity")

    print("\n=== 多人蒙特卡洛 (eval7) ===")
    try:
        r = equity_with_eval7(["As", "Ad"], ["Kh", "7d", "2c"], num_opponents=3, iterations=20000)
        print("AA vs 3 人 翻牌 K72:", r)
    except ImportError:
        print("请先 pip install eval7")
