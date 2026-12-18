/**
 * 德州扑克权益计算器（更精确版本）
 * - 河牌 / 转牌 / 人数少时：精确枚举
 * - 其他情况：高质量蒙特卡洛
 * 支持 1~9 个对手
 */

const RANKS = "A23456789TJQK";
const SUITS = "shdc";

function parseCard(str) {
  if (!str) return null;
  str = String(str).trim().toUpperCase().replace("10", "T");
  if (str.length < 2) return null;
  const rank = str.slice(0, -1);
  const suit = str.slice(-1).toLowerCase();
  if (!RANKS.includes(rank) || !SUITS.includes(suit)) return null;
  return rank + suit;
}

function cardToInt(card) {
  return RANKS.indexOf(card[0]) * 4 + SUITS.indexOf(card[1]);
}

function intToCard(i) {
  return RANKS[Math.floor(i / 4)] + SUITS[i % 4];
}

/* ========== 快速 7 张牌评估 ========== */
function evaluate7(cards) {
  const n = cards.length;
  const ranks = new Array(n);
  const suits = new Array(n);
  for (let i = 0; i < n; i++) {
    ranks[i] = Math.floor(cards[i] / 4);
    suits[i] = cards[i] % 4;
  }

  const suitCount = [0, 0, 0, 0];
  for (let i = 0; i < n; i++) suitCount[suits[i]]++;
  let flushSuit = -1;
  for (let s = 0; s < 4; s++) if (suitCount[s] >= 5) flushSuit = s;

  const rankCount = new Array(13).fill(0);
  for (let i = 0; i < n; i++) rankCount[ranks[i]]++;

  let flushRanks = null;
  if (flushSuit >= 0) {
    flushRanks = [];
    for (let i = 0; i < n; i++) if (suits[i] === flushSuit) flushRanks.push(ranks[i]);
    flushRanks.sort((a, b) => b - a);
  }

  function findStraight(rankList) {
    const uniq = [...new Set(rankList)].sort((a, b) => b - a);
    for (let i = 0; i <= uniq.length - 5; i++) {
      if (uniq[i] - uniq[i + 4] === 4) return uniq[i];
    }
    if (uniq.includes(12) && uniq.includes(0) && uniq.includes(1) && uniq.includes(2) && uniq.includes(3)) {
      return 3;
    }
    return -1;
  }

  const straightHigh = findStraight(ranks);
  const flushStraightHigh = flushRanks ? findStraight(flushRanks) : -1;

  const byCount = [];
  for (let r = 12; r >= 0; r--) {
    if (rankCount[r] > 0) byCount.push({ r, c: rankCount[r] });
  }
  byCount.sort((a, b) => b.c - a.c || b.r - a.r);

  if (flushStraightHigh >= 0) return [8, flushStraightHigh];
  if (byCount[0].c === 4) return [7, byCount[0].r, byCount[1] ? byCount[1].r : 0];
  if (byCount[0].c === 3 && byCount[1] && byCount[1].c >= 2) return [6, byCount[0].r, byCount[1].r];
  if (flushRanks) return [5, ...flushRanks.slice(0, 5)];
  if (straightHigh >= 0) return [4, straightHigh];
  if (byCount[0].c === 3) return [3, byCount[0].r, ...byCount.slice(1).map(x => x.r)];
  if (byCount[0].c === 2 && byCount[1] && byCount[1].c === 2) {
    const p1 = Math.max(byCount[0].r, byCount[1].r);
    const p2 = Math.min(byCount[0].r, byCount[1].r);
    const k = byCount[2] ? byCount[2].r : 0;
    return [2, p1, p2, k];
  }
  if (byCount[0].c === 2) return [1, byCount[0].r, ...byCount.slice(1).map(x => x.r)];
  return [0, ...byCount.map(x => x.r)];
}

function compareScores(a, b) {
  const len = Math.max(a.length, b.length);
  for (let i = 0; i < len; i++) {
    const va = a[i] || 0, vb = b[i] || 0;
    if (va !== vb) return va - vb;
  }
  return 0;
}

function bestHand(cards7) {
  if (cards7.length <= 5) return evaluate7(cards7);
  let best = null;
  const n = cards7.length;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const five = [];
      for (let k = 0; k < n; k++) if (k !== i && k !== j) five.push(cards7[k]);
      const sc = evaluate7(five);
      if (!best || compareScores(sc, best) > 0) best = sc;
    }
  }
  return best;
}

/* ========== 精确枚举 ========== */
function combinations(arr, k) {
  const res = [];
  function rec(start, path) {
    if (path.length === k) {
      res.push(path.slice());
      return;
    }
    for (let i = start; i < arr.length; i++) {
      path.push(arr[i]);
      rec(i + 1, path);
      path.pop();
    }
  }
  rec(0, []);
  return res;
}

function exactEquity(hero, board, numOpponents) {
  const used = new Set([...hero, ...board]);
  const deck = [];
  for (let i = 0; i < 52; i++) if (!used.has(i)) deck.push(i);

  const needBoard = 5 - board.length;
  const needVillain = numOpponents * 2;
  const totalNeed = needBoard + needVillain;

  if (totalNeed > deck.length) return null;

  let combosEst = 1;
  for (let i = 0; i < totalNeed; i++) combosEst = combosEst * (deck.length - i) / (i + 1);
  if (combosEst > 180000) return null;

  let wins = 0, ties = 0, total = 0;
  const boardCombos = needBoard === 0 ? [[]] : combinations(deck, needBoard);

  for (const bAdd of boardCombos) {
    const fullBoard = board.concat(bAdd);
    const remaining = deck.filter(c => !bAdd.includes(c));
    const villainCombos = combinations(remaining, needVillain);

    for (const vCards of villainCombos) {
      total++;
      const villains = [];
      for (let o = 0; o < numOpponents; o++) {
        villains.push([vCards[o * 2], vCards[o * 2 + 1]]);
      }

      const heroScore = bestHand(hero.concat(fullBoard));
      let heroBest = true;
      let anyTie = false;

      for (const v of villains) {
        const vScore = bestHand(v.concat(fullBoard));
        const cmp = compareScores(heroScore, vScore);
        if (cmp < 0) { heroBest = false; break; }
        if (cmp === 0) anyTie = true;
      }

      if (heroBest) {
        if (anyTie) ties++;
        else wins++;
      }
    }
  }

  if (total === 0) return null;
  const equity = ((wins + ties * 0.5) / total) * 100;
  return {
    win: (wins / total) * 100,
    tie: (ties / total) * 100,
    equity: Math.round(equity * 100) / 100,
    method: "exact",
    samples: total
  };
}

/* ========== 蒙特卡洛 ========== */
function monteCarloEquity(hero, board, numOpponents, iterations) {
  const used = new Set([...hero, ...board]);
  const deck = [];
  for (let i = 0; i < 52; i++) if (!used.has(i)) deck.push(i);

  let wins = 0, ties = 0;

  for (let it = 0; it < iterations; it++) {
    for (let i = deck.length - 1; i > 0; i--) {
      const j = (Math.random() * (i + 1)) | 0;
      const tmp = deck[i]; deck[i] = deck[j]; deck[j] = tmp;
    }

    let idx = 0;
    const villains = [];
    for (let o = 0; o < numOpponents; o++) {
      villains.push([deck[idx++], deck[idx++]]);
    }
    const fullBoard = board.slice();
    while (fullBoard.length < 5) fullBoard.push(deck[idx++]);

    const heroScore = bestHand(hero.concat(fullBoard));
    let heroBest = true;
    let anyTie = false;

    for (const v of villains) {
      const vScore = bestHand(v.concat(fullBoard));
      const cmp = compareScores(heroScore, vScore);
      if (cmp < 0) { heroBest = false; break; }
      if (cmp === 0) anyTie = true;
    }

    if (heroBest) {
      if (anyTie) ties++;
      else wins++;
    }
  }

  const equity = ((wins + ties * 0.5) / iterations) * 100;
  return {
    win: (wins / iterations) * 100,
    tie: (ties / iterations) * 100,
    equity: Math.round(equity * 10) / 10,
    method: "montecarlo",
    samples: iterations
  };
}

/**
 * 主入口：自动选择精确或蒙特卡洛
 */
function calculateEquity(heroCards, board = [], numOpponents = 1, iterations = 25000) {
  const hero = heroCards.map(parseCard).filter(Boolean).map(cardToInt);
  const knownBoard = board.map(parseCard).filter(Boolean).map(cardToInt);

  if (hero.length !== 2) {
    return { win: 0, tie: 0, equity: 0, error: "需要正好 2 张手牌" };
  }
  if (knownBoard.length > 5) {
    return { win: 0, tie: 0, equity: 0, error: "公共牌最多 5 张" };
  }
  const all = [...hero, ...knownBoard];
  if (new Set(all).size !== all.length) {
    return { win: 0, tie: 0, equity: 0, error: "存在重复牌" };
  }

  // 优先精确
  const exact = exactEquity(hero, knownBoard, numOpponents);
  if (exact) return exact;

  return monteCarloEquity(hero, knownBoard, numOpponents, iterations);
}

window.calculateEquity = calculateEquity;
window.parseCard = parseCard;
window.RANKS_LIST = ["A","2","3","4","5","6","7","8","9","T","J","Q","K"];
window.SUITS_LIST = ["s","h","d","c"];
window.SUIT_SYMBOL = { s: "♠", h: "♥", d: "♦", c: "♣" };
window.SUIT_COLOR = { s: "black", h: "red", d: "red", c: "black" };
