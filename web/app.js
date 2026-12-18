// ==================== 初始化选牌下拉 ====================
const ALL_CARDS = [];
RANKS_LIST.forEach(r => {
  SUITS_LIST.forEach(s => {
    ALL_CARDS.push(r + s);
  });
});

function fillSelect(sel, includeEmpty = true) {
  sel.innerHTML = includeEmpty ? '<option value="">--</option>' : "";
  ALL_CARDS.forEach(c => {
    const opt = document.createElement("option");
    opt.value = c;
    const sym = SUIT_SYMBOL[c[1]];
    opt.textContent = c[0] === "T" ? "10" + sym : c[0] + sym;
    opt.className = SUIT_COLOR[c[1]];
    sel.appendChild(opt);
  });
}

["hole1", "hole2", "b1", "b2", "b3", "b4", "b5"].forEach(id => {
  fillSelect(document.getElementById(id));
});

// 快捷按钮
const quickRanks = document.getElementById("quickRanks");
const quickSuits = document.getElementById("quickSuits");
let pendingRank = null;

RANKS_LIST.forEach(r => {
  const btn = document.createElement("button");
  btn.className = "secondary";
  btn.textContent = r === "T" ? "10" : r;
  btn.onclick = () => { pendingRank = r; };
  quickRanks.appendChild(btn);
});

SUITS_LIST.forEach(s => {
  const btn = document.createElement("button");
  btn.className = "secondary";
  btn.textContent = SUIT_SYMBOL[s];
  btn.style.color = SUIT_COLOR[s] === "red" ? "#f87171" : "#e2e8f0";
  btn.onclick = () => {
    if (!pendingRank) return;
    const card = pendingRank + s;
    // 找第一个空位填入
    const selects = ["hole1", "hole2", "b1", "b2", "b3", "b4", "b5"].map(id => document.getElementById(id));
    for (const sel of selects) {
      if (!sel.value) {
        sel.value = card;
        updateCardDisplay();
        break;
      }
    }
    pendingRank = null;
  };
  quickSuits.appendChild(btn);
});

function cardLabel(c) {
  if (!c) return "";
  const r = c[0] === "T" ? "10" : c[0];
  return r + SUIT_SYMBOL[c[1]];
}

function updateCardDisplay() {
  const hole = [document.getElementById("hole1").value, document.getElementById("hole2").value].filter(Boolean);
  const board = ["b1","b2","b3","b4","b5"].map(id => document.getElementById(id).value).filter(Boolean);

  const holeDiv = document.getElementById("holeCards");
  holeDiv.innerHTML = hole.map(c =>
    `<span class="card-chip ${SUIT_COLOR[c[1]]}">${cardLabel(c)}</span>`
  ).join("") || '<span style="color:#64748b">未选择</span>';

  const boardDiv = document.getElementById("boardCards");
  boardDiv.innerHTML = board.map(c =>
    `<span class="card-chip ${SUIT_COLOR[c[1]]}">${cardLabel(c)}</span>`
  ).join("") || '<span style="color:#64748b">无公共牌</span>';
}

["hole1","hole2","b1","b2","b3","b4","b5"].forEach(id => {
  document.getElementById(id).addEventListener("change", updateCardDisplay);
});

// ==================== 计算胜率 ====================
document.getElementById("btnCalc").onclick = () => {
  const hole = [document.getElementById("hole1").value, document.getElementById("hole2").value].filter(Boolean);
  const board = ["b1","b2","b3","b4","b5"].map(id => document.getElementById(id).value).filter(Boolean);
  const opp = parseInt(document.getElementById("opponents").value) || 1;

  if (hole.length !== 2) {
    alert("请选择正好 2 张手牌");
    return;
  }

  document.getElementById("equityValue").textContent = "计算中…";
  document.getElementById("equityDetail").textContent = "";

  // 异步避免卡 UI
  // 异步避免卡 UI
  setTimeout(() => {
    const result = calculateEquity(hole, board, opp, 25000);
    if (result.error) {
      document.getElementById("equityValue").textContent = "错误";
      document.getElementById("equityDetail").textContent = result.error;
      return;
    }
    document.getElementById("equityValue").textContent = result.equity.toFixed(1) + "%";
    const methodText = result.method === "exact" ? "精确枚举" : ("蒙特卡洛(" + result.samples + ")");
    document.getElementById("equityDetail").textContent =
      "胜 " + result.win.toFixed(1) + "% · 平 " + result.tie.toFixed(1) + "% · 对手 " + opp + " 人 · " + methodText;
  }, 30);
};

// ==================== 屏幕捕捉 / 图片 ====================
let stream = null;
const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const preview = document.getElementById("preview");
const statusEl = document.getElementById("status");

document.getElementById("btnCapture").onclick = async () => {
  try {
    stream = await navigator.mediaDevices.getDisplayMedia({
      video: { frameRate: 5 },
      audio: false
    });
    video.srcObject = stream;
    video.style.display = "block";
    preview.style.display = "none";
    document.getElementById("btnStop").disabled = false;
    statusEl.textContent = "正在捕捉屏幕…（可点击停止）";

    // 定时截帧（演示用，真实场景可接 ONNX）
    // 这里只做预览，自动识别需加载 ONNX 模型
  } catch (e) {
    statusEl.textContent = "无法获取屏幕权限: " + e.message;
  }
};

document.getElementById("btnStop").onclick = () => {
  if (stream) {
    stream.getTracks().forEach(t => t.stop());
    stream = null;
  }
  video.style.display = "none";
  document.getElementById("btnStop").disabled = true;
  statusEl.textContent = "已停止捕捉";
};

document.getElementById("fileInput").onchange = (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  preview.src = url;
  preview.style.display = "block";
  video.style.display = "none";
  statusEl.textContent = "已加载图片（可手动选牌计算胜率）";
  // 真实场景：在这里把图片喂给 ONNX 模型做检测
};

// ==================== ONNX 推理占位（可选启用） ====================
/*
async function loadOnnxAndDetect(imageElement) {
  // 需要引入 onnxruntime-web
  // <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/ort.min.js"></script>
  const session = await ort.InferenceSession.create("./models/poker_cards.onnx");
  // 预处理 image → tensor
  // const feeds = { images: tensor };
  // const results = await session.run(feeds);
  // 解析 boxes → 更新 hole/board 下拉框
}
*/
