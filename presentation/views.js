const state = {
  page: "try",
  dataset: "pen",
  budget: 4096,
  method: "refined",
  other: "mlp8",
  category: "all",
  digit: "2",
  index: 0,
  stamp: 16,
  writerMode: "group",
  end: "optical",
  which: "refined",
  witness: 0,
  worker: "pinned",
  mode: "ready",
};
const brand = () => T("Parity lab", "手写数字奇偶实验室");
const subtitle = () => T("Kernel vs neural  /  a 4 KiB limit", "核方法对比神经网络  /  4 KiB 上限");
const tabs = () => [
  ["try", T("Try a digit", "手写样本")],
  ["size", T("Model size", "模型大小")],
  ["errors", T("Errors", "错例")],
  ["stress", T("Input changes", "输入变化")],
  ["speed", T("C timing", "C 实测")],
];
const footer = () =>
  T(
    "Digit inputs from Alpaydin, Kaynak and Alimoglu via UCI, CC BY 4.0. The classifier sees counts or coordinates only. Each file has its own trained parameters.",
    "数据来自 UCI 的两个手写数字集，采用 CC BY 4.0。模型只读墨迹计数或坐标，各文件独立训练。",
  );
const ink = "var(--dark)",
  purple = "var(--accent)",
  amber = "var(--alt)";
const channels = () => [
  ["pen", T("Pen path", "笔轨迹")],
  ["optical", T("Optical", "光学图像")],
];
const selectors = () => options("dataset", T("Input", "输入"), channels());
const budgets = () =>
  options(
    "budget",
    T("File limit", "文件上限"),
    [1024, 2048, 4096].map((n) => [n, n / 1024 + " KiB"]),
  );
const pretty = (k) =>
  ({
    refined: T("Refined RBF", "优化中心 RBF"),
    greedy: T("Greedy RBF", "贪心 RBF"),
    uniform: T("Random RBF", "随机 RBF"),
    linear: T("Linear SVM", "线性 SVM"),
    mlp8: T("Wide MLP · 8 bit", "宽网络 · 8 位"),
    mlp8same: T("Repacked MLP", "同宽量化网络"),
    mlp32: T("MLP · 32 bit", "浮点网络"),
    digit8: T("10 logits · 8 bit", "十分类 · 8 位"),
    teacher32: T("Full RBF · 32 bit", "完整 RBF · 32 位"),
    teacher8: T("Full basis · 8 bit", "完整字典 · 8 位"),
    hard: T("Label fit", "直接拟合标签"),
    legacy: T("Previous file", "上版模型"),
  })[k];
const methods = ["refined", "greedy", "uniform", "linear", "mlp8", "mlp8same", "mlp32", "digit8"];
const modelMenu = (key, label) =>
  menu(
    key,
    label,
    methods.map((m) => [m, pretty(m)]),
  );
const n = (s) => fmt(s, 0);
const pp = (x) => signed(x * 100, 2) + T(" pp", " 个百分点");
const bytes = (x) => n(x) + " B";
const pick = (rows, m = state.method, d = state.dataset, b = state.budget) =>
  rows.find((a) => a.dataset === d && a.method === m && a.budget === b);
const curr = (d = state.dataset, b = state.budget) =>
  D.scores.filter((v) => v.dataset === d && v.budget === b);
const who = (x) => (x > 0 ? T("Odd", "奇数") : T("Even", "偶数"));
const unpack64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
const cache = new Map(),
  dataMap = {};
for (const [k, v] of Object.entries(D.data)) dataMap[k] = unpack64(v.raw);
function datum(panel, i) {
  const n = D.data[panel].d,
    j = i * (n + 1),
    x = dataMap[panel];
  return { digit: x[j + n], row: x.slice(j, j + n) };
}
// Decode the actual little-endian parameter file. Scores only use the supplied vector.
function compiled(rec) {
  if (cache.has(rec.id)) return cache.get(rec.id);
  const octets = unpack64(rec.base64);
  const view = new DataView(octets.buffer);
  if (octets.length !== rec.bytes || String.fromCharCode(...octets.slice(0, 4)) !== "PAR3")
    throw Error("Header");
  const kind = octets[4],
    bits = octets[5],
    d = octets[6],
    max = octets[7],
    h = view.getUint16(8, true),
    o = view.getUint16(10, true),
    gamma = view.getFloat32(12, true);
  let pos = 16;
  function fl() {
    const v = view.getFloat32(pos, true);
    pos += 4;
    return v;
  }
  function layer(cols, rows) {
    const w = Float64Array.from({ length: cols * rows }, () =>
      bits === 8 ? view.getInt8(pos++) : fl(),
    );
    if (bits === 8)
      for (let i = 0; i < rows; i++) {
        const scale = fl();
        for (let j = 0; j < cols; j++) w[i * cols + j] *= scale;
      }
    const bias = Float64Array.from({ length: rows }, fl);
    return (x, y, relu) => {
      for (let i = 0; i < rows; i++) {
        let z = bias[i];
        for (let j = 0; j < cols; j++) z += x[j] * w[i * cols + j];
        y[i] = relu ? Math.max(0, z) : z;
      }
    };
  }
  function lse(v, i) {
    let mx = -Infinity,
      t = 0;
    for (let j = i; j < v.length; j += 2) mx = Math.max(v[j], mx);
    for (let j = i; j < v.length; j += 2) t += Math.exp(v[j] - mx);
    return mx + Math.log(t);
  }
  let forward;
  const x = new Float64Array(d);
  if (kind === 3) {
    const centres = Float64Array.from({ length: d * h }, () =>
      bits === 8 ? octets[pos++] / 255 : fl(),
    );
    const weight = Float64Array.from({ length: h }, fl),
      bias = fl();
    forward = () => {
      let score = bias;
      for (let i = 0; i < h; i++) {
        let r = 0;
        for (let j = 0; j < d; j++) {
          const dif = x[j] - centres[i * d + j];
          r += dif * dif;
        }
        score += weight[i] * Math.exp(-gamma * r);
      }
      return score;
    };
  } else {
    const first = layer(d, h || 1),
      second = h ? layer(h, o) : null;
    const z = new Float64Array(h || 1),
      v = new Float64Array(o);
    forward = () => {
      first(x, z, !!h);
      if (!second) return z[0];
      second(z, v, false);
      return o === 1 ? v[0] : lse(v, 1) - lse(v, 0);
    };
  }
  if (pos !== octets.length) throw Error("Model length");
  const predict = (a) => {
    if (a.length !== d) throw Error("Input size");
    for (let k = 0; k < d; k++) {
      if (a[k] < 0 || a[k] > max || !Number.isInteger(a[k])) throw Error("Input range");
      x[k] = a[k] / max;
    }
    return forward();
  };
  const rec2 = { predict, octets };
  cache.set(rec.id, rec2);
  return rec2;
}
let sample = null,
  original = null;
const sampleCache = new Map();
function sampleSet() {
  const { dataset: p, method: a, other: b, category: t, digit: w, budget: q } = state;
  const key = [p, q, a, b, t, w].join("|");
  if (sampleCache.has(key)) return sampleCache.get(key);
  const A = compiled(pick(D.models, a)),
    B = compiled(pick(D.models, b)),
    group = [];
  for (let i = 0; i < D.data[p].count; i++) {
    const row = datum(p, i);
    if (w !== "any" && String(row.digit) !== w) continue;
    if (t !== "all") {
      const diff = A.predict(row.row) > 0 !== !!(row.digit % 2);
      if (t === "wrong" && !diff) continue;
      if (t === "disagree" && A.predict(row.row) > 0 === B.predict(row.row) > 0) continue;
    }
    group.push(i);
  }
  sampleCache.set(key, group);
  return group;
}
function adjust(k) {
  if (["dataset", "budget", "method", "other", "category", "digit"].includes(k)) state.index = 0;
  if (["dataset", "budget", "method", "other", "category", "digit", "index"].includes(k)) sample = null;
  if (k === "which") state.witness = 0;
}
function penPicture(a, editable) {
  const list = Array.from({ length: 8 }, (_, i) => [12 + a[2 * i] * 2, 212 - a[2 * i + 1] * 2]);
  let svg =
    '<svg class="stroke" viewBox="0 0 224 224" role="img" aria-label="' +
    T("Eight ordered points", "八个顺序采样点") +
    '">';
  for (let t = 12; t <= 212; t += 40)
    svg += '<path d="M12 ' + t + "H212 M" + t + ' 12V212" stroke="#e4e8f1" stroke-width=".8"/>';
  svg +=
    '<polyline fill="none" stroke="var(--accent)" stroke-width="5.5" stroke-linejoin="round" stroke-linecap="round" points="' +
    list.map((v) => v.join(",")).join(" ") +
    '"/>';
  list.forEach(([x, y], i) => {
    svg +=
      '<circle cx="' +
      x +
      '" cy="' +
      y +
      '" r="7.3" fill="' +
      (i === 0 ? "var(--alt)" : "var(--dark)") +
      '" stroke="white" stroke-width="1.4"/><text text-anchor="middle" fill="white" font-size="9.2" font-weight="700" x="' +
      x +
      '" y="' +
      (y + 3) +
      '">' +
      (i + 1) +
      "</text>";
  });
  return svg + "</svg>";
}
function pixels(a, editable = false, ref = null) {
  return (
    '<div class="pixels">' +
    Array.from(a, (v, i) => {
      const paint =
        "background:rgba(39,53,142," + v / 16 + ");color:" + (v >= 9 ? "white" : "#334065") + ";";
      if (editable)
        return (
          '<button type="button" style="' +
          paint +
          '" data-pixel="' +
          i +
          '" aria-label="' +
          (Math.floor(i / 8) + 1) +
          ", " +
          ((i % 8) + 1) +
          " = " +
          v +
          '">' +
          (v || "") +
          "</button>"
        );
      return (
        '<span style="' + paint + '"' + (ref && ref[i] !== v ? ' class="changed"' : "") + "></span>"
      );
    }).join("") +
    "</div>"
  );
}
function pointEditor(a) {
  return (
    '<div class="coordinates">' +
    Array.from(
      { length: 8 },
      (_, i) =>
        "<div><b>" +
        (i + 1) +
        "</b>" +
        [0, 1]
          .map(
            (k) =>
              "<label>" +
              (k ? "y" : "x") +
              '<input type="number" min="0" max="100" step="1" data-point="' +
              (2 * i + k) +
              '" value="' +
              a[2 * i + k] +
              '"></label>',
          )
          .join("") +
        "</div>",
    ).join("") +
    "</div>"
  );
}
function scoreCard(me, comparison = false) {
  const rec = pick(D.models, me),
    fit = pick(D.scores, me),
    raw = compiled(rec).predict(sample);
  const changed = sample.some((v, i) => v !== original.row[i]);
  const right = raw > 0 === !!(original.digit % 2);
  const check = changed
    ? T("Edited", "已修改")
    : right
      ? T("Correct", "判断正确")
      : T("Mistake", "误判");
  return (
    '<div class="scored ' +
    (comparison ? "altcard" : "") +
    '"><div class="spread"><h3>' +
    pretty(me) +
    '</h3><span class="mono">' +
    bytes(rec.bytes) +
    "</span></div>" +
    '<div class="spread bigcall"><b>' +
    who(raw) +
    '</b><span class="' +
    (changed ? "" : right ? "good" : "bad") +
    '">' +
    check +
    "</span></div>" +
    '<div class="flow">' +
    T("Margin", "模型分数") +
    ' <span class="mono">' +
    signed(raw, 4) +
    '</span></div><div class="flow">' +
    T("Test BA", "测试平衡准确率") +
    " <b>" +
    pct(fit.ba) +
    "</b></div>" +
    mini(
      T("File", "文件"),
      rec.bytes / state.budget,
      pct(rec.bytes / state.budget, 1),
      comparison ? amber : purple,
    ) +
    "</div>"
  );
}
function scoreView() {
  const changed = sample.some((v, i) => v !== original.row[i]);
  return (
    '<div class="duo">' +
    scoreCard(state.method) +
    scoreCard(state.other, true) +
    "</div>" +
    cap(
      T(
        "A positive score means odd. Margins have different scales across models.",
        "正分判奇数。不同模型的分数尺度不能直接比较。",
      ),
    ) +
    note(
      changed
        ? T(
            "These are edited inputs. No ground truth is assigned to the new shape.",
            "你正在修改输入，新形状没有已知标签。",
          )
        : T("Original digit ", "原始数字 ") +
            original.digit +
            " · " +
            who(original.digit % 2) +
            T(". Test labels are used to check decisions only.", "。模型打分时不会读取真实标签。"),
    ) +
    '<div class="rh flex">' +
    modelButton() +
    exportLink() +
    "</div>"
  );
}
function modelButton() {
  return (
    '<button id="downloadModel" class="primary">' +
    T("Save model A", "保存模型 A") +
    " · " +
    bytes(pick(D.models).bytes) +
    "</button>"
  );
}
function updateRow() {
  const row = {
    source: state.dataset,
    zero_based_row: original.idx,
    original_digit: original.digit,
    edited: sample.some((v, i) => v !== original.row[i]) ? "yes" : "no",
  };
  sample.forEach((v, i) => {
    row["x" + i] = v;
  });
  for (const [label, k] of [
    ["A", state.method],
    ["B", state.other],
  ]) {
    let rec = pick(D.models, k);
    row["model_" + label] = rec.id;
    row["score_" + label] = compiled(rec).predict(sample);
  }
  downloadRows = [row];
}
function play() {
  const p = state.dataset,
    pen = p === "pen",
    matches = sampleSet();
  const hero = intro(
    T("01   /   Score the exact model files", "01   /   使用实际参数文件推理"),
    T("One digit, two decisions", "同一个数字，两种模型怎么判？"),
    T(
      "Inspect real held-out handwriting. Switch storage limits or edit a point to see whether a compact classifier changes its mind.",
      "浏览未用于拟合的真实手写样本，改变文件上限或修改输入，直接观察哪些判断会翻转。",
    ),
  );
  const top = tools(
    selectors(),
    budgets(),
    modelMenu("method", T("Model A", "模型 A")),
    modelMenu("other", T("Model B", "模型 B")),
  );
  const inputs = tools(
    menu("digit", T("Digit", "数字"), [
      ["any", T("All digits", "全部")],
      ...Array.from({ length: 10 }, (_, j) => [String(j), String(j)]),
    ]),
    options("category", T("Examples", "样本筛选"), [
      ["all", T("All", "全部")],
      ["wrong", T("A missed", "A 误判")],
      ["disagree", T("Disagree", "判断不同")],
    ]),
  );
  if (!matches.length) {
    original = sample = null;
    return (
      hero +
      top +
      panel(
        heading(T("No matching example", "没有符合条件的样本")) +
          inputs +
          note(T("Try all digits or choose another model pair.", "可切换到全部数字或另一组模型。")),
      )
    );
  }
  state.index = ((state.index % matches.length) + matches.length) % matches.length;
  const idx = matches[state.index];
  original = { ...datum(p, idx), idx };
  if (!sample) sample = original.row.slice();
  updateRow();
  const nav =
    '<div class="spread plotnav"><button data-key="index" data-val="' +
    (state.index - 1) +
    '" aria-label="' +
    T("Previous", "上一个") +
    '">←</button><span class="small">' +
    (state.index + 1) +
    " / " +
    matches.length +
    " · " +
    T("row ", "行号 ") +
    (idx + 1) +
    '</span><button data-key="index" data-val="' +
    (state.index + 1) +
    '" aria-label="' +
    T("Next", "下一个") +
    '">→</button></div>';
  const picture =
    '<div class="drawing"><div id="draw" class="draw">' +
    (pen ? penPicture(sample, true) : pixels(sample, true)) +
    "</div>" +
    nav +
    "</div>";
  const edit = pen
    ? T(
        "Drag a numbered point or enter coordinates. Lines show sample order, including possible pen lifts.",
        "拖动编号点或输入坐标。连线表示采样顺序，可能跨越抬笔。",
      )
    : T("Pick a count and tap a square to replace its ink value.", "选择一个墨迹数，点选方格修改。");
  const controls = pen
    ? pointEditor(sample)
    : options(
        "stamp",
        T("Set ink to", "设置墨迹数"),
        [0, 4, 8, 12, 16].map((i) => [i, i]),
      );
  const pane = panel(
    heading(
      T("Handwriting", "手写输入"),
      '<button id="reset">' + T("Reset input", "重置输入") + "</button>",
    ) +
      '<div class="rh"></div>' +
      inputs +
      '<div class="board">' +
      picture +
      '<div><p class="small">' +
      edit +
      "</p>" +
      controls +
      "</div></div>",
  );
  const side = panel(
    heading(T("Live scores", "实时判别"), '<div class="label">' + T("Local", "本地计算") + "</div>") +
      '<div id="decision">' +
      scoreView() +
      "</div>",
  );
  return (
    hero +
    top +
    layout(pane, side, "equal") +
    panel(
      heading(T("About this input", "关于输入")) +
        "<p>" +
        (pen
          ? T(
              "Eight coordinate pairs trace the digit. Each axis is normalised to 0–100. The official evaluation covers 3,498 digits from a different writer partition.",
              "8 对坐标描出数字，横纵轴各为 0 到 100。官方评估划分包括 3,498 个样本，来源说明其书写者与训练集不同。",
            )
          : T(
              "Every value counts the ink in a four-by-four part of a scanned 32 by 32 image. This 1,797-image benchmark was already inspected in the earlier study.",
              "每个数字记录原始 32×32 图像内一个 4×4 区域的墨迹计数。这 1,797 张测试图已在早期研究中使用。",
            )) +
        "</p>" +
        cap(
          T(
            "BA averages the recalls for odd and even. Every score in this view uses seed 221. Downloads contain learned parameters derived from public training examples.",
            "平衡准确率是奇、偶两类召回率的平均。本页模型均使用随机种子 221，可下载从公开训练样本拟合的实际参数。",
          ),
        ),
    )
  );
}

function exportButton() {
  if ($("export")) $("export").onclick = exportRows;
}
function wireModel() {
  if (!$("downloadModel")) return;
  $("downloadModel").onclick = () => {
    const m = pick(D.models);
    download(m.id + ".par3", compiled(m).octets, "application/octet-stream");
  };
}
function enhance() {
  if (state.page === "stress" && $("example")) {
    $("example").onchange = (e) => update("witness", Number(e.target.value));
  }
  if (state.page !== "try" || !$("draw")) return;
  wireModel();
  const pen = state.dataset === "pen",
    draw = $("draw");
  function repaint() {
    draw.innerHTML = pen ? penPicture(sample, true) : pixels(sample, true);
    if (pen)
      document.querySelectorAll("[data-point]").forEach((el) => {
        el.value = sample[+el.dataset.point];
      });
    $("decision").innerHTML = scoreView();
    updateRow();
    exportButton();
    wireModel();
  }
  $("reset").onclick = () => {
    sample = original.row.slice();
    repaint();
  };
  if (!pen) {
    draw.onclick = (e) => {
      const item = e.target.closest("[data-pixel]");
      if (!item) return;
      const j = Number(item.dataset.pixel);
      sample[j] = state.stamp;
      repaint();
      draw.querySelector('[data-pixel="' + j + '"]')?.focus({ preventScroll: true });
    };
    return;
  }
  document.querySelectorAll("[data-point]").forEach(
    (el) =>
      (el.onchange = (e) => {
        sample[+el.dataset.point] = Math.max(0, Math.min(100, Math.round(+el.value || 0)));
        repaint();
      }),
  );
  let target = -1;
  function pos(e) {
    const r = draw.getBoundingClientRect();
    return [((e.clientX - r.left) * 224) / r.width, ((e.clientY - r.top) * 224) / r.height];
  }
  draw.onpointerdown = (e) => {
    const [x, y] = pos(e);
    const distances = Array.from({ length: 8 }, (_, j) =>
      Math.hypot(x - (12 + 2 * sample[2 * j]), y - (212 - 2 * sample[2 * j + 1])),
    );
    const best = Math.min(...distances);
    if (best > 18) return;
    target = distances.indexOf(best);
    draw.setPointerCapture(e.pointerId);
  };
  draw.onpointermove = (e) => {
    if (target < 0 || !draw.hasPointerCapture(e.pointerId)) return;
    const [x, y] = pos(e),
      limit = (v) => Math.round(Math.min(100, Math.max(0, v)));
    sample[target * 2] = limit((x - 12) / 2);
    sample[target * 2 + 1] = limit((212 - y) / 2);
    repaint();
  };
  draw.onlostpointercapture =
    draw.onpointerup =
    draw.onpointercancel =
      () => {
        target = -1;
      };
}
function size() {
  const { dataset: p, budget: b, method: m } = state;
  const group = curr().sort((a, b) => b.ba - a.ba);
  const dev = pick(D.dev),
    c = pick(D.scores),
    w = D.decisions[p],
    selected = w.at_budget[String(b)],
    tiny = w.smallest_near_best;
  const tinyScore = pick(D.scores, tiny.method, p, tiny.budget);
  const data = group.map((r) => ({
    ...r,
    development: pick(D.dev, r.method).ba,
    selected: r.method === selected ? 1 : 0,
  }));
  downloadRows = data;
  const series = methods
    .filter((k) => ["refined", "greedy", "mlp8", "digit8", m].includes(k))
    .map((k, i) => ({
      label: pretty(k),
      color: [purple, "#08837a", amber, "#59738d", "#ad4b86"][i],
      values: [1024, 2048, 4096].map((b) => pick(D.scores, k, p, b).ba),
    }));
  const min = Math.min(...series.flatMap((r) => r.values));
  const detail =
    heading(T("Spend the byte budget", "容量怎么用")) +
    trend(
      "Balanced accuracy",
      ["1 KiB", "2 KiB", "4 KiB"],
      series,
      Math.floor((min - 0.005) * 25) / 25,
      1,
      (v) => pct(v, 0),
    ) +
    cap(
      T(
        "Each point is a fitted file at a different limit. The chart uses actual test decisions.",
        "横轴为可用存储上限，图中为各容量下重新拟合后的实测表现。",
      ),
    );
  const why =
    heading(
      p === "pen"
        ? T("Chosen before testing", "测试前已选定")
        : T("Retrospective audit", "对旧测试集的回顾"),
    ) +
    "<p>" +
    T("Development choice at this limit", "当前上限的开发期选择") +
    '</p><h3 class="pick">' +
    pretty(selected) +
    "</h3>" +
    line(T("Size", "大小"), bytes(pick(D.scores, selected).bytes)) +
    line(T("Test BA", "测试平衡准确率"), pct(pick(D.scores, selected).ba)) +
    divider +
    "<p>" +
    T("Smallest near-best file", "开发期接近最优的最小文件") +
    '</p><h3 class="pick">' +
    pretty(tiny.method) +
    "</h3>" +
    line(T("Size", "大小"), bytes(tiny.bytes)) +
    line(T("Test BA", "测试平衡准确率"), pct(tinyScore.ba)) +
    cap(
      T(
        "Within 0.50 percentage points of the best training-fold result, across all three budgets.",
        "跨三档上限，在最优开发成绩 0.50 个百分点以内选择文件最小者。",
      ),
    );
  return (
    intro(
      T("02   /   generalisation", "02   /   泛化"),
      T("Do more bytes buy better decisions?", "多用字节就一定判得更准吗？"),
      T(
        "Compare fitted files including scales, biases and headers. These sizes exclude code and working memory. BA averages recall over both parity classes.",
        "文件大小包含缩放系数、偏置与头部。代码与工作内存分开计算。平衡准确率是奇偶两类召回率的均值。",
      ),
    ) +
    tools(selectors(), budgets(), modelMenu("method", T("Inspect", "查看模型")), exportLink()) +
    stats(
      stat(T("Stored size", "实际容量"), bytes(c.bytes), pct(c.bytes / b, 1) + T(" used", " 已用")),
      stat(T("Development BA", "开发平衡准确率"), pct(dev.ba), T("3 folds", "三折")),
      stat(T("Test BA", "测试平衡准确率"), pct(c.ba), pp(c.ba - dev.ba), "accent"),
      stat(T("Mistakes", "判断错误"), n(c.errors), T("Out of ", "总数 ") + n(c.n)),
    ) +
    layout(panel(detail), panel(why, "shade")) +
    panel(
      heading(T("Test ranking at the selected limit", "当前上限下的测试排名")) +
        table(
          [
            T("File", "模型"),
            T("Bytes", "字节"),
            T("Width¹", "宽度¹"),
            T("Dev BA", "开发"),
            T("Test BA", "测试"),
            T("Errors", "错误"),
            T("Weakest digit²", "最差数字²"),
          ],
          data.map((r) => [
            pretty(r.method) + (r.selected ? " ✓" : ""),
            n(r.bytes),
            r.width || "—",
            pct(r.development),
            pct(r.ba),
            r.errors,
            pct(r.worst_digit),
          ]),
          data.findIndex((r) => r.method === m),
        ) +
        cap(
          T(
            "✓ Development choice at this limit. ¹ Hidden units or centres. ² Lowest correct parity rate over the ten digits. The ten-output network has extra supervision. Development includes repeated model design work.",
            "✓ 本档开发期选择。¹ 隐藏单元或中心数量。² 十种数字中最低的奇偶判断正确率。十分类网络使用更细的监督标签。开发数据参与了多轮方法改进。",
          ),
        ) +
        note(
          p === "pen"
            ? T(
                "At 4 KiB all 202 quantised centres fit. All three students make the same decisions. Greedy and random even give identical bytes. At 1 KiB, refinement cuts errors from 102 to 28 at the same size.",
                "4 KiB 能装入量化后的全部 202 个中心，三种核方法判断一致。贪心和随机方案连文件内容都相同。1 KiB 下，同样大小的核模型经优化后，错误从 102 降到 28。",
              )
            : T(
                "The previous 4,056-byte model missed 75 images. The refined 4 KiB pipeline fixes 63, introduces 6 new misses and leaves 12 wrong. Its preprocessing and teacher also changed.",
                "上版 4,056 字节模型错 75 张。新版 4 KiB 优化中心方案改对 63 张、新错 6 张，另有 12 张仍错。预处理和教师模型也改变了。",
              ),
        ),
    )
  );
}
const line = (k, v) => '<div class="flow">' + k + " <b>" + v + "</b></div>";
function groups() {
  const { dataset: p, method: m, budget: b } = state;
  const statsFor = (unit) =>
    D.groups.filter((r) => r.dataset === p && r.budget === b && r.method === m && r.unit === unit);
  const digits = statsFor("digit"),
    who = statsFor("group"),
    strokes = statsFor("strokes");
  const crit = digits.slice().sort((a, b) => b.errors / b.n - a.errors / a.n)[0],
    max = Math.max(...digits.map((r) => r.errors / r.n));
  const check = pick(D.review),
    g = D.contrast;
  const obs = pick(D.scores);
  const bars = digits
    .map((z) =>
      mini(
        T("Digit ", "数字 ") + z.level,
        z.errors / z.n / Math.max(0.01, max),
        z.errors + " / " + z.n,
        z === crit ? amber : purple,
      ),
    )
    .join("");
  const curve = who.map((v, i) => [
    T("Group ", "组 ") + (i + 1),
    v.errors,
    n(v.n),
    pct(v.errors / v.n),
  ]);
  downloadRows = [...digits, ...who, ...strokes];
  const raw = panel(
    heading(T("Error rate by digit", "按数字拆分错误率")) +
      bars +
      cap(
        T(
          "Bars are relative to the highest error rate in this view. Counts show mistakes out of all examples.",
          "条长按本页最高错误率缩放。数字为判断错误数与样本总数。",
        ),
      ),
  );
  const right = panel(
    heading(T("Send uncertain cases to review", "把低分差样本交给复核")) +
      "<p>" +
      T(
        "Use a threshold learned from the lowest 10% of absolute training-fold margins. Cases at or below the cutoff go to review.",
        "在开发期分数绝对值最低的 10% 处设阈值，将不超过该阈值的样本交给复核。",
      ) +
      "</p>" +
      line(T("Absolute threshold", "绝对值阈值"), fmt(check.cutoff, 4)) +
      line(T("Sent for review", "交给复核"), n(check.reviewed)) +
      line(T("Errors sent to review", "送审中实际有误"), n(check.caught) + " / " + n(obs.errors)) +
      line(
        T("Errors left in use", "未送审中实际有误"),
        n(check.retained_errors) + " / " + n(check.retained),
      ) +
      line(T("File + cutoff", "文件和阈值合计"), bytes(check.threshold_bytes)) +
      (check.threshold_bytes > b
        ? '<p class="bad">' +
          T("Exceeds the chosen limit by ", "超出所选上限 ") +
          bytes(check.threshold_bytes - b) +
          "</p>"
        : "") +
      note(
        T(
          "This adds an external eight-byte threshold. A score margin is not a probability. Future errors can exceed the observed count.",
          "这条规则额外存放 8 字节阈值。分数差不能当作概率。未来错误数可能超过当前记录。",
        ),
      ),
  );
  const comparison =
    p === "pen"
      ? layout(
          panel(
            heading(T("Inferred writer groups", "推断书写者分组")) +
              table(
                [T("Group", "组别"), T("Errors", "错误"), T("Rows", "样本"), T("Rate", "错误率")],
                curve,
              ) +
              cap(
                T(
                  "Split-local grouping inferred from aligned trajectory records. No group code enters the classifier.",
                  "分组来自对齐的原始轨迹，只在当前数据划分内有效。模型看不到组号。",
                ),
              ),
          ),
          panel(
            heading(T("Strokes", "笔画")) +
              table(
                [T("Source trace", "原始轨迹"), T("Errors", "错误"), T("Rows", "数量")],
                strokes.map((v) => [
                  v.level === "one" ? T("One", "一笔") : T("Several", "多笔"),
                  v.errors,
                  v.n,
                ]),
              ) +
              divider +
              heading(T("Predefined 4 KiB comparison", "预先确定的 4 KiB 对照")) +
              "<p>" +
              T(
                "Refined RBF minus wide binary MLP. This fixed comparison stays the same when you change the controls.",
                "优化中心 RBF 对比宽二元网络。此对照固定，不随上方控件变化。",
              ) +
              "</p>" +
              line(T("Difference", "平衡准确率差"), pp(g.difference)) +
              line(
                T("Writer resampling", "按组重采样"),
                pp(g.bootstrap_low) + " … " + pp(g.bootstrap_high),
              ) +
              line(T("Win / tie / loss", "胜 / 平 / 负"), g.wins + " / " + g.ties + " / " + g.losses) +
              divider +
              table(
                [
                  T("Start", "起点"),
                  T("Δ BA", "准确率差"),
                  T("95% low", "95% 下界"),
                  T("95% high", "95% 上界"),
                ],
                D.seedcheck
                  .filter((a) => a.second === "mlp8")
                  .map((r) => [r.seed, pp(r.difference), pp(r.bootstrap_low), pp(r.bootstrap_high)]),
                0,
              ) +
              cap(
                T(
                  "Seed 221, 95% percentile interval from 10,000 resamples of 14 groups. Two groups contribute 11 of 14 net gains. Other neural starts have intervals spanning zero. An exploratory group sign flip yields two-sided p = 0.141.",
                  "种子 221。对 14 组重采样 10,000 次计算 95% 百分位区间。净少错的 14 条中，两组贡献 11 条。另四个起点的区间都跨过零。按组交换两种方法，探索性双侧检验 p = 0.141。",
                ),
              ),
          ),
          "equal",
        )
      : panel(
          heading(T("Previous optical comparison", "与上版光学模型比较")) +
            table(
              [
                T("Method", "方法"),
                T("Size", "大小"),
                T("Errors", "错误"),
                T("Fixed¹", "修正¹"),
                T("New misses¹", "新错¹"),
              ],
              D.legacy.map((r) => [
                pretty(r.method),
                bytes(r.bytes),
                r.errors,
                r.first_only,
                r.second_only,
              ]),
            ) +
            cap(
              T(
                "¹ Relative to the old file on the same images. The optical inputs have no usable writer key here.",
                "¹ 相对旧版文件，在完全相同的样本上重放。光学数据缺少可用书写者编号。",
              ),
            ),
        );
  return (
    intro(
      T("03   /   error analysis", "03   /   错误分析"),
      T("What the average hides", "平均成绩掩盖了什么？"),
      T(
        "Review a difficult digit and inspect the cost of declining low-margin predictions.",
        "查看最难的数字，并衡量把低分差样本交给人工复核需要多少工作量。",
      ),
    ) +
    tools(selectors(), budgets(), modelMenu("method", T("File", "模型")), exportLink()) +
    stats(
      stat(
        T("Weakest digit", "最难数字"),
        crit.level,
        pct(1 - crit.errors / crit.n) + T(" correct", " 正确"),
      ),
      stat(T("Total errors", "总错误数"), obs.errors, n(obs.n) + T(" inputs", " 条输入")),
      stat(T("Auto-decided", "自动决定"), pct(check.coverage), T("With review policy", "使用复核规则")),
      stat(
        T("Auto error rate", "自动部分错误率"),
        pct(check.error_if_retained),
        T("Kept predictions only", "仅统计自动判别的部分"),
      ),
    ) +
    layout(raw, right) +
    comparison
  );
}

function stress() {
  const method = state.which,
    rec = pick(D.models, method, "optical", 4096),
    f = compiled(rec).predict;
  const cases = D.witnesses.filter((x) => x.method === method && x.initial_correct === 1);
  const j = Math.min(cases.length - 1, state.witness),
    chosen = cases[j],
    a = datum("optical", chosen.row),
    b = [...chosen.example].map((x) => parseInt(x, 17));
  const c = D.box.find((y) => y.method === method);
  const grid = (p, z, orig) =>
    '<div class="wexample"><h3>' +
    p +
    "</h3>" +
    pixels(z, false, orig) +
    line(who(f(z)), signed(f(z), 4)) +
    "</div>";
  const pair = grid(T("Original", "原图"), a.row) + grid(T("Modified", "改动后"), b, a.row);
  const limit = n(c.correct);
  const aug = (k) => mean(D.augment.filter((t) => t.method === k).map((x) => x.all_five_rate));
  const changes = D.bounds.find((t) => t.method === method && t.dataset === "optical");
  downloadRows = cases;
  const inside = panel(
    heading(T("A verified flip", "可复算的翻转样例")) +
      '<div class="duo rh">' +
      pair +
      '</div><div class="plotnav spread"><button data-key="witness" data-val="' +
      ((j + cases.length - 1) % cases.length) +
      '">←</button><span class="small">' +
      (j + 1) +
      " / " +
      cases.length +
      " · " +
      T("digit ", "数字 ") +
      a.digit +
      '</span><button data-key="witness" data-val="' +
      ((j + 1) % cases.length) +
      '">→</button></div>' +
      cap(
        T(
          "Outlined cells changed by one ink count. Each of the 64 values may change independently. CSV examples use 0–G for 0–16.",
          "有描边的格子改变一个墨迹计数。64 个格子可以独立变化。导出文件里的 0–G 代表 0–16。",
        ),
      ),
  );
  const overview = panel(
    heading(T("All 1,797 images", "全部 1,797 张图")) +
      line(T("Stable sign¹", "判断稳定¹"), n(c.stable)) +
      line(T("Example flips found", "已找到翻转"), n(c.witness)) +
      line(T("Undecided", "仍未确定"), n(c.unresolved)) +
      '<div class="stack"><i style="width:' +
      (100 * c.stable) / c.n +
      "%;background:" +
      purple +
      '"></i><i style="width:' +
      (100 * c.witness) / c.n +
      "%;background:" +
      amber +
      '"></i></div>' +
      cap(
        T(
          "¹ Stable means the decision is unchanged across the whole continuous box in the real-valued model. A wrong decision can be stable. Every flip shown uses integers.",
          "¹ 稳定指模型按实数计算时，在整个连续范围内判断都不变，也可能一直判错。所有翻转样本均使用整数。",
        ),
      ) +
      note(
        T(
          "These edits deliberately challenge each model. A flipped example is evidence of sensitivity, not a frequency estimate for a scanner.",
          "这些改动有意挑战模型。翻转样本只能说明存在这种可能，不能代表扫描仪上的实际错误率。",
        ),
      ),
  );
  return (
    intro(
      T("04   /   Optical  ·  4 KiB  ·  follow-up", "04   /   光学图像  ·  4 KiB  ·  延伸检验"),
      T("Small changes can reverse a score", "微小改动能翻转判断"),
      T(
        "The left input was classified correctly. The version on its right changes any number of bins by at most one count each. Both are scored by the same file.",
        "左图原本判对。右图允许任意多个格子各变化最多一个计数，两图用完全相同的文件计算。",
      ),
    ) +
    tools(
      options(
        "which",
        T("Compact file", "紧凑模型"),
        ["refined", "greedy", "mlp8"].map((a) => [a, pretty(a)]),
      ),
      exportLink(),
    ) +
    stats(
      stat(T("Originally correct", "原图判对"), limit, pct(c.correct / c.n)),
      stat(
        T("Stable and correct", "判对且稳定"),
        n(c.stable_correct),
        T("All bins may vary", "多格同时变化"),
      ),
      stat(
        T("Found a failure", "已找到误判"),
        n(c.broken_correct),
        T("Of originally correct", "仅统计原图判对"),
      ),
      stat(T("One bin alone¹", "仅动一格¹"), n(changes.lost_one), T("One ink count", "一个墨迹数")),
    ) +
    layout(inside, overview, "equal") +
    panel(
      heading(T("Which criterion changes the ranking?", "换个标准，排序如何变化？")) +
        table(
          [
            T("Model", "模型"),
            T("Original hits", "原图正确"),
            T("Always correct", "始终正确"),
            T("Losses", "原图正确后翻转"),
            T("Stable accuracy", "稳定正确率"),
          ],
          D.box.map((r) => [
            pretty(r.method),
            n(r.correct),
            n(r.stable_correct),
            n(r.broken_correct),
            pct(r.stable_correct / r.n),
          ]),
          D.box.findIndex((r) => r.method === method),
        ) +
        cap(
          T(
            "4 KiB optical files at seed 221. The refined RBF gains 11 original hits over the wide MLP and loses 99 stable hits under the joint edit rule.",
            "种子 221，4 KiB 光学模型。优化中心 RBF 在原图上比宽网络多判对 11 张，在联合改动下始终判对的反而少 99 张。",
          ),
        ),
    ) +
    panel(
      heading(T("Moving the image instead", "移动原图时的表现")) +
        cap(
          T(
            "From the original 32 × 32 bitmap, shift one pixel left, right, up or down. Empty space becomes zero. Test the original and all four moves. Some ink can be cropped.",
            "在原始 32×32 图像上向四个方向各移一个像素，空白补零，可能裁掉笔迹。原图和移动图要全部判对。",
          ),
        ) +
        mini(pretty(method), changes.correct_all_five / c.n, pct(changes.correct_all_five / c.n)) +
        divider +
        heading(T("Change only the training views", "只改变训练时看到的视图")) +
        mini(T("Original training", "常规训练"), aug("mlp8"), pct(aug("mlp8"))) +
        mini(T("With shifts", "加入偏移"), aug("augmented"), pct(aug("augmented")), amber) +
        cap(
          T(
            "Mean all-five rate over five fits of the 4,039-byte MLP. At seed 221 augmentation raised clean errors from 29 to 33. ¹ The one-bin test enumerates all one-count changes on initially correct inputs.",
            "同样的 4,039 字节网络，取五次训练的五图全对比例均值。种子 221 下，增强使原图错误从 29 增加到 33。¹ 单格检验枚举原图判对样本的所有单格一步改动。",
          ),
        ),
    )
  );
}
function speed() {
  const { dataset: p, budget: b, method: m, mode: key, worker: w } = state;
  const a = (w === "pinned" ? D.timing : D.rawtime).filter((t) => t.dataset === p && t.budget === b);
  const list = methods
    .map((k) => {
      const r = a.filter((x) => x.method === k);
      const z = r.map((t) => t[key + "_ns_p50"] / 1000);
      return {
        dataset: p,
        budget: b,
        method: k,
        bytes: r[0].bytes,
        timing: key,
        worker: w,
        p50_us: median(z),
        p95_us: median(r.map((t) => t[key + "_ns_p95"] / 1000)),
        min_run: Math.min(...z),
        max_run: Math.max(...z),
        ba: pick(D.scores, k).ba,
      };
    })
    .sort((a, b) => a.p50_us - b.p50_us);
  downloadRows = list;
  const item = list.find((r) => r.method === m);
  const details = a.find((r) => r.method === m);
  const us = (x) => fmt(x, 3) + " µs";
  return (
    intro(
      T("05  /  CPU measurements", "05  /  CPU 实测"),
      T("What does a smaller file buy on this CPU?", "文件更小，在这台电脑上能快多少？"),
      T(
        "Windows x64 · Core Ultra 9 275HX · Zig cc 0.14.1 · C99. Median of three runs. Each run times 31 batches of 256 inputs. Figures are per-row batch averages.",
        "Windows x64 · Core Ultra 9 275HX · Zig cc 0.14.1 · C99。三轮取中位数，每轮 31 批，每批 256 条。显示每批折算的单条平均时间。",
      ),
    ) +
    tools(selectors(), budgets(), modelMenu("method", T("Inspect", "查看")), exportLink()) +
    tools(
      options("mode", T("Timed operation", "计时范围"), [
        ["ready", T("Inference", "仅推理")],
        ["reload", T("Validate + infer", "校验再推理")],
        ["validate", T("Validate", "仅校验")],
      ]),
      options("worker", T("Scheduling", "调度"), [
        ["pinned", T("One logical CPU", "固定逻辑核心")],
        ["default", T("OS default", "系统默认")],
      ]),
    ) +
    stats(
      stat(T("Run median", "中位数"), us(item.p50_us), pretty(m), "accent"),
      stat(T("Batch-average P95", "批平均 P95"), us(item.p95_us), T("Across 3 runs", "三次运行")),
      stat(T("Parameter file", "参数文件"), bytes(item.bytes), T("Header included", "包含头部")),
      stat(
        T("Explicit scratch", "显式工作区"),
        bytes(details.work_bytes),
        T("Additional descriptor 16 B", "另有 16 字节描述符"),
      ),
    ) +
    layout(
      panel(
        heading(T("Time per example", "每条平均耗时")) +
          list
            .map((r) =>
              mini(
                pretty(r.method),
                r.p50_us / list.at(-1).p50_us,
                us(r.p50_us),
                r === item ? amber : purple,
              ),
            )
            .join(""),
      ),
      panel(
        heading(T("Where the bytes go", "文件中的字节")) +
          line(T("Header", "头部"), bytes(details.header_bytes)) +
          line(T("Weights or centres", "权重或中心"), bytes(details.weights_or_centres)) +
          line(T("Scales", "缩放系数"), bytes(details.scales)) +
          line(T("Biases", "偏置"), bytes(details.biases)) +
          line(T("Coefficients", "核系数"), bytes(details.coefficients)) +
          note(
            T(
              "The native scorer reads the model in place. Count input, output, call stack, code and runtime separately. Compressed weights are used in floating-point calculations.",
              "C 程序直接读取模型字节，输入、输出、调用栈、代码和运行时另计。压缩权重仍用浮点运算。",
            ),
          ),
      ),
    ) +
    panel(
      heading(T("Accuracy and speed", "准确率与速度")) +
        table(
          [
            T("File", "模型"),
            T("Size", "大小"),
            T("Test BA", "平衡准确率"),
            "P50 · µs",
            "P95 · µs",
            T("Run range · µs", "各轮中位数范围 · µs"),
          ],
          list.map((r) => [
            pretty(r.method),
            bytes(r.bytes),
            pct(r.ba),
            fmt(r.p50_us, 3),
            fmt(r.p95_us, 3),
            fmt(r.min_run, 3) + " – " + fmt(r.max_run, 3),
          ]),
          list.findIndex((r) => r === item),
        ) +
        cap(
          T(
            "Wall-clock observations on one computer. These runs cannot measure phone latency, energy consumption or the tail latency of individual requests.",
            "单台电脑的实测结果，无法推断手机上的耗时、功耗或逐请求尾延迟。",
          ),
        ),
    )
  );
}
function page() {
  return { try: play, size, errors: groups, stress, speed }[state.page]();
}
