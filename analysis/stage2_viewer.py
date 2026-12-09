"""Build the HTML viewer for stage 2 panels: failure-type checkboxes, reviewer name, CSV export.

The page is opened from disk and references panels/ next to it (images are not embedded).
Labels are kept in the browser's localStorage; each reviewer exports a CSV that carries their
name. A Korean reading guide is built into the page. The frames are third-party YouTube content,
so the page is meant for sharing inside the team only.

Usage:  python stage2_viewer.py STAGE2_DIR
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

D = Path(sys.argv[1])
# Stored values stay in English so labels saved by earlier versions of the page remain valid.
LABELS = [
    "dynamic object", "brightness or colour shift", "outside context views (edge strip)", "hole",
    "screen-fixed overlay (text, logo)", "fine texture blur", "thin structure", "reflective or transparent",
    "gross failure (possible data error)", "geometry misalignment", "other",
]
LABEL_KO = {
    "dynamic object": "움직이는 물체",
    "brightness or colour shift": "밝기·색 변화",
    "outside context views (edge strip)": "입력 시야 밖 가장자리",
    "hole": "구멍",
    "screen-fixed overlay (text, logo)": "화면 고정 자막·로고",
    "fine texture blur": "미세 질감 blur",
    "thin structure": "가는 구조물",
    "reflective or transparent": "반사·투명 표면",
    "gross failure (possible data error)": "전면 실패(데이터 결함 의심)",
    "geometry misalignment": "기하 어긋남",
    "other": "기타(메모에 설명)",
}
sel = list(csv.DictReader(open(D / "selection.csv")))
roma = defaultdict(dict)
if (D / "roma_outdoor.csv").exists():
    for r in csv.DictReader(open(D / "roma_outdoor.csv")):
        roma[r["scene"]][(r["pair"], int(r["target"]))] = r

items, counter = [], defaultdict(int)
for s in sel:
    g, key = s["group"], f"{s['scene']}_{int(s['target']):04d}"
    k = counter[g]
    counter[g] += 1
    rs = roma.get(s["scene"], {})
    lr, cov = rs.get(("L-R", -1), {}), rs.get(("T-coverage", int(s["target"])), {})
    tl, tr = rs.get(("T-L", int(s["target"])), {}), rs.get(("T-R", int(s["target"])), {})
    items.append({
        "id": f"{s['scene']}:{s['target']}", "group": g, "img": f"panels/{g}/{k:02d}_{key}.png",
        "annot": {v: f"panels/{g}/annot/{k:02d}_{key}_{v}.jpg" for v in ("L", "R", "GT", "pred")},
        "psnr": s["psnr"], "lpips": s["lpips"], "residual": s["residual"], "bd": s["baseline_over_depth"],
        "rot": s["rotation_deg"], "gain": s["color_gain_db"],
        "overlap005": lr.get("overlap@0.005", ""), "overlap05": lr.get("overlap@0.5", ""), "cov05": cov.get("coverage@0.5", ""),
        "sampson": max([float(x) for x in (lr.get("sampson_med_px"), tl.get("sampson_med_px"), tr.get("sampson_med_px")) if x not in (None, "")] or [float("nan")]),
    })

GUIDE = """
<details id="guide"><summary>읽는 법 (처음 한 번 읽어 주세요)</summary>
<div class="guide">
<p>카드 하나가 target 하나입니다. 특이한 target 192개를 보고, 보이는 실패 유형을 체크하고 근거를 메모에 한 줄 적어 주세요. 유형은 여러 개를 함께 체크해도 됩니다.</p>
<h3>읽는 순서</h3>
<ol>
<li>Context 두 장과 정답(GT)을 비교합니다. 정답의 내용이 입력에 아예 없으면(다른 방 등) "전면 실패"로 표시하고 넘어갑니다.</li>
<li>정답과 예측의 전체 인상을 봅니다: 색, 선명도, 이중 상.</li>
<li>|error| 지도에서 오차의 위치와 모양을 보고 아래 표에서 유형 후보를 찾습니다.</li>
<li>나머지 지도와 숫자로 확인한 뒤 체크하고 메모합니다.</li>
</ol>
<h3>Panel 10칸</h3>
<ul>
<li><b>context L, R</b>: 모델이 받은 입력 두 장. <b>GT</b>: 정답. <b>prediction</b>: 검은 배경 위 예측.</li>
<li><b>|error| 0–0.5</b>: 픽셀별 오차. 눈금이 고정이라 카드끼리 비교 가능(검정 0, 밝은 노랑 0.5 이상).</li>
<li><b>1 − SSIM</b>: 국소 구조 차이(약 5픽셀 번짐). <b>LPIPS 지도</b>: 지각적 차이, 위치는 대략적인 덩어리로만 표시.</li>
<li><b>depth</b>: 예측 depth(보라 가까움, 노랑 멂). 카드마다 눈금이 달라 카드끼리 색 비교 불가.</li>
<li><b>alpha, 0.3 등고선</b>: 하늘색 선 안쪽이 실제 구멍. 0.3~0.9의 주황 영역은 대개 어두운 표면이지 구멍이 아님.</li>
<li><b>RoMa coverage</b>: target 픽셀이 입력과 확신 있게 대응되는 정도. 질감 있는 곳만 밝으므로 어둡다고 안 보이는 곳은 아님.</li>
</ul>
<h3>모양으로 유형 가르기</h3>
<table>
<tr><th>보이는 모양</th><th>유형</th></tr>
<tr><td>|error| 전체가 고르게 어둑한 보라, colour gain 1~2 dB 이상</td><td>밝기·색 변화</td></tr>
<tr><td>가장자리의 밝은 띠, 그 자리 예측이 검정</td><td>입력 시야 밖 가장자리, 구멍</td></tr>
<tr><td>모서리를 따라 가는 선이 화면 전체에</td><td>기하 어긋남</td></tr>
<tr><td>질감 영역에서 LPIPS는 밝은데 |error|는 어두움</td><td>미세 질감 blur</td></tr>
<tr><td>국소 덩어리, 예측에 이중 상(입력 두 장에서 위치가 다름)</td><td>움직이는 물체</td></tr>
<tr><td>글자·로고가 화면의 같은 자리에</td><td>화면 고정 자막·로고</td></tr>
<tr><td>거울, 유리, 수면, 반짝이는 바닥 / 난간·기둥이 끊기거나 겹침</td><td>반사·투명 표면 / 가는 구조물</td></tr>
<tr><td>예측이 정답과 무관, RoMa overlap @0.5가 0에 가까움</td><td>전면 실패(데이터 결함 의심)</td></tr>
<tr><td>카메라 바로 앞 물체가 떠다니는 덩어리</td><td>기타 + 메모 "근접 물체"</td></tr>
</table>
<h3>숫자의 기준값 (전체 test set)</h3>
<ul>
<li>PSNR 중앙값 26.4 dB. residual = PSNR − 시점 난이도로 예상한 PSNR(음수면 예상보다 나쁨).</li>
<li>LPIPS 중앙값 0.110. baseline/depth 중앙값 0.26(클수록 어려운 시점). rotation 중앙값 8.5°.</li>
<li>colour gain 중앙값 0.16 dB, 상위 10% 1.5 dB.</li>
<li>RoMa overlap @0.5 중앙값 0.08, coverage @0.5 중앙값 0.27. max Sampson 중앙값 0.13 px. 5 px를 넘으면 대응 실패이며 정답 pose 오류는 아님.</li>
</ul>
<h3>묶음</h3>
<ul>
<li>g1: PSNR 하위 5% 또는 LPIPS 상위 5%. g2: 시점 난이도로 예상한 것보다 크게 나쁨. g2b: 예상보다 크게 좋음(비교용).</li>
<li>g3a: PSNR만 나쁨. g3b: LPIPS만 나쁨. g4: 같은 장면의 다른 target보다 6 dB 이상 나쁨. g5: 진단값 극단. g0: 보통 target(비교용).</li>
</ul>
<h3>조명 영역 표시</h3>
<p>각 카드의 "조명 영역 표시"를 펼치면 context L, R, 정답(GT) 이미지가 나옵니다. 조명(반사, 하이라이트, 햇빛 자국 등)이 보이는 영역을 마우스로 드래그해 사각형으로 표시하고, 아래 기준으로 경우를 고릅니다. 사각형의 ×를 누르면 지워집니다.</p>
<ul>
<li><b>경우 1</b>: 조명이 L 또는 R 한쪽에서만 보임.</li>
<li><b>경우 2</b>: L과 R 모두에서 보이고, 시점이 비슷해 모양도 비슷함.</li>
<li><b>경우 3</b>: L과 R 모두에서 보이지만, 시점이 달라 조명의 모양이나 위치가 다름.</li>
</ul>
<p>표시한 영역은 모델 내부 수치(matching 확신도 등)와 오차를 영역 단위로 비교하는 데 쓰입니다. 조명이 없으면 "없음"을 고르면 됩니다.</p>
<h3>저장과 제출</h3>
<p>체크, 메모, 사각형은 이 브라우저에만 저장됩니다. 위에 이름을 적고, 다 보면 "Export CSV"와 "Export JSON"(사각형 포함) 두 파일을 내려받아 보내 주세요. zip으로 받았다면 반드시 압축을 푼 폴더에서 viewer.html을 여세요(압축 안에서 열면 그림이 보이지 않습니다).</p>
</div></details>
"""

page = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>MVSplat failure panels</title>
<style>
:root { --surface:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --line:#e4e3df; --accent:#2a78d6; }
@media (prefers-color-scheme: dark) { :root { --surface:#1a1a19; --ink:#ffffff; --ink2:#c3c2b7; --line:#383835; --accent:#3987e5; } }
body { margin:0; padding:16px; background:var(--surface); color:var(--ink); font:14px/1.5 system-ui, sans-serif; }
header { position:sticky; top:0; background:var(--surface); padding-bottom:8px; border-bottom:1px solid var(--line); z-index:1; }
h1 { font-size:18px; margin:0 0 8px; }
h3 { font-size:15px; margin:14px 0 4px; }
.controls { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
select, button, input[type=text] { font:inherit; padding:4px 8px; border:1px solid var(--line); border-radius:6px; background:var(--surface); color:var(--ink); }
button.primary { background:var(--accent); color:#fff; border-color:var(--accent); }
details#guide { border:1px solid var(--line); border-radius:8px; padding:8px 12px; margin:12px 0; }
details#guide summary { cursor:pointer; font-weight:600; }
.guide { max-width:1000px; }
.guide table { border-collapse:collapse; margin:4px 0; }
.guide td, .guide th { border:1px solid var(--line); padding:4px 8px; text-align:left; vertical-align:top; }
.card { border:1px solid var(--line); border-radius:8px; margin:16px 0; padding:8px; }
.card img { width:100%; height:auto; display:block; border-radius:4px; }
.meta { color:var(--ink2); font-size:13px; margin:6px 0; font-variant-numeric:tabular-nums; }
.labels { display:flex; flex-wrap:wrap; gap:4px 14px; font-size:13px; }
textarea { width:100%; box-sizing:border-box; margin-top:6px; font:inherit; border:1px solid var(--line); border-radius:6px; background:var(--surface); color:var(--ink); }
.done { border-color:var(--accent); }
details.annot { margin-top:8px; }
details.annot summary { cursor:pointer; font-size:13px; color:var(--ink2); }
.cases { display:flex; flex-wrap:wrap; gap:4px 14px; font-size:13px; margin:6px 0; }
.annot-row { display:flex; flex-wrap:wrap; gap:8px; }
.imgwrap { position:relative; width:256px; max-width:calc(50% - 4px); user-select:none; touch-action:none; cursor:crosshair; }
.imgwrap.view { cursor:default; }
.imgwrap img { width:100%; display:block; border-radius:4px; pointer-events:none; }
.imgwrap .cap { position:absolute; left:4px; top:2px; font-size:11px; color:#fff; text-shadow:0 0 3px #000; }
.box { position:absolute; border:2px solid #eda100; background:rgba(237,161,0,0.12); box-sizing:border-box; }
.box.temp { border-style:dashed; }
.box .del { position:absolute; right:-9px; top:-9px; width:18px; height:18px; line-height:16px; text-align:center; border-radius:9px;
            background:#e34948; color:#fff; font-size:12px; cursor:pointer; border:none; padding:0; }
</style></head><body>
<header><h1>MVSplat failure panels (RE10K, stage 2)</h1>
<div class="controls"><label>이름 <input type="text" id="reviewer" placeholder="reviewer name" size="12"></label>
<label>묶음 <select id="group"></select></label>
<span id="progress" class="meta"></span>
<button class="primary" id="export">Export CSV</button>
<button id="exportjson">Export JSON</button></div></header>
__GUIDE__
<main id="list"></main>
<script>
const ITEMS = __ITEMS__;
const LABELS = __LABELS__;
const LABEL_KO = __LABEL_KO__;
const KEY = "mvsplat-failure-labels-v1", NAME_KEY = "mvsplat-reviewer-name";
let store = {};
try { store = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { store = {}; }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(store)); } catch (e) {} };
const nameBox = document.getElementById("reviewer");
try { nameBox.value = localStorage.getItem(NAME_KEY) || ""; } catch (e) {}
nameBox.addEventListener("input", () => { try { localStorage.setItem(NAME_KEY, nameBox.value.trim()); } catch (e) {} });
const groups = [...new Set(ITEMS.map(i => i.group))];
const sel = document.getElementById("group");
["all", ...groups].forEach(g => { const o = document.createElement("option"); o.value = o.textContent = g; sel.appendChild(o); });
const fmt = (v, d = 2) => (v === "" || v === null || isNaN(+v)) ? "–" : (+v).toFixed(d);
function render() {
  const list = document.getElementById("list"); list.innerHTML = "";
  const shown = ITEMS.filter(i => sel.value === "all" || i.group === sel.value);
  for (const it of shown) {
    const st = store[it.id] || { labels: [], note: "" };
    const card = document.createElement("section"); card.className = "card" + (isDone(it.id) ? " done" : "");
    card.innerHTML = `<img loading="lazy" src="${it.img}" alt="panel ${it.id}">
      <div class="meta">[${it.group}] ${it.id} · PSNR ${fmt(it.psnr)} (residual ${fmt(it.residual)}) · LPIPS ${fmt(it.lpips, 3)} ·
      baseline/depth ${fmt(it.bd, 3)} · rotation ${fmt(it.rot, 1)}° · colour gain ${fmt(it.gain)} dB ·
      RoMa overlap @0.005 ${fmt(it.overlap005)} / @0.5 ${fmt(it.overlap05)} · coverage @0.5 ${fmt(it.cov05)} · max Sampson ${fmt(it.sampson)} px</div>
      <div class="labels">${LABELS.map(l => `<label><input type="checkbox" value="${l}" ${st.labels.includes(l) ? "checked" : ""}> ${LABEL_KO[l]}</label>`).join("")}</div>
      <textarea rows="2" placeholder="판단 근거 메모">${st.note || ""}</textarea>
      <details class="annot"><summary>조명 영역 표시 <span class="annot-sum"></span></summary>
        <div class="cases">조명 경우: ${CASES.map(([v, t]) => `<label><input type="radio" name="case-${it.id}" value="${v}" ${(st.lightcase || "") === v ? "checked" : ""}> ${t}</label>`).join("")}</div>
        <div class="annot-row">${["L", "R", "GT", "pred"].map(v => `<div class="imgwrap${v === "pred" ? " view" : ""}" data-img="${v}"><img loading="lazy" src="${it.annot[v]}" alt="${v}"><span class="cap">${v === "pred" ? "prediction (보기만)" : v}</span></div>`).join("")}</div>
      </details>`;
    card.querySelectorAll(".labels input").forEach(cb => cb.addEventListener("change", () => {
      const s = store[it.id] || { labels: [], note: "" };
      s.labels = [...card.querySelectorAll(".labels input:checked")].map(x => x.value);
      store[it.id] = s; save(); card.classList.toggle("done", isDone(it.id)); progress();
    }));
    card.querySelector("textarea").addEventListener("input", e => { const s = store[it.id] || { labels: [], note: "" }; s.note = e.target.value; store[it.id] = s; save(); });
    card.querySelectorAll(`input[name="case-${it.id}"]`).forEach(rb => rb.addEventListener("change", () => {
      const s = entry(it.id); s.lightcase = rb.value; save(); summarize(card, it.id); card.classList.toggle("done", isDone(it.id)); progress();
    }));
    card.querySelectorAll(".imgwrap:not(.view)").forEach(wrap => { attachDraw(wrap, it.id, card); renderBoxes(wrap, it.id, card); });
    summarize(card, it.id);
    list.appendChild(card);
  }
  progress();
}
const CASES = [["", "미표시"], ["none", "없음"], ["1", "1 (한쪽만)"], ["2", "2 (양쪽, 비슷한 모양)"], ["3", "3 (양쪽, 다르게 보임)"], ["unsure", "불확실"]];
function entry(id) { const s = store[id] || { labels: [], note: "" }; s.boxes = s.boxes || []; store[id] = s; return s; }
function isDone(id) { const s = store[id]; return !!s && (s.labels.length > 0 || !!s.lightcase || (s.boxes || []).length > 0); }
function summarize(card, id) {
  const s = store[id] || {}; const b = s.boxes || [];
  const c = { L: 0, R: 0, GT: 0 }; b.forEach(x => c[x.img]++);
  const name = (CASES.find(([v]) => v === (s.lightcase || "")) || CASES[0])[1];
  card.querySelector(".annot-sum").textContent = `(경우 ${name}, 사각형 L ${c.L} · R ${c.R} · GT ${c.GT})`;
}
function renderBoxes(wrap, id, card) {
  wrap.querySelectorAll(".box").forEach(el => el.remove());
  ((store[id] && store[id].boxes) || []).forEach((b, i) => {  // read only: no record is created by rendering
    if (b.img !== wrap.dataset.img) return;
    const el = document.createElement("div"); el.className = "box";
    Object.assign(el.style, { left: `${b.x0 * 100}%`, top: `${b.y0 * 100}%`, width: `${(b.x1 - b.x0) * 100}%`, height: `${(b.y1 - b.y0) * 100}%` });
    const del = document.createElement("button"); del.className = "del"; del.type = "button"; del.textContent = "×"; del.title = "지우기";
    del.addEventListener("pointerdown", e => e.stopPropagation());
    del.addEventListener("click", e => { e.stopPropagation(); entry(id).boxes.splice(i, 1); save(); renderBoxes(wrap, id, card); summarize(card, id); card.classList.toggle("done", isDone(id)); progress(); });
    el.appendChild(del); wrap.appendChild(el);
  });
}
function attachDraw(wrap, id, card) {
  let start = null, temp = null;
  const pos = e => { const r = wrap.getBoundingClientRect(); return [Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1), Math.min(Math.max((e.clientY - r.top) / r.height, 0), 1)]; };
  wrap.addEventListener("pointerdown", e => {
    start = pos(e); temp = document.createElement("div"); temp.className = "box temp"; wrap.appendChild(temp);
    try { wrap.setPointerCapture(e.pointerId); } catch (err) {}
    e.preventDefault();
  });
  wrap.addEventListener("pointermove", e => {
    if (!start) return; const p = pos(e);
    Object.assign(temp.style, { left: `${Math.min(start[0], p[0]) * 100}%`, top: `${Math.min(start[1], p[1]) * 100}%`,
      width: `${Math.abs(p[0] - start[0]) * 100}%`, height: `${Math.abs(p[1] - start[1]) * 100}%` });
  });
  const finish = e => {
    if (!start) return; const p = pos(e);
    const b = { img: wrap.dataset.img, x0: Math.min(start[0], p[0]), y0: Math.min(start[1], p[1]), x1: Math.max(start[0], p[0]), y1: Math.max(start[1], p[1]) };
    start = null; temp.remove(); temp = null;
    if (b.x1 - b.x0 < 0.02 || b.y1 - b.y0 < 0.02) return;  // ignore clicks and tiny drags
    ["x0", "y0", "x1", "y1"].forEach(k => b[k] = Math.round(b[k] * 1000) / 1000);
    entry(id).boxes.push(b); save(); renderBoxes(wrap, id, card); summarize(card, id); card.classList.toggle("done", true); progress();
  };
  wrap.addEventListener("pointerup", finish);
  wrap.addEventListener("pointercancel", () => { start = null; if (temp) temp.remove(); temp = null; });
}
function progress() {
  const n = ITEMS.filter(i => isDone(i.id)).length;
  document.getElementById("progress").textContent = `${n} / ${ITEMS.length} 분류함`;
}
document.getElementById("export").addEventListener("click", () => {
  const name = nameBox.value.trim();
  if (!name) { alert("먼저 이름을 입력해 주세요."); nameBox.focus(); return; }
  const q = s => `"${String(s).replace(/"/g, '""')}"`;
  const lines = ["reviewer,scene,target,group," + LABELS.map(q).join(",") + ",light_case,boxes_L,boxes_R,boxes_GT,note"];
  for (const it of ITEMS) {
    const st = store[it.id] || { labels: [], note: "" };
    const [scene, target] = it.id.split(":");
    const b = st.boxes || [], nb = v => b.filter(x => x.img === v).length;
    lines.push([q(name), scene, target, it.group, ...LABELS.map(l => st.labels.includes(l) ? 1 : 0), st.lightcase || "", nb("L"), nb("R"), nb("GT"), q(st.note || "")].join(","));
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["\\ufeff" + lines.join("\\n")], { type: "text/csv" }));
  a.download = `failure_labels_${name.replace(/[^\\w\\-가-힣]/g, "_")}.csv`; a.click();
});
document.getElementById("exportjson").addEventListener("click", () => {
  const name = nameBox.value.trim();
  if (!name) { alert("먼저 이름을 입력해 주세요."); nameBox.focus(); return; }
  const data = { reviewer: name, exported_at: new Date().toISOString(), box_coordinates: "fractions of image width and height, origin top left", items: store };
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 1)], { type: "application/json" }));
  a.download = `failure_labels_${name.replace(/[^\\w\\-가-힣]/g, "_")}.json`; a.click();
});
sel.addEventListener("change", render);
render();
</script></body></html>
"""
page = (page.replace("__GUIDE__", GUIDE).replace("__ITEMS__", json.dumps(items))
        .replace("__LABELS__", json.dumps(LABELS)).replace("__LABEL_KO__", json.dumps(LABEL_KO, ensure_ascii=False)))
(D / "viewer.html").write_text(page, encoding="utf-8")
print(f"viewer written: {D / 'viewer.html'} ({len(items)} targets)")
