"""Build costvolume.html, an interactive explorer of MVSplat cost volumes for the viewer scenes.

Reads selection.csv and the per-scene data files written by costvolume_export.py. The page is
opened from disk next to costvolume/ and accepts ?scene=<key>&view=L|R&x=..&y=.. in the URL.

Usage:  python costvolume_viewer.py STAGE2_DIR
"""

import csv
import json
import sys
from collections import OrderedDict
from pathlib import Path

import matplotlib

D = Path(sys.argv[1])
magma = [[round(c * 255) for c in matplotlib.colormaps["magma"](i / 255)[:3]] for i in range(256)]
scenes = OrderedDict()
for r in csv.DictReader(open(D / "selection.csv")):
    if (D / "costvolume" / f"{r['scene']}.js").exists():
        scenes.setdefault(r["scene"], {"group": r["group"], "targets": []})["targets"].append(f"t{r['target']} PSNR {float(r['psnr']):.1f}")

page = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>MVSplat cost volume explorer</title>
<style>
:root { --surface:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --line:#e4e3df; --raw:#2a78d6; --pdf:#eb6834; --coarse:#1baf7a; --fine:#e87ba4; }
@media (prefers-color-scheme: dark) { :root { --surface:#1a1a19; --ink:#ffffff; --ink2:#c3c2b7; --line:#383835; --raw:#3987e5; --pdf:#d95926; --coarse:#199e70; --fine:#d55181; } }
body { margin:0; padding:16px; background:var(--surface); color:var(--ink); font:14px/1.5 system-ui, sans-serif; }
h1 { font-size:18px; margin:0 0 8px; }
h3 { font-size:15px; margin:12px 0 4px; }
.controls { display:flex; flex-wrap:wrap; gap:8px 14px; align-items:center; margin-bottom:8px; }
select, button { font:inherit; padding:4px 8px; border:1px solid var(--line); border-radius:6px; background:var(--surface); color:var(--ink); }
details.guide { border:1px solid var(--line); border-radius:8px; padding:8px 12px; margin:8px 0 12px; max-width:1100px; }
details.guide summary { cursor:pointer; font-weight:600; }
.wrap { display:flex; flex-wrap:wrap; gap:16px; align-items:flex-start; }
.panel { border:1px solid var(--line); border-radius:8px; padding:8px; }
canvas { display:block; image-rendering:pixelated; }
#img { cursor:crosshair; width:384px; height:384px; max-width:100%; }
.dsi canvas { cursor:crosshair; }
.legend { display:flex; flex-wrap:wrap; gap:4px 14px; font-size:12px; color:var(--ink2); margin:4px 0; }
.sw { display:inline-block; width:14px; height:3px; vertical-align:middle; margin-right:4px; }
.read { font-size:13px; color:var(--ink2); font-variant-numeric:tabular-nums; margin-top:6px; }
.cap { font-size:12px; color:var(--ink2); }
</style></head><body>
<h1>MVSplat cost volume explorer</h1>
<div class="controls">
<label>장면 <select id="scene"></select></label>
<label>view <select id="view"><option value="0">L</option><option value="1">R</option></select></label>
<label>겹쳐 볼 지도 <select id="overlay">
<option value="none">없음</option><option value="pmax">matching 확신도 (pdf_max)</option><option value="wta">depth: 순수 matching 최고점</option>
<option value="coarse">depth: U-Net 후 가중평균</option><option value="fine">depth: 최종 (refinement 후)</option><option value="diff">|최종 − 순수 matching| (후보 칸 수)</option><option value="covis">최종 depth의 점이 다른 view에서 보이는가</option>
</select></label>
<span id="status" class="cap"></span>
</div>
<details class="guide"><summary>읽는 법</summary>
<p>MVSplat은 context 픽셀마다 depth 후보 128개(1/depth 공간에서 고르게, 먼 쪽 100부터 가까운 쪽 1까지)를 두고, 다른 view의 특징과 얼마나 맞는지 점수를 매깁니다. 이 "픽셀 × 후보" 점수 묶음이 cost volume이고 해상도는 64 × 64입니다.</p>
<ul>
<li><b>순수 matching (파랑)</b>: U-Net 보정 전, 특징끼리의 상관값. 픽셀마다 0~1로 정규화했습니다. 학습된 보정이 들어가기 전의 matching 증거입니다.</li>
<li><b>U-Net 후 분포 (주황)</b>: cost volume U-Net과 softmax를 거친 확률. MVSplat은 이 분포의 가중평균을 depth로 씁니다(<b>초록</b> 선).</li>
<li><b>최종 depth (분홍)</b>: refinement U-Net이 보정한 depth. 실제 Gaussian이 놓이는 위치입니다.</li>
<li><b>순수 matching 최고점 (파란 점)</b>: 학습된 보정 없이 가장 잘 맞는 후보.</li>
</ul>
<p><b>회색 영역은 판단에서 빼야 합니다.</b> 회색은 그 후보 depth의 점이 다른 view의 이미지 밖으로 투영되는 경우입니다. MVSplat은 그 위치의 특징을 0으로 채우므로, 회색 구간의 곡선은 matching 증거가 아니라 시야의 한계입니다(경계 2~3칸은 보간 때문에 중간값이 섞입니다). 조명 영역을 볼 때는 "최종 depth의 점이 다른 view에서 보이는가" 지도가 밝은(보이는) 픽셀을 고르세요.</p>
<p>이미지를 클릭하면 그 픽셀의 곡선과, 그 픽셀이 있는 가로줄의 DSI(가로: 픽셀 열, 세로: depth 후보, 위가 가까움)가 그려집니다. DSI를 클릭해도 열을 고를 수 있습니다.</p>
<h3>가설을 확인하는 방법</h3>
<ol>
<li>조명이 보이는 영역을 지나는 줄을 클릭합니다.</li>
<li>순수 matching DSI에서 표면은 이어진 능선으로 보입니다. 조명 영역에서 능선이 끊기거나 두 갈래로 갈라지면 matching 단계부터 모호하다는 뜻입니다.</li>
<li>초록(가중평균)과 분홍(최종) 선이 그 영역에서 능선을 벗어나는지, 그리고 영역 <b>밖</b>의 이웃 열까지 같이 휘는지 봅니다. 이웃까지 휘면 오류가 주변 geometry로 번진 것입니다.</li>
<li>곡선에서 봉우리가 두 개이면, 가중평균(초록)이 두 봉우리 사이에 떨어지는지 봅니다.</li>
</ol>
</details>
<div class="wrap">
<div class="panel"><canvas id="img" width="384" height="384"></canvas>
<div class="read" id="pixel">이미지를 클릭하세요.</div></div>
<div>
<div class="panel"><div class="cap">선택한 픽셀의 matching 곡선 (가로: depth 후보, 오른쪽이 가까움)</div>
<canvas id="curve" width="560" height="220"></canvas>
<div class="legend"><span><span class="sw" style="background:var(--raw)"></span>순수 matching</span><span><span class="sw" style="background:var(--pdf)"></span>U-Net 후 분포</span><span><span class="sw" style="background:var(--coarse)"></span>가중평균 depth</span><span><span class="sw" style="background:var(--fine)"></span>최종 depth</span><span>점선: 순수 matching 최고점</span><span>회색 띠: 다른 view 밖</span></div></div>
<div class="panel dsi" style="margin-top:12px"><div class="cap">선택한 가로줄의 DSI (가로: 픽셀 열, 세로: depth 후보, 위가 가까움)</div>
<div style="display:flex; gap:12px; flex-wrap:wrap">
<div><div class="cap">순수 matching</div><canvas id="dsiRaw" width="320" height="256"></canvas></div>
<div><div class="cap">U-Net 후 분포</div><canvas id="dsiPdf" width="320" height="256"></canvas></div></div>
<div class="legend"><span>회색: 다른 view 밖</span><span>● 순수 matching 최고점</span><span><span class="sw" style="background:var(--coarse)"></span>가중평균</span><span><span class="sw" style="background:var(--fine)"></span>최종</span><span>세로선: 선택한 열</span></div></div>
</div></div>
<script>
const SCENES = __SCENES__;
const MAGMA = __MAGMA__;
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const dec = s => { const b = atob(s), a = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) a[i] = b.charCodeAt(i); return a; };
let cur = null, sel = { x: 32, y: 32 };
const sceneSel = document.getElementById("scene"), viewSel = document.getElementById("view"), ovSel = document.getElementById("overlay");
for (const [k, v] of Object.entries(SCENES)) { const o = document.createElement("option"); o.value = k; o.textContent = `${v.group} | ${k.slice(0, 8)} | ${v.targets.join(", ")}`; sceneSel.appendChild(o); }
const params = new URLSearchParams(location.search);
if (params.get("scene") && SCENES[params.get("scene")]) sceneSel.value = params.get("scene");
if (params.get("view") === "R") viewSel.value = "1";
if (params.get("x")) sel = { x: +params.get("x"), y: +params.get("y") };
function load(scene) {
  document.getElementById("status").textContent = "불러오는 중…";
  const done = () => {
    const d = window.CV[scene];
    if (!d._decoded) {
      for (const k of ["raw", "pdf", "pmax", "wta", "coarse", "fine", "covis"]) d[k] = dec(d[k]);
      const bits = dec(d.inview), n = d.nd; d.inview = new Uint8Array(bits.length * 8);  // unpack numpy.packbits (big endian bit order)
      for (let i = 0; i < bits.length; i++) for (let b = 0; b < 8; b++) d.inview[i * 8 + b] = (bits[i] >> (7 - b)) & 1;
      d._decoded = true;
    }
    cur = d;
    if (!cur._imgs) cur._imgs = d.img.map(src => { const i = new Image(); i.onload = draw; i.src = src; return i; });
    draw();
    document.getElementById("status").textContent = `context frames ${d.context_index.join(", ")}`;
  };
  if (window.CV && window.CV[scene]) return done();
  const s = document.createElement("script"); s.src = `costvolume/${scene}.js`; s.onload = done;
  s.onerror = () => document.getElementById("status").textContent = "데이터 파일을 찾지 못했습니다 (costvolume/ 폴더가 같은 위치에 있어야 합니다).";
  document.head.appendChild(s);
}
const N = () => cur.nd, W = 64, H = 64;
const idx = (v, y, x) => ((v * H + y) * W + x);
const depthAt = p => { const lo = 1 / cur.far, hi = 1 / cur.near; return 1 / (lo + p / (N() - 1) * (hi - lo)); };
function overlayValue(v, y, x) {
  const i = idx(v, y, x), mode = ovSel.value;
  if (mode === "pmax") return cur.pmax[i] / 255;
  if (mode === "wta") return cur.wta[i] / (N() - 1);
  if (mode === "coarse") return cur.coarse[i] / 2 / (N() - 1);
  if (mode === "fine") return cur.fine[i] / 2 / (N() - 1);
  if (mode === "diff") return Math.min(Math.abs(cur.fine[i] / 2 - cur.wta[i]) / 32, 1);
  if (mode === "covis") return cur.covis[i] / 255;
  return null;
}
function draw() {
  if (!cur) return; const v = +viewSel.value;
  const c = document.getElementById("img"), g = c.getContext("2d");
  g.imageSmoothingEnabled = true; g.drawImage(cur._imgs[v], 0, 0, c.width, c.height);
  if (ovSel.value !== "none") {
    const off = document.createElement("canvas"); off.width = W; off.height = H; const og = off.getContext("2d"), id = og.createImageData(W, H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const t = Math.round(overlayValue(v, y, x) * 255), m = MAGMA[t], o = (y * W + x) * 4; id.data[o] = m[0]; id.data[o + 1] = m[1]; id.data[o + 2] = m[2]; id.data[o + 3] = 170; }
    og.putImageData(id, 0, 0); g.imageSmoothingEnabled = false; g.drawImage(off, 0, 0, c.width, c.height);
  }
  const s = c.width / W;
  g.strokeStyle = "rgba(255,255,255,0.8)"; g.lineWidth = 1; g.setLineDash([4, 3]);
  g.beginPath(); g.moveTo(0, (sel.y + 0.5) * s); g.lineTo(c.width, (sel.y + 0.5) * s); g.stroke(); g.setLineDash([]);
  g.strokeStyle = "#fff"; g.lineWidth = 2; g.strokeRect(sel.x * s, sel.y * s, s, s);
  drawCurve(v); drawDsi("dsiRaw", cur.raw, v); drawDsi("dsiPdf", cur.pdf, v); readout(v);
}
function drawCurve(v) {
  const c = document.getElementById("curve"), g = c.getContext("2d"), n = N(), pad = 30;
  g.clearRect(0, 0, c.width, c.height); g.fillStyle = css("--surface"); g.fillRect(0, 0, c.width, c.height);
  const X = k => pad + k / (n - 1) * (c.width - 2 * pad), Y = t => c.height - 24 - t * (c.height - 40);
  g.strokeStyle = css("--line"); g.fillStyle = css("--ink2"); g.font = "11px system-ui"; g.lineWidth = 1;
  for (const d of [100, 10, 5, 3, 2, 1.5, 1]) { const k = (1 / d - 1 / cur.far) / (1 / cur.near - 1 / cur.far) * (n - 1); g.beginPath(); g.moveTo(X(k), 10); g.lineTo(X(k), c.height - 24); g.stroke(); g.fillText(`d=${d}`, X(k) - 12, c.height - 8); }
  const base = idx(v, sel.y, sel.x) * n;
  g.fillStyle = "rgba(128,128,128,0.25)";  // candidates whose 3D point falls outside the other view
  for (let k = 0; k < n; k++) if (!cur.inview[base + k]) g.fillRect(X(k - 0.5), 10, X(k + 0.5) - X(k - 0.5) + 0.5, c.height - 34);
  for (const [arr, col] of [[cur.raw, css("--raw")], [cur.pdf, css("--pdf")]]) {
    g.strokeStyle = col; g.lineWidth = 2; g.beginPath();
    for (let k = 0; k < n; k++) { const y = Y(arr[base + k] / 255); k ? g.lineTo(X(k), y) : g.moveTo(X(k), y); } g.stroke();
  }
  const i = idx(v, sel.y, sel.x);
  const mark = (k, col, dash) => { g.strokeStyle = col; g.lineWidth = 2; g.setLineDash(dash); g.beginPath(); g.moveTo(X(k), 10); g.lineTo(X(k), c.height - 24); g.stroke(); g.setLineDash([]); };
  mark(cur.wta[i], css("--raw"), [4, 4]); mark(cur.coarse[i] / 2, css("--coarse"), []); mark(cur.fine[i] / 2, css("--fine"), []);
}
function drawDsi(id, vol, v) {
  const c = document.getElementById(id), g = c.getContext("2d"), n = N();
  const off = document.createElement("canvas"); off.width = W; off.height = n; const og = off.getContext("2d"), im = og.createImageData(W, n);
  for (let x = 0; x < W; x++) { const b = idx(v, sel.y, x) * n; for (let k = 0; k < n; k++) {
    const m = MAGMA[vol[b + k]], o = ((n - 1 - k) * W + x) * 4, vis = cur.inview[b + k];
    im.data[o] = vis ? m[0] : 110; im.data[o + 1] = vis ? m[1] : 110; im.data[o + 2] = vis ? m[2] : 110; im.data[o + 3] = 255; } }
  og.putImageData(im, 0, 0); g.imageSmoothingEnabled = false; g.drawImage(off, 0, 0, c.width, c.height);
  const sx = c.width / W, sy = c.height / n, Yk = k => (n - 1 - k + 0.5) * sy;
  const line = (getter, col) => { g.strokeStyle = col; g.lineWidth = 2; g.beginPath(); for (let x = 0; x < W; x++) { const y = Yk(getter(idx(v, sel.y, x))); x ? g.lineTo((x + 0.5) * sx, y) : g.moveTo((x + 0.5) * sx, y); } g.stroke(); };
  line(i => cur.coarse[i] / 2, css("--coarse")); line(i => cur.fine[i] / 2, css("--fine"));
  g.fillStyle = "#ffffff"; for (let x = 0; x < W; x++) { g.beginPath(); g.arc((x + 0.5) * sx, Yk(cur.wta[idx(v, sel.y, x)]), 1.6, 0, 7); g.fill(); }
  g.strokeStyle = "rgba(255,255,255,0.9)"; g.lineWidth = 1; g.beginPath(); g.moveTo((sel.x + 0.5) * sx, 0); g.lineTo((sel.x + 0.5) * sx, c.height); g.stroke();
}
function readout(v) {
  const i = idx(v, sel.y, sel.x), n = N(), base = i * n;
  let top = -1, k1 = 0; for (let k = 0; k < n; k++) if (cur.raw[base + k] > top) { top = cur.raw[base + k]; k1 = k; }
  let second = 0; for (let k = 1; k < n - 1; k++) { const r = cur.raw[base + k]; if (Math.abs(k - k1) > 4 && r >= cur.raw[base + k - 1] && r >= cur.raw[base + k + 1]) second = Math.max(second, r); }
  let nin = 0; for (let k = 0; k < n; k++) nin += cur.inview[base + k];
  document.getElementById("pixel").textContent =
    `pixel (${sel.x}, ${sel.y}) of 64 × 64 · 다른 view 안의 후보 ${nin}/${n} · 최종 점이 다른 view에서 ${cur.covis[i] ? "보임" : "안 보임"} · depth: 순수 matching ${depthAt(cur.wta[i]).toFixed(2)}, 가중평균 ${depthAt(cur.coarse[i] / 2).toFixed(2)}, 최종 ${depthAt(cur.fine[i] / 2).toFixed(2)} · 확신도 ${(cur.pmax[i] / 255).toFixed(2)} · 두 번째 봉우리 비율 ${(second / Math.max(top, 1)).toFixed(2)}`;
}
document.getElementById("img").addEventListener("click", e => { const r = e.target.getBoundingClientRect(); sel = { x: Math.min(63, Math.floor((e.clientX - r.left) / r.width * W)), y: Math.min(63, Math.floor((e.clientY - r.top) / r.height * H)) }; draw(); });
for (const id of ["dsiRaw", "dsiPdf"]) document.getElementById(id).addEventListener("click", e => { const r = e.target.getBoundingClientRect(); sel.x = Math.min(63, Math.floor((e.clientX - r.left) / r.width * W)); draw(); });
sceneSel.addEventListener("change", () => load(sceneSel.value)); viewSel.addEventListener("change", draw); ovSel.addEventListener("change", draw);
load(sceneSel.value);
</script></body></html>
"""
page = page.replace("__SCENES__", json.dumps(scenes)).replace("__MAGMA__", json.dumps(magma))
(D / "costvolume.html").write_text(page, encoding="utf-8")
print(f"explorer written: {D / 'costvolume.html'} ({len(scenes)} scenes)")
