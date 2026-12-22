// Viewer for a KITTI raw drive classified with k-NN, radius and Delaunay graph models.
// Data comes from scripts/export_drive_viewer.py (see that file for the binary layout).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const GRAPHS = ["knn", "radius", "delaunay"];
const LABEL = { knn: "k-NN", radius: "Radius", delaunay: "Delaunay" };
const COLOR = { knn: "#338ced", radius: "#e76624", delaunay: "#00a888" };
const SHORT = { Car: "Car", Pedestrian: "Ped", Cyclist: "Cyc" };
const INK = "#efefef", INK2 = "#9c9c9c", GRID = "#303030", SURFACE = "#191919";
const WHY = { too_few_points: "fewer than 4 points", empty: "no point within ε", flat: "all points on one plane" };
const BOX_EDGES = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];

const $ = (id) => document.getElementById(id);
const pad = (f) => String(f).padStart(5, "0");
const state = { m: null, idx: 0, playing: false, speed: 1, follow: true, selected: null, shownTrack: null,
                frames: new Map(), images: new Map(), hits: { cam: [], bev: [] }, data: null, img: null };

// ----------------------------------------------------------------------------- loading
async function gunzip(buf) {
  const b = new Uint8Array(buf, 0, 2);
  if (b[0] !== 0x1f || b[1] !== 0x8b) return buf;  // the server already decompressed it
  const stream = new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Response(stream).arrayBuffer();
}

function parseFrame(buf, meta) {
  const dv = new DataView(buf);
  let o = 0;
  const n = dv.getUint16(o, true); o += 2;
  const objects = new Map();
  for (let i = 0; i < n; i++) {
    const np = dv.getUint16(o, true); o += 2;
    const pts = new Float32Array(np * 3);
    for (let k = 0; k < np * 3; k++) { pts[k] = dv.getInt16(o, true) / 1000; o += 2; }
    const graphs = {};
    for (const g of GRAPHS) {
      const ne = dv.getUint32(o, true); o += 4;
      const idx = new Uint16Array(ne * 2);
      let a = 0;
      for (let k = 0; k < ne; k++) {
        a += dv.getUint16(o + 2 * k, true);
        idx[2 * k] = a;
        idx[2 * k + 1] = a + dv.getUint16(o + 2 * ne + 2 * k, true);
      }
      o += 4 * ne;
      graphs[g] = idx;
    }
    objects.set(meta.order[i], { pts, graphs });
  }
  const nb = dv.getUint32(o, true); o += 4;
  const bev = new Float32Array(nb * 3);
  for (let k = 0; k < nb * 3; k++) { bev[k] = dv.getInt16(o, true) / 100; o += 2; }
  return { objects, bev };
}

function loadFrame(i) {
  if (!state.frames.has(i)) {
    const meta = state.m.frames[i];
    state.frames.set(i, fetch(`data/frames/${pad(meta.frame)}.bin.gz`)
      .then((r) => r.arrayBuffer()).then(gunzip).then((buf) => parseFrame(buf, meta)));
  }
  return state.frames.get(i);
}

function loadImage(i) {
  if (!state.images.has(i)) {
    state.images.set(i, new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = reject;
      img.src = `data/img/${pad(state.m.frames[i].frame)}.jpg`;
    }));
  }
  return state.images.get(i);
}

function prefetch(i) {
  for (let k = 1; k <= 12 && i + k < state.m.frames.length; k++) { loadFrame(i + k); loadImage(i + k); }
  for (const key of state.frames.keys()) if (key < i - 30 || key > i + 40) state.frames.delete(key);
  for (const key of state.images.keys()) if (key < i - 30 || key > i + 40) state.images.delete(key);
}

// ----------------------------------------------------------------------------- helpers
function verdict(gr, cls) {
  if (gr.pred === null) return { kind: "none" };
  if (gr.status !== "ok") return { kind: "fallback", pred: gr.pred };
  return { kind: gr.pred === cls ? "right" : "wrong", pred: gr.pred, conf: gr.conf };
}

function fitCanvas(canvas, cssW, cssH) {
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  canvas.style.height = `${cssH}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

function drawMarker(ctx, x, y, g, v) {
  ctx.lineWidth = 2;
  ctx.strokeStyle = ctx.fillStyle = COLOR[g];
  if (v.kind === "fallback" || v.kind === "none") {
    ctx.beginPath(); ctx.moveTo(x - 4, y - 4); ctx.lineTo(x + 4, y + 4); ctx.moveTo(x + 4, y - 4); ctx.lineTo(x - 4, y + 4);
    ctx.lineWidth = 2.4; ctx.stroke();
    return;
  }
  ctx.beginPath(); ctx.arc(x, y, 4.6, 0, 2 * Math.PI);
  if (v.kind === "right") ctx.fill(); else ctx.stroke();
}

// ----------------------------------------------------------------------------- camera view
function drawCamera(meta) {
  const canvas = $("cam"), img = state.img;
  const cssW = canvas.parentElement.clientWidth;
  const [iw, ih] = state.m.image_size;
  const cssH = cssW * ih / iw;
  const ctx = fitCanvas(canvas, cssW, cssH);
  ctx.drawImage(img, 0, 0, cssW, cssH);
  const s = cssW / iw;
  state.hits.cam = [];
  const placed = [];
  const tracks = [...meta.tracks].sort((a, b) => (b.range ?? 0) - (a.range ?? 0));
  for (const t of tracks) {
    if (!t.cam) continue;
    const uv = t.cam.map(([u, v]) => [u * s, v * s]);
    const xs = uv.map((p) => p[0]), ys = uv.map((p) => p[1]);
    if (Math.max(...xs) < 0 || Math.min(...xs) > cssW) continue;
    const sel = t.track === state.selected, known = !!t.graphs;
    ctx.strokeStyle = sel ? "#ffffff" : known ? "#d0d0d0" : "#7a7a7a";
    ctx.lineWidth = sel ? 2.6 : known ? 1.1 : 0.7;
    ctx.globalAlpha = known ? 0.95 : 0.6;
    ctx.beginPath();
    for (const [a, b] of BOX_EDGES) { ctx.moveTo(...uv[a]); ctx.lineTo(...uv[b]); }
    ctx.stroke();
    ctx.globalAlpha = 1;
    if (!known) continue;
    state.hits.cam.push({ track: t.track, x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ys), y1: Math.max(...ys) });
    if (!t.points) continue;
    let x0 = Math.min(Math.max(xs.reduce((a, b) => a + b) / 8, 26 * s), cssW - 110 * s);
    let y0 = Math.max(Math.min(...ys) - 6, 14);
    while (placed.some(([px, py]) => Math.abs(px - x0) < 118 && Math.abs(py - y0) < 15)) y0 -= 15;
    placed.push([x0, y0]);
    const label = `${SHORT[t.cls]} ${Math.round(t.range)} m`;
    ctx.font = "12px system-ui, sans-serif";
    const w = ctx.measureText(label).width;
    ctx.fillStyle = "rgba(25,25,25,0.75)";
    ctx.beginPath(); ctx.roundRect(x0 + 24, y0 - 8, w + 10, 16, 4); ctx.fill();
    ctx.fillStyle = INK; ctx.textBaseline = "middle"; ctx.fillText(label, x0 + 29, y0 + 0.5);
    GRAPHS.forEach((g, k) => drawMarker(ctx, x0 - 12 + 13 * k, y0, g, verdict(t.graphs[g], t.cls)));
  }
}

// ----------------------------------------------------------------------------- bird's-eye view
function drawBev(meta) {
  const canvas = $("bev"), box = canvas.parentElement;
  const W = box.clientWidth, H = box.clientHeight;
  const ctx = fitCanvas(canvas, W, H);
  canvas.style.height = "100%";
  ctx.fillStyle = SURFACE; ctx.fillRect(0, 0, W, H);
  const [x0, x1] = state.m.bev.x, [y0, y1] = state.m.bev.y;
  // fill the width; crop the sides of the road rather than shrink the view (keep at least ±12 m)
  const s = Math.min((W - 16) / (x1 - x0), (H - 16) / 24);
  const ox = (W - s * (x1 - x0)) / 2 - s * x0, oy = H / 2;
  const P = (x, y) => [ox + s * x, oy - s * y];
  ctx.strokeStyle = GRID; ctx.lineWidth = 1; ctx.fillStyle = INK2; ctx.font = "11px system-ui, sans-serif";
  for (const r of [20, 40, 60, 80]) {
    ctx.beginPath();
    for (let a = -0.98; a <= 0.98; a += 0.02) { const [px, py] = P(r * Math.cos(a), r * Math.sin(a)); a === -0.98 ? ctx.moveTo(px, py) : ctx.lineTo(px, py); }
    ctx.stroke();
    const [lx, ly] = P(r + 0.6, y0 + 1.5); ctx.fillText(`${r} m`, lx, ly);
  }
  const bev = state.data.bev;
  for (let k = 0; k < bev.length; k += 3) {
    const z = Math.min(Math.max((bev[k + 2] + 2.2) / 3.2, 0), 1);
    ctx.fillStyle = `rgb(${Math.round(23 + 160 * z)},${Math.round(87 + 126 * z)},${Math.round(172 + 76 * z)})`;
    const [px, py] = P(bev[k], bev[k + 1]);
    ctx.fillRect(px - 0.7, py - 0.7, 1.4, 1.4);
  }
  state.hits.bev = [];
  for (const t of meta.tracks) {
    const poly = t.bev.map(([x, y]) => P(x, y));
    const sel = t.track === state.selected;
    ctx.strokeStyle = sel ? "#ffffff" : t.graphs ? "#d0d0d0" : "#6a6a6a";
    ctx.lineWidth = sel ? 2.4 : 1;
    ctx.beginPath(); poly.forEach(([px, py], k) => (k ? ctx.lineTo(px, py) : ctx.moveTo(px, py))); ctx.closePath(); ctx.stroke();
    if (t.graphs) state.hits.bev.push({ track: t.track, poly });
  }
  const [sx, sy] = P(0, 0);
  ctx.fillStyle = INK; ctx.beginPath(); ctx.moveTo(sx + 7, sy); ctx.lineTo(sx - 5, sy - 5); ctx.lineTo(sx - 5, sy + 5); ctx.fill();
}

function inPoly([x, y], poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

// ----------------------------------------------------------------------------- 3D views
const gl = { renderer: null, camera: null, controls: null, scenes: [], radius: 1 };

function initGL() {
  const canvas = $("gl");
  gl.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  gl.renderer.setPixelRatio(window.devicePixelRatio || 1);
  gl.renderer.setClearColor(SURFACE);
  gl.renderer.setScissorTest(true);
  gl.camera = new THREE.PerspectiveCamera(35, 1, 0.01, 200);
  gl.camera.up.set(0, 0, 1);
  gl.camera.position.set(2, -4, 1.2);
  gl.controls = new OrbitControls(gl.camera, canvas);
  gl.controls.enableDamping = true;
  gl.controls.autoRotateSpeed = 1.2;
  gl.controls.addEventListener("start", () => { gl.controls.autoRotate = false; });
  gl.scenes = GRAPHS.map(() => new THREE.Scene());
  const loop = () => {
    const { clientWidth: W, clientHeight: H } = canvas;
    const pr = gl.renderer.getPixelRatio();
    if (canvas.width !== Math.round(W * pr) || canvas.height !== Math.round(H * pr)) gl.renderer.setSize(W, H, false);
    gl.controls.update();
    const vh = H / 3, vw = W * 0.56;
    gl.camera.aspect = vw / vh;
    gl.camera.updateProjectionMatrix();
    gl.scenes.forEach((scene, k) => {
      const y = H - (k + 1) * vh;  // viewport origin is bottom-left
      gl.renderer.setViewport(0, y, vw, vh);
      gl.renderer.setScissor(0, y, vw, vh);
      gl.renderer.render(scene, gl.camera);
    });
    requestAnimationFrame(loop);
  };
  loop();
}

function setObject3D(obj, track) {
  const reframe = track !== state.shownTrack;
  state.shownTrack = track;
  gl.scenes.forEach((scene, k) => {
    for (const child of [...scene.children]) { child.geometry?.dispose(); child.material?.dispose(); scene.remove(child); }
    if (!obj || !obj.pts.length) return;
    const g = GRAPHS[k];
    const pos = new THREE.BufferAttribute(obj.pts, 3);
    const pg = new THREE.BufferGeometry(); pg.setAttribute("position", pos);
    const n = obj.pts.length / 3;
    scene.add(new THREE.Points(pg, new THREE.PointsMaterial({ color: INK, size: n > 150 ? 3 : 5, sizeAttenuation: false })));
    if (obj.graphs[g].length) {
      const lg = new THREE.BufferGeometry(); lg.setAttribute("position", pos);
      lg.setIndex(new THREE.BufferAttribute(obj.graphs[g], 1));
      scene.add(new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: COLOR[g], transparent: true, opacity: 0.8 })));
    }
  });
  if (!obj || !obj.pts.length) return;
  const geom = new THREE.BufferGeometry(); geom.setAttribute("position", new THREE.BufferAttribute(obj.pts, 3));
  geom.computeBoundingSphere();
  const { center, radius } = geom.boundingSphere;
  const shift = center.clone().sub(gl.controls.target);
  gl.controls.target.copy(center);
  gl.camera.position.add(shift);
  // re-fit when the object changes, or when its points now cover a much larger or smaller extent
  // (an approaching object gains points); the viewing direction is kept either way
  if (reframe || radius > gl.radius * 1.3 || radius < gl.radius * 0.6) {
    gl.radius = Math.max(radius, 0.25);
    const dir = gl.camera.position.clone().sub(center).normalize();
    gl.camera.position.copy(center).addScaledVector(dir, gl.radius / Math.sin((gl.camera.fov * Math.PI) / 360) * 1.05);
  }
}

function setLabels(t) {
  const host = $("view-labels");
  host.innerHTML = "";
  GRAPHS.forEach((g, k) => {
    const div = document.createElement("div");
    div.className = "view-label";
    div.style.top = `calc(${(100 / 3) * k}% + 14px)`;
    let lines = [];
    if (t && t.graphs && t.points) {
      const gr = t.graphs[g], v = verdict(gr, t.cls);
      if (v.kind === "fallback") {
        lines = [[`no graph: ${WHY[gr.status] || gr.status}`, false], ["same answer for every", true],
                 [`empty graph: ${SHORT[v.pred]}`, true]];
      } else {
        lines = [[`${gr.edges} edges · ${gr.pieces} piece${gr.pieces === 1 ? "" : "s"}`, false],
                 [`says ${SHORT[v.pred]} ${Math.round(100 * v.conf)}%`, false],
                 [v.kind === "right" ? "✓ correct" : "✗ wrong", true]];
      }
    }
    div.innerHTML = `<span class="name">${LABEL[g]}</span><span class="bar" style="background:${COLOR[g]}"></span>` +
      lines.map(([s, muted]) => `<span class="line${muted ? " muted" : ""}">${s}</span>`).join("");
    host.appendChild(div);
  });
}

// ----------------------------------------------------------------------------- panels
function updateObject(meta) {
  const t = meta.tracks.find((x) => x.track === state.selected && x.graphs);
  if (!t) {
    $("obj-title").textContent = state.selected === null ? "Click an object" : "Selected object is out of view";
    setObject3D(null, null); setLabels(null);
    return;
  }
  $("obj-title").textContent = `${t.cls} · ${Math.round(t.range)} m · ${t.points} LiDAR point${t.points === 1 ? "" : "s"}`;
  setObject3D(state.data.objects.get(t.track), t.track);
  setLabels(t);
}

function cellText(gr, cls) {
  const v = verdict(gr, cls);
  if (v.kind === "none") return ["–", ""];
  if (v.kind === "fallback") return [`× no graph (${SHORT[v.pred]})`, "wrong"];
  return [`${v.kind === "right" ? "✓" : "✗"} ${SHORT[v.pred]}`, v.kind === "right" ? "" : "wrong"];
}

function updateTable(meta) {
  const body = $("objects").querySelector("tbody");
  body.innerHTML = "";
  const rows = meta.tracks.filter((t) => t.graphs).sort((a, b) => a.range - b.range);
  for (const t of rows) {
    const tr = document.createElement("tr");
    if (t.track === state.selected) tr.className = "sel";
    const cells = [`${t.cls} #${t.track}`, `${t.range.toFixed(0)} m`, String(t.points)];
    tr.innerHTML = cells.map((c) => `<td>${c}</td>`).join("") +
      GRAPHS.map((g) => { const [txt, cls] = cellText(t.graphs[g], t.cls); return `<td class="${cls}">${txt}</td>`; }).join("");
    tr.addEventListener("click", () => select(t.track));
    body.appendChild(tr);
  }
}

function updateScore(meta) {
  $("score").innerHTML = `<span>Correct so far on this drive:</span>` + GRAPHS.map((g) =>
    `<span><span class="swatch" style="background:${COLOR[g]}"></span>${LABEL[g]} <b>${(100 * meta.score[g]).toFixed(1)}%</b></span>`).join("");
}

// ----------------------------------------------------------------------------- frame control
async function show(i) {
  i = Math.max(0, Math.min(i, state.m.frames.length - 1));
  state.idx = i;
  const meta = state.m.frames[i];
  const [data, img] = await Promise.all([loadFrame(i), loadImage(i)]);
  if (state.idx !== i) return;
  state.data = data; state.img = img;
  if (state.follow && meta.focus !== null) state.selected = meta.focus;
  $("slider").value = i;
  $("frame-label").textContent = `frame ${meta.frame} / ${state.m.frames[state.m.frames.length - 1].frame}`;
  drawCamera(meta); drawBev(meta); updateObject(meta); updateTable(meta); updateScore(meta);
  history.replaceState(null, "", `#frame=${meta.frame}`);
  prefetch(i);
}

function redraw() { if (state.data) { const meta = state.m.frames[state.idx]; drawCamera(meta); drawBev(meta); updateObject(meta); updateTable(meta); } }

function select(track) {
  state.selected = track;
  state.follow = false; $("follow").checked = false;
  redraw();
}

async function playLoop() {
  while (state.playing) {
    const t0 = performance.now();
    if (state.idx >= state.m.frames.length - 1) { state.playing = false; break; }
    await show(state.idx + 1);
    const wait = 100 / state.speed - (performance.now() - t0);
    await new Promise((r) => setTimeout(r, Math.max(0, wait)));
  }
  $("play").textContent = "▶";
}

function setPlaying(on) {
  state.playing = on;
  $("play").textContent = on ? "❚❚" : "▶";
  gl.controls.autoRotate = on;
  if (on) playLoop();
}

// ----------------------------------------------------------------------------- start
async function main() {
  state.m = await (await fetch("data/manifest.json")).json();
  $("drive-name").textContent = `KITTI raw drive ${state.m.drive}`;
  if (state.m.video) $("video-link").innerHTML = ` · <a href="${state.m.video}">Watch the video</a>`;
  $("slider").max = state.m.frames.length - 1;
  initGL();

  // start where it is most telling: the longest stretch featuring a cyclist or pedestrian
  let start = 0, best = 0;
  const clsOf = (fm, tid) => fm.tracks.find((t) => t.track === tid)?.cls;
  for (let i = 0; i < state.m.frames.length;) {
    const tid = state.m.frames[i].focus;
    let j = i;
    while (j < state.m.frames.length && state.m.frames[j].focus === tid) j++;
    const cls = tid === null ? null : clsOf(state.m.frames[i], tid);
    if ((cls === "Cyclist" || cls === "Pedestrian") && j - i > best) { best = j - i; start = i; }
    i = j;
  }
  const hash = new URLSearchParams(location.hash.slice(1));
  if (hash.has("frame")) start = Math.max(0, state.m.frames.findIndex((f) => f.frame === Number(hash.get("frame"))));

  $("play").addEventListener("click", () => setPlaying(!state.playing));
  $("prev").addEventListener("click", () => { setPlaying(false); show(state.idx - 1); });
  $("next").addEventListener("click", () => { setPlaying(false); show(state.idx + 1); });
  $("slider").addEventListener("input", (e) => show(Number(e.target.value)));
  $("speed").addEventListener("change", (e) => { state.speed = Number(e.target.value); });
  $("follow").addEventListener("change", (e) => { state.follow = e.target.checked; show(state.idx); });
  $("cam").addEventListener("click", (e) => {
    const r = e.target.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    const hit = state.hits.cam.filter((h) => x >= h.x0 && x <= h.x1 && y >= h.y0 && y <= h.y1)
      .sort((a, b) => (a.x1 - a.x0) * (a.y1 - a.y0) - (b.x1 - b.x0) * (b.y1 - b.y0))[0];
    if (hit) select(hit.track);
  });
  $("bev").addEventListener("click", (e) => {
    const r = e.target.getBoundingClientRect();
    const hit = state.hits.bev.find((h) => inPoly([e.clientX - r.left, e.clientY - r.top], h.poly));
    if (hit) select(hit.track);
  });
  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" && e.target.type !== "range") return;
    if (e.key === " ") { e.preventDefault(); setPlaying(!state.playing); }
    else if (e.key === "ArrowRight") { setPlaying(false); show(state.idx + 1); }
    else if (e.key === "ArrowLeft") { setPlaying(false); show(state.idx - 1); }
    else if (e.key === "f") { state.follow = !state.follow; $("follow").checked = state.follow; show(state.idx); }
  });
  new ResizeObserver(() => redraw()).observe(document.querySelector(".left"));
  await show(start);
}

main().catch((err) => {
  console.error(err);
  $("obj-title").textContent = "Could not load the drive data.";
});
