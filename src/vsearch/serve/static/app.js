// Visual search UI: upload -> proposals -> pick or draw a box -> search.
const $ = (id) => document.getElementById(id);
const canvas = $("canvas");
const ctx = canvas.getContext("2d");
let file = null, img = null, proposals = [], selected = null, drag = null;

fetch("/health").then((r) => r.json()).then((h) => {
  $("status").textContent = `${h.gallery.toLocaleString()} images · ${h.index} index · ${h.dim}-d`;
});

function scale() { return canvas.width / canvas.getBoundingClientRect().width; }

function draw() {
  if (!img) return;
  ctx.drawImage(img, 0, 0);
  const lw = Math.max(2, canvas.width / 300);
  for (const p of proposals) {
    const [x1, y1, x2, y2] = p.box;
    const on = selected && selected.join() === p.box.join();
    ctx.strokeStyle = on ? "#1f6feb" : "rgba(255,255,255,0.9)";
    ctx.lineWidth = on ? lw * 1.6 : lw;
    ctx.setLineDash(p.source === "scda" ? [lw * 4, lw * 3] : []);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.setLineDash([]);
    ctx.font = `${Math.max(12, canvas.width / 45)}px sans-serif`;
    ctx.fillStyle = on ? "#1f6feb" : "rgba(0,0,0,0.6)";
    const label = p.source === "scda" ? p.label : `${p.label} ${(p.score * 100).toFixed(0)}%`;
    const tw = ctx.measureText(label).width + 8, th = 20 * scale();
    // detector labels sit above their box, the salient-region label inside its bottom edge,
    // so the two do not collide when the boxes share a top edge
    const top = p.source === "scda" ? Math.min(y2, canvas.height) - th : Math.max(0, y1 - th);
    ctx.fillRect(x1, top, tw, th);
    ctx.fillStyle = "white";
    ctx.fillText(label, x1 + 4, top + th - 6 * scale());
  }
  if (selected && !proposals.some((p) => p.box.join() === selected.join())) {
    const [x1, y1, x2, y2] = selected;
    ctx.strokeStyle = "#1f6feb"; ctx.lineWidth = lw * 1.6;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  }
}

async function load(f) {
  file = f; selected = null; proposals = [];
  img = await createImageBitmap(f);
  canvas.width = img.width; canvas.height = img.height;
  $("stage").hidden = false; $("controls").hidden = false;
  drop.classList.add("compact");
  drop.querySelector("span").textContent = "Drop or choose another photo";
  draw();
  const body = new FormData(); body.append("file", f);
  const res = await fetch("/api/propose", { method: "POST", body });
  if (!res.ok) { $("timing").textContent = (await res.json()).detail; return; }
  proposals = (await res.json()).proposals;
  selected = proposals.length ? proposals[0].box : null;
  draw();
  search();
}

async function search(whole = false) {
  if (!file) return;
  const body = new FormData();
  body.append("file", file);
  if (selected && !whole) body.append("box", selected.map((v) => v.toFixed(1)).join(","));
  body.append("verify", $("verify").checked);
  body.append("expand", $("expand").checked);
  $("search-btn").disabled = $("whole-btn").disabled = true;
  try {
    const res = await fetch("/api/search", { method: "POST", body });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail);
    render(data.results);
    $("timing").textContent = Object.entries(data.timing).map(([k, v]) => `${k.replace("_ms", "")} ${v} ms`).join(" · ");
  } catch (e) {
    $("timing").textContent = `Search failed: ${e.message}`;
  } finally {
    $("search-btn").disabled = $("whole-btn").disabled = false;
  }
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;  // never innerHTML: class names come from the gallery
  return node;
}

function render(results) {
  const grid = $("results");
  grid.replaceChildren();
  if (!results.length) { grid.append(el("p", "muted empty", "No results.")); return; }
  for (const r of results) {
    const card = el("div", "card" + (r.exact_match ? " match" : ""));
    const thumb = el("img");
    thumb.loading = "lazy";
    thumb.alt = r.class_name;
    thumb.src = `/api/image/${r.id}`;
    const name = el("div", "name", r.class_name);
    name.title = r.class_name;
    const meta = el("div", "meta");
    meta.append(name, el("span", "muted", r.score.toFixed(3)));
    if (r.exact_match) meta.append(" ", el("span", "badge", `exact · ${r.inliers} inliers`));
    card.append(thumb, meta);
    grid.append(card);
  }
}

// --- interaction ---
$("file").addEventListener("change", (e) => e.target.files[0] && load(e.target.files[0]));
const drop = $("drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => e.dataTransfer.files[0] && load(e.dataTransfer.files[0]));

function point(e) {
  const r = canvas.getBoundingClientRect(), s = scale();
  return [(e.clientX - r.left) * s, (e.clientY - r.top) * s];
}
canvas.addEventListener("mousedown", (e) => { drag = { start: point(e), moved: false }; });
canvas.addEventListener("mousemove", (e) => {
  if (!drag) return;
  const [x0, y0] = drag.start, [x, y] = point(e);
  if (Math.abs(x - x0) + Math.abs(y - y0) > 6) drag.moved = true;
  if (drag.moved) { selected = [Math.min(x0, x), Math.min(y0, y), Math.max(x0, x), Math.max(y0, y)]; draw(); }
});
window.addEventListener("mouseup", (e) => {
  if (!drag) return;
  if (!drag.moved) {  // a click: select the smallest proposal under the cursor
    const [x, y] = point(e);
    const hits = proposals.filter((p) => x >= p.box[0] && x <= p.box[2] && y >= p.box[1] && y <= p.box[3]);
    hits.sort((a, b) => (a.box[2] - a.box[0]) * (a.box[3] - a.box[1]) - (b.box[2] - b.box[0]) * (b.box[3] - b.box[1]));
    if (hits.length) { selected = hits[0].box; draw(); search(); }
  } else if (selected && selected[2] - selected[0] > 8 && selected[3] - selected[1] > 8) {
    search();
  }
  drag = null;
});
$("search-btn").addEventListener("click", () => search(false));
$("whole-btn").addEventListener("click", () => search(true));
