/* PureTD Control Room: dependency-free SVG charts.
   Colours come from CSS custom properties, so charts follow the theme without a redraw. */

(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const SERIES = ["var(--series-1)", "var(--series-2)", "var(--series-3)", "var(--series-4)"];

  // ---------------------------------------------------------------- formatting

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function trimZeros(text) {
    return text.includes(".") ? text.replace(/0+$/, "").replace(/\.$/, "") : text;
  }

  function fmtCompact(val) {
    if (!Number.isFinite(val)) return "—";
    const abs = Math.abs(val);
    if (abs >= 1e9) return `${trimZeros((val / 1e9).toFixed(2))}B`;
    if (abs >= 1e6) return `${trimZeros((val / 1e6).toFixed(2))}M`;
    if (abs >= 1e4) return `${trimZeros((val / 1e3).toFixed(1))}k`;
    if (abs >= 100) return Math.round(val).toLocaleString("en-US");
    if (abs === 0) return "0";
    if (abs < 0.001) return val.toExponential(1);
    if (abs < 1) return trimZeros(val.toFixed(3));
    return trimZeros(val.toFixed(1));
  }

  function fmtSci(val) {
    if (!Number.isFinite(val)) return "—";
    if (val === 0) return "0";
    if (Math.abs(val) < 1e-3 || Math.abs(val) >= 1e5) return val.toExponential(2);
    return trimZeros(val.toFixed(4));
  }

  // ------------------------------------------------------------------- helpers

  function svgEl(tag, attrs = {}, parent = null, text = null) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== undefined && v !== null) node.setAttribute(k, String(v));
    }
    if (text !== null) node.textContent = text;
    if (parent) parent.appendChild(node);
    return node;
  }

  function widthOf(container) {
    return Math.max(280, Math.floor(container.clientWidth || 600));
  }

  function linearScale([d0, d1], [r0, r1]) {
    const span = d1 - d0 || 1;
    return (v) => r0 + ((v - d0) / span) * (r1 - r0);
  }

  function logScale([d0, d1], range) {
    const inner = linearScale([Math.log10(d0), Math.log10(d1)], range);
    return (v) => inner(Math.log10(v));
  }

  /** Ticks on round values that cover [lo, hi]. */
  function niceTicks(lo, hi, count = 5) {
    if (!(hi > lo)) return [lo];
    const raw = (hi - lo) / count;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || raw;
    const out = [];
    for (let i = Math.ceil(lo / step - 1e-9); i * step <= hi + step * 1e-9; i++) out.push(i * step);
    return out;
  }

  function logTicks(lo, hi) {
    const out = [];
    for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
      for (const m of [1, 2, 5]) {
        const v = m * Math.pow(10, e);
        if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v);
      }
    }
    return out.length > 6 ? out.filter((v) => Math.abs(Math.log10(v) % 1) < 1e-6) : out;
  }

  function extent(values, { log = false, zero = false, pad = 0.08 } = {}) {
    let lo = Infinity;
    let hi = -Infinity;
    for (const v of values) {
      if (!Number.isFinite(v) || (log && v <= 0)) continue;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    if (lo === Infinity) return log ? [0.1, 1] : [0, 1];
    if (log) return lo === hi ? [lo / 2, hi * 2] : [lo / 1.15, hi * 1.15];
    if (zero) lo = Math.min(0, lo);
    if (lo === hi) {
      const d = Math.abs(lo) * 0.1 || 1;
      return [lo - d, hi + d];
    }
    const p = (hi - lo) * pad;
    return [zero && lo === 0 ? 0 : lo - p, hi + p];
  }

  function empty(container, message) {
    container.innerHTML = `<p class="chart-empty">${escapeHtml(message)}</p>`;
  }

  // ------------------------------------------------------------------- tooltip

  function showTooltip(clientX, clientY, title, rows) {
    const el = document.getElementById("chart-tooltip");
    el.innerHTML = `<strong>${escapeHtml(title)}</strong>${rows
      .map(
        (r) =>
          `<div><span>${r.color ? `<i class="key" style="background:${r.color}"></i>` : ""}${escapeHtml(r.label)}</span><b>${escapeHtml(r.value)}</b></div>`
      )
      .join("")}`;
    el.hidden = false;
    const box = el.getBoundingClientRect();
    const gap = 14;
    let x = clientX + gap;
    let y = clientY + gap;
    if (x + box.width > window.innerWidth - 8) x = Math.max(8, clientX - box.width - gap);
    if (y + box.height > window.innerHeight - 8) y = Math.max(8, clientY - box.height - gap);
    el.style.left = `${x}px`;
    el.style.top = `${y}px`;
  }

  function hideTooltip() {
    document.getElementById("chart-tooltip").hidden = true;
  }

  /** Shared plot frame: axes, hairline grid and tick labels. */
  function frame(container, { height, margin, label, focusable }) {
    const width = widthOf(container);
    container.innerHTML = "";
    const svg = svgEl("svg", { class: "chart-svg", viewBox: `0 0 ${width} ${height}`, width, height, role: "img", "aria-label": label }, container);
    if (focusable) svg.setAttribute("tabindex", "0");
    const g = svgEl("g", { transform: `translate(${margin.left},${margin.top})` }, svg);
    return { svg, g, pw: width - margin.left - margin.right, ph: height - margin.top - margin.bottom };
  }

  function drawY(g, pw, ticks, y, format) {
    for (const t of ticks) {
      svgEl("line", { x1: 0, x2: pw, y1: y(t), y2: y(t), class: "grid" }, g);
      svgEl("text", { x: -8, y: y(t) + 4, "text-anchor": "end", class: "tick" }, g, format(t));
    }
  }

  function drawX(g, pw, ph, ticks, x, format) {
    svgEl("line", { x1: 0, x2: pw, y1: ph, y2: ph, class: "axis" }, g);
    for (const t of ticks) {
      const px = x(t);
      const anchor = px > pw - 14 ? "end" : px < 10 ? "start" : "middle";
      svgEl("text", { x: px, y: ph + 18, "text-anchor": anchor, class: "tick" }, g, format(t));
    }
  }

  // --------------------------------------------------------------- line chart

  /**
   * One or more lines on a single y axis.
   * series: [{ label, color, points: [{ x, y }] }]
   */
  function renderLineChart(container, opts) {
    const log = Boolean(opts.log);
    const series = (opts.series || [])
      .map((s) => ({ ...s, points: s.points.filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && (!log || p.y > 0)) }))
      .filter((s) => s.points.length);
    if (!series.length) {
      empty(container, opts.empty || "No data for this chart.");
      return;
    }
    const yFormat = opts.yFormat || fmtCompact;
    const xFormat = opts.xFormat || fmtCompact;
    const height = opts.height || 220;
    const { svg, g, pw, ph } = frame(container, {
      height,
      margin: { top: 12, right: 14, bottom: 26, left: 62 },
      label: `${opts.label || "Line chart"}. ${series.map((s) => `${s.label}: latest ${yFormat(s.points[s.points.length - 1].y)}`).join("; ")}. Use the arrow keys to read values.`,
      focusable: true,
    });

    const all = series.flatMap((s) => s.points);
    const xDom = opts.xDomain || extent(all.map((p) => p.x), { pad: 0 });
    const yDom = extent(all.map((p) => p.y), { log, zero: opts.zero });
    const x = linearScale(xDom, [0, pw]);
    const y = (log ? logScale : linearScale)(yDom, [ph, 0]);

    drawY(g, pw, log ? logTicks(...yDom) : niceTicks(...yDom, 4), y, yFormat);
    const xTicks = niceTicks(...xDom, Math.max(2, Math.floor(pw / 110)));
    drawX(g, pw, ph, opts.wholeX ? xTicks.filter(Number.isInteger) : xTicks, x, xFormat);

    for (const s of series) {
      const pts = s.points.map((p) => `${x(p.x).toFixed(1)},${y(p.y).toFixed(1)}`);
      if (pts.length > 1) svgEl("polyline", { points: pts.join(" "), class: "line", style: `stroke:${s.color}` }, g);
      else svgEl("circle", { cx: x(s.points[0].x), cy: y(s.points[0].y), r: 4, style: `fill:${s.color}` }, g);
    }

    // Hover and keyboard reading share one cursor over the union of x values.
    const xs = [...new Set(all.map((p) => p.x))].sort((a, b) => a - b);
    const cursor = svgEl("line", { y1: 0, y2: ph, class: "cursor", visibility: "hidden" }, g);
    const dots = series.map((s) => svgEl("circle", { r: 4.5, class: "dot", style: `fill:${s.color}`, visibility: "hidden" }, g));
    const hit = svgEl("rect", { width: pw, height: ph, fill: "transparent" }, g);
    let index = -1;

    const nearest = (points, target) => points.reduce((best, p) => (Math.abs(p.x - target) < Math.abs(best.x - target) ? p : best));

    const moveTo = (i, clientY) => {
      index = Math.max(0, Math.min(xs.length - 1, i));
      const at = xs[index];
      cursor.setAttribute("x1", x(at));
      cursor.setAttribute("x2", x(at));
      cursor.setAttribute("visibility", "visible");
      const rows = series.map((s, k) => {
        const p = nearest(s.points, at);
        dots[k].setAttribute("cx", x(p.x));
        dots[k].setAttribute("cy", y(p.y));
        dots[k].setAttribute("visibility", "visible");
        return { label: s.label, value: yFormat(p.y), color: series.length > 1 ? s.color : null };
      });
      const box = hit.getBoundingClientRect();
      showTooltip(box.left + x(at), clientY ?? box.top + 10, opts.titleFor ? opts.titleFor(at) : xFormat(at), rows);
    };
    const clear = () => {
      cursor.setAttribute("visibility", "hidden");
      dots.forEach((d) => d.setAttribute("visibility", "hidden"));
      hideTooltip();
    };

    hit.addEventListener("mousemove", (evt) => {
      const target = xDom[0] + ((evt.clientX - hit.getBoundingClientRect().left) / pw) * (xDom[1] - xDom[0]);
      let lo = 0;
      let hi = xs.length - 1;
      while (hi - lo > 1) {
        const mid = (lo + hi) >> 1;
        if (xs[mid] < target) lo = mid;
        else hi = mid;
      }
      moveTo(target - xs[lo] < xs[hi] - target ? lo : hi, evt.clientY);
    });
    hit.addEventListener("mouseleave", clear);
    svg.addEventListener("blur", clear);
    svg.addEventListener("keydown", (evt) => {
      const step = evt.shiftKey ? 10 : 1;
      const next = { ArrowLeft: index - step, ArrowRight: index + step, Home: 0, End: xs.length - 1 }[evt.key];
      if (evt.key === "Escape") clear();
      if (next === undefined) return;
      evt.preventDefault();
      moveTo(index < 0 && evt.key !== "Home" ? xs.length - 1 : next);
    });
  }

  // ------------------------------------------------- collect vs train per round

  function renderTimeSplit(container, opts) {
    const raw = (opts.data || []).filter((d) => Number.isFinite(d.collect_s) || Number.isFinite(d.train_s));
    if (!raw.length) {
      empty(container, "No round timings recorded.");
      return;
    }
    const maxBars = Math.max(20, Math.floor(widthOf(container) / 11));
    const stride = Math.ceil(raw.length / maxBars);
    const mean = (rows, key) => rows.reduce((sum, d) => sum + (Number(d[key]) || 0), 0) / rows.length;
    const bars = [];
    for (let i = 0; i < raw.length; i += stride) {
      const rows = raw.slice(i, i + stride);
      const first = rows[0].round ?? i + 1;
      const last = rows[rows.length - 1].round ?? i + rows.length;
      bars.push({ first, title: first === last ? `Round ${first}` : `Rounds ${first} to ${last}, average`, collect: mean(rows, "collect_s"), train: mean(rows, "train_s") });
    }

    const { g, pw, ph } = frame(container, {
      height: opts.height || 220,
      margin: { top: 12, right: 14, bottom: 26, left: 62 },
      label: "Seconds per round spent collecting games and training",
    });
    const yDom = [0, Math.max(...bars.map((b) => b.collect + b.train)) * 1.06 || 1];
    const y = linearScale(yDom, [ph, 0]);
    const step = pw / bars.length;
    const bw = Math.min(24, Math.max(2, step - 2));
    drawY(g, pw, niceTicks(...yDom, 4), y, (v) => `${fmtCompact(v)} s`);

    bars.forEach((b, i) => {
      const bx = i * step + (step - bw) / 2;
      const yc = y(b.collect);
      const yt = y(b.collect + b.train);
      svgEl("rect", { x: bx, y: yc, width: bw, height: Math.max(0, ph - yc), style: "fill:var(--series-1)" }, g);
      if (yc - yt > 0.5) svgEl("rect", { x: bx, y: yt, width: bw, height: Math.max(1, yc - yt - 2), style: "fill:var(--series-2)" }, g);
      const hit = svgEl("rect", { x: i * step, y: 0, width: step, height: ph, fill: "transparent" }, g);
      hit.addEventListener("mousemove", (evt) =>
        showTooltip(evt.clientX, evt.clientY, b.title, [
          { label: "Collecting games", value: `${b.collect.toFixed(1)} s`, color: "var(--series-1)" },
          { label: "Training", value: `${b.train.toFixed(1)} s`, color: "var(--series-2)" },
        ])
      );
      hit.addEventListener("mouseleave", hideTooltip);
    });
    svgEl("line", { x1: 0, x2: pw, y1: ph, y2: ph, class: "axis" }, g);
    const every = Math.max(1, Math.ceil(bars.length / Math.max(2, Math.floor(pw / 90))));
    bars.forEach((b, i) => {
      if (i % every === 0) svgEl("text", { x: i * step + step / 2, y: ph + 18, "text-anchor": "middle", class: "tick" }, g, fmtCompact(b.first));
    });
  }

  // -------------------------------------------------- confidence interval strip

  /** Inline strip that shows an estimate and its 95% interval around zero. */
  function intervalStrip({ mean, lo, hi, limit, color = "var(--series-1)" }) {
    const span = limit || Math.max(Math.abs(lo), Math.abs(hi), 0.1) * 1.25;
    const pos = (v) => `${(50 + (Math.max(-span, Math.min(span, v)) / span) * 50).toFixed(2)}%`;
    const width = `${(((Math.min(span, hi) - Math.max(-span, lo)) / span) * 50).toFixed(2)}%`;
    return `<div class="interval" role="img" aria-label="Estimate ${mean.toFixed(1)}, 95% interval ${lo.toFixed(1)} to ${hi.toFixed(1)} mEq">
      <span class="interval-zero"></span>
      <span class="interval-bar" style="left:${pos(lo)};width:${width};background:${color}"></span>
      <span class="interval-dot" style="left:${pos(mean)};background:${color}"></span>
    </div>`;
  }

  // ---------------------------------------------------------- strength vs speed

  function trackSlot(track) {
    const t = String(track || "");
    return t.includes("cubeful") ? 0 : t.includes("prob5") ? 1 : 2;
  }

  function renderParetoScatter(container, opts) {
    const byParams = opts.xMode === "params";
    const xOf = (m) => (byParams ? m.params : m.est_2ply_ms);
    const yOf = (m) => m.benchmarks.vs_gnubg0_meq;
    const models = (opts.models || []).filter((m) => m.benchmarks && Number.isFinite(yOf(m)) && xOf(m) > 0);
    if (!models.length) {
      empty(container, "None of these models has a result against GNU Backgammon yet.");
      return;
    }

    const height = opts.height || 380;
    const { g, pw, ph } = frame(container, {
      height,
      margin: { top: 14, right: 20, bottom: 44, left: 52 },
      label: `Strength against speed for ${models.length} models. The table below lists every value.`,
    });
    const xDom = [0, Math.max(...models.map(xOf)) * 1.1];
    const yDom = extent(models.map(yOf), { pad: 0.1 });
    const x = linearScale(xDom, [0, pw]);
    const y = linearScale(yDom, [ph, 0]);
    const signed = (v) => `${v > 0 ? "+" : ""}${Math.round(v)}`;
    drawY(g, pw, niceTicks(...yDom, 5), y, signed);
    drawX(g, pw, ph, niceTicks(...xDom, 6), x, (v) => (byParams ? fmtCompact(v) : `${fmtCompact(v)} ms`));
    if (yDom[0] < 0 && yDom[1] > 0) {
      svgEl("line", { x1: 0, x2: pw, y1: y(0), y2: y(0), class: "reference" }, g);
      svgEl("text", { x: pw, y: y(0) - 6, "text-anchor": "end", class: "tick" }, g, "Equal to GNU 0-ply");
    }
    svgEl("text", { x: pw / 2, y: ph + 38, "text-anchor": "middle", class: "tick" }, g, byParams ? "Parameters" : "Estimated time per 2-ply move");
    svgEl("text", { transform: `translate(-42 ${ph / 2}) rotate(-90)`, "text-anchor": "middle", class: "tick" }, g, "mEq per game against GNU 0-ply");

    // Best model at each speed, per game type.
    const labels = [];
    for (const slot of [0, 1, 2]) {
      const sorted = models.filter((m) => trackSlot(m.track) === slot).sort((a, b) => xOf(a) - xOf(b) || yOf(b) - yOf(a));
      const best = [];
      for (const m of sorted) if (!best.length || yOf(m) > yOf(best[best.length - 1])) best.push(m);
      if (best.length > 1) {
        svgEl("polyline", { points: best.map((m) => `${x(xOf(m)).toFixed(1)},${y(yOf(m)).toFixed(1)}`).join(" "), class: "frontier", style: `stroke:${SERIES[slot]}` }, g);
      }
      if (slot < 2) best.forEach((m) => labels.push(m));
    }

    const marks = models.map((m) => ({ m, cx: x(xOf(m)), cy: y(yOf(m)) }));
    const chosen = (m) => (m.path === opts.selectedA ? "A" : m.path === opts.selectedB ? "B" : null);
    marks.sort((a, b) => Boolean(chosen(a.m)) - Boolean(chosen(b.m)));
    for (const { m, cx, cy } of marks) {
      const node = svgEl("g", { class: "point" }, g);
      svgEl("circle", { cx, cy, r: 14, fill: "transparent" }, node);
      const tag = chosen(m);
      if (tag) svgEl("circle", { cx, cy, r: 11, class: "point-ring" }, node);
      svgEl("circle", { cx, cy, r: tag ? 8 : 5.5, class: "dot", style: `fill:${SERIES[trackSlot(m.track)]}` }, node);
      if (tag) svgEl("text", { x: cx, y: cy + 4, "text-anchor": "middle", class: "point-tag" }, node, tag);
      node.addEventListener("mousemove", (evt) =>
        showTooltip(evt.clientX, evt.clientY, opts.nameOf(m), [
          { label: "Against GNU 0-ply", value: `${yOf(m) >= 0 ? "+" : ""}${yOf(m).toFixed(1)} mEq` },
          { label: "Time per move", value: `${m.est_2ply_ms.toFixed(1)} ms` },
          { label: "Parameters", value: fmtCompact(m.params) },
          { label: "File", value: m.name },
        ])
      );
      node.addEventListener("mouseleave", hideTooltip);
      node.addEventListener("click", () => opts.onSelect && opts.onSelect(m));
    }

    // Label the best models only, and drop any label that would touch a mark or another label.
    const taken = marks.map(({ cx, cy }) => [cx - 9, cy - 9, cx + 9, cy + 9]);
    const seen = new Set();
    for (const m of labels.sort((a, b) => yOf(b) - yOf(a))) {
      const text = opts.shortNameOf(m);
      const cx = x(xOf(m));
      const cy = y(yOf(m));
      const key = `${text}:${trackSlot(m.track)}`;
      if (seen.has(key)) continue;
      const w = text.length * 6.6;
      const spots = [
        ["middle", cx, cy - 14, cx - w / 2],
        ["middle", cx, cy + 23, cx - w / 2],
        ["start", cx + 13, cy + 4, cx + 13],
        ["end", cx - 13, cy + 4, cx - 13 - w],
      ];
      for (const [anchor, tx, ty, left] of spots) {
        const box = [left, ty - 11, left + w, ty + 3];
        if (box[0] < 0 || box[2] > pw + 16 || box[1] < -10 || box[3] > ph) continue;
        if (taken.some((b) => box[0] < b[2] && box[2] > b[0] && box[1] < b[3] && box[3] > b[1])) continue;
        svgEl("text", { x: tx, y: ty, "text-anchor": anchor, class: "point-label" }, g, text);
        taken.push(box);
        seen.add(key);
        break;
      }
    }
  }

  // ------------------------------------------------------------------- roadmap

  /** Stages are real buttons placed over an SVG that draws the dependencies. */
  function renderRoadmap(container, opts) {
    const stages = opts.stages || [];
    const cols = Math.max(...stages.map((s) => s.col)) + 1;
    const rows = Math.max(...stages.map((s) => s.row)) + 1;
    const gap = 20;
    const pad = 16;
    const nodeH = 78;
    const rowH = nodeH + 22;
    const colW = Math.max(143, Math.floor((container.clientWidth - pad * 2 + gap) / cols));
    const nodeW = colW - gap;
    const width = pad * 2 + cols * colW - gap;
    const height = pad * 2 + rows * rowH - 22;
    const at = (s) => ({ x: pad + s.col * colW, y: pad + s.row * rowH });
    const byId = new Map(stages.map((s) => [s.id, s]));

    container.innerHTML = `<div class="roadmap" style="width:${width}px;height:${height}px"></div>`;
    const root = container.firstChild;
    const svg = svgEl("svg", { width, height, "aria-hidden": "true" }, root);
    for (const e of opts.edges || []) {
      const a = byId.get(e.from);
      const b = byId.get(e.to);
      if (!a || !b) continue;
      const p = at(a);
      const q = at(b);
      const x1 = p.x + nodeW;
      const y1 = p.y + nodeH / 2;
      const y2 = q.y + nodeH / 2;
      // Turn inside the gap just before the target, so a line never crosses a stage.
      const turn = q.x - gap / 2;
      const d = y1 === y2 ? `M${x1} ${y1}H${q.x}` : `M${x1} ${y1}H${turn}V${y2}H${q.x}`;
      svgEl("path", { d, class: a.status === "completed" ? "edge done" : "edge" }, svg);
    }
    for (const s of stages) {
      const { x, y } = at(s);
      const st = opts.statusOf(s);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `stage stage-${st.key}`;
      btn.dataset.stage = s.id;
      btn.style.cssText = `left:${x}px;top:${y}px;width:${nodeW}px;height:${nodeH}px`;
      btn.setAttribute("aria-pressed", String(s.id === opts.selectedId));
      btn.innerHTML = `<span class="stage-name">${escapeHtml(s.short_title || s.title)}</span>
        <span class="stage-meta"><span class="status status-${st.tone}">${escapeHtml(st.label)}</span><span>${escapeHtml(String(s.est_label || "").replace("~", ""))}</span></span>`;
      root.appendChild(btn);
    }
  }

  // ------------------------------------------------------------------- lineage

  /** An indented family tree. Each entry says how it was made from the one above it. */
  function renderLineage(container, opts) {
    const byId = new Map(opts.nodes.map((n) => [n.id, n]));
    const edges = opts.edges.filter((e) => byId.has(e.from) && byId.has(e.to));
    const children = new Map();
    for (const e of edges) children.set(e.from, [...(children.get(e.from) || []), e]);
    const hasParent = new Set(edges.map((e) => e.to));
    const roots = opts.nodes.filter((n) => children.has(n.id) && !hasParent.has(n.id));
    if (!roots.length) {
      empty(container, "No checkpoint records its parent yet.");
      return;
    }
    const seen = new Set();
    const item = (id, relation) => {
      if (seen.has(id)) return "";
      seen.add(id);
      const n = byId.get(id);
      const meq = Number.isFinite(n.vs_gnubg0_meq) ? `${n.vs_gnubg0_meq >= 0 ? "+" : "−"}${Math.abs(n.vs_gnubg0_meq).toFixed(1)} mEq` : "Not rated";
      const kids = (children.get(id) || []).map((e) => item(e.to, e.relation)).join("");
      return `<li><button type="button" data-lineage="${escapeHtml(id)}" title="${escapeHtml(id)}">
          <i class="key" style="background:${SERIES[trackSlot(n.track)]}"></i>
          <span class="tree-name"><b>${escapeHtml(opts.nameOf(n))}</b><span>${escapeHtml(n.name)}</span></span>
          <span class="tree-how">${relation ? escapeHtml(opts.relationLabel(relation)) : "Starting point"}</span>
          <span class="tree-where">${escapeHtml(opts.collectionOf(n))}</span>
          <span class="num">${meq}</span>
        </button>${kids ? `<ul>${kids}</ul>` : ""}</li>`;
    };
    container.innerHTML = `<ul class="tree">${roots.map((n) => item(n.id, null)).join("")}</ul>`;
  }

  window.Charts = {
    SERIES,
    escapeHtml,
    fmtCompact,
    fmtSci,
    trackSlot,
    hideTooltip,
    intervalStrip,
    renderLineChart,
    renderTimeSplit,
    renderParetoScatter,
    renderRoadmap,
    renderLineage,
  };
})();
