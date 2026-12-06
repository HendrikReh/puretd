/* ==========================================================================
   PureTD Grandmaster Control Room — Zero-Dependency Responsive SVG Chart Engine
   ========================================================================== */

(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  const PALETTE = {
    cyan: "#38bdf8",
    emerald: "#10b981",
    amber: "#f59e0b",
    rose: "#f43f5e",
    violet: "#a78bfa",
    slate: "#697b94",
    grid: "#1d283a",
    axis: "#30415c",
    text: "#9fb0c7",
    textBright: "#e6edf7",
    surface: "#161f2e",
    surfaceDeep: "#0e1522",
  };

  const OVERLAY_COLORS = ["#38bdf8", "#10b981", "#a78bfa", "#f59e0b", "#f43f5e"];

  // --------------------------------------------------------------------------
  // Shared Floating Tooltip
  // --------------------------------------------------------------------------

  let tooltipEl = null;

  function ensureTooltip() {
    if (!tooltipEl) {
      tooltipEl = document.getElementById("chart-tooltip");
      if (!tooltipEl) {
        tooltipEl = document.createElement("div");
        tooltipEl.id = "chart-tooltip";
        tooltipEl.className = "chart-tooltip";
        document.body.appendChild(tooltipEl);
      }
    }
    return tooltipEl;
  }

  function showTooltip(evt, html) {
    const el = ensureTooltip();
    el.innerHTML = html;
    el.classList.add("visible");
    const pad = 14;
    const rect = el.getBoundingClientRect();
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    if (x + rect.width > window.innerWidth - 10) {
      x = Math.max(10, evt.clientX - rect.width - pad);
    }
    if (y + rect.height > window.innerHeight - 10) {
      y = Math.max(10, evt.clientY - rect.height - pad);
    }
    el.style.left = `${x}px`;
    el.style.top = `${y}px`;
  }

  function hideTooltip() {
    if (tooltipEl) tooltipEl.classList.remove("visible");
  }

  // --------------------------------------------------------------------------
  // SVG & Formatting Helpers
  // --------------------------------------------------------------------------

  function svgEl(tag, attrs = {}, parent = null) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== undefined && v !== null) node.setAttribute(k, String(v));
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtCompact(val) {
    if (val === null || val === undefined || !Number.isFinite(val)) return "—";
    const abs = Math.abs(val);
    if (abs >= 1e9) return `${(val / 1e9).toFixed(2)}B`;
    if (abs >= 1e6) return `${(val / 1e6).toFixed(abs >= 1e7 ? 1 : 2)}M`;
    if (abs >= 1e3) return `${(val / 1e3).toFixed(abs >= 1e4 ? 1 : 1)}k`;
    if (abs === 0) return "0";
    if (abs < 0.001) return val.toExponential(1);
    if (abs < 1) return val.toFixed(4).replace(/0+$/, "").replace(/\.$/, "");
    return Number.isInteger(val) ? String(val) : val.toFixed(2).replace(/\.?0+$/, "");
  }

  function fmtSci(val) {
    if (val === null || val === undefined || !Number.isFinite(val)) return "—";
    if (val === 0) return "0";
    if (Math.abs(val) < 1e-2 || Math.abs(val) >= 1e5) return val.toExponential(2);
    return val.toFixed(5).replace(/0+$/, "").replace(/\.$/, "");
  }

  function computeExtent(vals, logScale = false, padRatio = 0.08) {
    const finite = vals.filter((v) => Number.isFinite(v) && (!logScale || v > 0));
    if (!finite.length) return logScale ? [1e-6, 1] : [0, 1];
    let lo = Math.min(...finite);
    let hi = Math.max(...finite);
    if (lo === hi) {
      if (logScale) {
        lo = lo / 2;
        hi = hi * 2;
      } else {
        const d = Math.abs(lo) * 0.1 || 1;
        lo -= d;
        hi += d;
      }
    } else if (!logScale) {
      const pad = (hi - lo) * padRatio;
      lo -= pad;
      hi += pad;
    } else {
      const logLo = Math.log10(lo);
      const logHi = Math.log10(hi);
      const pad = (logHi - logLo) * padRatio;
      lo = Math.pow(10, logLo - pad);
      hi = Math.pow(10, logHi + pad);
    }
    return [lo, hi];
  }

  function makeScale(domain, range, logScale = false) {
    const [d0, d1] = domain;
    const [r0, r1] = range;
    if (logScale) {
      const l0 = Math.log10(Math.max(d0, 1e-12));
      const l1 = Math.log10(Math.max(d1, 1e-11));
      const span = l1 - l0 || 1;
      return (v) => {
        const lv = Math.log10(Math.max(v, 1e-12));
        return r0 + ((lv - l0) / span) * (r1 - r0);
      };
    }
    const span = d1 - d0 || 1;
    return (v) => r0 + ((v - d0) / span) * (r1 - r0);
  }

  function linearTicks(lo, hi, count = 5) {
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [0, 1];
    if (lo === hi) return [lo];
    const step = (hi - lo) / Math.max(1, count - 1);
    const out = [];
    for (let i = 0; i < count; i++) out.push(lo + step * i);
    return out;
  }

  function logTicks(lo, hi, count = 4) {
    const l0 = Math.log10(Math.max(lo, 1e-12));
    const l1 = Math.log10(Math.max(hi, 1e-11));
    const out = [];
    for (let i = 0; i < count; i++) {
      out.push(Math.pow(10, l0 + ((l1 - l0) * i) / Math.max(1, count - 1)));
    }
    return out;
  }

  function renderEmpty(container, message, sub = "") {
    container.innerHTML = `<div class="chart-empty"><div>${escapeHtml(message)}</div>${
      sub ? `<div style="font-size:11px;color:#52637c">${escapeHtml(sub)}</div>` : ""
    }</div>`;
  }

  function getBoxWidth(container, fallback = 620) {
    const w = container.clientWidth || container.getBoundingClientRect().width;
    return Math.max(320, Math.floor(w || fallback));
  }

  // --------------------------------------------------------------------------
  // 1. Dual-Axis Line Chart (Loss & LR, Throughput & Pool/GameLen)
  // --------------------------------------------------------------------------

  function renderDualLineChart(container, opts) {
    const data = opts.data || [];
    if (!data.length) {
      renderEmpty(container, opts.emptyTitle || "No telemetry series yet", opts.emptySub || "Launch a run or select a completed run to inspect curves.");
      return;
    }

    const width = getBoxWidth(container, 640);
    const height = opts.height || 235;
    const hasRight = Boolean(opts.rightSeries && data.some((d) => Number.isFinite(opts.rightSeries.accessor(d))));
    const m = { top: 14, right: hasRight ? 62 : 18, bottom: 28, left: 56 };
    const pw = Math.max(80, width - m.left - m.right);
    const ph = Math.max(80, height - m.top - m.bottom);

    const xAcc = opts.xAccessor || ((d, i) => i + 1);
    const xVals = data.map((d, i) => xAcc(d, i));
    const xMin = Math.min(...xVals);
    const xMax = Math.max(...xVals);
    const xScale = makeScale(xMin === xMax ? [xMin - 1, xMax + 1] : [xMin, xMax], [0, pw], false);

    const leftAcc = opts.leftSeries.accessor;
    const leftLog = Boolean(opts.leftSeries.logScale);
    const leftVals = data.map(leftAcc);
    let leftDomain = computeExtent(leftVals, leftLog, 0.08);
    if (!leftLog && opts.leftSeries.zeroFloor) leftDomain[0] = Math.min(0, leftDomain[0]);
    const yLeft = makeScale(leftDomain, [ph, 0], leftLog);

    let yRight = null;
    let rightDomain = null;
    const rightLog = Boolean(opts.rightSeries && opts.rightSeries.logScale);
    if (hasRight) {
      const rightVals = data.map(opts.rightSeries.accessor);
      rightDomain = computeExtent(rightVals, rightLog, 0.08);
      if (!rightLog && opts.rightSeries.zeroFloor) rightDomain[0] = Math.min(0, rightDomain[0]);
      yRight = makeScale(rightDomain, [ph, 0], rightLog);
    }

    container.innerHTML = "";
    const svg = svgEl("svg", { class: "chart-svg", viewBox: `0 0 ${width} ${height}`, width, height }, container);
    const defs = svgEl("defs", {}, svg);
    const gradId = `grad-${Math.random().toString(36).slice(2, 9)}`;
    const grad = svgEl("linearGradient", { id: gradId, x1: "0", y1: "0", x2: "0", y2: "1" }, defs);
    svgEl("stop", { offset: "0%", "stop-color": opts.leftSeries.color || PALETTE.cyan, "stop-opacity": "0.22" }, grad);
    svgEl("stop", { offset: "100%", "stop-color": opts.leftSeries.color || PALETTE.cyan, "stop-opacity": "0.0" }, grad);

    const g = svgEl("g", { transform: `translate(${m.left},${m.top})` }, svg);

    // Horizontal gridlines & Left Y ticks
    const lTicks = leftLog ? logTicks(leftDomain[0], leftDomain[1], 5) : linearTicks(leftDomain[0], leftDomain[1], 5);
    const lFmt = opts.leftSeries.format || fmtCompact;
    for (const t of lTicks) {
      const y = yLeft(t);
      svgEl("line", { x1: 0, x2: pw, y1: y, y2: y, stroke: PALETTE.grid, "stroke-dasharray": "3,3" }, g);
      const lbl = svgEl("text", { x: -8, y: y + 3.5, "text-anchor": "end", fill: opts.leftSeries.color || PALETTE.text, "font-size": 10.5, class: "mono" }, g);
      lbl.textContent = lFmt(t);
    }

    // Right Y ticks
    if (hasRight) {
      const rTicks = rightLog ? logTicks(rightDomain[0], rightDomain[1], 5) : linearTicks(rightDomain[0], rightDomain[1], 5);
      const rFmt = opts.rightSeries.format || fmtCompact;
      for (const t of rTicks) {
        const y = yRight(t);
        const lbl = svgEl("text", { x: pw + 8, y: y + 3.5, "text-anchor": "start", fill: opts.rightSeries.color || PALETTE.amber, "font-size": 10.5, class: "mono" }, g);
        lbl.textContent = rFmt(t);
      }
    }

    // X ticks
    const xTicks = linearTicks(xMin, xMax, Math.min(6, Math.max(2, data.length)));
    const xFmt = opts.xFormat || fmtCompact;
    for (const t of xTicks) {
      const x = xScale(t);
      svgEl("line", { x1: x, x2: x, y1: ph, y2: ph + 4, stroke: PALETTE.axis }, g);
      const lbl = svgEl("text", { x, y: ph + 17, "text-anchor": "middle", fill: PALETTE.text, "font-size": 10.5, class: "mono" }, g);
      lbl.textContent = xFmt(t);
    }
    svgEl("line", { x1: 0, x2: pw, y1: ph, y2: ph, stroke: PALETTE.axis }, g);

    // Optional Left Secondary Series (e.g., val_loss)
    if (opts.leftSecondary) {
      const pts = [];
      data.forEach((d, i) => {
        const v = opts.leftSecondary.accessor(d);
        if (Number.isFinite(v) && (!leftLog || v > 0)) {
          pts.push(`${xScale(xVals[i]).toFixed(1)},${yLeft(v).toFixed(1)}`);
        }
      });
      if (pts.length > 1) {
        svgEl("polyline", { fill: "none", stroke: opts.leftSecondary.color || PALETTE.emerald, "stroke-width": 1.6, "stroke-dasharray": "4,3", points: pts.join(" ") }, g);
      }
    }

    // Left Series Area & Line
    const lPts = [];
    data.forEach((d, i) => {
      const v = leftAcc(d);
      if (Number.isFinite(v) && (!leftLog || v > 0)) {
        lPts.push([xScale(xVals[i]), yLeft(v)]);
      }
    });
    if (lPts.length > 1) {
      const areaD = `M ${lPts[0][0].toFixed(1)},${ph} ` + lPts.map((p) => `L ${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ") + ` L ${lPts[lPts.length - 1][0].toFixed(1)},${ph} Z`;
      svgEl("path", { d: areaD, fill: `url(#${gradId})` }, g);
      svgEl("polyline", { fill: "none", stroke: opts.leftSeries.color || PALETTE.cyan, "stroke-width": 2, "stroke-linejoin": "round", points: lPts.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ") }, g);
    } else if (lPts.length === 1) {
      svgEl("circle", { cx: lPts[0][0], cy: lPts[0][1], r: 3.5, fill: opts.leftSeries.color || PALETTE.cyan }, g);
    }

    // Right Series Line
    if (hasRight) {
      const rPts = [];
      data.forEach((d, i) => {
        const v = opts.rightSeries.accessor(d);
        if (Number.isFinite(v) && (!rightLog || v > 0)) {
          rPts.push([xScale(xVals[i]), yRight(v)]);
        }
      });
      if (rPts.length > 1) {
        svgEl("polyline", { fill: "none", stroke: opts.rightSeries.color || PALETTE.amber, "stroke-width": 1.75, "stroke-dasharray": opts.rightSeries.dashed ? "5,3" : null, points: rPts.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ") }, g);
      } else if (rPts.length === 1) {
        svgEl("circle", { cx: rPts[0][0], cy: rPts[0][1], r: 3.5, fill: opts.rightSeries.color || PALETTE.amber }, g);
      }
    }

    // Hover crosshair + dots
    const hoverLine = svgEl("line", { x1: 0, x2: 0, y1: 0, y2: ph, stroke: "#4c6388", "stroke-dasharray": "3,3", visibility: "hidden" }, g);
    const dotL = svgEl("circle", { r: 4, fill: opts.leftSeries.color || PALETTE.cyan, stroke: "#0b0f17", "stroke-width": 1.5, visibility: "hidden" }, g);
    const dotR = hasRight ? svgEl("circle", { r: 4, fill: opts.rightSeries.color || PALETTE.amber, stroke: "#0b0f17", "stroke-width": 1.5, visibility: "hidden" }, g) : null;

    const overlay = svgEl("rect", { x: 0, y: 0, width: pw, height: ph, fill: "transparent", style: "cursor:crosshair" }, g);
    overlay.addEventListener("mousemove", (evt) => {
      const rect = overlay.getBoundingClientRect();
      const mx = evt.clientX - rect.left;
      let bestIdx = 0;
      let bestDist = Infinity;
      for (let i = 0; i < data.length; i++) {
        const px = xScale(xVals[i]);
        const d = Math.abs(px - mx);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }
      const d = data[bestIdx];
      const cx = xScale(xVals[bestIdx]);
      hoverLine.setAttribute("x1", cx);
      hoverLine.setAttribute("x2", cx);
      hoverLine.setAttribute("visibility", "visible");

      const lv = leftAcc(d);
      if (Number.isFinite(lv) && (!leftLog || lv > 0)) {
        dotL.setAttribute("cx", cx);
        dotL.setAttribute("cy", yLeft(lv));
        dotL.setAttribute("visibility", "visible");
      } else {
        dotL.setAttribute("visibility", "hidden");
      }

      if (dotR && hasRight) {
        const rv = opts.rightSeries.accessor(d);
        if (Number.isFinite(rv) && (!rightLog || rv > 0)) {
          dotR.setAttribute("cx", cx);
          dotR.setAttribute("cy", yRight(rv));
          dotR.setAttribute("visibility", "visible");
        } else {
          dotR.setAttribute("visibility", "hidden");
        }
      }

      const title = opts.tooltipTitle ? opts.tooltipTitle(d, bestIdx) : `Point ${bestIdx + 1}`;
      const rows = [];
      rows.push(`<div class="tt-row"><span class="tt-label"><span class="legend-swatch round" style="background:${opts.leftSeries.color || PALETTE.cyan}"></span>${escapeHtml(opts.leftSeries.label)}</span><span class="tt-val">${escapeHtml(lFmt(lv))}</span></div>`);
      if (opts.leftSecondary) {
        const sv = opts.leftSecondary.accessor(d);
        if (Number.isFinite(sv)) {
          rows.push(`<div class="tt-row"><span class="tt-label"><span class="legend-swatch round" style="background:${opts.leftSecondary.color || PALETTE.emerald}"></span>${escapeHtml(opts.leftSecondary.label)}</span><span class="tt-val">${escapeHtml((opts.leftSecondary.format || lFmt)(sv))}</span></div>`);
        }
      }
      if (hasRight) {
        const rv = opts.rightSeries.accessor(d);
        const rFmt = opts.rightSeries.format || fmtCompact;
        rows.push(`<div class="tt-row"><span class="tt-label"><span class="legend-swatch round" style="background:${opts.rightSeries.color || PALETTE.amber}"></span>${escapeHtml(opts.rightSeries.label)}</span><span class="tt-val">${escapeHtml(rFmt(rv))}</span></div>`);
      }
      if (opts.extraTooltipRows) {
        for (const row of opts.extraTooltipRows(d, bestIdx)) {
          rows.push(`<div class="tt-row"><span class="tt-label">${escapeHtml(row.label)}</span><span class="tt-val">${escapeHtml(row.value)}</span></div>`);
        }
      }
      showTooltip(evt, `<div class="tt-title">${escapeHtml(title)}</div>${rows.join("")}`);
    });
    overlay.addEventListener("mouseleave", () => {
      hoverLine.setAttribute("visibility", "hidden");
      dotL.setAttribute("visibility", "hidden");
      if (dotR) dotR.setAttribute("visibility", "hidden");
      hideTooltip();
    });
  }

  // --------------------------------------------------------------------------
  // 2. Stacked Bar Chart (Collect vs Train Time per Round)
  // --------------------------------------------------------------------------

  function renderStackedBarChart(container, opts) {
    const raw = (opts.data || []).filter((d) => Number.isFinite(d.collect_s) || Number.isFinite(d.train_s));
    if (!raw.length) {
      renderEmpty(container, opts.emptyTitle || "No round timing breakdown yet", "Collect vs Train timing bars appear as rounds complete.");
      return;
    }

    // Downsample into buckets if > 90 bars so bars remain readable
    let data = raw;
    if (raw.length > 90) {
      const stride = Math.ceil(raw.length / 90);
      data = [];
      for (let i = 0; i < raw.length; i += stride) {
        const slice = raw.slice(i, i + stride);
        const avgC = slice.reduce((a, b) => a + (b.collect_s || 0), 0) / slice.length;
        const avgT = slice.reduce((a, b) => a + (b.train_s || 0), 0) / slice.length;
        data.push({
          label: `R${slice[0].round ?? i + 1}–${slice[slice.length - 1].round ?? i + slice.length}`,
          collect_s: avgC,
          train_s: avgT,
        });
      }
    } else {
      data = raw.map((d, idx) => ({
        label: d.round != null ? `R${d.round}` : `#${idx + 1}`,
        collect_s: Math.max(0, Number(d.collect_s) || 0),
        train_s: Math.max(0, Number(d.train_s) || 0),
      }));
    }

    const width = getBoxWidth(container, 640);
    const height = opts.height || 215;
    const m = { top: 14, right: 16, bottom: 26, left: 48 };
    const pw = Math.max(80, width - m.left - m.right);
    const ph = Math.max(70, height - m.top - m.bottom);

    const maxTot = Math.max(0.1, ...data.map((d) => d.collect_s + d.train_s)) * 1.12;
    const yScale = makeScale([0, maxTot], [ph, 0], false);

    container.innerHTML = "";
    const svg = svgEl("svg", { class: "chart-svg", viewBox: `0 0 ${width} ${height}`, width, height }, container);
    const g = svgEl("g", { transform: `translate(${m.left},${m.top})` }, svg);

    for (const t of linearTicks(0, maxTot, 5)) {
      const y = yScale(t);
      svgEl("line", { x1: 0, x2: pw, y1: y, y2: y, stroke: PALETTE.grid, "stroke-dasharray": "3,3" }, g);
      const lbl = svgEl("text", { x: -8, y: y + 3.5, "text-anchor": "end", fill: PALETTE.text, "font-size": 10.5, class: "mono" }, g);
      lbl.textContent = `${t.toFixed(t >= 10 ? 0 : 1)}s`;
    }
    svgEl("line", { x1: 0, x2: pw, y1: ph, y2: ph, stroke: PALETTE.axis }, g);

    const step = pw / data.length;
    const barW = Math.max(2, Math.min(28, step * 0.74));
    const labelEvery = Math.max(1, Math.ceil(data.length / 8));

    data.forEach((d, i) => {
      const x = i * step + (step - barW) / 2;
      const tot = d.collect_s + d.train_s;
      const yCollect = yScale(d.collect_s);
      const hCollect = Math.max(0, ph - yCollect);
      const yTotal = yScale(tot);
      const hTrain = Math.max(0, yCollect - yTotal);

      const group = svgEl("g", { style: "cursor:pointer" }, g);
      svgEl("rect", { x, y: yCollect, width: barW, height: hCollect, fill: PALETTE.cyan, rx: 1 }, group);
      svgEl("rect", { x, y: yTotal, width: barW, height: hTrain, fill: PALETTE.violet, rx: 1 }, group);
      // Full-height invisible hit target
      const hit = svgEl("rect", { x: i * step, y: 0, width: step, height: ph, fill: "transparent" }, group);
      hit.addEventListener("mousemove", (evt) => {
        const pctC = tot > 0 ? ((d.collect_s / tot) * 100).toFixed(1) : "0.0";
        const pctT = tot > 0 ? ((d.train_s / tot) * 100).toFixed(1) : "0.0";
        showTooltip(
          evt,
          `<div class="tt-title">${escapeHtml(d.label)}</div>
           <div class="tt-row"><span class="tt-label"><span class="legend-swatch" style="background:${PALETTE.cyan}"></span>CPU NEON Collect</span><span class="tt-val">${d.collect_s.toFixed(2)}s (${pctC}%)</span></div>
           <div class="tt-row"><span class="tt-label"><span class="legend-swatch" style="background:${PALETTE.violet}"></span>MLX GPU Train</span><span class="tt-val">${d.train_s.toFixed(2)}s (${pctT}%)</span></div>
           <div class="tt-row"><span class="tt-label">Round Total</span><span class="tt-val">${tot.toFixed(2)}s</span></div>`
        );
      });
      hit.addEventListener("mouseleave", hideTooltip);

      if (i % labelEvery === 0 || i === data.length - 1) {
        const lbl = svgEl("text", { x: x + barW / 2, y: ph + 16, "text-anchor": "middle", fill: PALETTE.text, "font-size": 10, class: "mono" }, g);
        lbl.textContent = d.label;
      }
    });
  }

  // --------------------------------------------------------------------------
  // 3. Multi-Run Overlay Line Chart (2–4 Runs on Normalized Axis)
  // --------------------------------------------------------------------------

  function renderMultiLineChart(container, opts) {
    const runs = (opts.series || []).filter((s) => s.points && s.points.length);
    if (!runs.length) {
      renderEmpty(container, opts.emptyTitle || "Select 1–4 runs below to overlay curves", "Compare Loss or Throughput (ep/s) on a normalized progress axis.");
      return;
    }

    const width = getBoxWidth(container, 780);
    const height = opts.height || 260;
    const m = { top: 14, right: 20, bottom: 28, left: 58 };
    const pw = Math.max(100, width - m.left - m.right);
    const ph = Math.max(90, height - m.top - m.bottom);

    const allX = [];
    const allY = [];
    runs.forEach((s) => {
      s.points.forEach((p) => {
        if (Number.isFinite(p.x) && Number.isFinite(p.y)) {
          allX.push(p.x);
          allY.push(p.y);
        }
      });
    });

    if (!allY.length) {
      renderEmpty(container, "Selected runs have no numeric metric points for this metric.");
      return;
    }

    const xMin = opts.normalizedX ? 0 : Math.min(...allX);
    const xMax = opts.normalizedX ? 100 : Math.max(...allX);
    const yDom = computeExtent(allY, Boolean(opts.logScale), 0.08);
    const xScale = makeScale(xMin === xMax ? [0, 100] : [xMin, xMax], [0, pw], false);
    const yScale = makeScale(yDom, [ph, 0], Boolean(opts.logScale));

    container.innerHTML = "";
    const svg = svgEl("svg", { class: "chart-svg", viewBox: `0 0 ${width} ${height}`, width, height }, container);
    const g = svgEl("g", { transform: `translate(${m.left},${m.top})` }, svg);

    const yTicks = opts.logScale ? logTicks(yDom[0], yDom[1], 5) : linearTicks(yDom[0], yDom[1], 5);
    const yFmt = opts.yFormat || fmtCompact;
    for (const t of yTicks) {
      const y = yScale(t);
      svgEl("line", { x1: 0, x2: pw, y1: y, y2: y, stroke: PALETTE.grid, "stroke-dasharray": "3,3" }, g);
      const lbl = svgEl("text", { x: -8, y: y + 3.5, "text-anchor": "end", fill: PALETTE.text, "font-size": 10.5, class: "mono" }, g);
      lbl.textContent = yFmt(t);
    }

    for (const t of linearTicks(xMin, xMax, 6)) {
      const x = xScale(t);
      svgEl("line", { x1: x, x2: x, y1: ph, y2: ph + 4, stroke: PALETTE.axis }, g);
      const lbl = svgEl("text", { x, y: ph + 17, "text-anchor": "middle", fill: PALETTE.text, "font-size": 10.5, class: "mono" }, g);
      lbl.textContent = opts.normalizedX ? `${Math.round(t)}%` : fmtCompact(t);
    }
    svgEl("line", { x1: 0, x2: pw, y1: ph, y2: ph, stroke: PALETTE.axis }, g);

    runs.forEach((s, idx) => {
      const color = s.color || OVERLAY_COLORS[idx % OVERLAY_COLORS.length];
      const pts = s.points
        .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && (!opts.logScale || p.y > 0))
        .map((p) => `${xScale(p.x).toFixed(1)},${yScale(p.y).toFixed(1)}`);
      if (pts.length > 1) {
        svgEl("polyline", { fill: "none", stroke: color, "stroke-width": 2, points: pts.join(" ") }, g);
      } else if (pts.length === 1) {
        const [cx, cy] = pts[0].split(",");
        svgEl("circle", { cx, cy, r: 4, fill: color }, g);
      }
    });

    const hoverLine = svgEl("line", { x1: 0, x2: 0, y1: 0, y2: ph, stroke: "#4c6388", "stroke-dasharray": "3,3", visibility: "hidden" }, g);
    const overlay = svgEl("rect", { x: 0, y: 0, width: pw, height: ph, fill: "transparent", style: "cursor:crosshair" }, g);
    overlay.addEventListener("mousemove", (evt) => {
      const rect = overlay.getBoundingClientRect();
      const mx = evt.clientX - rect.left;
      const frac = Math.max(0, Math.min(1, mx / pw));
      const targetX = xMin + frac * (xMax - xMin);
      hoverLine.setAttribute("x1", mx);
      hoverLine.setAttribute("x2", mx);
      hoverLine.setAttribute("visibility", "visible");

      const rows = runs.map((s, idx) => {
        const color = s.color || OVERLAY_COLORS[idx % OVERLAY_COLORS.length];
        let best = s.points[0];
        let bd = Infinity;
        for (const p of s.points) {
          const d = Math.abs(p.x - targetX);
          if (d < bd) {
            bd = d;
            best = p;
          }
        }
        return `<div class="tt-row"><span class="tt-label"><span class="legend-swatch round" style="background:${color}"></span>${escapeHtml(s.label)}</span><span class="tt-val">${escapeHtml(yFmt(best.y))}</span></div>`;
      });
      const head = opts.normalizedX ? `Progress ${targetX.toFixed(0)}%` : `${opts.xLabel || "X"}: ${fmtCompact(targetX)}`;
      showTooltip(evt, `<div class="tt-title">${escapeHtml(head)}</div>${rows.join("")}`);
    });
    overlay.addEventListener("mouseleave", () => {
      hoverLine.setAttribute("visibility", "hidden");
      hideTooltip();
    });
  }

  // --------------------------------------------------------------------------
  // 4. Pareto Scatter Plot (Strength mEq vs Latency / Params + M4 Pro L2 Knee)
  // --------------------------------------------------------------------------

  function renderParetoScatter(container, opts) {
    const xMode = opts.xMode || "est_2ply_ms"; // "est_2ply_ms" | "params"
    const models = (opts.models || []).filter((m) => {
      const y = m.benchmarks && m.benchmarks.vs_gnubg0_meq;
      const x = xMode === "params" ? m.params : m.est_2ply_ms;
      return Number.isFinite(y) && Number.isFinite(x) && x > 0;
    });

    if (!models.length) {
      renderEmpty(container, "No benchmarked models match current filters", "Models with measured mEq vs gnubg 0-ply appear on the Pareto plot.");
      return;
    }

    const width = getBoxWidth(container, 820);
    const height = opts.height || 340;
    const m = { top: 22, right: 28, bottom: 38, left: 60 };
    const pw = Math.max(120, width - m.left - m.right);
    const ph = Math.max(120, height - m.top - m.bottom);

    const xVals = models.map((d) => (xMode === "params" ? d.params : d.est_2ply_ms));
    const yVals = models.map((d) => d.benchmarks.vs_gnubg0_meq);

    // M4 Pro 16 MB L2 knee: ~1.6M params (~15.5-16 MB live 10-thread) or ~45ms 2-ply estimate
    const l2KneeX = xMode === "params" ? 1600000 : 42;

    const xDom = computeExtent([...xVals, l2KneeX], false, 0.1);
    xDom[0] = Math.max(0, xDom[0]);
    const yDom = computeExtent(yVals, false, 0.12);

    const xScale = makeScale(xDom, [0, pw], false);
    const yScale = makeScale(yDom, [ph, 0], false);

    container.innerHTML = "";
    const svg = svgEl("svg", { class: "chart-svg", viewBox: `0 0 ${width} ${height}`, width, height }, container);
    const g = svgEl("g", { transform: `translate(${m.left},${m.top})` }, svg);

    // Grid
    for (const t of linearTicks(yDom[0], yDom[1], 6)) {
      const y = yScale(t);
      svgEl("line", { x1: 0, x2: pw, y1: y, y2: y, stroke: PALETTE.grid, "stroke-dasharray": "3,3" }, g);
      const lbl = svgEl("text", { x: -9, y: y + 3.5, "text-anchor": "end", fill: PALETTE.text, "font-size": 10.5, class: "mono" }, g);
      lbl.textContent = `${t >= 0 ? "+" : ""}${t.toFixed(0)}`;
    }
    for (const t of linearTicks(xDom[0], xDom[1], 6)) {
      const x = xScale(t);
      svgEl("line", { x1: x, x2: x, y1: 0, y2: ph, stroke: PALETTE.grid, "stroke-dasharray": "2,4" }, g);
      const lbl = svgEl("text", { x, y: ph + 17, "text-anchor": "middle", fill: PALETTE.text, "font-size": 10.5, class: "mono" }, g);
      lbl.textContent = xMode === "params" ? fmtCompact(t) : `${t.toFixed(0)}ms`;
    }

    // Zero equity reference line if in view
    if (yDom[0] < 0 && yDom[1] > 0) {
      const y0 = yScale(0);
      svgEl("line", { x1: 0, x2: pw, y1: y0, y2: y0, stroke: "#475569", "stroke-width": 1.1 }, g);
    }

    // M4 Pro 16 MB L2 Knee vertical dashed line
    const kneePx = xScale(l2KneeX);
    if (kneePx >= 0 && kneePx <= pw) {
      svgEl("rect", { x: kneePx, y: 0, width: Math.max(0, pw - kneePx), height: ph, fill: "rgba(244, 63, 94, 0.04)" }, g);
      svgEl("line", { x1: kneePx, x2: kneePx, y1: 0, y2: ph, stroke: PALETTE.amber, "stroke-width": 1.4, "stroke-dasharray": "6,4" }, g);
      const kLbl = svgEl("text", { x: Math.min(pw - 6, kneePx - 6), y: 12, "text-anchor": "end", fill: PALETTE.amber, "font-size": 10.5, "font-weight": 600, class: "mono" }, g);
      kLbl.textContent = "M4 Pro 16 MB L2 Knee";
    }

    // Axes lines & titles
    svgEl("line", { x1: 0, x2: pw, y1: ph, y2: ph, stroke: PALETTE.axis }, g);
    svgEl("line", { x1: 0, x2: 0, y1: 0, y2: ph, stroke: PALETTE.axis }, g);

    const xAxisTitle = svgEl("text", { x: pw / 2, y: ph + 33, "text-anchor": "middle", fill: PALETTE.text, "font-size": 11 }, g);
    xAxisTitle.textContent = xMode === "params" ? "Model Parameters (count)" : "Estimated M4 Pro 2-Ply Latency (ms)";

    const yAxisTitle = svgEl("text", { x: -ph / 2, y: -44, transform: "rotate(-90)", "text-anchor": "middle", fill: PALETTE.text, "font-size": 11 }, g);
    yAxisTitle.textContent = "Strength vs gnubg 0-ply (mEq/game)";

    // Compute and draw Pareto frontier curves per track
    const byTrack = {};
    models.forEach((d) => {
      const t = d.track || "other";
      (byTrack[t] = byTrack[t] || []).push(d);
    });
    for (const [track, arr] of Object.entries(byTrack)) {
      const sorted = [...arr].sort((a, b) => (xMode === "params" ? a.params - b.params : a.est_2ply_ms - b.est_2ply_ms));
      const frontier = [];
      let bestY = -Infinity;
      for (const item of sorted) {
        if (item.benchmarks.vs_gnubg0_meq > bestY) {
          bestY = item.benchmarks.vs_gnubg0_meq;
          frontier.push(item);
        }
      }
      if (frontier.length > 1) {
        const col = track.includes("prob5") ? PALETTE.violet : track.includes("cubeful") ? PALETTE.cyan : PALETTE.emerald;
        const pts = frontier.map((d) => `${xScale(xMode === "params" ? d.params : d.est_2ply_ms).toFixed(1)},${yScale(d.benchmarks.vs_gnubg0_meq).toFixed(1)}`);
        svgEl("polyline", { fill: "none", stroke: col, "stroke-opacity": 0.45, "stroke-width": 1.6, "stroke-dasharray": "4,3", points: pts.join(" ") }, g);
      }
    }

    // Plot model points + collision-free labels for production / Pareto flagship points
    const selA = opts.selectedA;
    const selB = opts.selectedB;
    const labelCandidates = [];

    models.forEach((d) => {
      const cx = xScale(xMode === "params" ? d.params : d.est_2ply_ms);
      const cy = yScale(d.benchmarks.vs_gnubg0_meq);
      const isProb5 = (d.track || "").includes("prob5") || d.output_mode === "prob5";
      const isCubeful = (d.track || "").includes("cubeful");
      const color = isProb5 ? PALETTE.violet : isCubeful ? PALETTE.cyan : PALETTE.emerald;
      const isProd = d.category === "production";
      const isSelected = d.path === selA || d.path === selB;
      const r = isProd ? 6.5 : 5;

      const ptG = svgEl("g", { style: "cursor:pointer" }, g);
      if (isSelected) {
        svgEl("circle", { cx, cy, r: r + 4.5, fill: "none", stroke: d.path === selA ? PALETTE.cyan : PALETTE.violet, "stroke-width": 2 }, ptG);
      }
      svgEl("circle", {
        cx,
        cy,
        r,
        fill: color,
        "fill-opacity": isProd ? 0.95 : 0.72,
        stroke: isProd ? "#ffffff" : "#0b0f17",
        "stroke-width": isProd ? 1.8 : 1.2,
      }, ptG);

      // Queue flagship labels (production or Pareto frontier) for greedy de-confliction
      if (isProd || (d.benchmarks && d.benchmarks.is_pareto)) {
        const shortArch = String(d.arch_label || d.name || "")
          .replace(/^\[|\]$/g, "")
          .replace(/^200→|^196→/, "")
          .replace(/→[15]$/, "");
        const text = `${isProd ? "★ " : ""}${shortArch}`;
        const priority = (isProd ? 100 : 50) + (d.benchmarks.vs_gnubg0_meq || 0) * 0.1;
        labelCandidates.push({ cx, cy, r, text, priority, color });
      }

      ptG.addEventListener("mousemove", (evt) => {
        const bm = d.benchmarks || {};
        const ci0 = bm.vs_gnubg0_ci ? ` [${bm.vs_gnubg0_ci[0] >= 0 ? "+" : ""}${bm.vs_gnubg0_ci[0]}, ${bm.vs_gnubg0_ci[1] >= 0 ? "+" : ""}${bm.vs_gnubg0_ci[1]}]` : "";
        const prStr = Number.isFinite(bm.xg_pr_0ply) ? `${bm.xg_pr_0ply.toFixed(2)}${bm.xg_pr_0ply_ci ? ` [${bm.xg_pr_0ply_ci[0]}, ${bm.xg_pr_0ply_ci[1]}]` : ""}` : "—";
        const vsProd = Number.isFinite(bm.vs_prod_meq) ? `${bm.vs_prod_meq >= 0 ? "+" : ""}${bm.vs_prod_meq.toFixed(1)} mEq` : "—";
        showTooltip(
          evt,
          `<div class="tt-title">${escapeHtml(d.name)}</div>
           <div class="tt-row"><span class="tt-label">Arch / Params</span><span class="tt-val">${escapeHtml(d.arch_label)} (${fmtCompact(d.params)})</span></div>
           <div class="tt-row"><span class="tt-label">Track / Category</span><span class="tt-val">${escapeHtml(d.track)} · ${escapeHtml(d.category)}</span></div>
           <div class="tt-row"><span class="tt-label">vs gnubg 0-ply</span><span class="tt-val" style="color:${PALETTE.emerald}">${bm.vs_gnubg0_meq >= 0 ? "+" : ""}${bm.vs_gnubg0_meq.toFixed(1)} mEq${ci0}</span></div>
           <div class="tt-row"><span class="tt-label">vs Prod 4L</span><span class="tt-val">${vsProd}</span></div>
           <div class="tt-row"><span class="tt-label">XG++ PR (0-ply)</span><span class="tt-val">${prStr}</span></div>
           <div class="tt-row"><span class="tt-label">Est. 2-Ply / L2</span><span class="tt-val">${Number.isFinite(d.est_2ply_ms) ? d.est_2ply_ms.toFixed(1) + " ms" : "—"} · ${Number.isFinite(d.l2_mb_10t) ? d.l2_mb_10t.toFixed(1) + " MB" : "—"}</span></div>
           <div style="margin-top:4px;font-size:10.5px;color:#7dd3fc">Click to select for Side-by-Side Diff</div>`
        );
      });
      ptG.addEventListener("mouseleave", hideTooltip);
      ptG.addEventListener("click", () => {
        if (opts.onSelect) opts.onSelect(d);
      });
    });

    // Greedy 2D bounding-box de-confliction for permanent labels
    labelCandidates.sort((a, b) => b.priority - a.priority);
    const placedBoxes = [];
    const labelLayer = svgEl("g", { "pointer-events": "none" }, g);
    const overlaps = (b1, b2) => !(b1.x2 < b2.x1 || b1.x1 > b2.x2 || b1.y2 < b2.y1 || b1.y1 > b2.y2);

    for (const c of labelCandidates) {
      const estW = Math.min(130, c.text.length * 6.2 + 8);
      const estH = 14;
      const tries = [
        { anchor: "start", lx: c.cx + c.r + 6, ly: c.cy + 3.5 },
        { anchor: "start", lx: c.cx + c.r + 6, ly: c.cy - 10 },
        { anchor: "start", lx: c.cx + c.r + 6, ly: c.cy + 16 },
        { anchor: "end", lx: c.cx - c.r - 6, ly: c.cy + 3.5 },
        { anchor: "end", lx: c.cx - c.r - 6, ly: c.cy - 10 },
        { anchor: "end", lx: c.cx - c.r - 6, ly: c.cy + 16 },
      ];
      for (const t of tries) {
        const x1 = t.anchor === "start" ? t.lx : t.lx - estW;
        const x2 = x1 + estW;
        const y1 = t.ly - 10;
        const y2 = y1 + estH;
        if (x1 < 2 || x2 > pw - 2 || y1 < 2 || y2 > ph - 2) continue;
        const box = { x1, x2, y1, y2 };
        if (!placedBoxes.some((b) => overlaps(b, box))) {
          placedBoxes.push(box);
          if (Math.abs(t.ly - (c.cy + 3.5)) > 6) {
            svgEl("line", { x1: c.cx, y1: c.cy, x2: t.anchor === "start" ? t.lx - 2 : t.lx + 2, y2: t.ly - 3, stroke: c.color, "stroke-opacity": 0.4, "stroke-width": 1 }, labelLayer);
          }
          const tag = svgEl("text", { x: t.lx, y: t.ly, "text-anchor": t.anchor, fill: PALETTE.textBright, "font-size": 9.8, class: "mono", "fill-opacity": 0.9 }, labelLayer);
          tag.textContent = c.text;
          break;
        }
      }
    }
  }

  // --------------------------------------------------------------------------
  // 5. Interactive Grandmaster Pipeline DAG
  // --------------------------------------------------------------------------

  function renderPipelineDag(container, opts) {
    const stages = opts.stages || [];
    const edges = opts.edges || [];
    if (!stages.length) {
      renderEmpty(container, "Pipeline roadmap unavailable");
      return;
    }

    const colW = 136;
    const rowH = 92;
    const nodeW = 118;
    const nodeH = 68;
    const padX = 12;
    const padY = 34;

    const maxCol = Math.max(...stages.map((s) => Number(s.col) || 0));
    const maxRow = Math.max(...stages.map((s) => Number(s.row) || 0));
    const width = padX * 2 + (maxCol + 1) * colW - (colW - nodeW);
    const height = padY + (maxRow + 1) * rowH + 10;

    const posMap = new Map();
    stages.forEach((s) => {
      const x = padX + (Number(s.col) || 0) * colW;
      const y = padY + (Number(s.row) || 0) * rowH;
      posMap.set(s.id, { x, y, stage: s });
    });

    container.innerHTML = "";
    const wrap = document.createElement("div");
    wrap.className = "dag-svg-wrap";
    container.appendChild(wrap);

    const svg = svgEl("svg", { class: "chart-svg", viewBox: `0 0 ${width} ${height}`, width: "100%", preserveAspectRatio: "xMidYMid meet" }, wrap);
    svg.style.height = "auto";
    svg.style.display = "block";
    const defs = svgEl("defs", {}, svg);
    const marker = svgEl("marker", { id: "dag-arrow", viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" }, defs);
    svgEl("path", { d: "M 0 1 L 10 5 L 0 9 z", fill: "#465c80" }, marker);
    const markerActive = svgEl("marker", { id: "dag-arrow-done", viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" }, defs);
    svgEl("path", { d: "M 0 1 L 10 5 L 0 9 z", fill: PALETTE.emerald }, markerActive);

    // Phase Column Headers (combine unique phases in mixed columns)
    const phaseByCol = new Map();
    stages.forEach((s) => {
      const c = Number(s.col) || 0;
      if (!phaseByCol.has(c)) phaseByCol.set(c, []);
      const ph = s.phase || `Stage ${c}`;
      if (!phaseByCol.get(c).includes(ph)) phaseByCol.get(c).push(ph);
    });
    for (const [col, phases] of phaseByCol.entries()) {
      const cx = padX + col * colW + nodeW / 2;
      const t = svgEl("text", { x: cx, y: 18, "text-anchor": "middle", fill: "#7d92b0", "font-size": 10, "font-weight": 650, class: "mono" }, svg);
      t.textContent = phases.join(" / ").toUpperCase();
    }

    // Draw Edges first
    const edgeG = svgEl("g", {}, svg);
    edges.forEach((e) => {
      const src = posMap.get(e.from);
      const dst = posMap.get(e.to);
      if (!src || !dst) return;
      const done = src.stage.status === "completed";
      let d;
      if (src.x === dst.x) {
        // Vertical edge inside same column
        const x1 = src.x + nodeW / 2;
        const y1 = src.y + nodeH;
        const x2 = dst.x + nodeW / 2;
        const y2 = dst.y - 2;
        d = `M ${x1} ${y1} L ${x2} ${y2}`;
      } else {
        const x1 = src.x + nodeW;
        const y1 = src.y + nodeH / 2;
        const x2 = dst.x - 2;
        const y2 = dst.y + nodeH / 2;
        const dx = Math.max(24, (x2 - x1) * 0.48);
        d = `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
      }
      svgEl("path", {
        d,
        fill: "none",
        stroke: done ? PALETTE.emerald : "#384b6a",
        "stroke-width": done ? 2 : 1.5,
        "stroke-opacity": done ? 0.8 : 0.85,
        "marker-end": done ? "url(#dag-arrow-done)" : "url(#dag-arrow)",
      }, edgeG);
    });

    // Draw Nodes
    const statusStyles = {
      completed: { stroke: PALETTE.emerald, fill: "#102321", badge: PALETTE.emerald, label: "DONE" },
      running: { stroke: PALETTE.cyan, fill: "#102234", badge: PALETTE.cyan, label: "RUNNING" },
      gated: { stroke: PALETTE.amber, fill: "#231e12", badge: PALETTE.amber, label: "GATED" },
      not_started: { stroke: "#2b3a54", fill: "#131c2b", badge: "#697b94", label: "READY" },
    };

    const nodeG = svgEl("g", {}, svg);
    stages.forEach((s) => {
      const pos = posMap.get(s.id);
      const st = statusStyles[s.status] || statusStyles.not_started;
      const isSel = opts.selectedId === s.id;
      const g = svgEl("g", { class: `dag-node${isSel ? " selected" : ""}`, transform: `translate(${pos.x},${pos.y})` }, nodeG);

      svgEl("rect", {
        class: "node-box",
        width: nodeW,
        height: nodeH,
        rx: 8,
        fill: st.fill,
        stroke: isSel ? PALETTE.cyan : st.stroke,
        "stroke-width": isSel ? 2.2 : 1.3,
      }, g);

      // Left accent bar
      svgEl("rect", { x: 0, y: 8, width: 3, height: nodeH - 16, rx: 1.5, fill: st.badge }, g);

      // Status pill text
      const stTxt = svgEl("text", { x: 11, y: 17, fill: st.badge, "font-size": 9.5, "font-weight": 700, class: "mono" }, g);
      stTxt.textContent = st.label;

      // Est wall clock top right
      const estTxt = svgEl("text", { x: nodeW - 9, y: 17, "text-anchor": "end", fill: "#7e93b3", "font-size": 9.5, class: "mono" }, g);
      estTxt.textContent = s.est_label || (Number.isFinite(s.est_wall_clock_hours) ? `~${s.est_wall_clock_hours}h` : "");

      // Short title (wrap max 2 lines inside 118px box)
      const titleStr = s.short_title || s.title || s.id;
      const words = titleStr.split(/\s+/);
      let line1 = "";
      let line2 = "";
      for (const w of words) {
        if ((line1 + " " + w).trim().length <= 15) line1 = (line1 + " " + w).trim();
        else line2 = (line2 + " " + w).trim();
      }
      const t1 = svgEl("text", { x: 9, y: 33, fill: PALETTE.textBright, "font-size": 10.5, "font-weight": 620 }, g);
      t1.textContent = line1.length > 16 ? line1.slice(0, 15) + "…" : line1;
      if (line2) {
        const t2 = svgEl("text", { x: 9, y: 46, fill: "#b8c7dc", "font-size": 10 }, g);
        t2.textContent = line2.length > 16 ? line2.slice(0, 15) + "…" : line2;
      }

      // Mini progress bar
      const pct = Math.max(0, Math.min(100, Number(s.progress_pct) || (s.status === "completed" ? 100 : 0)));
      svgEl("rect", { x: 11, y: nodeH - 12, width: nodeW - 22, height: 4, rx: 2, fill: "#0a0f18" }, g);
      if (pct > 0) {
        svgEl("rect", { x: 11, y: nodeH - 12, width: ((nodeW - 22) * pct) / 100, height: 4, rx: 2, fill: st.badge }, g);
      }

      g.addEventListener("click", () => {
        if (opts.onSelectStage) opts.onSelectStage(s);
      });
    });
  }

  // --------------------------------------------------------------------------
  // 6. Checkpoint Lineage Tree (DAG of parent -> child checkpoints)
  // --------------------------------------------------------------------------

  function renderLineageTree(container, opts) {
    const nodes = opts.nodes || [];
    const edges = opts.edges || [];
    if (!nodes.length) {
      renderEmpty(container, "No checkpoint lineage detected yet", "Lineage links appear from train_params parent paths and known model ancestry.");
      return;
    }

    // Build adjacency & compute depth layers
    const nodeMap = new Map(nodes.map((n) => [n.id, n]));
    const inDeg = new Map(nodes.map((n) => [n.id, 0]));
    const children = new Map(nodes.map((n) => [n.id, []]));
    edges.forEach((e) => {
      if (nodeMap.has(e.from) && nodeMap.has(e.to)) {
        children.get(e.from).push(e);
        inDeg.set(e.to, (inDeg.get(e.to) || 0) + 1);
      }
    });

    // Keep connected nodes first, plus up to 10 standalone production/experimental roots
    const depth = new Map();
    const queue = [];
    nodes.forEach((n) => {
      if ((inDeg.get(n.id) || 0) === 0) {
        depth.set(n.id, 0);
        queue.push(n.id);
      }
    });
    while (queue.length) {
      const cur = queue.shift();
      const d = depth.get(cur) || 0;
      for (const e of children.get(cur) || []) {
        const nextD = Math.max(depth.get(e.to) || 0, d + 1);
        if (nextD <= 10) {
          depth.set(e.to, nextD);
          queue.push(e.to);
        }
      }
    }
    nodes.forEach((n) => {
      if (!depth.has(n.id)) depth.set(n.id, 0);
    });

    // Group by depth column
    const cols = new Map();
    nodes.forEach((n) => {
      const d = depth.get(n.id) || 0;
      if (!cols.has(d)) cols.set(d, []);
      cols.get(d).push(n);
    });

    const nodeW = 224;
    const nodeH = 58;
    const colGap = 96;
    const rowGap = 16;
    const padX = 18;
    const padY = 18;

    const maxCol = Math.max(0, ...cols.keys());
    const maxRows = Math.max(1, ...Array.from(cols.values()).map((arr) => arr.length));
    const width = Math.max(760, padX * 2 + (maxCol + 1) * nodeW + maxCol * colGap);
    const height = Math.max(220, padY * 2 + maxRows * (nodeH + rowGap));

    const pos = new Map();
    for (const [c, arr] of cols.entries()) {
      // Sort by track then name
      arr.sort((a, b) => String(a.track).localeCompare(String(b.track)) || String(a.name).localeCompare(String(b.name)));
      const totalH = arr.length * nodeH + (arr.length - 1) * rowGap;
      const startY = Math.max(padY, (height - totalH) / 2);
      arr.forEach((n, r) => {
        pos.set(n.id, { x: padX + c * (nodeW + colGap), y: startY + r * (nodeH + rowGap) });
      });
    }

    container.innerHTML = "";
    const svg = svgEl("svg", { class: "chart-svg", viewBox: `0 0 ${width} ${height}`, width, height }, container);
    const defs = svgEl("defs", {}, svg);
    const marker = svgEl("marker", { id: "lin-arrow", viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto" }, defs);
    svgEl("path", { d: "M 0 1 L 10 5 L 0 9 z", fill: "#4e678f" }, marker);

    // Edges + relation labels
    edges.forEach((e) => {
      const p1 = pos.get(e.from);
      const p2 = pos.get(e.to);
      if (!p1 || !p2) return;
      const x1 = p1.x + nodeW;
      const y1 = p1.y + nodeH / 2;
      const x2 = p2.x - 2;
      const y2 = p2.y + nodeH / 2;
      const dx = Math.max(24, (x2 - x1) * 0.45);
      svgEl("path", {
        d: `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`,
        fill: "none",
        stroke: "#465e85",
        "stroke-width": 1.5,
        "marker-end": "url(#lin-arrow)",
      }, svg);
      if (e.relation) {
        const mx = (x1 + x2) / 2;
        const my = (y1 + y2) / 2 - 5;
        const lbl = svgEl("text", { x: mx, y: my, "text-anchor": "middle", fill: "#7dd3fc", "font-size": 9.5, class: "mono" }, svg);
        lbl.textContent = e.relation;
      }
    });

    // Nodes
    nodes.forEach((n) => {
      const p = pos.get(n.id);
      if (!p) return;
      const isProb5 = String(n.track || "").includes("prob5");
      const accent = isProb5 ? PALETTE.violet : String(n.track || "").includes("cubeful") ? PALETTE.cyan : PALETTE.emerald;
      const g = svgEl("g", { transform: `translate(${p.x},${p.y})`, style: "cursor:pointer" }, svg);

      svgEl("rect", {
        width: nodeW,
        height: nodeH,
        rx: 7,
        fill: n.category === "production" ? "#152336" : "#111827",
        stroke: n.category === "production" ? accent : "#293852",
        "stroke-width": n.category === "production" ? 1.6 : 1.1,
      }, g);

      svgEl("rect", { x: 0, y: 7, width: 3, height: nodeH - 14, rx: 1.5, fill: accent }, g);

      const title = svgEl("text", { x: 10, y: 19, fill: PALETTE.textBright, "font-size": 10.5, "font-weight": 620, class: "mono" }, g);
      const shortName = String(n.name || n.id).replace(/\.pt$/, "");
      title.textContent = shortName.length > 29 ? shortName.slice(0, 28) + "…" : shortName;

      const archClean = String(n.arch_label || "?").replace(/^\[|\]$/g, "");
      const metaLeft = svgEl("text", { x: 10, y: 35, fill: PALETTE.text, "font-size": 9.8, class: "mono" }, g);
      metaLeft.textContent = archClean.length > 22 ? archClean.slice(0, 21) + "…" : archClean;

      const paramsRight = svgEl("text", { x: nodeW - 9, y: 35, "text-anchor": "end", fill: "#8ca0bc", "font-size": 9.8, class: "mono" }, g);
      paramsRight.textContent = fmtCompact(n.params);

      if (Number.isFinite(n.vs_gnubg0_meq)) {
        const eq = svgEl("text", { x: nodeW - 9, y: 50, "text-anchor": "end", fill: PALETTE.emerald, "font-size": 10, "font-weight": 650, class: "mono" }, g);
        eq.textContent = `${n.vs_gnubg0_meq >= 0 ? "+" : ""}${n.vs_gnubg0_meq.toFixed(1)} mEq`;
      }

      g.addEventListener("mousemove", (evt) => {
        showTooltip(
          evt,
          `<div class="tt-title">${escapeHtml(n.name)}</div>
           <div class="tt-row"><span class="tt-label">Category / Track</span><span class="tt-val">${escapeHtml(n.category)} · ${escapeHtml(n.track)}</span></div>
           <div class="tt-row"><span class="tt-label">Arch / Params</span><span class="tt-val">${escapeHtml(n.arch_label)} (${fmtCompact(n.params)})</span></div>
           <div class="tt-row"><span class="tt-label">vs gnubg 0-ply</span><span class="tt-val">${Number.isFinite(n.vs_gnubg0_meq) ? (n.vs_gnubg0_meq >= 0 ? "+" : "") + n.vs_gnubg0_meq.toFixed(1) + " mEq" : "—"}</span></div>
           <div class="tt-row"><span class="tt-label">MD5 / L2</span><span class="tt-val">${escapeHtml(n.md5 || "—")} · ${escapeHtml(n.l2_verdict || "—")}</span></div>`
        );
      });
      g.addEventListener("mouseleave", hideTooltip);
    });
  }

  window.Charts = {
    PALETTE,
    OVERLAY_COLORS,
    fmtCompact,
    fmtSci,
    escapeHtml,
    renderDualLineChart,
    renderStackedBarChart,
    renderMultiLineChart,
    renderParetoScatter,
    renderPipelineDag,
    renderLineageTree,
  };
})();
