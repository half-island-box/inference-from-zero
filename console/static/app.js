/* Bench Console 单页前端：原生 JS + SVG 图表，无外部依赖 */
(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const SERIES_COLORS = ["var(--series-1)", "var(--series-2)", "var(--series-3)"];
  const STATUS_GOOD = "var(--status-good)";
  const STATUS_CRITICAL = "var(--status-critical)";
  const STATUS_WARNING = "var(--status-warning)";

  const $ = (selector, root) => (root || document).querySelector(selector);
  const tooltipEl = $("#tooltip");

  const state = {
    allRuns: [],
    runs: [],
    compareRuns: [],
    experiments: [],
    compareMode: "run",
    currentRunId: null,
    currentView: "runs",
    runsPage: 1,
    runsPageSize: 20,
    runsTotal: 0,
    selectedRunIds: [],
    promptCache: new Map(),
    hoveredRequestRow: null,
    requestModalKey: null,
  };

  // ------------------------------------------------------------------ DOM 工具
  function appendChildren(node, children) {
    if (children === undefined || children === null || children === false) return;
    if (Array.isArray(children)) {
      children.forEach((child) => appendChildren(node, child));
      return;
    }
    if (children instanceof Node) {
      node.appendChild(children);
      return;
    }
    node.appendChild(document.createTextNode(String(children)));
  }

  function el(tag, attrs, children) {
    const node = document.createElement(tag);
    applyAttrs(node, attrs);
    appendChildren(node, children);
    return node;
  }

  function svg(tag, attrs) {
    const node = document.createElementNS(SVG_NS, tag);
    applySvgAttrs(node, attrs);
    return node;
  }

  function applyAttrs(node, attrs) {
    if (!attrs) return;
    Object.entries(attrs).forEach(([key, value]) => {
      if (value === undefined || value === null || value === false) return;
      if (key === "className") node.className = value;
      else if (key === "text") node.textContent = String(value);
      else if (key === "onClick") node.addEventListener("click", value);
      else if (key === "onKeydown") node.addEventListener("keydown", value);
      else if (key === "onInput") node.addEventListener("input", value);
      else if (key === "onChange") node.addEventListener("change", value);
      else if (key === "dataset") Object.assign(node.dataset, value);
      else if (key === "style") Object.assign(node.style, value);
      else if (key === "value") node.value = value;
      else node.setAttribute(key, String(value));
    });
  }

  function applySvgAttrs(node, attrs) {
    if (!attrs) return;
    Object.entries(attrs).forEach(([key, value]) => {
      if (value === undefined || value === null || value === false) return;
      if (key === "text") node.textContent = String(value);
      else if (key === "className") node.setAttribute("class", String(value));
      else node.setAttribute(key, String(value));
    });
  }

  function clear(node) {
    if (node) node.replaceChildren();
  }

  // ------------------------------------------------------------------ 格式化
  function isNum(value) {
    return typeof value === "number" && Number.isFinite(value);
  }

  function fmtNum(value, digits) {
    if (!isNum(value)) return "—";
    return value.toFixed(digits === undefined ? 1 : digits);
  }

  function fmtInt(value) {
    if (!isNum(value)) return "—";
    return Math.round(value).toLocaleString("zh-CN");
  }

  function fmtPct(value, digits) {
    if (!isNum(value)) return "—";
    return (value * 100).toFixed(digits === undefined ? 1 : digits) + "%";
  }

  function hasNonEmptyObject(value) {
    return Boolean(
      value && typeof value === "object" && !Array.isArray(value) && Object.keys(value).length > 0
    );
  }

  function hasOneBatchData(summary) {
    const oneBatch = summary && summary.one_batch;
    if (!oneBatch || typeof oneBatch !== "object" || Array.isArray(oneBatch)) return false;
    return Object.values(oneBatch).some((value) => {
      if (typeof value === "number") return Number.isFinite(value);
      if (typeof value === "string") return value.length > 0;
      if (typeof value === "boolean") return true;
      if (Array.isArray(value)) return value.length > 0;
      if (value && typeof value === "object") return Object.keys(value).length > 0;
      return false;
    });
  }

  function fmtDeltaPct(value) {
    if (!isNum(value)) return "—";
    return (value >= 0 ? "+" : "") + (value * 100).toFixed(2) + "%";
  }

  function fmtMs(value) {
    return isNum(value) ? value.toFixed(1) + " ms" : "—";
  }

  function fmtTokS(value) {
    return isNum(value) ? value.toFixed(1) + " tok/s" : "—";
  }

  function fmtGb(value) {
    return isNum(value) ? value.toFixed(2) + " GB" : "—";
  }

  function fmtTick(value) {
    const abs = Math.abs(value);
    if (abs >= 1000) return (value / 1000).toFixed(abs % 1000 === 0 ? 0 : 1) + "k";
    if (abs > 0 && abs < 1) return value.toFixed(2);
    return String(Math.round(value * 100) / 100);
  }

  function formatBytes(value) {
    if (!isNum(value)) return "—";
    if (value >= 1024 * 1024) return (value / 1024 / 1024).toFixed(2) + " MB";
    if (value >= 1024) return (value / 1024).toFixed(1) + " KB";
    return Math.round(value) + " B";
  }

  function median(values) {
    if (!values || values.length === 0) return null;
    const sorted = values.slice().sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    if (sorted.length % 2 === 1) return sorted[mid];
    return (sorted[mid - 1] + sorted[mid]) / 2;
  }

  // ------------------------------------------------------------------ Tooltip
  function showTooltip(title, rows, note) {
    const nodes = [];
    if (title) nodes.push(el("div", { className: "tt-title", text: title }));
    (rows || []).forEach((row) => {
      nodes.push(
        el("div", { className: "tt-row" }, [
          el("span", {
            className: "tt-key",
            style: { background: row.color || "var(--text-secondary)" },
          }),
          el("span", { className: "tt-label", text: row.label }),
          el("span", { className: "tt-value", text: row.value }),
        ])
      );
    });
    if (note) nodes.push(el("div", { className: "tt-note", text: note }));
    tooltipEl.classList.remove("prompt-tooltip");
    tooltipEl.replaceChildren(...nodes);
    tooltipEl.classList.remove("hidden");
  }

  function moveTooltip(event) {
    const padding = 12;
    const rect = tooltipEl.getBoundingClientRect();
    let x = event.clientX + padding;
    let y = event.clientY + padding;
    if (x + rect.width > window.innerWidth - 8) x = event.clientX - rect.width - padding;
    if (y + rect.height > window.innerHeight - 8) y = event.clientY - rect.height - padding;
    tooltipEl.style.left = Math.max(4, x) + "px";
    tooltipEl.style.top = Math.max(4, y) + "px";
  }

  function hideTooltip() {
    tooltipEl.classList.add("hidden");
    tooltipEl.classList.remove("prompt-tooltip");
  }

  // ------------------------------------------------------------------ 请求 Prompt（方案 A：按配置/产物还原）
  function promptSourceLabel(source) {
    if (source === "artifact") return "来源：产物内 prompt";
    if (source === "derived") return "来源：按 run 配置还原";
    if (source === "lazy") return "来源：按 run 配置按需还原";
    if (source === "unavailable") return "来源：无法还原";
    return "";
  }

  function promptInfoFromRecord(record) {
    return {
      source: record.prompt_source || "unavailable",
      kind: record.prompt_kind || null,
      prompt: null,
      prompt_preview: record.prompt_preview,
      prompt_chars: record.prompt_chars,
      token_ids: null,
      token_count: record.prompt_token_count,
      reason: record.prompt_reason || null,
    };
  }

  function promptInfoFromApi(data) {
    return {
      source: data.source || "unavailable",
      kind: data.kind || null,
      prompt: data.prompt,
      prompt_preview: data.prompt_preview,
      prompt_chars: data.prompt_chars,
      token_ids: data.token_ids,
      token_count: data.token_count,
      reason: data.reason || null,
    };
  }

  function promptPreviewText(info) {
    if (info.source === "unavailable") {
      return info.reason || "该 run 未保存 prompt，且无法按配置还原";
    }
    if (info.kind === "tokens") {
      if (typeof info.prompt_preview === "string" && info.prompt_preview.length) {
        return info.prompt_preview;
      }
      const ids = Array.isArray(info.token_ids) ? info.token_ids : [];
      if (!ids.length) return "（无 token）";
      const shown = ids.slice(0, 24).join(", ");
      return `[${shown}${ids.length > 24 ? ", …" : ""}]`;
    }
    if (typeof info.prompt_preview === "string") {
      return info.prompt_preview.length ? info.prompt_preview : "（空 prompt）";
    }
    if (typeof info.prompt === "string") {
      const text = info.prompt;
      return text.length ? text.slice(0, 200) + (text.length > 200 ? "…" : "") : "（空 prompt）";
    }
    return "（无 prompt 文本）";
  }

  function showRequestPromptLoading(record, pointer) {
    tooltipEl.classList.add("prompt-tooltip");
    tooltipEl.replaceChildren(
      el("div", { className: "tt-title", text: `请求 #${record.index} · Prompt` }),
      el("div", { className: "tt-prompt", text: "加载 prompt…" })
    );
    tooltipEl.classList.remove("hidden");
    if (pointer) moveTooltip(pointer);
  }

  function showRequestPromptTooltip(record, info, pointer) {
    const nodes = [
      el("div", { className: "tt-title", text: `请求 #${record.index} · Prompt` }),
      el("div", { className: "tt-prompt", text: promptPreviewText(info) }),
    ];
    const metaParts = [promptSourceLabel(info.source)];
    if (info.source !== "unavailable") {
      if (info.kind === "tokens" && isNum(info.token_count)) {
        metaParts.push(`共 ${info.token_count} tokens`);
      } else if (isNum(info.prompt_chars)) {
        metaParts.push(`共 ${info.prompt_chars} 字符`);
      }
      metaParts.push("点击行查看完整详情");
    }
    nodes.push(el("div", { className: "tt-note", text: metaParts.filter(Boolean).join(" · ") }));
    tooltipEl.classList.add("prompt-tooltip");
    tooltipEl.replaceChildren(...nodes);
    tooltipEl.classList.remove("hidden");
    if (pointer) moveTooltip(pointer);
  }

  function promptCacheKey(runId, index) {
    return `${runId}:${index}`;
  }

  function fetchRequestPrompt(runId, index) {
    const key = promptCacheKey(runId, index);
    if (state.promptCache.has(key)) return state.promptCache.get(key);
    const pending = api(`/api/runs/${encodeURIComponent(runId)}/requests/${index}/prompt`)
      .then((data) => promptInfoFromApi(data))
      .catch((error) => ({
        source: "unavailable",
        kind: null,
        prompt: null,
        prompt_preview: null,
        prompt_chars: null,
        token_ids: null,
        token_count: null,
        reason: `加载 prompt 失败：${error.message}`,
      }));
    state.promptCache.set(key, pending);
    return pending;
  }

  function bindRequestRow(row, record, runId) {
    let pointer = null;
    row.addEventListener("pointerenter", (event) => {
      state.hoveredRequestRow = row;
      pointer = { clientX: event.clientX, clientY: event.clientY };
      const cached = state.promptCache.get(promptCacheKey(runId, record.index));
      if (cached) {
        showRequestPromptLoading(record, pointer);
        Promise.resolve(cached).then((info) => {
          if (state.hoveredRequestRow === row) showRequestPromptTooltip(record, info, pointer);
        });
        return;
      }
      const info = promptInfoFromRecord(record);
      const hasImmediate =
        info.source === "unavailable" ||
        (info.source !== "lazy" && typeof info.prompt_preview === "string");
      if (hasImmediate) {
        showRequestPromptTooltip(record, info, pointer);
        return;
      }
      showRequestPromptLoading(record, pointer);
      fetchRequestPrompt(runId, record.index).then((result) => {
        if (state.hoveredRequestRow === row) showRequestPromptTooltip(record, result, pointer);
      });
    });
    row.addEventListener("pointermove", (event) => {
      pointer = { clientX: event.clientX, clientY: event.clientY };
      if (!tooltipEl.classList.contains("hidden")) moveTooltip(pointer);
    });
    row.addEventListener("pointerleave", () => {
      if (state.hoveredRequestRow === row) state.hoveredRequestRow = null;
      hideTooltip();
    });
    row.addEventListener("click", () => {
      state.hoveredRequestRow = null;
      hideTooltip();
      openRequestModal(runId, record);
    });
    row.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        state.hoveredRequestRow = null;
        hideTooltip();
        openRequestModal(runId, record);
      }
    });
  }

  function renderPromptDetail(container, info) {
    clear(container);
    const sourceText = promptSourceLabel(info.source);
    if (sourceText) container.appendChild(el("div", { className: "muted", text: sourceText }));
    if (info.source === "unavailable") {
      container.appendChild(
        el("div", {
          className: "notice",
          text: info.reason || "该 run 未保存 prompt，且无法按配置还原",
        })
      );
      return;
    }
    if (info.kind === "tokens") {
      const ids = Array.isArray(info.token_ids) ? info.token_ids : [];
      if (isNum(info.token_count)) {
        container.appendChild(el("div", { className: "muted", text: `${info.token_count} tokens` }));
      }
      container.appendChild(
        el("pre", {
          className: "prompt-block",
          text: ids.length ? ids.join(", ") : "（无 token）",
        })
      );
      return;
    }
    const text =
      typeof info.prompt === "string"
        ? info.prompt
        : typeof info.prompt_preview === "string"
          ? info.prompt_preview
          : null;
    if (text === null) {
      container.appendChild(el("div", { className: "notice", text: "没有可展示的 prompt 文本" }));
      return;
    }
    container.appendChild(el("div", { className: "muted", text: `${text.length} 字符` }));
    container.appendChild(
      el("pre", { className: "prompt-block", text: text.length ? text : "（空 prompt）" })
    );
  }

  function openRequestModal(runId, record) {
    const modal = $("#request-modal");
    if (!modal) return;
    const key = promptCacheKey(runId, record.index);
    state.requestModalKey = key;
    $("#request-modal-title").textContent = `请求 #${record.index}`;
    $("#request-modal-sub").textContent = [
      `run: ${runId}`,
      record.ok ? "成功" : "失败",
      record.finish_reason ? `finish_reason: ${record.finish_reason}` : null,
    ]
      .filter(Boolean)
      .join(" · ");
    const body = $("#request-modal-body");
    clear(body);

    const itlValues = Array.isArray(record.itl_ms) ? record.itl_ms : [];
    const numericItl = itlValues.filter((value) => isNum(value));
    let itlMin = null;
    let itlMax = null;
    numericItl.forEach((value) => {
      if (itlMin === null || value < itlMin) itlMin = value;
      if (itlMax === null || value > itlMax) itlMax = value;
    });
    const metricRows = [
      ["状态", record.ok ? "成功" : "失败"],
      ["输入 tokens", formatCellInt(record.input_tokens)],
      ["输出 tokens", formatCellInt(record.output_tokens)],
      ["cached tokens", formatCellInt(record.cached_tokens)],
      ["cache_phase", record.cache_phase || "—"],
      ["TTFT", isNum(record.ttft_ms) ? `${record.ttft_ms.toFixed(2)} ms` : "—"],
      ["ITL p50", numericItl.length ? `${median(numericItl).toFixed(2)} ms` : "—"],
      [
        "ITL min / max",
        numericItl.length ? `${itlMin.toFixed(2)} / ${itlMax.toFixed(2)} ms` : "—",
      ],
      ["E2EL", isNum(record.latency_ms) ? `${record.latency_ms.toFixed(2)} ms` : "—"],
      [
        "start_s / end_s",
        isNum(record.start_s) && isNum(record.end_s)
          ? `${record.start_s.toFixed(3)} s / ${record.end_s.toFixed(3)} s`
          : "—",
      ],
      ["finish_reason", record.finish_reason || "—"],
      ["错误", record.error || "—"],
    ];
    body.appendChild(
      el("div", { className: "modal-section" }, [
        el("h3", { text: "请求指标" }),
        el("div", { className: "table-wrap" }, [
          el(
            "table",
            { className: "data-table request-metrics-table" },
            [
              el("thead", {}, el("tr", {}, ["字段", "值"].map((c) => el("th", { text: c })))),
              el(
                "tbody",
                {},
                metricRows.map(([label, value]) =>
                  el("tr", {}, [el("td", { text: label }), el("td", { text: String(value) })])
                )
              ),
            ]
          ),
        ]),
      ])
    );

    const promptBody = el("div", { className: "request-prompt-detail" });
    promptBody.appendChild(el("div", { className: "muted", text: "加载 prompt…" }));
    body.appendChild(
      el("div", { className: "modal-section" }, [el("h3", { text: "Prompt" }), promptBody])
    );

    if (numericItl.length) {
      body.appendChild(
        el("div", { className: "modal-section" }, [
          el("h3", { text: `ITL 逐步耗时（${numericItl.length} 次）` }),
          el("pre", {
            className: "prompt-block itl-block",
            text: numericItl.map((value) => value.toFixed(2)).join(", "),
          }),
        ])
      );
    }

    body.appendChild(
      el("details", { className: "raw-json-details" }, [
        el("summary", { text: "原始请求记录 JSON" }),
        el("pre", { className: "json-block", text: JSON.stringify(record, null, 2) }),
      ])
    );

    modal.classList.remove("hidden");
    fetchRequestPrompt(runId, record.index).then((info) => {
      if (state.requestModalKey !== key || modal.classList.contains("hidden")) return;
      renderPromptDetail(promptBody, info);
    });
  }

  function closeRequestModal() {
    const modal = $("#request-modal");
    if (!modal) return;
    modal.classList.add("hidden");
    state.requestModalKey = null;
    const body = $("#request-modal-body");
    if (body) clear(body);
  }

  // ------------------------------------------------------------------ 通用图表工具
  function niceMax(value) {
    if (!isNum(value) || value <= 0) return 1;
    const exp = Math.floor(Math.log10(value));
    const base = Math.pow(10, exp);
    const frac = value / base;
    let nice;
    if (frac <= 1) nice = 1;
    else if (frac <= 2) nice = 2;
    else if (frac <= 5) nice = 5;
    else nice = 10;
    return nice * base;
  }

  function roundedTopBarPath(x, y, width, height, radius) {
    const r = Math.min(radius, width / 2, height);
    const bottom = y + height;
    return [
      "M", x, bottom,
      "L", x, y + r,
      "Q", x, y, x + r, y,
      "L", x + width - r, y,
      "Q", x + width, y, x + width, y + r,
      "L", x + width, bottom,
      "Z",
    ].join(" ");
  }

  function buildLegend(items, kind) {
    if (!items || items.length < 2) return null;
    const cls = kind === "line" ? "legend-line" : kind === "dot" ? "legend-dot" : "legend-swatch";
    return el(
      "div",
      { className: "legend" },
      items.map((item) =>
        el("span", { className: "legend-item" }, [
          el("span", { className: cls, style: { background: item.color } }),
          el("span", { text: item.name }),
        ])
      )
    );
  }

  function dataTableDetails(columns, rows) {
    const thead = el(
      "thead",
      {},
      el(
        "tr",
        {},
        columns.map((column) => el("th", { text: column }))
      )
    );
    const tbody = el(
      "tbody",
      {},
      rows.map((row) =>
        el(
          "tr",
          {},
          row.map((cell) => el("td", { text: cell === null || cell === undefined ? "—" : String(cell) }))
        )
      )
    );
    return el("details", { className: "data-table-details" }, [
      el("summary", { text: `数据表（${rows.length} 行）` }),
      el("table", {}, [thead, tbody]),
    ]);
  }

  function emptyState(text) {
    return el("div", { className: "empty-state", text });
  }

  // 分组柱状图：categories × series[{name,color,values}]
  function createGroupedBarChart(opts) {
    const categories = opts.categories || [];
    const series = opts.series || [];
    const unit = opts.unit || "";
    const valueDigits = opts.valueDigits === undefined ? 1 : opts.valueDigits;
    const width = opts.width || 560;
    const height = opts.height || 300;
    const wrap = el("div");
    if (!categories.length || !series.length) {
      wrap.appendChild(emptyState("无图表数据"));
      return wrap;
    }
    const legend = buildLegend(
      series.map((item, index) => ({
        name: item.name,
        color: item.color || SERIES_COLORS[index % SERIES_COLORS.length],
      })),
      "bar"
    );
    if (legend) wrap.appendChild(legend);

    const margin = { top: 10, right: 16, bottom: 42, left: 60 };
    const plotW = width - margin.left - margin.right;
    const plotH = height - margin.top - margin.bottom;
    const allValues = [];
    series.forEach((item) =>
      item.values.forEach((value) => {
        if (isNum(value)) allValues.push(value);
      })
    );
    const maxVal = niceMax(Math.max(0, ...allValues));
    const root = svg("svg", {
      viewBox: `0 0 ${width} ${height}`,
      className: "chart-svg",
      role: "img",
      "aria-label": opts.title || "bar chart",
    });
    const g = svg("g", { transform: `translate(${margin.left},${margin.top})` });

    for (let i = 0; i <= 4; i += 1) {
      const value = (maxVal * i) / 4;
      const y = plotH - (plotH * i) / 4;
      g.appendChild(svg("line", { x1: 0, x2: plotW, y1: y, y2: y, class: "grid-line" }));
      g.appendChild(
        svg("text", { x: -8, y: y + 4, "text-anchor": "end", text: fmtTick(value) })
      );
    }
    g.appendChild(svg("line", { x1: 0, x2: plotW, y1: plotH, y2: plotH, class: "axis-line" }));

    const groupW = plotW / categories.length;
    const gap = 2;
    const seriesCount = series.length;
    const barW = Math.max(2, (groupW * 0.68 - gap * (seriesCount - 1)) / seriesCount);
    const innerW = barW * seriesCount + gap * (seriesCount - 1);

    categories.forEach((category, ci) => {
      const groupX = ci * groupW + (groupW - innerW) / 2;
      const rows = [];
      series.forEach((item, si) => {
        const color = item.color || SERIES_COLORS[si % SERIES_COLORS.length];
        const rawValue = item.values[ci];
        rows.push({
          label: item.name,
          value: isNum(rawValue) ? rawValue.toFixed(valueDigits) + (unit ? " " + unit : "") : "—",
          color,
        });
        if (isNum(rawValue) && rawValue > 0) {
          const barH = Math.max(1, (rawValue / maxVal) * plotH);
          const x = groupX + si * (barW + gap);
          const y = plotH - barH;
          g.appendChild(
            svg("path", {
              d: roundedTopBarPath(x, y, barW, barH, 4),
              fill: color,
            })
          );
        }
      });
      g.appendChild(
        svg("text", {
          x: ci * groupW + groupW / 2,
          y: plotH + 18,
          "text-anchor": "middle",
          text: category,
        })
      );
      const hit = svg("rect", {
        x: ci * groupW,
        y: 0,
        width: groupW,
        height: plotH,
        fill: "transparent",
        tabindex: "0",
        role: "img",
        "aria-label": `${category}: ${rows.map((r) => r.label + " " + r.value).join(", ")}`,
      });
      hit.addEventListener("pointermove", (event) => {
        showTooltip(category, rows);
        moveTooltip(event);
      });
      hit.addEventListener("pointerleave", hideTooltip);
      hit.addEventListener("focus", () => showTooltip(category, rows));
      hit.addEventListener("blur", hideTooltip);
      g.appendChild(hit);
    });

    root.appendChild(g);
    wrap.appendChild(root);
    const tableRows = categories.map((category, ci) => [
      category,
      ...series.map((item) =>
        isNum(item.values[ci]) ? item.values[ci].toFixed(valueDigits) : "—"
      ),
    ]);
    wrap.appendChild(
      dataTableDetails(
        ["类别", ...series.map((item) => item.name + (unit ? ` (${unit})` : ""))],
        tableRows
      )
    );
    return wrap;
  }

  // 折线图：series[{name,color,points:[{x,y}]}]
  function createLineChart(opts) {
    const width = opts.width || 560;
    const height = opts.height || 300;
    const unit = opts.unit || "";
    const valueDigits = opts.valueDigits === undefined ? 1 : opts.valueDigits;
    const xLabel = opts.xLabel || "t (s)";
    const wrap = el("div");
    const allSeries = (opts.series || [])
      .map((item, index) => ({
        name: item.name,
        color: item.color || SERIES_COLORS[index % SERIES_COLORS.length],
        points: (item.points || [])
          .filter((point) => isNum(point.x) && isNum(point.y))
          .sort((a, b) => a.x - b.x),
      }))
      .filter((item) => item.points.length > 0);
    if (!allSeries.length) {
      wrap.appendChild(emptyState("无时序数据"));
      return wrap;
    }
    const legend = buildLegend(
      allSeries.map((item) => ({ name: item.name, color: item.color })),
      "line"
    );
    if (legend) wrap.appendChild(legend);

    const allPoints = allSeries.flatMap((item) => item.points);
    const xs = allPoints.map((point) => point.x);
    const ys = allPoints.map((point) => point.y);
    let xMin = Math.min(...xs);
    let xMax = Math.max(...xs);
    if (xMin === xMax) {
      xMin -= 0.5;
      xMax += 0.5;
    }
    const yMin = 0;
    const yMax = niceMax(Math.max(0, ...ys));
    const margin = { top: 10, right: 18, bottom: 42, left: 60 };
    const plotW = width - margin.left - margin.right;
    const plotH = height - margin.top - margin.bottom;
    const sx = (x) => ((x - xMin) / (xMax - xMin)) * plotW;
    const sy = (y) => plotH - ((y - yMin) / (yMax - yMin || 1)) * plotH;

    const root = svg("svg", {
      viewBox: `0 0 ${width} ${height}`,
      className: "chart-svg",
      role: "img",
      "aria-label": opts.title || "line chart",
    });
    const g = svg("g", { transform: `translate(${margin.left},${margin.top})` });

    for (let i = 0; i <= 4; i += 1) {
      const value = (yMax * i) / 4;
      const y = plotH - (plotH * i) / 4;
      g.appendChild(svg("line", { x1: 0, x2: plotW, y1: y, y2: y, class: "grid-line" }));
      g.appendChild(
        svg("text", { x: -8, y: y + 4, "text-anchor": "end", text: fmtTick(value) })
      );
    }
    g.appendChild(svg("line", { x1: 0, x2: plotW, y1: plotH, y2: plotH, class: "axis-line" }));
    for (let i = 0; i <= 4; i += 1) {
      const value = xMin + ((xMax - xMin) * i) / 4;
      const x = (plotW * i) / 4;
      g.appendChild(
        svg("text", { x, y: plotH + 18, "text-anchor": "middle", text: fmtTick(value) })
      );
    }
    g.appendChild(
      svg("text", {
        x: plotW / 2,
        y: plotH + 38,
        "text-anchor": "middle",
        text: xLabel,
      })
    );

    const showMarkers = allPoints.length <= 80;
    allSeries.forEach((item) => {
      const points = item.points.map((point) => `${sx(point.x)},${sy(point.y)}`).join(" ");
      g.appendChild(
        svg("polyline", {
          points,
          fill: "none",
          stroke: item.color,
          "stroke-width": 2,
          "stroke-linejoin": "round",
          "stroke-linecap": "round",
        })
      );
      if (showMarkers) {
        item.points.forEach((point) => {
          g.appendChild(
            svg("circle", {
              cx: sx(point.x),
              cy: sy(point.y),
              r: 4,
              fill: item.color,
              stroke: "var(--surface-1)",
              "stroke-width": 2,
            })
          );
        });
      }
    });

    const crosshair = svg("line", {
      x1: 0,
      x2: 0,
      y1: 0,
      y2: plotH,
      stroke: "var(--text-secondary)",
      "stroke-width": 1,
      "stroke-dasharray": "3 3",
      visibility: "hidden",
    });
    g.appendChild(crosshair);

    const uniqueXs = Array.from(new Set(allPoints.map((point) => point.x))).sort((a, b) => a - b);
    const valueMaps = allSeries.map((item) => {
      const map = new Map();
      item.points.forEach((point) => map.set(point.x, point.y));
      return map;
    });
    const overlay = svg("rect", {
      x: 0,
      y: 0,
      width: plotW,
      height: plotH,
      fill: "transparent",
    });
    overlay.addEventListener("pointermove", (event) => {
      const rect = root.getBoundingClientRect();
      const scaleX = width / rect.width;
      const localX = (event.clientX - rect.left) * scaleX - margin.left;
      if (localX < 0 || localX > plotW) return;
      const dataX = xMin + (localX / plotW) * (xMax - xMin);
      let nearestX = uniqueXs[0];
      let bestDist = Math.abs(nearestX - dataX);
      uniqueXs.forEach((x) => {
        const dist = Math.abs(x - dataX);
        if (dist < bestDist) {
          bestDist = dist;
          nearestX = x;
        }
      });
      const pixelX = sx(nearestX);
      crosshair.setAttribute("x1", String(pixelX));
      crosshair.setAttribute("x2", String(pixelX));
      crosshair.setAttribute("visibility", "visible");
      const rows = allSeries.map((item, index) => {
        const value = valueMaps[index].get(nearestX);
        return {
          label: item.name,
          color: item.color,
          value: isNum(value) ? value.toFixed(valueDigits) + (unit ? " " + unit : "") : "—",
        };
      });
      showTooltip(`${xLabel} ${fmtTick(nearestX)}`, rows);
      moveTooltip(event);
    });
    overlay.addEventListener("pointerleave", () => {
      crosshair.setAttribute("visibility", "hidden");
      hideTooltip();
    });
    g.appendChild(overlay);
    root.appendChild(g);
    wrap.appendChild(root);

    const tableRows = uniqueXs.map((x) => [
      fmtTick(x),
      ...allSeries.map((item, index) => {
        const value = valueMaps[index].get(x);
        return isNum(value) ? value.toFixed(valueDigits) : "—";
      }),
    ]);
    wrap.appendChild(
      dataTableDetails(
        [xLabel, ...allSeries.map((item) => item.name + (unit ? ` (${unit})` : ""))],
        tableRows
      )
    );
    return wrap;
  }

  // 散点图：series[{name,color,points:[{x,y,record}]}]
  function createScatterChart(opts) {
    const width = opts.width || 560;
    const height = opts.height || 320;
    const wrap = el("div");
    const series = (opts.series || [])
      .map((item, index) => ({
        name: item.name,
        color: item.color || SERIES_COLORS[index % SERIES_COLORS.length],
        points: (item.points || []).filter((point) => isNum(point.x) && isNum(point.y)),
      }))
      .filter((item) => item.points.length > 0);
    if (!series.length) {
      wrap.appendChild(emptyState("无请求数据"));
      return wrap;
    }
    const legend = buildLegend(
      series.map((item) => ({ name: item.name, color: item.color })),
      "dot"
    );
    if (legend) wrap.appendChild(legend);

    const allPoints = series.flatMap((item) => item.points);
    const xs = allPoints.map((point) => point.x);
    const ys = allPoints.map((point) => point.y);
    let xMin = Math.min(...xs);
    let xMax = Math.max(...xs);
    if (xMin === xMax) {
      xMin -= 1;
      xMax += 1;
    }
    const yMax = niceMax(Math.max(0, ...ys));
    const margin = { top: 12, right: 18, bottom: 44, left: 60 };
    const plotW = width - margin.left - margin.right;
    const plotH = height - margin.top - margin.bottom;
    const sx = (x) => ((x - xMin) / (xMax - xMin)) * plotW;
    const sy = (y) => plotH - (y / (yMax || 1)) * plotH;

    const root = svg("svg", {
      viewBox: `0 0 ${width} ${height}`,
      className: "chart-svg",
      role: "img",
      "aria-label": opts.title || "scatter chart",
    });
    const g = svg("g", { transform: `translate(${margin.left},${margin.top})` });
    for (let i = 0; i <= 4; i += 1) {
      const value = (yMax * i) / 4;
      const y = plotH - (plotH * i) / 4;
      g.appendChild(svg("line", { x1: 0, x2: plotW, y1: y, y2: y, class: "grid-line" }));
      g.appendChild(
        svg("text", { x: -8, y: y + 4, "text-anchor": "end", text: fmtTick(value) })
      );
    }
    for (let i = 0; i <= 4; i += 1) {
      const value = xMin + ((xMax - xMin) * i) / 4;
      const x = (plotW * i) / 4;
      g.appendChild(
        svg("text", { x, y: plotH + 18, "text-anchor": "middle", text: fmtTick(value) })
      );
    }
    g.appendChild(svg("line", { x1: 0, x2: plotW, y1: plotH, y2: plotH, class: "axis-line" }));
    g.appendChild(
      svg("line", { x1: 0, x2: 0, y1: 0, y2: plotH, class: "axis-line" })
    );
    g.appendChild(
      svg("text", { x: plotW / 2, y: plotH + 38, "text-anchor": "middle", text: opts.xLabel })
    );
    g.appendChild(
      svg("text", { x: 8, y: -2, text: opts.yLabel, "text-anchor": "start" })
    );

    const rendered = [];
    series.forEach((item) => {
      item.points.forEach((point) => {
        const cx = sx(point.x);
        const cy = sy(point.y);
        rendered.push({ cx, cy, item, point });
        g.appendChild(
          svg("circle", {
            cx,
            cy,
            r: 4,
            fill: item.color,
            stroke: "var(--surface-1)",
            "stroke-width": 2,
          })
        );
      });
    });

    const hoverRing = svg("circle", {
      cx: 0,
      cy: 0,
      r: 8,
      fill: "none",
      stroke: "var(--text-primary)",
      "stroke-width": 1.5,
      visibility: "hidden",
    });
    g.appendChild(hoverRing);

    const overlay = svg("rect", {
      x: 0,
      y: 0,
      width: plotW,
      height: plotH,
      fill: "transparent",
    });
    overlay.addEventListener("pointermove", (event) => {
      const rect = root.getBoundingClientRect();
      const scaleX = width / rect.width;
      const scaleY = height / rect.height;
      const px = (event.clientX - rect.left) * scaleX - margin.left;
      const py = (event.clientY - rect.top) * scaleY - margin.top;
      let best = null;
      let bestDist = 24;
      rendered.forEach((entry) => {
        const dist = Math.hypot(entry.cx - px, entry.cy - py);
        if (dist <= bestDist) {
          bestDist = dist;
          best = entry;
        }
      });
      if (!best) {
        hoverRing.setAttribute("visibility", "hidden");
        hideTooltip();
        return;
      }
      hoverRing.setAttribute("cx", String(best.cx));
      hoverRing.setAttribute("cy", String(best.cy));
      hoverRing.setAttribute("visibility", "visible");
      const record = best.point.record || {};
      const rows = [
        {
          label: "输入 tokens",
          color: best.item.color,
          value: isNum(best.point.x) ? String(best.point.x) : "—",
        },
        {
          label: "TTFT",
          color: best.item.color,
          value: fmtMs(best.point.y),
        },
        {
          label: "E2EL",
          color: best.item.color,
          value: fmtMs(record.latency_ms),
        },
      ];
      const noteParts = [];
      if (isNum(record.output_tokens)) noteParts.push(`输出 ${record.output_tokens} tokens`);
      if (record.finish_reason) noteParts.push(`结束: ${record.finish_reason}`);
      if (record.error) noteParts.push(`错误: ${record.error}`);
      showTooltip(`请求 #${record.index !== undefined ? record.index : "?"}`, rows, noteParts.join(" · "));
      moveTooltip(event);
    });
    overlay.addEventListener("pointerleave", () => {
      hoverRing.setAttribute("visibility", "hidden");
      hideTooltip();
    });
    g.appendChild(overlay);
    root.appendChild(g);
    wrap.appendChild(root);

    const sorted = allPoints
      .map((point) => point.record || {})
      .sort((a, b) => (a.index || 0) - (b.index || 0))
      .slice(0, 500);
    wrap.appendChild(
      dataTableDetails(
        ["#", "状态", "输入 tokens", "输出 tokens", "TTFT (ms)", "E2EL (ms)", "错误"],
        sorted.map((record) => [
          record.index,
          record.ok === false ? "失败" : "成功",
          record.input_tokens,
          record.output_tokens,
          isNum(record.ttft_ms) ? record.ttft_ms.toFixed(1) : "—",
          isNum(record.latency_ms) ? record.latency_ms.toFixed(1) : "—",
          record.error || "",
        ])
      )
    );
    return wrap;
  }

  // ------------------------------------------------------------------ 卡片与表格
  function kpiTile(label, value, unit, sub) {
    const valueNode = el("div", { className: "value", text: value });
    if (unit) valueNode.appendChild(el("span", { className: "unit", text: unit }));
    return el("div", { className: "kpi" }, [
      el("div", { className: "label", text: label }),
      valueNode,
      sub ? el("div", { className: "sub", text: sub }) : null,
    ]);
  }

  function badge(text, cls) {
    return el("span", { className: "badge " + cls, text });
  }

  function tagsNode(tags) {
    return el(
      "div",
      { className: "tags" },
      (tags || []).map((tag) => el("span", { className: "tag", text: tag }))
    );
  }

  function renderStatusBadge(ok) {
    return ok ? badge("✓ 成功", "good") : badge("✕ 失败", "critical");
  }

  // ------------------------------------------------------------------ API
  async function apiFetch(path, options) {
    const response = await fetch(path, options);
    if (!response.ok) {
      let detail = response.statusText;
      try {
        const body = await response.json();
        if (body && body.detail) detail = body.detail;
      } catch (_err) {
        // ignore
      }
      throw new Error(`HTTP ${response.status}: ${detail}`);
    }
    return response;
  }

  async function api(path, options) {
    const response = await apiFetch(path, options);
    return response.json();
  }

  async function apiPaged(path) {
    const response = await apiFetch(path);
    const rows = await response.json();
    const headerTotal = response.headers.get("X-Total-Count");
    const total = headerTotal !== null && headerTotal !== "" ? Number(headerTotal) : rows.length;
    return { rows, total: isNum(total) ? total : rows.length };
  }

  async function refreshHealth() {
    const pill = $("#health-pill");
    try {
      const health = await api("/api/health");
      pill.textContent = health.has_store ? "已连接 · 有数据" : "已连接 · 无数据";
      pill.classList.remove("error");
      pill.classList.add("ok");
    } catch (error) {
      pill.textContent = "连接失败";
      pill.classList.remove("ok");
      pill.classList.add("error");
    }
  }

  // ------------------------------------------------------------------ Runs 列表
  function setSelectOptions(select, options, preserve) {
    const current = preserve ? select.value : "";
    clear(select);
    options.forEach((option) => {
      select.appendChild(el("option", { value: option.value, text: option.label }));
    });
    if (preserve && current && options.some((option) => option.value === current)) {
      select.value = current;
    } else {
      select.value = "";
    }
  }

  const FILTER_SELECT_FIELDS = [
    { param: "scenario", idSuffix: "scenario", field: "scenario" },
    { param: "cache_state", idSuffix: "cache-state", field: "cache_state" },
    { param: "concurrency", idSuffix: "concurrency", field: "concurrency" },
    { param: "input_len", idSuffix: "input-len", field: "input_len" },
    { param: "output_len", idSuffix: "output-len", field: "output_len" },
    { param: "model", idSuffix: "model", field: "model" },
    { param: "label", idSuffix: "label", field: "label" },
    { param: "mode", idSuffix: "mode", field: "mode" },
    { param: "source", idSuffix: "source", field: "source" },
    { param: "kind", idSuffix: "kind", field: "artifact_kind" },
    { param: "attention_backend", idSuffix: "attention-backend", field: "attention_backend" },
    { param: "kv_management", idSuffix: "kv-management", field: "kv_management" },
    { param: "scheduler_mode", idSuffix: "scheduler-mode", field: "scheduler_mode" },
    { param: "scheduler_policy", idSuffix: "scheduler-policy", field: "scheduler_policy" },
    { param: "parallelism_type", idSuffix: "parallelism-type", field: "parallelism_type" },
    { param: "model_quant", idSuffix: "model-quant", field: "model_quant" },
    { param: "kv_quant", idSuffix: "kv-quant", field: "kv_quant" },
    {
      param: "cuda_graph_enabled",
      idSuffix: "cuda-graph",
      field: "cuda_graph_enabled",
      boolean: true,
    },
    {
      param: "overlap_scheduling",
      idSuffix: "overlap-scheduling",
      field: "overlap_scheduling",
      boolean: true,
    },
    { param: "optimization_module", idSuffix: "optimization-module", field: "optimization_module" },
    { param: "optimization_variant", idSuffix: "optimization-variant", field: "optimization_variant" },
    { param: "optimization_pair_id", idSuffix: "optimization-pair", field: "optimization_pair_id" },
    { param: "page_size", idSuffix: "page-size", field: "page_size" },
    { param: "memory_ratio", idSuffix: "memory-ratio", field: "memory_ratio" },
    { param: "num_pages", idSuffix: "num-pages", field: "num_pages" },
  ];
  const FILTER_TEXT_FIELDS = [
    { param: "experiment_id", idSuffix: "experiment" },
    { param: "tag", idSuffix: "tag" },
    { param: "commit", idSuffix: "commit" },
  ];

  function filterElementId(prefix, suffix) {
    return `#${prefix}filter-${suffix}`;
  }

  function populateSelectFilterOptions(prefix) {
    FILTER_SELECT_FIELDS.forEach((field) => {
      const values = [];
      state.allRuns.forEach((run) => {
        let value = run[field.field];
        if (field.boolean && value !== undefined && value !== null) {
          value = value ? "true" : "false";
        }
        if (value !== undefined && value !== null && value !== "") {
          values.push(String(value));
        }
      });
      const unique = Array.from(new Set(values)).sort((a, b) =>
        a.localeCompare(b, undefined, { numeric: true })
      );
      const options = [{ value: "", label: "全部" }];
      unique.forEach((value) => {
        let label = value;
        if (field.boolean) label = value === "true" ? "开启" : "关闭";
        options.push({ value, label });
      });
      const select = $(filterElementId(prefix, field.idSuffix));
      if (select) setSelectOptions(select, options, true);
    });
  }

  function populateAllFilterOptions() {
    populateSelectFilterOptions("");
    populateSelectFilterOptions("compare-");
  }

  function collectFilters(prefix) {
    const filters = {};
    FILTER_SELECT_FIELDS.forEach((field) => {
      const select = $(filterElementId(prefix, field.idSuffix));
      if (select && select.value) filters[field.param] = select.value;
    });
    FILTER_TEXT_FIELDS.forEach((field) => {
      const input = $(filterElementId(prefix, field.idSuffix));
      if (input && input.value.trim()) filters[field.param] = input.value.trim();
    });
    return filters;
  }

  function clearFilterControls(prefix) {
    FILTER_SELECT_FIELDS.forEach((field) => {
      const select = $(filterElementId(prefix, field.idSuffix));
      if (select) select.value = "";
    });
    FILTER_TEXT_FIELDS.forEach((field) => {
      const input = $(filterElementId(prefix, field.idSuffix));
      if (input) input.value = "";
    });
  }

  function bindFilterEvents(prefix, handler) {
    FILTER_SELECT_FIELDS.forEach((field) => {
      const select = $(filterElementId(prefix, field.idSuffix));
      if (select) select.addEventListener("change", handler);
    });
    FILTER_TEXT_FIELDS.forEach((field) => {
      const input = $(filterElementId(prefix, field.idSuffix));
      if (input) {
        input.addEventListener("keydown", (event) => {
          if (event.key === "Enter") handler();
        });
      }
    });
  }

  function workloadSummary(run) {
    const parts = [];
    if (run.scenario) parts.push(run.scenario);
    if (isNum(run.concurrency)) parts.push(`c${run.concurrency}`);
    if (isNum(run.input_len)) parts.push(`in${run.input_len}`);
    if (isNum(run.output_len)) parts.push(`out${run.output_len}`);
    return parts.length ? parts.join(" · ") : "—";
  }

  function engineSummary(run) {
    const parts = [];
    if (run.attention_backend) parts.push(`attn=${run.attention_backend}`);
    if (run.kv_management) parts.push(`kv=${run.kv_management}`);
    if (run.scheduler_policy) parts.push(`sched=${run.scheduler_policy}`);
    if (run.model_quant && run.model_quant !== "none") parts.push(`quant=${run.model_quant}`);
    return parts.length ? parts.join(" · ") : "—";
  }

  function optimizationSummary(run) {
    const module = run.optimization_module || (run.module ?? "");
    if (!module) return "";
    const parts = [module];
    const variant = run.optimization_variant ?? run.variant ?? "";
    if (variant) parts.push(variant);
    return parts.join(" · ");
  }

  function optimizationCell(run) {
    if (!run.optimization_module) return el("span", { className: "muted", text: "—" });
    const variant = String(run.optimization_variant || "").toLowerCase();
    const badgeClass = variant === "on" ? "good" : variant === "off" ? "info" : "info";
    const nodes = [badge(optimizationSummary(run), badgeClass)];
    if (run.optimization_inferred) {
      nodes.push(el("span", { className: "tag", title: "由旧 run 的 label / experiment_id 推断", text: "推断" }));
    }
    if (run.optimization_pair_id) {
      nodes.push(
        el("div", {
          className: "muted",
          style: { fontSize: "11px" },
          text: `pair ${run.optimization_pair_id}`,
        })
      );
    }
    return el("div", { className: "tags", title: "优化模块 / 变体 / 配对组" }, nodes);
  }

  function sourceKindCell(run) {
    const kind = run.artifact_kind || run.mode || "run";
    const source = run.source || "bench_store";
    const caps = run.capabilities || {};
    const badges = [el("span", { className: "badge info", text: kind })];
    if (caps.timing === "none") badges.push(el("span", { className: "tag", text: "仅正确性" }));
    else if (caps.timing === "decode_only") {
      badges.push(el("span", { className: "tag", text: "decode only" }));
    }
    if ((caps.derived_metrics || []).length) {
      badges.push(el("span", { className: "tag", text: "含推导" }));
    }
    return [
      el("div", { className: "tags" }, badges),
      el("div", { className: "muted", style: { fontSize: "11px" }, text: source }),
    ];
  }

  function updateSelectionControls() {
    const count = state.selectedRunIds.length;
    const info = $("#runs-selection-info");
    const button = $("#runs-compare-selected");
    if (info) {
      info.textContent =
        count === 0
          ? "勾选 2 个 run 可直接对比（先选为 Baseline，后选为 Candidate）"
          : `已选 ${count}/2 个 run（先选为 Baseline，后选为 Candidate）`;
      info.title = state.selectedRunIds.join(" → ");
    }
    if (button) button.disabled = count !== 2;
    document.querySelectorAll("#runs-table-wrap input.row-select").forEach((input) => {
      const runId = input.dataset.runId;
      const selected = state.selectedRunIds.includes(runId);
      input.checked = selected;
      input.disabled = !selected && count >= 2;
    });
  }

  function toggleRunSelection(runId, checked) {
    if (checked) {
      if (!state.selectedRunIds.includes(runId)) {
        if (state.selectedRunIds.length >= 2) {
          updateSelectionControls();
          return;
        }
        state.selectedRunIds.push(runId);
      }
    } else {
      state.selectedRunIds = state.selectedRunIds.filter((id) => id !== runId);
    }
    updateSelectionControls();
  }

  async function compareRunPair(baselineId, candidateId, info) {
    if (!baselineId || !candidateId) return;
    try {
      const rows = await api("/api/runs?limit=1000");
      const baseline = rows.find((run) => run.run_id === baselineId);
      const candidate = rows.find((run) => run.run_id === candidateId);
      if (!baseline || !candidate) {
        if (info) info.textContent = "所选 run 已不存在，请重新勾选";
        return;
      }
      if (!runsComparable(baseline, candidate)) {
        if (info) {
          info.textContent =
            "所选两个 run 不可直接比较（需同模型，且 timing 或正确性输出可对齐）";
        }
        return;
      }
      clearFilterControls("compare-");
      state.compareRuns = rows;
      state.compareMode = "run";
      setCompareMode("run");
      populateCompareSelects(rows);
      $("#compare-baseline").value = baselineId;
      populateCompareSelects(rows);
      const candSelect = $("#compare-candidate");
      if (!Array.from(candSelect.options).some((option) => option.value === candidateId)) {
        if (info) info.textContent = "所选 candidate 不在可比较列表中";
        return;
      }
      candSelect.value = candidateId;
      updateCompareAvailability();
      updateCompareHint();
      clear($("#compare-result"));
      showView("compare");
      await runCompare();
    } catch (error) {
      if (info) info.textContent = `对比失败：${error.message}`;
    }
  }

  async function compareSelectedRuns() {
    if (state.selectedRunIds.length !== 2) return;
    const [baselineId, candidateId] = state.selectedRunIds;
    await compareRunPair(baselineId, candidateId, $("#runs-selection-info"));
  }

  function optimizationPairNode(pair) {
    const header = [pair.model, pair.mode, pair.case_id].filter(Boolean).join(" · ");
    const variantNodes = (pair.variants || []).map((variant) => {
      const runIds = (variant.runs || []).map((run) => run.run_id);
      const label = variant.variant || "未标变体";
      const badgeClass = variant.variant === "off" ? "info" : variant.variant === "on" ? "good" : "info";
      const node = el("span", { className: "optimization-pair-variant" }, [
        badge(label, badgeClass),
        el("span", {
          className: "optimization-pair-run",
          title: runIds.join(", "),
          text: `${runIds.length} 条${runIds.length === 1 ? ` · ${runIds[0]}` : ""}`,
        }),
      ]);
      return node;
    });
    const compareButton = el("button", {
      className: "btn primary",
      type: "button",
      text: "对比 on/off",
      title: pair.comparable
        ? `${pair.suggested_candidate_run_id} vs ${pair.suggested_baseline_run_id}`
        : "需要同组同时存在 off/on（或至少两个变体）",
      onClick: () => {
        if (!pair.comparable) return;
        compareRunPair(
          pair.suggested_baseline_run_id,
          pair.suggested_candidate_run_id,
          $("#runs-selection-info")
        );
      },
    });
    compareButton.disabled = !pair.comparable;
    return el("div", { className: "optimization-pair-row" }, [
      el("div", { className: "optimization-pair-main" }, [
        el("div", { className: "optimization-pair-title" }, [
          `${pair.module}${pair.pair_id ? ` · pair ${pair.pair_id}` : ""}`,
          pair.inferred
            ? el("span", { className: "tag", title: "旧 run 推断元数据", text: "旧数据推断" })
            : null,
        ]),
        header ? el("div", { className: "muted", text: header }) : null,
        el("div", { className: "optimization-pair-variants" }, variantNodes),
      ]),
      compareButton,
    ]);
  }

  async function loadOptimizationPairs() {
    const panel = $("#optimization-pairs-panel");
    const list = $("#optimization-pairs-list");
    const info = $("#optimization-pairs-info");
    if (!panel || !list) return;
    try {
      const filters = collectFilters("");
      delete filters.optimization_variant;
      const params = new URLSearchParams();
      Object.entries(filters).forEach(([key, value]) => {
        if (value !== undefined && value !== null && value !== "") params.set(key, value);
      });
      const query = params.toString();
      const data = await api("/api/optimization_pairs" + (query ? "?" + query : ""));
      const pairs = data.pairs || [];
      if (!pairs.length) {
        panel.classList.add("hidden");
        clear(list);
        if (info) info.textContent = "";
        return;
      }
      panel.classList.remove("hidden");
      if (info) info.textContent = `共 ${pairs.length} 组配对（按 module / pair_id / case 自动分组）`;
      clear(list);
      pairs.forEach((pair) => list.appendChild(optimizationPairNode(pair)));
    } catch (error) {
      panel.classList.add("hidden");
      clear(list);
      if (info) info.textContent = "";
    }
  }

  function runsTable(rows) {
    if (!rows.length) return emptyState("暂无符合条件的 run");
    const columns = [
      "Run ID",
      "创建时间",
      "Mode",
      "来源 / 类型",
      "工作负载",
      "引擎配置",
      "优化",
      "模型",
      "Label",
      "Tags",
      "请求 ok/失败",
      "TTFT p50/p99 (ms)",
      "ITL p50/p99 (ms)",
      "TPOT p50 (ms)",
      "E2EL p50 (ms)",
      "输出吞吐 (tok/s)",
      "稳态吞吐 (tok/s)",
      "请求/秒",
      "峰值显存 (GB)",
      "Goodput 达成率",
      "操作",
    ];
    const thead = el(
      "thead",
      {},
      el(
        "tr",
        {},
        columns.map((column) => el("th", { text: column }))
      )
    );
    const tbody = el("tbody");
    rows.forEach((run) => {
      const summary = run.summary || {};
      const ttft = summary.ttft_ms || {};
      const itl = summary.itl_ms || {};
      const tpot = summary.tpot_ms || {};
      const e2el = summary.e2el_ms || {};
      const goodput = summary.goodput;
      const tr = el(
        "tr",
        {
          className: "clickable",
          tabindex: "0",
          onClick: () => openDetail(run.run_id),
          onKeydown: (event) => {
            if (event.key === "Enter" || event.key === " ") {
              event.preventDefault();
              openDetail(run.run_id);
            }
          },
        },
        [
          el("td", { className: "run-id" }, [
            (() => {
              const selected = state.selectedRunIds.includes(run.run_id);
              const checkbox = el("input", {
                type: "checkbox",
                className: "row-select",
                dataset: { runId: run.run_id },
                title: "选择该 run 用于对比（最多 2 个）",
                onClick: (event) => event.stopPropagation(),
                onKeydown: (event) => event.stopPropagation(),
                onChange: (event) => {
                  event.stopPropagation();
                  toggleRunSelection(run.run_id, event.target.checked);
                },
              });
              checkbox.checked = selected;
              checkbox.disabled = !selected && state.selectedRunIds.length >= 2;
              return checkbox;
            })(),
            run.run_id,
            run.repeat_count > 1
              ? el("span", {
                  className: "tag",
                  text: `×${run.repeat_count} · r${(run.repeat_index || 0) + 1}`,
                })
              : null,
          ]),
          el("td", { text: run.created_at }),
          el("td", { text: run.mode }),
          el("td", {}, sourceKindCell(run)),
          el("td", { text: workloadSummary(run) }),
          el("td", { text: engineSummary(run) }),
          el("td", {}, optimizationCell(run)),
          el("td", { text: run.model }),
          el("td", { text: run.label }),
          el("td", {}, tagsNode(run.tags)),
          el("td", {
            text: `${run.ok ?? 0} / ${run.failed ?? 0}`,
          }),
          el("td", {
            text: `${fmtNum(ttft.p50)} / ${fmtNum(ttft.p99)}`,
          }),
          el("td", { text: `${fmtNum(itl.p50)} / ${fmtNum(itl.p99)}` }),
          el("td", { text: fmtNum(tpot.p50) }),
          el("td", { text: fmtNum(e2el.p50) }),
          el("td", { text: fmtNum(summary.output_throughput_tok_s) }),
          el("td", { text: fmtNum(summary.steady_state_output_throughput_tok_s) }),
          el("td", { text: fmtNum(summary.request_throughput_rps) }),
          el("td", { text: fmtNum(summary.peak_memory_gb, 2) }),
          el("td", {
            text: goodput && isNum(goodput.slo_attainment) ? fmtPct(goodput.slo_attainment) : "—",
          }),
          el("td", {}, [
            run.source === "legacy_json"
              ? el("span", { className: "muted", title: "legacy JSON 为只读产物", text: "只读" })
              : el("button", {
                  className: "btn ghost danger",
                  type: "button",
                  text: "删除",
                  title: "删除该 run 及其产物目录",
                  onClick: (event) => {
                    event.stopPropagation();
                    deleteRun(run);
                  },
                }),
          ]),
        ]
      );
      tbody.appendChild(tr);
    });
    return el("table", { className: "data-table" }, [thead, tbody]);
  }

  function renderPagination(total, page, pageSize, shown) {
    const totalPages = Math.max(1, Math.ceil(total / pageSize));
    const pageInfo = $("#runs-page-info");
    if (pageInfo) {
      pageInfo.textContent =
        total > 0
          ? `第 ${page} / ${totalPages} 页 · 共 ${total} 条（当前页 ${shown} 条）`
          : "暂无记录";
    }
    const prev = $("#runs-prev");
    const next = $("#runs-next");
    if (prev) prev.disabled = page <= 1 || total === 0;
    if (next) next.disabled = page >= totalPages || total === 0;
  }

  async function loadRunsPage() {
    const statusEl = $("#runs-status");
    const wrap = $("#runs-table-wrap");
    statusEl.textContent = "加载中…";
    try {
      const filters = collectFilters("");
      const params = new URLSearchParams();
      Object.entries(filters).forEach(([key, value]) => {
        if (value !== undefined && value !== null && value !== "") params.set(key, value);
      });
      params.set("page", String(state.runsPage));
      params.set("per_page", String(state.runsPageSize));
      const { rows, total } = await apiPaged("/api/runs?" + params.toString());
      const totalPages = Math.max(1, Math.ceil(total / state.runsPageSize));
      if (rows.length === 0 && total > 0 && state.runsPage > totalPages) {
        state.runsPage = totalPages;
        return loadRunsPage();
      }
      state.runs = rows;
      state.runsTotal = total;
      statusEl.textContent =
        total > 0
          ? `共 ${total} 条 run · 第 ${state.runsPage}/${totalPages} 页（当前 ${rows.length} 条）`
          : "共 0 条 run";
      clear(wrap);
      wrap.appendChild(runsTable(rows));
      updateSelectionControls();
      renderPagination(total, state.runsPage, state.runsPageSize, rows.length);
    } catch (error) {
      statusEl.textContent = `加载失败：${error.message}`;
      clear(wrap);
      wrap.appendChild(el("div", { className: "error-box", text: String(error.message) }));
      renderPagination(0, state.runsPage, state.runsPageSize, 0);
    }
  }

  async function applyFilters() {
    state.runsPage = 1;
    await loadRunsPage();
    await loadOptimizationPairs();
  }

  async function deleteRun(run) {
    const message = `确认删除 run ${run.run_id} 及其产物目录？此操作不可恢复。`;
    if (typeof window.confirm === "function" && !window.confirm(message)) return;
    try {
      await api("/api/runs/" + encodeURIComponent(run.run_id), { method: "DELETE" });
      if (state.currentRunId === run.run_id) state.currentRunId = null;
      state.selectedRunIds = state.selectedRunIds.filter((id) => id !== run.run_id);
      await refreshAll();
    } catch (error) {
      if (typeof window.alert === "function") window.alert(`删除失败：${error.message}`);
      else $("#runs-status").textContent = `删除失败：${error.message}`;
    }
  }

  async function refreshAll() {
    await refreshHealth();
    try {
      const all = await api("/api/runs?limit=1000");
      state.allRuns = all;
      const validIds = new Set(all.map((run) => run.run_id));
      state.selectedRunIds = state.selectedRunIds.filter((id) => validIds.has(id));
      populateAllFilterOptions();
      await loadRunsPage();
      await loadOptimizationPairs();
      await loadCompareRuns();
      await loadExperiments();
    } catch (error) {
      $("#runs-status").textContent = `加载失败：${error.message}`;
    }
  }

  // ------------------------------------------------------------------ Run 详情
  function kpisFromRun(run) {
    const summary = run.summary || {};
    const caps = run.capabilities || {};
    const timing = caps.timing || "full";
    const derived = caps.derived_metrics || [];
    const derivedSuffix = (name) => (derived.includes(name) ? "（推导）" : "");
    const ttft = summary.ttft_ms || {};
    const itl = summary.itl_ms || {};
    const tpot = summary.tpot_ms || {};
    const e2el = summary.e2el_ms || {};
    const goodput = summary.goodput;
    const tiles = [kpiTile("请求", `${summary.ok ?? 0} / ${summary.failed ?? 0}`, "", "ok / 失败")];
    if (hasOneBatchData(summary)) {
      const oneBatch = summary.one_batch;
      const prefill = oneBatch.prefill_ms || {};
      const decode = oneBatch.decode_step_ms || {};
      if (isNum(prefill.median) || isNum(prefill.p95)) {
        tiles.push(
          kpiTile("Prefill 中位", fmtNum(prefill.median, 3), "ms", `p95 ${fmtNum(prefill.p95, 3)} ms`)
        );
      }
      if (isNum(oneBatch.prefill_tokens_per_s)) {
        tiles.push(
          kpiTile(
            "Prefill 吞吐",
            fmtNum(oneBatch.prefill_tokens_per_s),
            "tok/s",
            `batch ${oneBatch.batch_size} · in ${oneBatch.input_len}`
          )
        );
      }
      if (isNum(decode.median) || isNum(decode.p95)) {
        tiles.push(
          kpiTile(
            "Decode 步中位",
            fmtNum(decode.median, 3),
            "ms",
            `p95 ${fmtNum(decode.p95, 3)} ms`
          )
        );
      }
      if (isNum(oneBatch.decode_tokens_per_s)) {
        tiles.push(
          kpiTile(
            "Decode 吞吐",
            fmtNum(oneBatch.decode_tokens_per_s),
            "tok/s",
            `batch ${oneBatch.batch_size} · steps ${oneBatch.decode_steps ?? 0}`
          )
        );
      }
      return tiles;
    }
    if (timing === "none") {
      tiles.push(
        kpiTile("产物类型", run.artifact_kind || run.mode || "—", "", "无时延数据（正确性基线）"),
        kpiTile("Cases", `${(run.cases || []).length}`, "条", "可做 token 级对比")
      );
      return tiles;
    }
    if (timing !== "decode_only") {
      tiles.push(
        kpiTile(
          "TTFT p50",
          fmtNum(ttft.p50),
          "ms",
          `p99 ${fmtNum(ttft.p99)} ms${derivedSuffix("e2el_ms") ? "" : ""}`
        ),
        kpiTile("TPOT p50", fmtNum(tpot.p50), "ms", `p99 ${fmtNum(tpot.p99)} ms`),
        kpiTile("E2EL p50", fmtNum(e2el.p50), "ms", `p99 ${fmtNum(e2el.p99)} ms`)
      );
    }
    tiles.push(
      kpiTile("ITL p50", fmtNum(itl.p50), "ms", `p99 ${fmtNum(itl.p99)} ms${derivedSuffix("itl_ms")}`),
      kpiTile(
        "输出吞吐",
        fmtNum(summary.output_throughput_tok_s),
        "tok/s",
        `总吞吐 ${fmtNum(summary.total_throughput_tok_s)} tok/s${derivedSuffix("output_throughput_tok_s")}`
      ),
      kpiTile(
        "稳态吞吐",
        fmtNum(summary.steady_state_output_throughput_tok_s),
        "tok/s",
        timing === "full" ? "满 batch 窗口" : "decode only 不可用"
      ),
      kpiTile(
        "请求吞吐",
        fmtNum(summary.request_throughput_rps, 2),
        "req/s",
        `wall ${fmtNum(summary.wall_time_s, 2)} s${derivedSuffix("wall_time_s")}`
      ),
      kpiTile("峰值显存", fmtNum(summary.peak_memory_gb, 2), "GB", "summary.peak_memory_gb"),
      kpiTile(
        "Goodput 达成率",
        goodput && isNum(goodput.slo_attainment) ? fmtPct(goodput.slo_attainment) : "—",
        "",
        goodput ? `good ${goodput.good_requests ?? "—"} 条` : "未设置 SLO"
      )
    );
    return tiles;
  }

  function statsPoints(stats, key, transform) {
    return (stats || [])
      .map((item) => ({
        x: item.t_s,
        y: typeof item[key] === "number" ? (transform ? transform(item[key]) : item[key]) : null,
      }))
      .filter((point) => isNum(point.x) && isNum(point.y));
  }

  function memoryPoints(stats) {
    return (stats || [])
      .map((item) => {
        let gb = null;
        if (isNum(item.gpu_memory_reserved_bytes) && item.gpu_memory_reserved_bytes > 0) {
          gb = item.gpu_memory_reserved_bytes / 1024 ** 3;
        } else if (isNum(item.gpu_memory_allocated_bytes) && item.gpu_memory_allocated_bytes > 0) {
          gb = item.gpu_memory_allocated_bytes / 1024 ** 3;
        } else if (isNum(item.gpu_mem_used_mb) && item.gpu_mem_used_mb > 0) {
          gb = item.gpu_mem_used_mb / 1024;
        }
        return { x: item.t_s, y: gb };
      })
      .filter((point) => isNum(point.x) && isNum(point.y));
  }

  function chartCard(title, subtitle, bodyNode) {
    return el("div", { className: "card" }, [
      el("h2", { text: title }),
      subtitle ? el("div", { className: "card-sub", text: subtitle }) : null,
      bodyNode,
    ]);
  }

  function renderDetailCharts(run) {
    const container = $("#detail-charts");
    clear(container);
    const summary = run.summary || {};
    const caps = run.capabilities || {};
    const timing = caps.timing || "full";
    const ttft = summary.ttft_ms || {};
    const itl = summary.itl_ms || {};
    const tpot = summary.tpot_ms || {};
    const e2el = summary.e2el_ms || {};

    if (hasOneBatchData(summary)) {
      const oneBatch = summary.one_batch;
      const prefill = oneBatch.prefill_ms || {};
      const decode = oneBatch.decode_step_ms || {};
      const hasTiming = [prefill.median, prefill.p95, decode.median, decode.p95].some(isNum);
      if (hasTiming) {
        const chart = createGroupedBarChart({
          categories: ["Prefill", "Decode Step"],
          series: [
            { name: "median", color: SERIES_COLORS[0], values: [prefill.median, decode.median] },
            { name: "p95", color: SERIES_COLORS[1], values: [prefill.p95, decode.p95] },
          ],
          unit: "ms",
          valueDigits: 3,
          title: "one_batch",
        });
        container.appendChild(
          chartCard("单 Batch 步耗时", "固定形状 prefill / decode 单步延迟 (ms)", chart)
        );
      }
      return;
    }

    if (timing === "none") {
      return;
    }

    if (timing === "decode_only") {
      if ([itl.p50, itl.p90, itl.p99].some(isNum)) {
        const itlChart = createGroupedBarChart({
          categories: ["ITL"],
          series: [
            { name: "p50", color: SERIES_COLORS[0], values: [itl.p50] },
            { name: "p90", color: SERIES_COLORS[1], values: [itl.p90] },
            { name: "p99", color: SERIES_COLORS[2], values: [itl.p99] },
          ],
          unit: "ms",
          valueDigits: 1,
          title: "decode 步耗时",
        });
        container.appendChild(
          chartCard(
            "decode 步耗时",
            "decode_only：仅有 decode_ms 分布，无 TTFT / E2EL",
            itlChart
          )
        );
      }
    } else {
      const hasLatency = [ttft, itl, tpot, e2el].some((metric) =>
        [metric.p50, metric.p90, metric.p99].some(isNum)
      );
      if (hasLatency) {
        const latencyChart = createGroupedBarChart({
          categories: ["TTFT", "ITL", "TPOT", "E2EL"],
          series: [
            {
              name: "p50",
              color: SERIES_COLORS[0],
              values: [ttft.p50, itl.p50, tpot.p50, e2el.p50].map((v) => (isNum(v) ? v : null)),
            },
            {
              name: "p90",
              color: SERIES_COLORS[1],
              values: [ttft.p90, itl.p90, tpot.p90, e2el.p90].map((v) => (isNum(v) ? v : null)),
            },
            {
              name: "p99",
              color: SERIES_COLORS[2],
              values: [ttft.p99, itl.p99, tpot.p99, e2el.p99].map((v) => (isNum(v) ? v : null)),
            },
          ],
          unit: "ms",
          valueDigits: 1,
          title: "延迟分位",
        });
        container.appendChild(
          chartCard(
            "延迟分位",
            "TTFT / ITL / TPOT / E2EL 的 p50 / p90 / p99 (ms)",
            latencyChart
          )
        );
      }
    }

    const stats = run.server_stats || [];
    if (stats.length > 0) {
      const queueSeries = [
        { name: "running", color: SERIES_COLORS[0], points: statsPoints(stats, "num_running_reqs") },
        { name: "waiting", color: SERIES_COLORS[1], points: statsPoints(stats, "num_waiting_reqs") },
      ];
      if (queueSeries.some((series) => series.points.length > 0)) {
        container.appendChild(
          chartCard(
            "请求队列",
            "压测期间运行中 / 等待中请求数",
            createLineChart({ series: queueSeries, unit: "req", valueDigits: 0, title: "请求队列" })
          )
        );
      }

      const kvSeries = [
        { name: "已用页", color: SERIES_COLORS[0], points: statsPoints(stats, "kv_used_pages") },
        { name: "缓存页", color: SERIES_COLORS[1], points: statsPoints(stats, "kv_cache_pages") },
      ];
      if (kvSeries.some((series) => series.points.length > 0)) {
        container.appendChild(
          chartCard(
            "KV 页使用",
            "服务端 /stats 快照：已用页 / 前缀缓存页",
            createLineChart({ series: kvSeries, unit: "页", valueDigits: 0, title: "KV 页使用" })
          )
        );
      }

      const memPoints = memoryPoints(stats);
      if (memPoints.length) {
        container.appendChild(
          chartCard(
            "显存",
            "服务端显存 / 外部 GPU 已用显存",
            createLineChart({
              series: [{ name: "显存", color: SERIES_COLORS[0], points: memPoints }],
              unit: "GB",
              valueDigits: 2,
              title: "显存",
            })
          )
        );
      }

      const hitPoints = statsPoints(stats, "prefix_cache_hit_rate", (value) => value * 100);
      if (hitPoints.some((point) => point.y > 0)) {
        container.appendChild(
          chartCard(
            "前缀缓存命中率",
            "累计命中 token / 累计 prompt token",
            createLineChart({
              series: [{ name: "命中率", color: SERIES_COLORS[0], points: hitPoints }],
              unit: "%",
              valueDigits: 1,
              title: "前缀缓存命中率",
            })
          )
        );
      }
    }

    const requests = run.requests || [];
    const okPoints = [];
    const failedPoints = [];
    requests.forEach((record) => {
      if (!isNum(record.input_tokens) || !isNum(record.ttft_ms)) return;
      const entry = { x: record.input_tokens, y: record.ttft_ms, record };
      if (record.ok === false) failedPoints.push(entry);
      else okPoints.push(entry);
    });
    if (okPoints.length || failedPoints.length) {
      const scatterSeries = [{ name: "成功", color: SERIES_COLORS[0], points: okPoints }];
      if (failedPoints.length) {
        scatterSeries.push({ name: "失败", color: STATUS_CRITICAL, points: failedPoints });
      }
      const scatterChart = createScatterChart({
        series: scatterSeries,
        xLabel: "输入 tokens",
        yLabel: "TTFT (ms)",
        title: "请求散点",
      });
      container.appendChild(
        chartCard("请求散点", "输入 token 数 vs TTFT (ms)，每点一个请求", scatterChart)
      );
    }
  }

  function casesCard(cases) {
    const thead = el(
      "thead",
      {},
      el(
        "tr",
        {},
        ["Case ID", "Prompt 摘要", "输入 tokens", "输出 tokens", "stop_reason", "output_ids 预览"].map(
          (column) => el("th", { text: column })
        )
      )
    );
    const tbody = el(
      "tbody",
      {},
      cases.map((item) => {
        const prompt = String(item.prompt || "");
        const promptView = prompt.length > 80 ? prompt.slice(0, 80) + "…" : prompt;
        const ids = item.output_ids || [];
        const preview =
          ids.slice(0, 12).join(", ") + (ids.length > 12 ? ` … (+${ids.length - 12})` : "");
        return el("tr", {}, [
          el("td", { text: item.id }),
          el("td", { className: "scroll-cell", text: promptView, title: prompt }),
          el("td", { text: formatCellInt(item.input_tokens) }),
          el("td", { text: formatCellInt(item.output_tokens) }),
          el("td", { text: item.stop_reason || "—" }),
          el("td", { className: "scroll-cell", text: preview }),
        ]);
      })
    );
    return el("div", { className: "card" }, [
      el("h2", { text: "Cases 明细" }),
      el("div", { className: "card-sub", text: `共 ${cases.length} 条 case` }),
      el("div", { className: "table-wrap" }, [
        el("table", { className: "data-table" }, [thead, tbody]),
      ]),
    ]);
  }

  function renderDetailSections(run) {
    const container = $("#detail-sections");
    clear(container);
    if (hasNonEmptyObject(run.config)) {
      container.appendChild(
        el("div", { className: "card" }, [
          el("h2", { text: "配置快照" }),
          el("pre", { className: "json-block", text: JSON.stringify(run.config, null, 2) }),
        ])
      );
    }
    if (run.optimization && run.optimization.module) {
      const opt = run.optimization;
      const switchInfo = opt.switch || {};
      const rowsData = [
        ["模块", opt.module],
        ["变体", opt.variant || "—"],
        ["配对组", opt.pair_id || "—"],
        ["目标开关", switchInfo.key ? `${switchInfo.key} = ${String(switchInfo.value)}` : "—"],
      ];
      container.appendChild(
        el("div", { className: "card" }, [
          el("h2", { text: run.optimization_inferred ? "优化模块（旧数据推断）" : "优化模块" }),
          el(
            "div",
            { className: "table-wrap" },
            [
              el("table", { className: "data-table" }, [
                el(
                  "tbody",
                  {},
                  rowsData.map(([label, value]) =>
                    el("tr", {}, [
                      el("td", { text: label }),
                      el("td", { className: "scroll-cell", text: String(value) }),
                    ])
                  )
                ),
              ]),
            ]
          ),
        ])
      );
    }
    if (hasNonEmptyObject(run.correctness)) {
      container.appendChild(
        el("div", { className: "card" }, [
          el("h2", { text: "正确性" }),
          el("pre", { className: "json-block", text: JSON.stringify(run.correctness, null, 2) }),
        ])
      );
    }
    const correctnessOutputs = run.correctness_outputs || [];
    if (correctnessOutputs.length) {
      const outputsHead = el(
        "thead",
        {},
        el(
          "tr",
          {},
          ["#", "Prompt 摘要", "输出 tokens 预览", "文本输出预览", "匹配"].map((c) =>
            el("th", { text: c })
          )
        )
      );
      const outputsBody = el(
        "tbody",
        {},
        correctnessOutputs.slice(0, 200).map((item, index) => {
          const prompt = String(item.prompt || "");
          const promptView = prompt.length > 60 ? prompt.slice(0, 60) + "…" : prompt;
          const tokens = item.token_ids || [];
          const tokenView =
            tokens.slice(0, 12).join(", ") + (tokens.length > 12 ? ` … (+${tokens.length - 12})` : "");
          const text = String(item.text ?? "");
          const textView = text.length > 80 ? text.slice(0, 80) + "…" : text;
          const matchedNode =
            item.matched === undefined ? "—" : item.matched ? badge("✓", "good") : badge("✕", "critical");
          return el("tr", {}, [
            el("td", { text: item.id || index }),
            el("td", { className: "scroll-cell", text: promptView || "—", title: prompt }),
            el("td", { className: "scroll-cell", text: tokenView || "—" }),
            el("td", { className: "scroll-cell output-text-cell", text: textView || "—", title: text }),
            el("td", {}, matchedNode),
          ]);
        })
      );
      container.appendChild(
        el("div", { className: "card" }, [
          el("h2", { text: `正确性输出明细（${correctnessOutputs.length} 条）` }),
          el("div", { className: "table-wrap" }, [
            el("table", { className: "data-table" }, [outputsHead, outputsBody]),
          ]),
        ])
      );
    }
    if (run.profile_trace) {
      const trace = run.profile_trace;
      const traceChildren = [
        el("h2", { text: "Profiler Trace" }),
        el("div", {
          className: "card-sub",
          text: trace.exists
            ? `${trace.path} · ${formatBytes(trace.size_bytes)}`
            : `${trace.path || "—"}（文件不存在）`,
        }),
      ];
      if (trace.url) {
        traceChildren.push(
          el("a", {
            className: "btn",
            href: trace.url,
            download: "",
            text: "下载 chrome trace",
          })
        );
      }
      container.appendChild(el("div", { className: "card" }, traceChildren));
    }
    if (run.logits && run.logits.exists) {
      container.appendChild(
        el("div", { className: "card" }, [
          el("h2", { text: "Logits 文件" }),
          el("div", {
            className: "card-sub",
            text: `${run.logits.path} · ${formatBytes(run.logits.size_bytes)}（控制台不加载 npz，logits 容差对比请用 tools/compare.py）`,
          }),
        ])
      );
    }
    const summary = run.summary || {};
    if (hasOneBatchData(summary)) {
      const oneBatch = summary.one_batch;
      const prefill = oneBatch.prefill_ms || {};
      const decode = oneBatch.decode_step_ms || {};
      const metricRows = [
        ["batch_size", oneBatch.batch_size],
        ["input_len", oneBatch.input_len],
        ["output_len", oneBatch.output_len],
        ["decode_steps", oneBatch.decode_steps],
        ["repeats", oneBatch.repeats],
        ["verified", oneBatch.verified ? "是" : "否"],
        ["prefill_ms median", fmtNum(prefill.median, 3)],
        ["prefill_ms p95", fmtNum(prefill.p95, 3)],
        ["prefill_tokens_per_s", fmtNum(oneBatch.prefill_tokens_per_s, 1)],
        ["decode_step_ms median", fmtNum(decode.median, 3)],
        ["decode_step_ms p95", fmtNum(decode.p95, 3)],
        ["decode_tokens_per_s", fmtNum(oneBatch.decode_tokens_per_s, 1)],
        ["profile_trace", oneBatch.profile_trace || "—"],
      ];
      const table = el(
        "table",
        { className: "data-table" },
        [
          el("thead", {}, el("tr", {}, ["指标", "值"].map((c) => el("th", { text: c })))),
          el(
            "tbody",
            {},
            metricRows.map(([name, value]) =>
              el("tr", {}, [el("td", { text: name }), el("td", { text: String(value) })])
            )
          ),
        ]
      );
      container.appendChild(
        el("div", { className: "card" }, [
          el("h2", { text: "One Batch 微基准指标" }),
          el("div", { className: "table-wrap" }, [table]),
        ])
      );
    }
    const cases = run.cases || [];
    if (cases.length) container.appendChild(casesCard(cases));
    const requests = run.requests || [];
    const timing = (run.capabilities && run.capabilities.timing) || "full";
    const showRequests = requests.length > 0 && timing !== "none";
    if (!showRequests) {
      return;
    }
    const shown = requests.slice(0, 300);
    const thead = el(
      "thead",
      {},
      el("tr", {}, [
        "请求 #",
        "状态",
        "输入 tokens",
        "输出 tokens",
        "TTFT (ms)",
        "ITL p50 (ms)",
        "E2EL (ms)",
        "finish_reason",
        "错误",
      ].map((column) => el("th", { text: column })))
    );
    const runId = (run.meta && run.meta.run_id) || state.currentRunId;
    const tbody = el("tbody", {});
    shown.forEach((record) => {
      const row = el(
        "tr",
        { className: "clickable request-row", tabindex: "0" },
        [
          el("td", { text: record.index }),
          el("td", {}, renderStatusBadge(record.ok)),
          el("td", { text: formatCellInt(record.input_tokens) }),
          el("td", { text: formatCellInt(record.output_tokens) }),
          el("td", { text: isNum(record.ttft_ms) ? record.ttft_ms.toFixed(1) : "—" }),
          el("td", {
            text: isNum(median(record.itl_ms)) ? median(record.itl_ms).toFixed(1) : "—",
          }),
          el("td", { text: isNum(record.latency_ms) ? record.latency_ms.toFixed(1) : "—" }),
          el("td", { text: record.finish_reason || "—" }),
          el("td", { className: "scroll-cell", text: record.error || "" }),
        ]
      );
      bindRequestRow(row, record, runId);
      tbody.appendChild(row);
    });
    const table = el("div", { className: "table-wrap" }, [
      el("table", { className: "data-table" }, [thead, tbody]),
    ]);
    const note =
      (requests.length > shown.length
        ? `仅显示前 ${shown.length} 条，共 ${requests.length} 条`
        : `共 ${requests.length} 条请求`) + " · 悬停查看 prompt，点击行查看完整详情";
    container.appendChild(
      el("div", { className: "card" }, [
        el("h2", { text: "请求明细" }),
        el("div", { className: "card-sub", text: note }),
        table,
      ])
    );
  }

  function formatCellInt(value) {
    return isNum(value) ? String(Math.round(value)) : "—";
  }

  async function openDetail(runId) {
    state.currentRunId = runId;
    state.promptCache = new Map();
    state.hoveredRequestRow = null;
    state.requestModalKey = null;
    closeRequestModal();
    showView("detail");
    const title = $("#detail-title");
    title.textContent = runId;
    clear($("#detail-meta"));
    clear($("#detail-tags"));
    clear($("#detail-kpis"));
    clear($("#detail-charts"));
    clear($("#detail-sections"));
    $("#detail-notes").textContent = "加载中…";
    try {
      const run = await api("/api/runs/" + encodeURIComponent(runId));
      const meta = run.meta || {};
      title.textContent = meta.run_id || runId;
      $("#detail-meta").textContent = [
        meta.created_at,
        meta.mode,
        meta.model,
        meta.label,
        meta.git_commit ? `commit ${meta.git_commit}` : null,
        run.repeat_count > 1
          ? `repeat ${run.repeat_index + 1}/${run.repeat_count}`
          : null,
        run.experiment_id ? `exp ${run.experiment_id}` : null,
        run.case_id ? `case ${run.case_id}` : null,
        run.optimization && run.optimization.module
          ? `优化 ${optimizationSummary(run.optimization)}`
          : null,
      ]
        .filter(Boolean)
        .join(" · ");
      clear($("#detail-tags"));
      if (meta.tags && meta.tags.length) $("#detail-tags").appendChild(tagsNode(meta.tags));
      const notes = $("#detail-notes");
      clear(notes);
      if (meta.notes) notes.appendChild(el("div", { text: `备注：${meta.notes}` }));
      const caps = run.capabilities || {};
      if (
        run.source === "legacy_json" ||
        caps.timing !== "full" ||
        (caps.derived_metrics && caps.derived_metrics.length)
      ) {
        const parts = [];
        if (run.source === "legacy_json") parts.push(`来源：${run.source_path || "legacy_json"}`);
        if (caps.timing) parts.push(`timing: ${caps.timing}`);
        if (caps.derived_metrics && caps.derived_metrics.length) {
          parts.push(`推导指标：${caps.derived_metrics.join(", ")}`);
        }
        if (run.logits && run.logits.exists) {
          parts.push(`logits: ${run.logits.path} (${formatBytes(run.logits.size_bytes)})`);
        }
        if (parts.length) notes.appendChild(el("div", { className: "notice", text: parts.join(" · ") }));
      }
      clear($("#detail-kpis"));
      kpisFromRun(run).forEach((tile) => $("#detail-kpis").appendChild(tile));
      renderDetailCharts(run);
      renderDetailSections(run);
    } catch (error) {
      $("#detail-notes").textContent = `加载失败：${error.message}`;
    }
  }

  // ------------------------------------------------------------------ Compare
  function timingLevel(run) {
    const timing = (run.capabilities && run.capabilities.timing) || "full";
    if (timing === "full") return 2;
    if (timing === "decode_only" || timing === "partial") return 1;
    return 0;
  }

  function runsComparable(first, second) {
    if (!first || !second) return false;
    if ((first.model || "") !== (second.model || "")) return false;
    if (
      (first.source || "bench_store") === "bench_store" &&
      (second.source || "bench_store") === "bench_store" &&
      (first.mode || "") !== (second.mode || "")
    ) {
      return false;
    }
    const timingOk = Math.min(timingLevel(first), timingLevel(second)) >= 1;
    const corrOk = Boolean(
      first.capabilities &&
        first.capabilities.correctness &&
        second.capabilities &&
        second.capabilities.correctness
    );
    return timingOk || corrOk;
  }

  function compareOptionLabel(run) {
    const kind = run.artifact_kind || run.mode || "";
    const source = run.source || "bench_store";
    return `${run.created_at || "?"} · ${kind} · ${source} · ${run.label || ""} · ${run.run_id}`;
  }

  function populateCompareSelects(rows) {
    const baseSelect = $("#compare-baseline");
    const candSelect = $("#compare-candidate");
    const prevBase = baseSelect.value;
    const prevCand = candSelect.value;
    const baseOptions = rows.map((run) => ({ value: run.run_id, label: compareOptionLabel(run) }));
    setSelectOptions(baseSelect, baseOptions, true);
    const rowIds = new Set(rows.map((run) => run.run_id));
    if (!prevBase || !rowIds.has(prevBase)) {
      const fallback = rows.length >= 2 ? rows[1] : rows[0];
      baseSelect.value = fallback ? fallback.run_id : "";
    }
    const baselineRun = rows.find((run) => run.run_id === baseSelect.value);
    const candidateRows = rows.filter(
      (run) => run.run_id !== (baselineRun && baselineRun.run_id) && runsComparable(baselineRun, run)
    );
    const candOptions = candidateRows.map((run) => ({
      value: run.run_id,
      label: compareOptionLabel(run),
    }));
    setSelectOptions(candSelect, candOptions, true);
    if (!prevCand || !candOptions.some((option) => option.value === prevCand)) {
      candSelect.value = candOptions.length ? candOptions[0].value : "";
    }
    updateCompareAvailability();
  }

  function currentCompareMode() {
    return state.compareMode || "run";
  }

  function compareExperimentOptionLabel(exp) {
    const opt = exp.optimization && exp.optimization.module
      ? ` · ${exp.optimization.module}${exp.optimization.variant ? "/" + exp.optimization.variant : ""}`
      : "";
    return `${exp.created_at || "?"} · ${exp.label || ""} · ${exp.mode || ""} · ${exp.model || ""}${opt} · ${exp.experiment_id}`;
  }

  function populateExperimentSelects() {
    const baseSelect = $("#compare-baseline-experiment");
    const candSelect = $("#compare-candidate-experiment");
    const prevBase = baseSelect.value;
    const prevCand = candSelect.value;
    const options = state.experiments.map((exp) => ({
      value: exp.experiment_id,
      label: compareExperimentOptionLabel(exp),
    }));
    setSelectOptions(baseSelect, options, true);
    const ids = new Set(options.map((item) => item.value));
    if (!prevBase || !ids.has(prevBase)) {
      const fallback = state.experiments.length >= 2 ? state.experiments[1] : state.experiments[0];
      baseSelect.value = fallback ? fallback.experiment_id : "";
    }
    const candOptions = options.filter((item) => item.value !== baseSelect.value);
    setSelectOptions(candSelect, candOptions, true);
    if (!prevCand || !candOptions.some((item) => item.value === prevCand)) {
      candSelect.value = candOptions.length ? candOptions[0].value : "";
    }
    updateCompareAvailability();
  }

  async function loadExperiments() {
    try {
      const experiments = await api("/api/experiments");
      state.experiments = Array.isArray(experiments) ? experiments : [];
    } catch (error) {
      state.experiments = [];
    }
    populateExperimentSelects();
  }

  function setCompareMode(mode) {
    state.compareMode = mode === "experiment" ? "experiment" : "run";
    const isExp = state.compareMode === "experiment";
    $("#compare-baseline-label").classList.toggle("hidden", isExp);
    $("#compare-candidate-label").classList.toggle("hidden", isExp);
    $("#compare-baseline-experiment-label").classList.toggle("hidden", !isExp);
    $("#compare-candidate-experiment-label").classList.toggle("hidden", !isExp);
    clear($("#compare-result"));
    updateCompareAvailability();
    updateCompareHint();
    if (isExp && state.experiments.length === 0) loadExperiments();
  }

  function updateCompareAvailability() {
    if (currentCompareMode() === "experiment") {
      const base = $("#compare-baseline-experiment").value;
      const cand = $("#compare-candidate-experiment").value;
      $("#compare-run").disabled = !(base && cand && base !== cand);
      return;
    }
    const base = $("#compare-baseline").value;
    const cand = $("#compare-candidate").value;
    $("#compare-run").disabled = !(base && cand);
  }

  function updateCompareHint() {
    const status = $("#compare-status");
    if (currentCompareMode() === "experiment") {
      const total = state.experiments.length;
      if (!total) {
        status.textContent = "暂无实验聚合数据（运行带 experiment_id 的 bench 后会生成）";
      } else if (total < 2) {
        status.textContent = `共有 ${total} 个实验，至少需要 2 个实验才能对比`;
      } else {
        status.textContent = `共有 ${total} 个实验，按 case 自动匹配对比`;
      }
      return;
    }
    const total = state.compareRuns.length;
    const candCount = $("#compare-candidate").options.length;
    if (!total) {
      status.textContent = "没有符合筛选条件的 run";
    } else if (total < 2) {
      status.textContent = `筛选结果 ${total} 条，至少需要 2 条 run 才能对比`;
    } else if (!candCount) {
      status.textContent = `筛选结果 ${total} 条，但当前 baseline 下没有可比较的条目（需同模型且 timing 或输出可对齐）`;
    } else {
      status.textContent = `筛选结果 ${total} 条，可选 ${candCount} 个可比较的 candidate`;
    }
  }

  async function loadCompareRuns() {
    const status = $("#compare-status");
    status.textContent = "加载中…";
    try {
      const filters = collectFilters("compare-");
      const params = new URLSearchParams();
      Object.entries(filters).forEach(([key, value]) => {
        if (value !== undefined && value !== null && value !== "") params.set(key, value);
      });
      const query = params.toString();
      const rows = await api("/api/runs?limit=1000" + (query ? "&" + query : ""));
      state.compareRuns = rows;
      populateCompareSelects(rows);
      updateCompareHint();
      clear($("#compare-result"));
    } catch (error) {
      state.compareRuns = [];
      populateCompareSelects([]);
      status.textContent = `加载失败：${error.message}`;
      clear($("#compare-result"));
    }
  }

  function compareMetricValue(metric, value) {
    if (!isNum(value)) return "—";
    if (metric.name === "failed") return fmtInt(value);
    if (metric.name === "peak_memory_gb") return value.toFixed(2) + " GB";
    if (metric.name.endsWith("_ms")) return value.toFixed(2) + " ms";
    if (metric.name.endsWith("_tok_s")) return value.toFixed(2) + " tok/s";
    if (metric.name.endsWith("_rps")) return value.toFixed(2) + " req/s";
    return value.toFixed(2);
  }

  function prettyLabel(metricName) {
    const map = {
      ttft_p50_ms: "TTFT p50",
      ttft_p99_ms: "TTFT p99",
      itl_p50_ms: "ITL p50",
      itl_p99_ms: "ITL p99",
      tpot_p50_ms: "TPOT p50",
      e2el_p50_ms: "E2EL p50",
      e2el_p99_ms: "E2EL p99",
      output_throughput_tok_s: "输出吞吐",
      total_throughput_tok_s: "总吞吐",
      request_throughput_rps: "请求吞吐",
      steady_state_output_throughput_tok_s: "稳态输出吞吐",
      goodput_request_goodput_rps: "Goodput req/s",
      failed: "失败请求数",
      peak_memory_gb: "峰值显存",
      one_batch_prefill_ms: "One Batch Prefill 中位",
      one_batch_prefill_tokens_per_s: "One Batch Prefill 吞吐",
      one_batch_decode_step_ms: "One Batch Decode 步中位",
      one_batch_decode_tokens_per_s: "One Batch Decode 吞吐",
    };
    return map[metricName] || metricName;
  }

  function metricRowsChart(metrics, filterFn, labels, unit) {
    const selected = metrics.filter(filterFn);
    if (!selected.length) return null;
    const categories = selected.map((metric) => labels[metric.name] || prettyLabel(metric.name));
    const baselineValues = selected.map((metric) => (isNum(metric.baseline) ? metric.baseline : null));
    const candidateValues = selected.map((metric) => (isNum(metric.candidate) ? metric.candidate : null));
    if (!baselineValues.some(isNum) && !candidateValues.some(isNum)) return null;
    return createGroupedBarChart({
      categories,
      series: [
        { name: "baseline", color: SERIES_COLORS[0], values: baselineValues },
        { name: "candidate", color: SERIES_COLORS[1], values: candidateValues },
      ],
      unit: unit || "",
      valueDigits: 2,
      title: "compare",
    });
  }

  function dimensionDiffCard(data) {
    const diff = data.dimension_diff;
    if (!diff) return null;
    const rowsDef = [
      ["模型", "model"],
      ["Label", "label"],
      ["Mode", "mode"],
      ["来源", "source"],
      ["类型", "artifact_kind"],
    ];
    const displayValue = (value) => (value === undefined || value === null || value === "" ? "—" : String(value));
    let diffCount = 0;
    const thead = el(
      "thead",
      {},
      el("tr", {}, ["属性", "Baseline", "Candidate", "状态"].map((c) => el("th", { text: c })))
    );
    const tbody = el(
      "tbody",
      {},
      rowsDef.map(([label, key]) => {
        const item = diff[key] || {};
        const same = item.same !== false;
        if (!same) diffCount += 1;
        return el("tr", {}, [
          el("td", { text: label }),
          el("td", { className: "scroll-cell", text: displayValue(item.baseline) }),
          el("td", { className: "scroll-cell", text: displayValue(item.candidate) }),
          el("td", {}, badge(same ? "✓ 一致" : "≠ 不同", same ? "good" : "critical")),
        ]);
      })
    );
    const children = [
      el("h2", { text: `数据属性差异（${diffCount ? diffCount + " 项不同" : "全部一致"}）` }),
    ];
    if (diffCount) {
      children.push(
        el("div", {
          className: "card-sub",
          text: "上述属性不同时，指标口径或数据集可能不同，差距不一定代表性能变化",
        })
      );
    }
    children.push(
      el("div", { className: "table-wrap" }, [
        el("table", { className: "data-table" }, [thead, tbody]),
      ])
    );
    const caps = data.capabilities || {};
    const baseCaps = caps.baseline || {};
    const candCaps = caps.candidate || {};
    const baseTiming = baseCaps.timing || "full";
    const candTiming = candCaps.timing || "full";
    const derivedText = (capsItem) =>
      capsItem.derived_metrics && capsItem.derived_metrics.length
        ? capsItem.derived_metrics.join(", ")
        : "无";
    const baseDerived = derivedText(baseCaps);
    const candDerived = derivedText(candCaps);
    const notes = [];
    if (baseTiming !== candTiming) notes.push(`timing baseline=${baseTiming} / candidate=${candTiming}`);
    if (baseDerived !== candDerived) {
      notes.push(`推导指标 baseline=${baseDerived} / candidate=${candDerived}`);
    }
    if (notes.length) {
      children.push(
        el("div", {
          className: "notice",
          text: `统计口径差异：${notes.join("；")}（会影响指标可比性）`,
        })
      );
    }
    return el("div", { className: "card", style: { marginBottom: "14px" } }, children);
  }

  function correctnessCard(correctness) {
    if (!correctness || !correctness.comparable) return null;
    const passed =
      correctness.matched === correctness.total &&
      !(correctness.missing_in_baseline || []).length &&
      !(correctness.missing_in_candidate || []).length;
    const children = [
      el("h2", { text: "正确性对比" }),
      el("div", { className: "status-line" }, [
        badge(passed ? "✓ 一致" : "✕ 存在差异", passed ? "good" : "critical"),
        " ",
        `token 级匹配 ${correctness.matched} / ${correctness.total} 个 case`,
      ]),
    ];
    if ((correctness.mismatches || []).length) {
      const thead = el(
        "thead",
        {},
        el(
          "tr",
          {},
          ["Case ID", "首个不同位置", "baseline 长度", "candidate 长度"].map((c) =>
            el("th", { text: c })
          )
        )
      );
      const tbody = el(
        "tbody",
        {},
        correctness.mismatches.map((item) =>
          el("tr", {}, [
            el("td", { text: item.id }),
            el("td", { text: item.first_diff }),
            el("td", { text: item.baseline_len }),
            el("td", { text: item.candidate_len }),
          ])
        )
      );
      children.push(
        el("div", { className: "table-wrap" }, [
          el("table", { className: "data-table" }, [thead, tbody]),
        ])
      );
    }
    const missingBase = correctness.missing_in_baseline || [];
    const missingCand = correctness.missing_in_candidate || [];
    if (missingBase.length || missingCand.length) {
      const parts = [];
      if (missingBase.length) parts.push(`baseline 缺少 case：${missingBase.join(", ")}`);
      if (missingCand.length) parts.push(`candidate 缺少 case：${missingCand.join(", ")}`);
      children.push(el("div", { className: "card-sub", text: parts.join("；") }));
    }
    return el("div", { className: "card", style: { marginBottom: "14px" } }, children);
  }

  function formatComponentValue(value) {
    if (value === undefined || value === null || value === "") return "—";
    if (typeof value === "boolean") return value ? "是" : "否";
    if (typeof value === "object") return JSON.stringify(value);
    return String(value);
  }

  function componentDiffCard(data) {
    const groups = data.component_diff || [];
    let diffCount = 0;
    groups.forEach((group) => {
      (group.items || []).forEach((item) => {
        if (item.same === false) diffCount += 1;
      });
    });
    const children = [
      el("h2", {
        text: `引擎组件配置差异（${diffCount ? diffCount + " 项不同" : "全部一致"}）`,
      }),
    ];
    if (diffCount) {
      children.push(
        el("div", {
          className: "card-sub",
          text: "组件或工作负载不同可能导致指标口径/场景不一致，请结合公平性提示判断差距来源",
        })
      );
    }
    groups.forEach((group) => {
      const groupDiffs = (group.items || []).filter((item) => item.same === false).length;
      const thead = el(
        "thead",
        {},
        el("tr", {}, ["属性", "Baseline", "Candidate", "状态"].map((c) => el("th", { text: c })))
      );
      const tbody = el(
        "tbody",
        {},
        (group.items || []).map((item) =>
          el("tr", {}, [
            el("td", { text: item.label }),
            el("td", { className: "scroll-cell", text: formatComponentValue(item.baseline) }),
            el("td", { className: "scroll-cell", text: formatComponentValue(item.candidate) }),
            el("td", {}, badge(item.same === false ? "≠ 不同" : "✓ 一致", item.same === false ? "critical" : "good")),
          ])
        )
      );
      children.push(
        el("div", { style: { marginTop: "10px" } }, [
          el("h3", {
            text: `${group.label}${groupDiffs ? `（${groupDiffs} 项不同）` : ""}`,
          }),
          el("div", { className: "table-wrap" }, [
            el("table", { className: "data-table" }, [thead, tbody]),
          ]),
        ])
      );
    });
    const caps = data.capabilities || {};
    const baseCaps = caps.baseline || {};
    const candCaps = caps.candidate || {};
    const baseTiming = baseCaps.timing || "full";
    const candTiming = candCaps.timing || "full";
    const derivedText = (capsItem) =>
      capsItem.derived_metrics && capsItem.derived_metrics.length
        ? capsItem.derived_metrics.join(", ")
        : "无";
    const notes = [];
    if (baseTiming !== candTiming) notes.push(`timing baseline=${baseTiming} / candidate=${candTiming}`);
    if (derivedText(baseCaps) !== derivedText(candCaps)) {
      notes.push(
        `推导指标 baseline=${derivedText(baseCaps)} / candidate=${derivedText(candCaps)}`
      );
    }
    if (notes.length) {
      children.push(
        el("div", {
          className: "notice",
          text: `统计口径差异：${notes.join("；")}（会影响指标可比性）`,
        })
      );
    }
    return el("div", { className: "card", style: { marginBottom: "14px" } }, children);
  }

  function renderCompare(data, containerNode) {
    const container = containerNode || $("#compare-result");
    clear(container);
    const passed = Boolean(data.passed);
    const comparisonMode = data.comparison_mode || "performance";
    const modeLabel =
      comparisonMode === "correctness_only"
        ? "仅正确性"
        : comparisonMode === "performance+correctness"
          ? "性能 + 正确性"
          : comparisonMode === "performance"
            ? "性能"
            : "无可比指标";
    const verdict = el("div", { className: "verdict " + (passed ? "pass" : "fail") }, [
      el("span", {
        className: "verdict-status",
        text: passed ? "✓ PASS" : "✕ FAIL",
      }),
      el("span", {
        text: `${data.candidate_run_id} vs ${data.baseline_run_id}`,
      }),
      badge(modeLabel, "info"),
    ]);
    if (!data.compatible) {
      verdict.appendChild(badge("不兼容", "critical"));
    }
    (data.regressions || []).forEach((name) => {
      verdict.appendChild(badge(`▲ 回归: ${prettyLabel(name)}`, "critical"));
    });
    container.appendChild(verdict);

    if (data.incompatibilities && data.incompatibilities.length) {
      container.appendChild(
        el("div", { className: "error-box", text: "不兼容原因：" + data.incompatibilities.join("；") })
      );
    }

    const metaLine = el("div", { className: "muted status-line", text: [
      data.baseline_meta ? `baseline ${data.baseline_meta.created_at} · ${data.baseline_meta.model}` : "",
      data.candidate_meta ? `candidate ${data.candidate_meta.created_at} · ${data.candidate_meta.model}` : "",
      `阈值：延迟 ${(data.thresholds?.latency_pct ?? 0) * 100}% / 吞吐 ${(data.thresholds?.throughput_pct ?? 0) * 100}%`,
      data.baseline_repeats > 1 || data.candidate_repeats > 1
        ? `repeats: ${data.baseline_repeats ?? 1} vs ${data.candidate_repeats ?? 1}`
        : "",
    ].filter(Boolean).join(" · ") });
    container.appendChild(metaLine);

    if (data.fairness_warning) {
      container.appendChild(
        el("div", { className: "notice warning", text: `⚠ 公平性提示：${data.fairness_warning}` })
      );
    }
    const dimensionNode = data.component_diff
      ? componentDiffCard(data)
      : dimensionDiffCard(data);
    if (dimensionNode) container.appendChild(dimensionNode);

    const correctnessNode = correctnessCard(data.correctness);
    if (correctnessNode) container.appendChild(correctnessNode);

    const timingComparable = data.timing_comparable !== false;
    const metrics = data.metrics || [];
    const latencyLabels = {
      ttft_p50_ms: "TTFT p50",
      ttft_p99_ms: "TTFT p99",
      itl_p50_ms: "ITL p50",
      itl_p99_ms: "ITL p99",
      tpot_p50_ms: "TPOT p50",
      e2el_p50_ms: "E2EL p50",
      e2el_p99_ms: "E2EL p99",
    };
    const throughputLabels = {
      output_throughput_tok_s: "输出吞吐",
      total_throughput_tok_s: "总吞吐",
      steady_state_output_throughput_tok_s: "稳态输出吞吐",
    };
    const latencyChart = metricRowsChart(
      metrics,
      (metric) => metric.name.endsWith("_ms"),
      latencyLabels,
      "ms"
    );
    const throughputChart = metricRowsChart(
      metrics,
      (metric) => Object.prototype.hasOwnProperty.call(throughputLabels, metric.name),
      throughputLabels,
      "tok/s"
    );
    if (!timingComparable) {
      container.appendChild(
        el("div", { className: "card", style: { marginBottom: "14px" } }, [
          el("h2", { text: "时延 / 吞吐对比" }),
          el("div", { className: "card-sub", text: "至少一方缺少 timing 数据，跳过性能指标对比，仅展示正确性结果" }),
        ])
      );
    } else if (latencyChart || throughputChart) {
      const grid = el("div", { className: "compare-grid" });
      if (latencyChart) {
        grid.appendChild(chartCard("延迟对比 (ms)", "baseline vs candidate", latencyChart));
      }
      if (throughputChart) {
        grid.appendChild(chartCard("吞吐对比 (tok/s)", "baseline vs candidate", throughputChart));
      }
      container.appendChild(grid);
    }

    if (timingComparable) {
    const tableHead = el(
      "thead",
      {},
      el("tr", {}, ["指标", "Baseline", "Candidate", "Delta", "Delta %", "状态"].map((column) =>
        el("th", { text: column })
      ))
    );
    const tableBody = el(
      "tbody",
      {},
      metrics.map((metric) => {
        let statusNode;
        if (metric.kind === "info") statusNode = badge("信息", "info");
        else if (metric.regressed) statusNode = badge("▲ 回归", "critical");
        else statusNode = badge("✓ 正常", "good");
        return el("tr", {}, [
          el("td", { text: prettyLabel(metric.name) }),
          el("td", { text: compareMetricValue(metric, metric.baseline) }),
          el("td", { text: compareMetricValue(metric, metric.candidate) }),
          el("td", { text: compareMetricValue(metric, metric.delta) }),
          el("td", { text: fmtDeltaPct(metric.delta_pct) }),
          el("td", {}, statusNode),
        ]);
      })
    );
    container.appendChild(
      el("div", { className: "card" }, [
        el("h2", { text: "指标对比" }),
        el("div", { className: "table-wrap" }, [
          el("table", { className: "data-table" }, [tableHead, tableBody]),
        ]),
      ])
    );
    }

    const diffKeys = Object.keys(data.config_diff || {}).sort();
    if (diffKeys.length) {
      const diffHead = el(
        "thead",
        {},
        el("tr", {}, ["配置项", "Baseline", "Candidate"].map((c) => el("th", { text: c })))
      );
      const diffBody = el(
        "tbody",
        {},
        diffKeys.map((key) =>
          el("tr", {}, [
            el("td", { text: key }),
            el("td", {
              text: JSON.stringify(data.config_diff[key].baseline),
              className: "scroll-cell",
            }),
            el("td", {
              text: JSON.stringify(data.config_diff[key].candidate),
              className: "scroll-cell",
            }),
          ])
        )
      );
      container.appendChild(
        el("div", { className: "card", style: { marginTop: "14px" } }, [
          el("h2", { text: "配置差异" }),
          el("div", { className: "table-wrap" }, [
            el("table", { className: "data-table" }, [diffHead, diffBody]),
          ]),
        ])
      );
    }

    if (data.baseline_correctness || data.candidate_correctness) {
      container.appendChild(
        el("div", { className: "compare-grid", style: { marginTop: "14px" } }, [
          el("div", { className: "card" }, [
            el("h2", { text: "Baseline 正确性" }),
            el("pre", {
              className: "json-block",
              text: JSON.stringify(data.baseline_correctness || null, null, 2),
            }),
          ]),
          el("div", { className: "card" }, [
            el("h2", { text: "Candidate 正确性" }),
            el("pre", {
              className: "json-block",
              text: JSON.stringify(data.candidate_correctness || null, null, 2),
            }),
          ]),
        ])
      );
    }
  }

  function experimentCaseStatus(caseItem) {
    return caseItem.passed ? badge("✓ PASS", "good") : badge("✕ FAIL", "critical");
  }

  function renderExperimentCompare(data) {
    const container = $("#compare-result");
    clear(container);
    const passed = Boolean(data.passed);
    const verdict = el("div", { className: "verdict " + (passed ? "pass" : "fail") }, [
      el("span", { className: "verdict-status", text: passed ? "✓ PASS" : "✕ FAIL" }),
      el("span", {
        text: `${data.candidate_experiment_id} vs ${data.baseline_experiment_id}`,
      }),
      badge("实验聚合对比", "info"),
      badge(`${(data.matched_cases || []).length} 个匹配 case`, "info"),
    ]);
    container.appendChild(verdict);
    const metaLine = el("div", {
      className: "muted status-line",
      text: `阈值：延迟 ${(data.thresholds?.latency_pct ?? 0) * 100}% / 吞吐 ${(data.thresholds?.throughput_pct ?? 0) * 100}% · 每个 case 使用重复实验的中位数 summary 对比`,
    });
    container.appendChild(metaLine);
    if ((data.missing_in_baseline || []).length) {
      container.appendChild(
        el("div", {
          className: "notice warning",
          text: `baseline 缺少 case：${data.missing_in_baseline.join(", ")}`,
        })
      );
    }
    if ((data.missing_in_candidate || []).length) {
      container.appendChild(
        el("div", {
          className: "notice warning",
          text: `candidate 缺少 case：${data.missing_in_candidate.join(", ")}`,
        })
      );
    }
    const thead = el(
      "thead",
      {},
      el(
        "tr",
        {},
        ["Case ID", "Repeats", "状态", "回归项", "提示", "操作"].map((c) =>
          el("th", { text: c })
        )
      )
    );
    const tbody = el("tbody");
    (data.matched_cases || []).forEach((caseItem) => {
      const compareData = caseItem.compare || {};
      const regressions = compareData.regressions || [];
      const notes = [];
      (caseItem.fairness_warnings || []).forEach((item) => notes.push(`公平性: ${item}`));
      (caseItem.variance_warnings || []).forEach((item) => notes.push(`方差: ${item}`));
      const runLinksNode = (label, runIds) => {
        const node = el("div", { className: "muted" });
        node.appendChild(document.createTextNode(`${label}: `));
        (runIds || []).forEach((runId, index) => {
          if (index > 0) node.appendChild(document.createTextNode(", "));
          node.appendChild(
            el("a", {
              className: "run-link",
              href: "#",
              text: runId,
              onClick: (event) => {
                event.preventDefault();
                openDetail(runId);
              },
            })
          );
        });
        if (!(runIds || []).length) node.appendChild(document.createTextNode("—"));
        return node;
      };
      const detailRow = el("tr", { className: "hidden" }, [
        el(
          "td",
          { colSpan: 6 },
          [
            runLinksNode("baseline runs", caseItem.baseline_run_ids),
            runLinksNode("candidate runs", caseItem.candidate_run_ids),
          ]
        ),
      ]);
      let expanded = false;
      const detailContainer = el("div");
      detailRow.firstChild.appendChild(detailContainer);
      const toggleBtn = el("button", {
        className: "btn ghost",
        type: "button",
        text: "展开",
        onClick: () => {
          expanded = !expanded;
          detailRow.classList.toggle("hidden", !expanded);
          toggleBtn.textContent = expanded ? "收起" : "展开";
          if (expanded && detailContainer.childNodes.length === 0) {
            const compareNode = el("div");
            detailContainer.appendChild(compareNode);
            renderCompare(compareData, compareNode);
          }
        },
      });
      const tr = el("tr", {}, [
        el("td", { className: "run-id", text: caseItem.case_id }),
        el("td", { text: `${caseItem.baseline_repeat_count} vs ${caseItem.candidate_repeat_count}` }),
        el("td", {}, experimentCaseStatus(caseItem)),
        el("td", { text: regressions.length ? regressions.join(", ") : "—" }),
        el("td", { className: "scroll-cell", text: notes.length ? notes.join("；") : "—" }),
        el("td", {}, toggleBtn),
      ]);
      tbody.appendChild(tr);
      tbody.appendChild(detailRow);
    });
    container.appendChild(
      el("div", { className: "card" }, [
        el("h2", { text: "实验 Case 对比" }),
        el("div", { className: "table-wrap" }, [
          el("table", { className: "data-table" }, [thead, tbody]),
        ]),
      ])
    );
  }

  async function runCompare() {
    const statusEl = $("#compare-status");
    const latencyPct = Number($("#compare-latency").value || 10);
    const throughputPct = Number($("#compare-throughput").value || 10);
    const params = new URLSearchParams({
      latency_threshold: String(latencyPct / 100),
      throughput_threshold: String(throughputPct / 100),
    });
    if (currentCompareMode() === "experiment") {
      const baseExp = $("#compare-baseline-experiment").value;
      const candExp = $("#compare-candidate-experiment").value;
      if (!baseExp || !candExp) {
        statusEl.textContent = "请选择 baseline 与 candidate 实验";
        return;
      }
      params.set("baseline_experiment", baseExp);
      params.set("candidate_experiment", candExp);
      statusEl.textContent = "实验对比中…";
      try {
        const data = await api("/api/compare_experiments?" + params.toString());
        statusEl.textContent = data.passed ? "实验对比完成：PASS" : "实验对比完成：FAIL";
        renderExperimentCompare(data);
      } catch (error) {
        statusEl.textContent = `实验对比失败：${error.message}`;
        clear($("#compare-result"));
        $("#compare-result").appendChild(
          el("div", { className: "error-box", text: String(error.message) })
        );
      }
      return;
    }
    const baseline = $("#compare-baseline").value;
    const candidate = $("#compare-candidate").value;
    if (!baseline || !candidate) {
      statusEl.textContent = "请选择 baseline 与 candidate";
      return;
    }
    params.set("baseline", baseline);
    params.set("candidate", candidate);
    statusEl.textContent = "对比中…";
    try {
      const data = await api("/api/compare?" + params.toString());
      statusEl.textContent = data.passed ? "对比完成：PASS" : "对比完成：FAIL";
      renderCompare(data);
    } catch (error) {
      statusEl.textContent = `对比失败：${error.message}`;
      clear($("#compare-result"));
      $("#compare-result").appendChild(
        el("div", { className: "error-box", text: String(error.message) })
      );
    }
  }

  // ------------------------------------------------------------------ 视图与主题
  function resetRunSelection() {
    state.selectedRunIds = [];
    updateSelectionControls();
  }

  function showView(view) {
    const previousView = state.currentView;
    const views = { runs: $("#view-runs"), detail: $("#view-detail"), compare: $("#view-compare") };
    Object.entries(views).forEach(([name, node]) => {
      node.classList.toggle("hidden", name !== view);
    });
    $("#tab-runs").classList.toggle("active", view === "runs" || view === "detail");
    $("#tab-compare").classList.toggle("active", view === "compare");
    if (view === "runs" && previousView === "compare") {
      resetRunSelection();
    }
    if (view !== "detail") {
      hideTooltip();
      state.hoveredRequestRow = null;
      closeRequestModal();
    }
    state.currentView = view;
    if (view === "compare") {
      if (state.compareRuns.length === 0) loadCompareRuns();
      if (state.experiments.length === 0) loadExperiments();
    }
  }

  function currentTheme() {
    const explicit = document.documentElement.dataset.theme;
    if (explicit === "dark" || explicit === "light") return explicit;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
      ? "dark"
      : "light";
  }

  function updateThemeButton() {
    const button = $("#theme-toggle");
    button.textContent = currentTheme() === "dark" ? "浅色" : "深色";
    button.title = currentTheme() === "dark" ? "切换到浅色主题" : "切换到深色主题";
  }

  function initTheme() {
    const saved = window.localStorage ? window.localStorage.getItem("bench-console-theme") : null;
    if (saved === "dark" || saved === "light") {
      document.documentElement.dataset.theme = saved;
    }
    updateThemeButton();
  }

  function toggleTheme() {
    const next = currentTheme() === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try {
      window.localStorage.setItem("bench-console-theme", next);
    } catch (_err) {
      // ignore storage errors
    }
    updateThemeButton();
  }

  function bindEvents() {
    $("#tab-runs").addEventListener("click", () => showView("runs"));
    $("#tab-compare").addEventListener("click", () => showView("compare"));
    $("#back-to-runs").addEventListener("click", () => showView("runs"));
    $("#refresh-btn").addEventListener("click", refreshAll);
    $("#apply-filters").addEventListener("click", applyFilters);
    $("#clear-filters").addEventListener("click", () => {
      clearFilterControls("");
      applyFilters();
    });
    $("#runs-prev").addEventListener("click", () => {
      if (state.runsPage <= 1) return;
      state.runsPage -= 1;
      loadRunsPage();
    });
    $("#runs-next").addEventListener("click", () => {
      const totalPages = Math.max(1, Math.ceil(state.runsTotal / state.runsPageSize));
      if (state.runsPage >= totalPages) return;
      state.runsPage += 1;
      loadRunsPage();
    });
    $("#runs-page-size").addEventListener("change", (event) => {
      state.runsPageSize = Number(event.target.value) || 20;
      state.runsPage = 1;
      loadRunsPage();
    });
    $("#runs-compare-selected").addEventListener("click", compareSelectedRuns);
    bindFilterEvents("", applyFilters);
    $("#compare-apply-filters").addEventListener("click", loadCompareRuns);
    $("#compare-clear-filters").addEventListener("click", () => {
      clearFilterControls("compare-");
      loadCompareRuns();
    });
    bindFilterEvents("compare-", loadCompareRuns);
    $("#compare-mode").addEventListener("change", (event) => {
      setCompareMode(event.target.value);
    });
    $("#compare-baseline").addEventListener("change", () => {
      populateCompareSelects(state.compareRuns);
      updateCompareHint();
      clear($("#compare-result"));
    });
    $("#compare-candidate").addEventListener("change", updateCompareAvailability);
    $("#compare-baseline-experiment").addEventListener("change", () => {
      populateExperimentSelects();
      updateCompareHint();
      clear($("#compare-result"));
    });
    $("#compare-candidate-experiment").addEventListener("change", updateCompareAvailability);
    $("#compare-swap").addEventListener("click", () => {
      if (currentCompareMode() === "experiment") {
        const baseExp = $("#compare-baseline-experiment");
        const candExp = $("#compare-candidate-experiment");
        if (!baseExp.value || !candExp.value) return;
        const temp = baseExp.value;
        baseExp.value = candExp.value;
        populateExperimentSelects();
        candExp.value = temp;
        if (!candExp.value) {
          const first = $("#compare-candidate-experiment option");
          candExp.value = first ? first.value : "";
        }
        updateCompareAvailability();
        updateCompareHint();
        clear($("#compare-result"));
        return;
      }
      const base = $("#compare-baseline");
      const cand = $("#compare-candidate");
      if (!base.value || !cand.value) return;
      const temp = base.value;
      base.value = cand.value;
      populateCompareSelects(state.compareRuns);
      // 保留交换后的 candidate（若仍兼容）
      cand.value = temp;
      if (!cand.value) {
        const first = $("#compare-candidate option");
        cand.value = first ? first.value : "";
      }
      updateCompareAvailability();
      updateCompareHint();
      clear($("#compare-result"));
    });
    $("#compare-run").addEventListener("click", runCompare);
    $("#theme-toggle").addEventListener("click", toggleTheme);
    $("#request-modal-close").addEventListener("click", closeRequestModal);
    $("#request-modal-backdrop").addEventListener("click", closeRequestModal);
    document.addEventListener("keydown", (event) => {
      if (event.key !== "Escape") return;
      const modal = $("#request-modal");
      if (modal && !modal.classList.contains("hidden")) closeRequestModal();
    });
  }

  function init() {
    initTheme();
    bindEvents();
    showView("runs");
    refreshAll();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
