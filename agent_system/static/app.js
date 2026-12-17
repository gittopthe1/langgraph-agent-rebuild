(() => {
  "use strict";

  const $ = (selector) => document.querySelector(selector);
  const messagesEl = $("#messages");
  const queryEl = $("#query");
  const sendBtn = $("#send-btn");
  const threadEl = $("#thread-id");
  const runStatusEl = $("#run-status");
  const inspectorBody = $("#inspector-body");
  const historyList = $("#history-list");
  const apiKeyEl = $("#api-key");

  const STATUS_LABELS = {
    answered: "已回答",
    uncertain: "信息不足",
    aborted: "已终止",
    clarification_needed: "需要补充",
    approval_required: "等待确认",
  };
  const STATUS_HINTS = {
    answered: "ok",
    uncertain: "warn",
    aborted: "bad",
    clarification_needed: "warn",
    approval_required: "warn",
  };

  let threadId = newThreadId();
  let currentQuery = "";
  let busy = false;
  let currentRunData = null;
  let activeTab = "overview";
  let progressSteps = [];
  let progressTimer = null;

  const NODE_LABELS = {
    plan: "规划",
    tool: "执行工具",
    reflect: "修正重试",
    finalize: "汇总回答",
    abort: "终止",
    clarify: "追问",
  };

  function newThreadId() {
    if (window.crypto && crypto.randomUUID) {
      return crypto.randomUUID().replace(/-/g, "").slice(0, 16);
    }
    return Math.random().toString(36).slice(2, 18);
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function setThread(id) {
    threadId = id;
    threadEl.textContent = id;
  }

  function setBusy(value) {
    busy = value;
    sendBtn.disabled = value;
    queryEl.disabled = value;
  }

  function statusBadge(status, prefix = "") {
    const s = status || "idle";
    return `<span class="badge badge-${escapeHtml(s)}">${escapeHtml(prefix + (STATUS_LABELS[s] || s))}</span>`;
  }

  function kindLabel(kind) {
    return { knowledge: "知识库", document: "文档解析", tool: "工具结果" }[kind] || "证据";
  }

  function sourceLabel(item) {
    if (item.kind === "tool") return item.tool || "工具";
    return item.source || "未知来源";
  }

  function evidenceHref(data, index) {
    const id = data.thread_id || threadId;
    return `/evidence?thread_id=${encodeURIComponent(id)}&index=${index}`;
  }

  function citationLine(item) {
    if (item.char_start != null && item.char_end != null) {
      return `${sourceLabel(item)} · 字符 ${item.char_start}–${item.char_end}`;
    }
    return `${sourceLabel(item)} · ${kindLabel(item.kind)}`;
  }

  function chainStatusLabel(status) {
    return {
      success: "成功",
      error: "失败",
      answered: "已回答",
      uncertain: "信息不足",
      aborted: "已终止",
      clarification_needed: "需要补充",
      approval_required: "等待确认",
      skipped: "跳过",
    }[status] || status || "";
  }

  function formatMs(value) {
    const ms = Number(value || 0);
    if (!ms) return "0 ms";
    return ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${ms.toFixed(1)} ms`;
  }

  function prettyJson(value) {
    let parsed = value;
    if (typeof value === "string") {
      try {
        parsed = JSON.parse(value);
      } catch (_) {
        return value;
      }
    }
    try {
      return JSON.stringify(parsed ?? null, null, 2);
    } catch (_) {
      return String(value);
    }
  }

  function showToast(message) {
    const old = document.querySelector(".error-toast");
    if (old) old.remove();
    const toast = document.createElement("div");
    toast.className = "error-toast";
    toast.textContent = message;
    document.body.appendChild(toast);
    setTimeout(() => toast.remove(), 6000);
  }

  function apiHeaders() {
    const headers = { "Content-Type": "application/json" };
    const key = localStorage.getItem("agent_api_key") || "";
    if (key) headers["X-API-Key"] = key;
    return headers;
  }

  async function api(path, options = {}) {
    const response = await fetch(path, { ...options, headers: { ...apiHeaders(), ...(options.headers || {}) } });
    if (response.status === 401) {
      throw new Error("API Key 无效：请在左侧连接设置中填写正确的 X-API-Key。");
    }
    if (!response.ok) {
      let detail = `HTTP ${response.status}`;
      try {
        const body = await response.json();
        if (body.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      } catch (_) { /* ignore */ }
      throw new Error(detail);
    }
    return response.json();
  }

  function clearEmptyState() {
    const empty = $("#empty-state");
    if (empty) empty.remove();
  }

  function addUserMessage(text) {
    clearEmptyState();
    const row = document.createElement("div");
    row.className = "msg user";
    row.innerHTML = `
      <div class="avatar">你</div>
      <div class="bubble-wrap"><div class="bubble">${escapeHtml(text)}</div></div>
    `;
    messagesEl.appendChild(row);
    scrollToBottom();
  }

  function addNote(text) {
    const row = document.createElement("div");
    row.className = "msg assistant";
    row.innerHTML = `
      <div class="avatar">·</div>
      <div class="bubble-wrap"><div class="meta">${escapeHtml(text)}</div></div>
    `;
    messagesEl.appendChild(row);
    scrollToBottom();
  }

  function addTyping() {
    clearEmptyState();
    const row = document.createElement("div");
    row.className = "msg assistant";
    row.id = "typing-row";
    row.innerHTML = `
      <div class="avatar">AI</div>
      <div class="bubble-wrap">
        <div class="bubble"><span class="typing"><i></i><i></i><i></i></span></div>
        <div class="meta-row"><span class="meta" id="typing-elapsed">规划与执行中</span></div>
        <div class="progress-steps" id="progress-steps"></div>
      </div>
    `;
    messagesEl.appendChild(row);
    progressSteps = [];
    const startedAt = Date.now();
    progressTimer = setInterval(() => {
      const el = $("#typing-elapsed");
      if (el) el.textContent = `规划与执行中 · ${((Date.now() - startedAt) / 1000).toFixed(1)}s`;
    }, 200);
    scrollToBottom();
    return row;
  }

  function removeTyping() {
    if (progressTimer) {
      clearInterval(progressTimer);
      progressTimer = null;
    }
    const row = $("#typing-row");
    if (row) row.remove();
  }

  function stepText(event) {
    const label = NODE_LABELS[event.node] || event.node;
    if (event.phase === "start") return `${label}…`;
    const ms = event.latency_ms != null ? ` ${Number(event.latency_ms).toFixed(0)}ms` : "";
    if (event.node === "tool" && Array.isArray(event.tools)) {
      const names = event.tools.map((tool) => `${tool.tool}${tool.status === "error" ? "✗" : "✓"}`).join("、");
      return `${label}：${names || "无"}${ms}`;
    }
    if (event.node === "plan" && Array.isArray(event.plan) && event.plan.length) {
      return `${label}：${event.plan.join(" → ")}${ms}`;
    }
    return `${label} ✓${ms}`;
  }

  function renderProgress(event) {
    const container = $("#progress-steps");
    if (!container) return;
    const index = progressSteps.findIndex((step) => step.key === `${event.node}:${event.phase}`);
    const step = {
      key: `${event.node}:${event.phase}`,
      node: event.node,
      phase: event.phase,
      text: stepText(event),
    };
    if (index >= 0) progressSteps[index] = step;
    else progressSteps.push(step);
    container.innerHTML = progressSteps.map((item) => `
      <div class="progress-step ${item.phase === "start" ? "running" : "done"}">
        <span class="progress-dot"></span><span>${escapeHtml(item.text)}</span>
      </div>`).join("");
    scrollToBottom();
  }

  async function streamRun(body) {
    const response = await fetch("/run/stream", {
      method: "POST",
      headers: apiHeaders(),
      body: JSON.stringify(body),
    });
    if (response.status === 401) {
      throw new Error("API Key 无效：请在左侧连接设置中填写正确的 X-API-Key。");
    }
    if (!response.ok || !response.body) {
      let detail = `HTTP ${response.status}`;
      try {
        const payload = await response.json();
        if (payload.detail) detail = typeof payload.detail === "string" ? payload.detail : JSON.stringify(payload.detail);
      } catch (_) { /* ignore */ }
      // 请求在执行前就被拒绝（404/405/415 等）：可以安全退回同步接口重试一次。
      // 其它失败发生在执行过程中，重试会造成任务重复执行，直接报错。
      const error = new Error(detail);
      error.streamUnavailable = response.status === 404 || response.status === 405 || response.status === 415;
      throw error;
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let result = null;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let index;
      while ((index = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, index).trim();
        buffer = buffer.slice(index + 1);
        if (!line) continue;
        let event;
        try {
          event = JSON.parse(line);
        } catch (_) {
          continue;
        }
        if (event.node === "__ping__") continue;
        if (event.node === "__error__") throw new Error(event.detail || "任务执行失败");
        if (event.node === "__end__") result = event.result;
        else renderProgress(event);
      }
    }
    if (!result) throw new Error("连接中断，未收到完整结果");
    return result;
  }

  function scrollToBottom() {
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function addAssistantMessage(data) {
    clearEmptyState();
    const status = data.status || "uncertain";
    const row = document.createElement("div");
    row.className = "msg assistant";

    const meta = [];
    meta.push(`<span class="meta ${STATUS_HINTS[status] || ""}">${escapeHtml(STATUS_LABELS[status] || status)}</span>`);
    if (data.approval_required) {
      meta.push('<span class="meta warn">待批准执行</span>');
    } else if (typeof data.grounding_score === "number") {
      meta.push(`<span class="meta ${data.grounding_score >= 0.5 ? "ok" : "warn"}">证据支撑 ${Math.round(data.grounding_score * 100)}%</span>`);
    }
    meta.push(`<span class="meta">证据 ${data.evidence_count ?? 0} 条</span>`);
    meta.push(`<span class="meta">工具轮次 ${data.tool_rounds ?? 0}</span>`);
    if (data.finish_reason) meta.push(`<span class="meta">${escapeHtml(data.finish_reason)}</span>`);

    const evidence = data.evidence || [];
    const evidenceStrip = evidence.length
      ? `<div class="evidence-strip">
           <span class="evidence-label">证据</span>
           ${evidence.slice(0, 3).map((item, index) => `
             <a class="evidence-chip" href="${evidenceHref(data, index)}" target="_blank" rel="noopener"
                title="${escapeHtml(citationLine(item))}">
               <b>${escapeHtml(sourceLabel(item))}</b>
               <span>${escapeHtml(String(item.text || "").replace(/\s+/g, " ").slice(0, 64))}</span>
             </a>`).join("")}
           <span class="evidence-more">共 ${evidence.length} 条</span>
         </div>`
      : "";

    const actions = `
      <div class="answer-actions">
        <button class="link-btn" type="button" data-copy-answer>复制回答</button>
        ${evidence.length ? `<a class="link-btn" href="${evidenceHref(data, 0)}" target="_blank" rel="noopener">打开证据页</a>` : ""}
      </div>`;

    const approval = data.approval_required
      ? `<div class="approval-card">
           <h4>高风险工具需要人工确认</h4>
           <div class="tool-line">${escapeHtml(
             (data.pending_approval || []).map((call) => call.tool).filter(Boolean).join("、") || "未知工具"
           )}</div>
           <p class="muted tiny" style="margin:0">批准后从工具节点继续，不会重新规划；拒绝则终止本次任务。</p>
           <div class="approval-actions">
             <button class="primary-btn" data-approve="1">批准并继续</button>
             <button class="danger-btn" data-reject="1">拒绝</button>
           </div>
         </div>`
      : "";

    row.innerHTML = `
      <div class="avatar">AI</div>
      <div class="bubble-wrap">
        <div class="bubble ${escapeHtml(status)}">${escapeHtml(data.answer || "（空回答）")}</div>
        <div class="meta-row">${meta.join("")}</div>
        ${actions}
        ${evidenceStrip}
        ${approval}
      </div>
    `;
    messagesEl.appendChild(row);

    const approveBtn = row.querySelector("[data-approve]");
    const rejectBtn = row.querySelector("[data-reject]");
    if (approveBtn) {
      const tools = [...new Set((data.pending_approval || []).map((call) => call.tool).filter(Boolean))];
      approveBtn.addEventListener("click", () => {
        approveBtn.disabled = true;
        if (rejectBtn) rejectBtn.disabled = true;
        addNote(`已批准执行：${tools.join("、") || "全部待确认工具"}`);
        runTask(currentQuery, tools);
      });
    }
    if (rejectBtn) {
      rejectBtn.addEventListener("click", () => {
        if (approveBtn) approveBtn.disabled = true;
        rejectBtn.disabled = true;
        addNote("已拒绝执行高风险工具，任务终止。");
        runTask(currentQuery, []);
      });
    }

    const copyBtn = row.querySelector("[data-copy-answer]");
    if (copyBtn) {
      copyBtn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(data.answer || "");
          copyBtn.textContent = "已复制 ✓";
          setTimeout(() => { copyBtn.textContent = "复制回答"; }, 1500);
        } catch (_) {
          showToast("浏览器不允许剪贴板访问，请手动选择文本。");
        }
      });
    }
    scrollToBottom();
  }

  function renderInspector(data) {
    currentRunData = data;
    const status = data.status || "uncertain";
    runStatusEl.textContent = STATUS_LABELS[status] || status;
    runStatusEl.className = `badge badge-${status}`;
    renderInspectorTab();
  }

  function renderInspectorTab() {
    const data = currentRunData;
    if (!data) {
      inspectorBody.innerHTML = '<div class="empty-detail"><p>运行后这里会展示计划、工具轨迹、证据与句子支撑率。</p></div>';
      return;
    }
    const status = data.status || "uncertain";
    const grounding = typeof data.grounding_score === "number" ? data.grounding_score : 0;
    const groundingLabel = data.approval_required ? "待执行" : `${Math.round(grounding * 100)}%`;
    const groundingWidth = data.approval_required ? 0 : Math.max(0, Math.min(100, grounding * 100));
    const retries = data.retry_counts && Object.keys(data.retry_counts).length
      ? Object.entries(data.retry_counts).map(([k, v]) => `${k}×${v}`).join("、")
      : "无";
    const planItems = (data.plan || []).map((step) => `<li>${escapeHtml(step)}</li>`).join("");
    const evidenceItems = data.evidence || [];

    if (activeTab === "evidence") {
      inspectorBody.innerHTML = `
        <div class="panel-block">
          <h4>证据列表（${evidenceItems.length}）</h4>
          ${evidenceItems.length ? `
            <div class="evidence-list">
              ${evidenceItems.map((item, index) => `
                <a class="evidence-item" href="${evidenceHref(data, index)}" target="_blank" rel="noopener">
                  <div class="es"><span>${escapeHtml(sourceLabel(item))}</span><em>${escapeHtml(kindLabel(item.kind))}</em></div>
                  <div class="et">${escapeHtml(item.text || "")}</div>
                  <div class="em">${escapeHtml(citationLine(item))} · 点击查看原文高亮</div>
                </a>`).join("")}
            </div>` : '<div class="empty-hint">本轮没有可用证据。<br />拒答或澄清时不会产生证据。</div>'}
        </div>`;
      return;
    }

    if (activeTab === "perf") {
      const metrics = data.metrics || {};
      const timings = metrics.node_timings || [];
      const usage = metrics.llm_usage || [];
      const maxMs = Math.max(1, ...timings.map((item) => Number(item.latency_ms || 0)));
      const slowest = timings.reduce((best, item) => (
        Number(item.latency_ms || 0) > Number(best.latency_ms || 0) ? item : best
      ), {});
      inspectorBody.innerHTML = `
        <div class="panel-block">
          <h4>耗时</h4>
          <div class="kv"><span>总耗时</span><span>${formatMs(metrics.total_ms)}</span></div>
          <div class="kv"><span>LLM 调用</span><span>${metrics.llm_calls ?? 0} 次 · ${formatMs(metrics.llm_ms)}</span></div>
          <div class="kv"><span>最慢节点</span><span>${escapeHtml(NODE_LABELS[slowest.node] || slowest.node || "–")}</span></div>
          <div class="kv"><span>Token</span><span>${metrics.prompt_tokens ?? 0} 输入 / ${metrics.completion_tokens ?? 0} 输出</span></div>
        </div>
        <div class="panel-block">
          <h4>节点耗时（${timings.length}）</h4>
          ${timings.length ? `
            <div class="timing-list">
              ${timings.map((item) => `
                <div class="timing-row">
                  <span class="timing-name">${escapeHtml(NODE_LABELS[item.node] || item.node)}</span>
                  <span class="timing-bar"><i style="width:${Math.max(2, (Number(item.latency_ms || 0) / maxMs) * 100)}%"></i></span>
                  <span class="timing-ms">${formatMs(item.latency_ms)}</span>
                </div>`).join("")}
            </div>` : '<div class="empty-hint">这条记录没有运行时度量（保存在加入度量之前）。</div>'}
        </div>
        <div class="panel-block">
          <h4>LLM 调用明细（${usage.length}）</h4>
          ${usage.length ? `
            <div class="timing-list">
              ${usage.map((item) => `
                <div class="timing-row wide">
                  <span class="timing-name">${escapeHtml(NODE_LABELS[item.node] || item.node || "–")}</span>
                  <span class="timing-extra">${escapeHtml(item.backend || "")}${item.model ? ` · ${escapeHtml(item.model)}` : ""}${item.prompt_tokens != null ? ` · ${item.prompt_tokens}+${item.completion_tokens ?? 0} tok` : ""}</span>
                  <span class="timing-ms">${item.latency_ms != null ? formatMs(item.latency_ms) : "–"}</span>
                </div>`).join("")}
            </div>` : '<div class="empty-hint">本轮没有 LLM 调用记录。</div>'}
        </div>`;
      return;
    }

    if (activeTab === "tools") {
      const chain = data.tool_chain || [];
      const trace = data.tool_trace || [];
      const chainNodes = chain.map((node, index) => {
        const clickable = node.tool_index != null;
        return `
          ${index > 0 ? `<div class="chain-link ${node.retry_after_error ? "retry" : ""}"><span class="chain-arrow">↓</span>${node.retry_after_error ? "修正重试" : ""}</div>` : ""}
          <div class="chain-step ${escapeHtml(node.status || "")} ${clickable ? "clickable" : ""}"
               ${clickable ? `data-chain-tool="${node.tool_index}" role="button" tabindex="0"` : ""}>
            <div class="chain-node">
              <span class="chain-dot"></span>
              <div class="chain-body">
                <div class="chain-top">
                  <b>${escapeHtml(node.label || "")}</b>
                  <span class="chain-badge">${escapeHtml(chainStatusLabel(node.status))}</span>
                  ${node.round ? `<span class="chain-round">第 ${node.round} 轮</span>` : ""}
                  ${clickable ? '<span class="chain-hint">点击定位明细</span>' : ""}
                </div>
                <div class="chain-detail">${escapeHtml(node.detail || "")}</div>
              </div>
              ${node.latency_ms != null ? `<span class="chain-latency">${Number(node.latency_ms).toFixed(1)}ms</span>` : ""}
            </div>
          </div>`;
      }).join("");

      const toolItems = trace.map((tool, index) => `
        <div class="tool-item" id="tool-item-${index}" data-tool-card="${index}">
          <button class="tool-card-head" type="button" data-tool-toggle="${index}">
            <span class="tool-top">
              <span class="tool-name"><span class="tool-index">${index + 1}</span>${escapeHtml(tool.tool)}</span>
              <span class="tool-status ${escapeHtml(tool.status)}">${escapeHtml(tool.status)}</span>
            </span>
            <span class="tool-args">${escapeHtml(JSON.stringify(tool.arguments || {}))}</span>
            <span class="tool-args">
              ${tool.round ? `第 ${tool.round} 轮 · ` : ""}
              ${tool.error_type ? `错误：${escapeHtml(tool.error_type)} · ` : ""}
              ${Number(tool.latency_ms || 0).toFixed(2)} ms
            </span>
          </button>
          <div class="tool-detail" hidden>
            <div class="tool-detail-block">
              <h5>参数</h5>
              <pre>${escapeHtml(prettyJson(tool.arguments || {}))}</pre>
            </div>
            <div class="tool-detail-block">
              <h5>返回内容</h5>
              <pre>${escapeHtml(prettyJson(tool.result))}</pre>
            </div>
          </div>
        </div>
      `).join("");

      inspectorBody.innerHTML = `
        <div class="panel-block">
          <h4>调用链路（${chain.length} 步）</h4>
          ${chainNodes ? `<div class="tool-chain">${chainNodes}</div>` : '<div class="empty-hint">本轮没有可展示的调用链路。</div>'}
        </div>
        <div class="panel-block">
          <h4>调用明细（${trace.length}）</h4>
          ${toolItems ? `<div class="tool-list">${toolItems}</div>` : '<div class="empty-hint">本轮未调用工具。</div>'}
        </div>`;
      bindToolChain();
      return;
    }

    inspectorBody.innerHTML = `
      <div class="panel-block">
        <h4>概览</h4>
        <div class="kv"><span>thread</span><span><code>${escapeHtml(data.thread_id || threadId)}</code></span></div>
        <div class="kv"><span>状态</span><span>${escapeHtml(STATUS_LABELS[status] || status)}</span></div>
        <div class="kv"><span>结束原因</span><span>${escapeHtml(data.finish_reason || "–")}</span></div>
        <div class="kv"><span>工具轮次</span><span>${data.tool_rounds ?? 0}</span></div>
        <div class="kv"><span>重试计数</span><span>${escapeHtml(retries)}</span></div>
        <div class="kv"><span>证据条数</span><span>${data.evidence_count ?? 0}</span></div>
        <div class="kv"><span>句子支撑率</span><span>${escapeHtml(groundingLabel)}</span></div>
        <div class="meter ${grounding >= 0.5 ? "" : "warn"}"><i style="width:${groundingWidth}%"></i></div>
      </div>

      <div class="panel-block">
        <h4>执行计划</h4>
        ${planItems ? `<ol class="plan-list">${planItems}</ol>` : '<p class="muted small">无计划步骤</p>'}
      </div>

      ${data.approval_required ? `
        <div class="panel-block">
          <h4>待确认调用</h4>
          ${(data.pending_approval || []).map((call) => `
            <div class="tool-item static">
              <div class="tool-top"><span class="tool-name">${escapeHtml(call.tool)}</span><span class="tool-status error">pending</span></div>
              <div class="tool-args">${escapeHtml(JSON.stringify(call.arguments || {}))}</div>
            </div>`).join("")}
        </div>` : ""}
    `;
  }

  function bindToolChain() {
    const cards = Array.from(inspectorBody.querySelectorAll("[data-tool-card]"));
    const chainNodes = Array.from(inspectorBody.querySelectorAll("[data-chain-tool]"));

    const setActive = (index) => {
      const key = String(index);
      cards.forEach((card) => card.classList.toggle("active", card.dataset.toolCard === key));
      chainNodes.forEach((node) => node.classList.toggle("active", node.dataset.chainTool === key));
    };

    const openCard = (index, scroll) => {
      const key = String(index);
      const card = cards.find((item) => item.dataset.toolCard === key);
      if (!card) return;
      const detail = card.querySelector(".tool-detail");
      if (detail) detail.hidden = false;
      setActive(key);
      if (scroll) card.scrollIntoView({ block: "nearest", behavior: "smooth" });
    };

    chainNodes.forEach((node) => {
      const open = () => openCard(node.dataset.chainTool, true);
      node.addEventListener("click", open);
      node.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          open();
        }
      });
    });

    cards.forEach((card) => {
      const toggle = card.querySelector("[data-tool-toggle]");
      if (!toggle) return;
      toggle.addEventListener("click", () => {
        const detail = card.querySelector(".tool-detail");
        const opening = detail.hidden;
        detail.hidden = !opening;
        if (opening) {
          setActive(card.dataset.toolCard);
        } else {
          card.classList.remove("active");
          chainNodes.forEach((node) => node.classList.remove("active"));
        }
      });
    });
  }

  document.querySelectorAll(".inspector-tab").forEach((button) => {
    button.addEventListener("click", () => {
      activeTab = button.dataset.tab || "overview";
      document.querySelectorAll(".inspector-tab").forEach((tab) => {
        tab.classList.toggle("active", tab === button);
      });
      renderInspectorTab();
    });
  });

  async function runTask(query, approveTools = null) {
    if (busy) return;
    const isApproval = Array.isArray(approveTools);
    if (!isApproval) {
      currentQuery = query;
      addUserMessage(query);
    }
    setBusy(true);
    addTyping();
    try {
      const body = { query, thread_id: threadId };
      if (isApproval) body.approve_tools = approveTools;
      let data;
      try {
        data = await streamRun(body);
      } catch (error) {
        if (!error.streamUnavailable) throw error;
        // 旧版本服务端没有流式接口：退回同步 /run，保证仍能拿到结果
        data = await api("/run", { method: "POST", body: JSON.stringify(body) });
      }
      removeTyping();
      addAssistantMessage(data);
      renderInspector(data);
      localStorage.setItem("agent_last_thread", threadId);
      refreshSidebar();
    } catch (error) {
      removeTyping();
      showToast(error.message || String(error));
    } finally {
      setBusy(false);
      queryEl.focus();
    }
  }

  function submitQuery() {
    const value = queryEl.value.trim();
    if (!value || busy) return;
    queryEl.value = "";
    autoResize();
    runTask(value);
  }

  function autoResize() {
    queryEl.style.height = "auto";
    queryEl.style.height = `${Math.min(queryEl.scrollHeight, 160)}px`;
  }

  async function refreshSidebar() {
    try {
      const [rows, stats] = await Promise.all([api("/history?limit=12"), api("/stats")]);
      $("#stat-total").textContent = stats.total ?? 0;
      $("#stat-answered").textContent = stats.answered ?? 0;

      if (!rows.length) {
        historyList.innerHTML = '<p class="muted small">暂无运行记录</p>';
        return;
      }
      historyList.innerHTML = rows.map((row) => `
        <div class="history-row" data-thread="${escapeHtml(row.thread_id)}">
          <button class="history-item" data-open="${escapeHtml(row.thread_id)}" title="${escapeHtml(row.query)}">
            <span class="hq">${escapeHtml(row.query)}</span>
            <span class="hm">
              <span class="history-dot ${escapeHtml(row.status || "")}"></span>
              ${escapeHtml(STATUS_LABELS[row.status] || row.status || "unknown")}
              · ${escapeHtml(relativeTime(row.updated_at))}
            </span>
          </button>
          <button class="history-del" data-delete="${escapeHtml(row.thread_id)}" type="button"
                  title="删除这条记录" aria-label="删除这条记录">×</button>
        </div>
      `).join("");
      historyList.querySelectorAll("[data-open]").forEach((button) => {
        button.addEventListener("click", () => loadExecution(button.dataset.open));
      });
      historyList.querySelectorAll("[data-delete]").forEach((button) => {
        button.addEventListener("click", () => deleteExecution(button.dataset.delete, button));
      });
    } catch (error) {
      historyList.innerHTML = `<p class="muted small">${escapeHtml(error.message)}</p>`;
    }
  }

  async function deleteExecution(id, button) {
    if (busy) return;
    if (!window.confirm("删除这条运行记录？该对话的全部轮次都会一起删除，且无法恢复。")) return;
    button.disabled = true;
    try {
      await api(`/executions/${encodeURIComponent(id)}`, { method: "DELETE" });
      if (id === threadId) resetChat();
      await refreshSidebar();
    } catch (error) {
      button.disabled = false;
      showToast(error.message || String(error));
    }
  }

  function relativeTime(seconds) {
    if (!seconds) return "–";
    const diff = Math.max(0, Date.now() / 1000 - seconds);
    if (diff < 60) return "刚刚";
    if (diff < 3600) return `${Math.floor(diff / 60)} 分钟前`;
    if (diff < 86400) return `${Math.floor(diff / 3600)} 小时前`;
    return `${Math.floor(diff / 86400)} 天前`;
  }

  async function loadExecution(id, silent = false) {
    if (busy) return;
    try {
      const data = await api(`/executions/${encodeURIComponent(id)}`);
      setThread(id);
      currentQuery = data.query || "";
      localStorage.setItem("agent_last_thread", id);
      history.replaceState(null, "", `/?thread=${encodeURIComponent(id)}`);
      messagesEl.innerHTML = "";
      for (const turn of data.history || []) {
        if (turn.role === "user") addUserMessage(turn.content);
        if (turn.role === "assistant") {
          const row = document.createElement("div");
          row.className = "msg assistant";
          row.innerHTML = `
            <div class="avatar">AI</div>
            <div class="bubble-wrap"><div class="bubble">${escapeHtml(turn.content)}</div></div>
          `;
          messagesEl.appendChild(row);
        }
      }
      if (data.query) addUserMessage(data.query);
      addAssistantMessage(data);
      renderInspector(data);
      scrollToBottom();
    } catch (error) {
      if (!silent) showToast(error.message || String(error));
    }
  }

  function resetChat() {
    if (busy) return;
    setThread(newThreadId());
    currentQuery = "";
    currentRunData = null;
    activeTab = "overview";
    document.querySelectorAll(".inspector-tab").forEach((tab) => {
      tab.classList.toggle("active", tab.dataset.tab === "overview");
    });
    localStorage.removeItem("agent_last_thread");
    history.replaceState(null, "", "/");
    messagesEl.innerHTML = `
      <div class="empty-state" id="empty-state">
        <div class="empty-icon">⌘</div>
        <h3>规划 · 调用工具 · 校验证据</h3>
        <p>输入一个多步骤任务，Agent 会调用工具并只依据工具结果回答。<br />没有证据时会明确拒答，而不是编造。</p>
        <div class="chips">
          <button class="chip" data-prompt="检索项目说明">检索项目说明</button>
          <button class="chip" data-prompt="共享状态的作用是什么？">共享状态的作用</button>
          <button class="chip" data-prompt="解析 project_notes.md 的段落">解析文档</button>
          <button class="chip" data-prompt="统计 metrics 数据集的 count">统计数据集</button>
          <button class="chip" data-prompt="请计算 (13-5)/5*100">数值计算</button>
        </div>
      </div>`;
    bindChips();
    runStatusEl.textContent = "待运行";
    runStatusEl.className = "badge badge-idle";
    inspectorBody.innerHTML = '<div class="empty-detail"><p>运行后这里会展示计划、工具轨迹、证据与句子支撑率。</p></div>';
    queryEl.focus();
  }

  function bindChips() {
    document.querySelectorAll(".chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        queryEl.value = chip.dataset.prompt || "";
        submitQuery();
      });
    });
  }

  async function refreshHealth() {
    try {
      const data = await api("/health");
      $("#backend-pill").textContent = data.llm_backend || "mock";
    } catch (_) { /* keep default */ }
  }

  $("#composer").addEventListener("submit", (event) => {
    event.preventDefault();
    submitQuery();
  });

  queryEl.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submitQuery();
    }
  });
  queryEl.addEventListener("input", autoResize);

  $("#new-chat").addEventListener("click", resetChat);

  apiKeyEl.value = localStorage.getItem("agent_api_key") || "";
  apiKeyEl.addEventListener("change", () => {
    const value = apiKeyEl.value.trim();
    if (value) localStorage.setItem("agent_api_key", value);
    else localStorage.removeItem("agent_api_key");
  });

  setThread(threadId);
  bindChips();
  refreshHealth();
  refreshSidebar();
  setInterval(refreshSidebar, 30000);

  const initialThread = new URLSearchParams(location.search).get("thread")
    || localStorage.getItem("agent_last_thread");
  if (initialThread) loadExecution(initialThread, true);
})();
