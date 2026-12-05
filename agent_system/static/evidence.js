(() => {
  "use strict";

  const $ = (selector) => document.querySelector(selector);
  const params = new URLSearchParams(location.search);
  const threadId = params.get("thread_id") || "";
  const index = Number(params.get("index") || "0");

  const KIND_LABELS = {
    knowledge: "知识库检索证据",
    document: "文档解析证据",
    tool: "工具计算证据",
  };

  function headers() {
    const result = { "Content-Type": "application/json" };
    const key = localStorage.getItem("agent_api_key") || "";
    if (key) result["X-API-Key"] = key;
    return result;
  }

  async function api(path) {
    const response = await fetch(path, { headers: headers() });
    if (response.status === 401) throw new Error("API Key 无效，请回到控制台设置后再打开证据。");
    if (!response.ok) {
      let detail = `HTTP ${response.status}`;
      try {
        const body = await response.json();
        if (body.detail) detail = body.detail;
      } catch (_) { /* ignore */ }
      throw new Error(detail);
    }
    return response.json();
  }

  function showError(message) {
    const box = $("#evidence-error");
    box.hidden = false;
    box.textContent = message;
    $("#source").textContent = "无法加载证据";
    $("#quote").textContent = message;
  }

  function renderDocument(text, start, end) {
    const pre = $("#doc-text");
    pre.textContent = "";
    if (start == null || end == null || start < 0 || end > text.length || start >= end) {
      pre.textContent = text;
      $("#note").textContent = "该证据没有精确字符区间，已展示来源文档全文。";
      return;
    }
    pre.append(document.createTextNode(text.slice(0, start)));
    const mark = document.createElement("mark");
    mark.className = "evidence-highlight";
    mark.textContent = text.slice(start, end);
    pre.append(mark);
    pre.append(document.createTextNode(text.slice(end)));
    $("#doc-range").textContent = `字符 ${start}–${end}`;
    setTimeout(() => mark.scrollIntoView({ block: "center", behavior: "smooth" }), 150);
  }

  async function main() {
    if (!threadId) {
      showError("缺少 thread_id 参数，请从对话页的“证据”链接进入。");
      return;
    }
    $("#back-link").href = `/?thread=${encodeURIComponent(threadId)}`;
    $("#open-thread").href = `/?thread=${encodeURIComponent(threadId)}`;

    const execution = await api(`/executions/${encodeURIComponent(threadId)}`);
    const evidence = (execution.evidence || [])[index];
    if (!evidence) {
      showError(`未找到第 ${index + 1} 条证据。`);
      return;
    }

    const kind = evidence.kind || "tool";
    $("#kind-badge").textContent = KIND_LABELS[kind] || "证据";
    $("#kind-badge").className = `badge badge-${kind === "tool" ? "clarification_needed" : "answered"}`;
    $("#kind-label").textContent = `证据 ${String(index + 1).padStart(2, "0")} · ${KIND_LABELS[kind] || kind}`;
    $("#source").textContent = evidence.source || evidence.tool || "未知来源";
    $("#quote").textContent = evidence.text || "（无文本）";

    const badges = [];
    badges.push(`<span class="meta">来源 ${escape(evidence.source || "–")}</span>`);
    if (evidence.char_start != null && evidence.char_end != null) {
      badges.push(`<span class="meta">字符 ${evidence.char_start}–${evidence.char_end}</span>`);
    }
    if (evidence.mode) badges.push(`<span class="meta">模式 ${escape(evidence.mode)}</span>`);
    if (evidence.score != null) badges.push(`<span class="meta">相关度 ${Number(evidence.score).toFixed(3)}</span>`);
    if (execution.query) badges.push(`<span class="meta">任务 ${escape(execution.query.slice(0, 40))}</span>`);
    $("#badges").innerHTML = badges.join("");

    if (kind === "tool") {
      $("#doc-title").textContent = "工具返回";
      $("#doc-text").hidden = true;
      $("#tool-json").hidden = false;
      $("#tool-json").textContent = JSON.stringify(JSON.parse(evidence.text || "{}"), null, 2);
      $("#doc-range").textContent = evidence.tool || "";
      $("#note").textContent = "该证据直接来自工具返回值，没有对应的原文段落。";
    } else if (evidence.source) {
      try {
        // 逐段编码，保留子目录分隔符（sub/a.md 而不是 sub%2Fa.md）
        const docPath = String(evidence.source).split("/").map(encodeURIComponent).join("/");
        const documentData = await api(`/documents/${docPath}`);
        $("#doc-title").textContent = documentData.file;
        renderDocument(documentData.text, evidence.char_start, evidence.char_end);
      } catch (error) {
        $("#doc-text").textContent = "原文加载失败：" + error.message;
      }
    }

    $("#copy-quote").addEventListener("click", async () => {
      const citation = `${evidence.source}${evidence.char_start != null ? `:${evidence.char_start}-${evidence.char_end}` : ""}\n${evidence.text}`;
      try {
        await navigator.clipboard.writeText(citation);
        $("#copy-quote").textContent = "已复制 ✓";
        setTimeout(() => { $("#copy-quote").textContent = "复制证据"; }, 1500);
      } catch (_) {
        showError("浏览器不允许剪贴板访问，请手动选择文本。");
      }
    });
  }

  function escape(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  main().catch((error) => showError(error.message || String(error)));
})();
