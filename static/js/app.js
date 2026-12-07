/* ==========================================================================
   CortexAI — Frontend Application Logic (static/js/app.js)
   Dual-slot API failover settings, drag-and-drop Vision & document uploads,
   dynamic Chart.js visualizations, Markdown + Highlight.js + table rendering,
   humanized multilingual TTS/STT, & 3-dots/long-press session management.
   ========================================================================== */

(() => {
  "use strict";

  const STORAGE_KEYS = {
    THEME: "cortexai_theme",
    SESSIONS: "cortexai_sessions_v1",
    ACTIVE_SESSION: "cortexai_active_session_v1",
    API_SETTINGS_V2: "cortexai_api_settings_v2",
    API_SETTINGS_V1: "cortexai_api_settings_v1",
    SIDEBAR_COLLAPSED: "cortexai_sidebar_collapsed",
  };

  const IMAGE_EXTENSIONS = new Set([".png", ".jpg", ".jpeg", ".webp"]);
  const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;

  const els = {
    html: document.documentElement,
    body: document.body,
    appShell: document.getElementById("app-shell"),
    mainCanvas: document.getElementById("main-canvas"),
    dropOverlay: document.getElementById("drop-overlay"),
    sidebar: document.getElementById("sidebar"),
    sidebarBackdrop: document.getElementById("sidebar-backdrop"),
    sidebarOpenBtn: document.getElementById("sidebar-open-btn"),
    sidebarCollapseBtn: document.getElementById("sidebar-collapse-btn"),
    newChatBtn: document.getElementById("new-chat-btn"),
    sessionList: document.getElementById("session-list"),
    sessionCountBadge: document.getElementById("session-count-badge"),
    kbDocList: document.getElementById("kb-doc-list"),
    kbCountBadge: document.getElementById("kb-count-badge"),
    apiSettingsBtn: document.getElementById("api-settings-btn"),
    apiStatusDot: document.getElementById("api-status-dot"),
    engineIndicator: document.getElementById("engine-indicator"),
    themeToggleBtn: document.getElementById("theme-toggle-btn"),
    mobileThemeBtn: document.getElementById("mobile-theme-btn"),
    mobileThemeLabel: document.getElementById("mobile-theme-label"),
    mobileActiveModeBadge: document.getElementById("mobile-active-mode-badge"),
    mobileModeBtns: Array.from(document.querySelectorAll(".mobile-mode-btn")),
    modePills: Array.from(document.querySelectorAll(".mode-pill")),
    workspaceScroll: document.getElementById("workspace-scroll"),
    welcomeScreen: document.getElementById("welcome-screen"),
    quickChips: document.getElementById("quick-chips"),
    starterCards: Array.from(document.querySelectorAll(".starter-card")),
    chatFeed: document.getElementById("chat-feed"),
    imagePreviewBar: document.getElementById("image-preview-bar"),
    imagePreviewThumb: document.getElementById("image-preview-thumb"),
    imagePreviewName: document.getElementById("image-preview-name"),
    imagePreviewSize: document.getElementById("image-preview-size"),
    imagePreviewRemove: document.getElementById("image-preview-remove"),
    chatForm: document.getElementById("chat-form"),
    fileInput: document.getElementById("file-input"),
    uploadBtn: document.getElementById("upload-btn"),
    chatInput: document.getElementById("chat-input"),
    micBtn: document.getElementById("mic-btn"),
    sendBtn: document.getElementById("send-btn"),
    sessionContextMenu: document.getElementById("session-context-menu"),
    ctxRenameBtn: document.getElementById("ctx-rename-btn"),
    ctxPinBtn: document.getElementById("ctx-pin-btn"),
    ctxPinLabel: document.getElementById("ctx-pin-label"),
    ctxExportBtn: document.getElementById("ctx-export-btn"),
    ctxDeleteBtn: document.getElementById("ctx-delete-btn"),
    settingsModal: document.getElementById("settings-modal"),
    settingsCloseBtn: document.getElementById("settings-close-btn"),
    settingsForm: document.getElementById("settings-form"),
    primaryProviderSelect: document.getElementById("primary-provider-select"),
    primaryApiKeyInput: document.getElementById("primary-api-key-input"),
    primaryEyeBtn: document.getElementById("primary-eye-btn"),
    primaryClearBtn: document.getElementById("primary-clear-btn"),
    primarySlotStatus: document.getElementById("primary-slot-status"),
    backupProviderSelect: document.getElementById("backup-provider-select"),
    backupApiKeyInput: document.getElementById("backup-api-key-input"),
    backupEyeBtn: document.getElementById("backup-eye-btn"),
    backupClearBtn: document.getElementById("backup-clear-btn"),
    backupSlotStatus: document.getElementById("backup-slot-status"),
    testKeyResult: document.getElementById("test-key-result"),
    testConnectionBtn: document.getElementById("test-connection-btn"),
    clearAllKeysBtn: document.getElementById("clear-all-keys-btn"),
    toastContainer: document.getElementById("toast-container"),
  };

  const state = {
    sessions: [],
    activeSessionId: null,
    contextSessionId: null,
    activeMode: "General Assistant",
    isSending: false,
    recognition: null,
    isRecording: false,
    activeSpeechBtn: null,
    voices: [],
    chartInstances: [],
    pendingImage: null,
    dragCounter: 0,
    suppressNextSessionClick: false,
    directGeminiModelCache: {},
    apiSettings: {
      primaryProvider: "auto",
      primaryKey: "",
      backupProvider: "auto",
      backupKey: "",
    },
  };

  /* -------------------- Utilities -------------------- */
  function generateId() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID().slice(0, 12);
    }
    return `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
  }

  function showToast(message, isError = false) {
    const toast = document.createElement("div");
    toast.className = `toast${isError ? " is-error" : ""}`;
    toast.textContent = message;
    els.toastContainer.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transform = "translateY(-4px)";
      setTimeout(() => toast.remove(), 220);
    }, 3400);
  }

  function scrollToBottom() {
    requestAnimationFrame(() => {
      els.workspaceScroll.scrollTop = els.workspaceScroll.scrollHeight;
    });
  }

  function autoResizeTextarea() {
    els.chatInput.style.height = "auto";
    els.chatInput.style.height = `${Math.min(els.chatInput.scrollHeight, 150)}px`;
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function sanitizeHtmlFragment(rawHtml) {
    const template = document.createElement("template");
    template.innerHTML = rawHtml;
    const blockedTags = new Set(["SCRIPT", "IFRAME", "OBJECT", "EMBED", "STYLE", "LINK"]);
    const walker = document.createTreeWalker(template.content, NodeFilter.SHOW_ELEMENT);
    const toRemove = [];

    while (walker.nextNode()) {
      const el = walker.currentNode;
      if (blockedTags.has(el.tagName)) {
        toRemove.push(el);
        continue;
      }
      for (const attr of Array.from(el.attributes)) {
        const name = attr.name.toLowerCase();
        const val = attr.value.trim().toLowerCase();
        if (name.startsWith("on") || ((name === "href" || name === "src") && val.startsWith("javascript:"))) {
          el.removeAttribute(attr.name);
        }
      }
    }
    toRemove.forEach((node) => node.remove());
    return template.content;
  }

  function renderMarkdown(text) {
    if (window.marked && typeof window.marked.parse === "function") {
      const html = window.marked.parse(text || "", { breaks: true, gfm: true });
      return sanitizeHtmlFragment(html);
    }
    const fallback = document.createElement("p");
    fallback.textContent = text || "";
    return fallback;
  }

  function stripMarkdownForSpeech(text) {
    return (text || "")
      .replace(/```[\s\S]*?```/g, " Code snippet omitted. ")
      .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
      .replace(/[*#`$|>~_]/g, " ")
      .replace(/\s+/g, " ")
      .trim();
  }

  /* -------------------- Theme Management -------------------- */
  function syncThemeLabel(theme) {
    if (els.mobileThemeLabel) {
      els.mobileThemeLabel.textContent =
        theme === "dark" ? "Switch to Light Mode" : "Switch to Dark Mode";
    }
  }

  function initTheme() {
    const saved = localStorage.getItem(STORAGE_KEYS.THEME);
    const theme = saved === "light" ? "light" : "dark";
    els.html.setAttribute("data-theme", theme);
    syncThemeLabel(theme);
  }

  function toggleTheme() {
    const current = els.html.getAttribute("data-theme") === "light" ? "light" : "dark";
    const next = current === "dark" ? "light" : "dark";
    els.html.setAttribute("data-theme", next);
    localStorage.setItem(STORAGE_KEYS.THEME, next);
    syncThemeLabel(next);
    rethemeCharts();
  }

  function getChartColors() {
    const isLight = els.html.getAttribute("data-theme") === "light";
    return {
      text: isLight ? "#334155" : "#cbd5e1",
      grid: isLight ? "rgba(15, 23, 42, 0.08)" : "rgba(148, 163, 184, 0.12)",
      barFill: isLight ? "rgba(79, 70, 229, 0.72)" : "rgba(99, 102, 241, 0.72)",
      barBorder: "#6366f1",
      lineStroke: "#22d3ee",
      lineFill: isLight ? "rgba(6, 182, 212, 0.14)" : "rgba(34, 211, 238, 0.18)",
      doughnutPalette: [
        "rgba(99, 102, 241, 0.85)",
        "rgba(34, 211, 238, 0.85)",
        "rgba(168, 85, 247, 0.82)",
        "rgba(16, 185, 129, 0.82)",
        "rgba(245, 158, 11, 0.82)",
        "rgba(244, 63, 94, 0.82)",
      ],
    };
  }

  function rethemeCharts() {
    const palette = getChartColors();
    state.chartInstances.forEach((chart) => {
      if (!chart || !chart.options) return;
      if (chart.options.plugins?.legend?.labels) {
        chart.options.plugins.legend.labels.color = palette.text;
      }
      ["x", "y"].forEach((axis) => {
        if (chart.options.scales?.[axis]) {
          chart.options.scales[axis].ticks.color = palette.text;
          chart.options.scales[axis].grid.color = palette.grid;
        }
      });
      chart.update();
    });
  }

  /* -------------------- Sidebar & Drawer -------------------- */
  function isMobileViewport() {
    return window.innerWidth <= 900;
  }

  function closeMobileDrawer() {
    els.appShell.classList.remove("mobile-drawer-open");
    els.body.classList.remove("drawer-open");
    els.sidebarBackdrop.classList.remove("is-visible");
  }

  function openMobileDrawer() {
    els.appShell.classList.add("mobile-drawer-open");
    els.body.classList.add("drawer-open");
    els.sidebarBackdrop.classList.add("is-visible");
  }

  function initSidebar() {
    const collapsed = localStorage.getItem(STORAGE_KEYS.SIDEBAR_COLLAPSED) === "true";
    if (collapsed && !isMobileViewport()) {
      els.appShell.classList.add("sidebar-collapsed");
    }

    els.sidebarCollapseBtn.addEventListener("click", () => {
      if (isMobileViewport()) {
        closeMobileDrawer();
      } else {
        const next = !els.appShell.classList.contains("sidebar-collapsed");
        els.appShell.classList.toggle("sidebar-collapsed", next);
        localStorage.setItem(STORAGE_KEYS.SIDEBAR_COLLAPSED, String(next));
      }
    });

    els.sidebarOpenBtn.addEventListener("click", () => {
      if (isMobileViewport()) {
        openMobileDrawer();
      } else {
        els.appShell.classList.remove("sidebar-collapsed");
        localStorage.setItem(STORAGE_KEYS.SIDEBAR_COLLAPSED, "false");
      }
    });

    els.sidebarBackdrop.addEventListener("click", closeMobileDrawer);
  }

  /* -------------------- Dual-Slot API Settings Modal -------------------- */
  function detectProviderLabel(provider, key) {
    if (!key) return "Not Set";
    if (provider === "groq" || (provider === "auto" && key.startsWith("gsk_"))) return "Active · Groq";
    return "Active · Gemini";
  }

  function cleanApiKeyValue(raw) {
    return String(raw || "")
      .trim()
      .replace(/^["']+|["']+$/g, "")
      .trim();
  }

  function loadApiSettings() {
    try {
      const rawV2 = localStorage.getItem(STORAGE_KEYS.API_SETTINGS_V2);
      if (rawV2) {
        const parsed = JSON.parse(rawV2);
        state.apiSettings = {
          primaryProvider: parsed.primaryProvider || "auto",
          primaryKey: cleanApiKeyValue(parsed.primaryKey),
          backupProvider: parsed.backupProvider || "auto",
          backupKey: cleanApiKeyValue(parsed.backupKey),
        };
      } else {
        const rawV1 = localStorage.getItem(STORAGE_KEYS.API_SETTINGS_V1);
        if (rawV1) {
          const legacy = JSON.parse(rawV1);
          state.apiSettings.primaryProvider = legacy.provider || "auto";
          state.apiSettings.primaryKey = cleanApiKeyValue(legacy.apiKey);
        }
      }
    } catch {
      state.apiSettings = {
        primaryProvider: "auto",
        primaryKey: "",
        backupProvider: "auto",
        backupKey: "",
      };
    }
    syncApiUi();
  }

  function saveApiSettings() {
    state.apiSettings.primaryKey = cleanApiKeyValue(state.apiSettings.primaryKey);
    state.apiSettings.backupKey = cleanApiKeyValue(state.apiSettings.backupKey);
    localStorage.setItem(STORAGE_KEYS.API_SETTINGS_V2, JSON.stringify(state.apiSettings));
    syncApiUi();
  }

  function clearTestDiagnostics() {
    [els.primarySlotStatus, els.backupSlotStatus].forEach((badge) => {
      if (!badge) return;
      badge.classList.remove("is-connected", "is-error");
    });
    if (els.testKeyResult) {
      els.testKeyResult.hidden = true;
      els.testKeyResult.textContent = "";
      els.testKeyResult.classList.remove("is-ok", "is-error");
    }
  }

  function syncApiUi() {
    const pKey = state.apiSettings.primaryKey.trim();
    const bKey = state.apiSettings.backupKey.trim();

    els.primaryProviderSelect.value = state.apiSettings.primaryProvider;
    els.primaryApiKeyInput.value = state.apiSettings.primaryKey;
    els.backupProviderSelect.value = state.apiSettings.backupProvider;
    els.backupApiKeyInput.value = state.apiSettings.backupKey;

    const pLabel = detectProviderLabel(state.apiSettings.primaryProvider, pKey);
    const bLabel = detectProviderLabel(state.apiSettings.backupProvider, bKey);

    els.primarySlotStatus.textContent = pLabel;
    els.primarySlotStatus.classList.remove("is-connected", "is-error");
    els.primarySlotStatus.classList.toggle("is-active", Boolean(pKey));
    els.backupSlotStatus.textContent = bKey ? bLabel.replace("Active", "Backup") : "Not Set";
    els.backupSlotStatus.classList.remove("is-connected", "is-error");
    els.backupSlotStatus.classList.toggle("is-active", Boolean(bKey));

    if (pKey || bKey) {
      const mainReady = pKey
        ? pLabel.replace("Active · ", "") + " Ready"
        : bLabel.replace("Active · ", "") + " Backup";
      els.engineIndicator.textContent = bKey && pKey ? `${mainReady} (+1)` : mainReady;
      els.apiStatusDot.title = bKey && pKey ? "Primary + Backup Failover Ready" : mainReady;
    } else {
      els.engineIndicator.textContent = "Local NLP";
      els.apiStatusDot.title = "Local NLP Ready (or server .env key)";
    }
  }

  function openSettingsModal() {
    syncApiUi();
    clearTestDiagnostics();
    els.settingsModal.hidden = false;
  }

  function closeSettingsModal() {
    els.settingsModal.hidden = true;
  }

  function toggleKeyVisibility(inputEl) {
    inputEl.type = inputEl.type === "password" ? "text" : "password";
  }

  function detectSlotProvider(provider, key) {
    const cleanKey = cleanApiKeyValue(key);
    const prov = String(provider || "auto").toLowerCase();
    if (prov === "groq" || (prov === "auto" && cleanKey.startsWith("gsk_"))) {
      return "groq";
    }
    return cleanKey ? "gemini" : null;
  }

  function extractGeminiBrowserError(payload, status) {
    const errObj = payload?.error || {};
    let msg = String(errObj.message || "").trim();
    const details = Array.isArray(errObj.details) ? errObj.details : [];
    const reason = String(details[0]?.reason || errObj.status || "").trim();
    if (!msg) {
      msg = status === 429 ? "Quota Exceeded" : "Request failed";
    } else {
      const firstLine = msg.split(/\r?\n/)[0].trim();
      msg = firstLine.length > 160 ? `${firstLine.slice(0, 157)}...` : firstLine;
    }
    return reason && !msg.includes(reason) ? `${status} ${reason}: ${msg}` : `${status}: ${msg}`;
  }

  async function callGeminiDirectInBrowser(apiKey, llmContext) {
    const cleanKey = cleanApiKeyValue(apiKey);
    const cacheKey = cleanKey.slice(0, 14);
    const cachedModel = state.directGeminiModelCache[cacheKey];
    const baseModels =
      Array.isArray(llmContext?.candidate_models) && llmContext.candidate_models.length
        ? llmContext.candidate_models
        : ["gemini-2.5-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-2.0-flash"];

    const models = [];
    [cachedModel, ...baseModels].forEach((m) => {
      if (m && !models.includes(m)) models.push(m);
    });

    const bodyObj = {
      contents: llmContext.contents,
      generationConfig: llmContext.generationConfig || { temperature: 0.4, maxOutputTokens: 1024 },
    };
    if (Array.isArray(llmContext.safetySettings) && llmContext.safetySettings.length) {
      bodyObj.safetySettings = llmContext.safetySettings;
    }

    let lastError = "Unable to reach Gemini API.";
    for (const model of models) {
      const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(cleanKey)}`;
      try {
        const resp = await fetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(bodyObj),
        });
        const data = await resp.json().catch(() => ({}));
        if (resp.ok) {
          const parts = data?.candidates?.[0]?.content?.parts || [];
          const text = parts.map((p) => p.text || "").join("").trim();
          if (!text) {
            lastError = `${model} returned an empty response.`;
            continue;
          }
          state.directGeminiModelCache[cacheKey] = model;
          return { ok: true, model, text };
        }
        lastError = extractGeminiBrowserError(data, resp.status);
        delete state.directGeminiModelCache[cacheKey];
        if (
          resp.status === 400 &&
          (lastError.includes("API_KEY_INVALID") ||
            lastError.includes("API key not valid") ||
            lastError.includes("FAILED_PRECONDITION") ||
            lastError.toLowerCase().includes("location is not supported"))
        ) {
          break;
        }
        if ([404, 429, 500, 503].includes(resp.status)) {
          continue;
        }
        break;
      } catch (err) {
        delete state.directGeminiModelCache[cacheKey];
        lastError = err?.message || "Network error contacting Gemini API.";
      }
    }
    return { ok: false, error: lastError };
  }

  async function testApiSlot(apiKey, provider, badgeEl, slotName) {
    const cleanKey = cleanApiKeyValue(apiKey);
    const detectedProv = detectSlotProvider(provider, cleanKey);

    if (detectedProv === "gemini") {
      const directRes = await callGeminiDirectInBrowser(cleanKey, {
        contents: [{ role: "user", parts: [{ text: "Reply OK" }] }],
        candidate_models: ["gemini-2.5-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-2.0-flash"],
        generationConfig: { maxOutputTokens: 8, temperature: 0 },
      });
      if (directRes.ok) {
        const badgeText = `Connected: ${directRes.model}`;
        if (badgeEl) {
          badgeEl.textContent = badgeText;
          badgeEl.classList.remove("is-active", "is-error");
          badgeEl.classList.add("is-connected");
        }
        return { ok: true, line: `${slotName}: ${badgeText}` };
      }
      if (badgeEl) {
        badgeEl.textContent = "Failed";
        badgeEl.classList.remove("is-active", "is-connected");
        badgeEl.classList.add("is-error");
      }
      return { ok: false, line: `${slotName}: ${directRes.error}` };
    }

    try {
      const resp = await fetch("/api/test-key", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ api_key: cleanKey, provider: provider || "auto" }),
      });
      const data = await resp.json().catch(() => ({}));
      if (resp.ok && data.ok) {
        const badgeText = data.message || `Connected (${data.model || "OK"})`;
        if (badgeEl) {
          badgeEl.textContent = badgeText;
          badgeEl.classList.remove("is-active", "is-error");
          badgeEl.classList.add("is-connected");
        }
        return { ok: true, line: `${slotName}: ${badgeText}` };
      }
      const errMsg = data.error || `HTTP ${resp.status || 400}`;
      if (badgeEl) {
        badgeEl.textContent = "Failed";
        badgeEl.classList.remove("is-active", "is-connected");
        badgeEl.classList.add("is-error");
      }
      return { ok: false, line: `${slotName}: ${errMsg}` };
    } catch (err) {
      const errMsg = err?.message || "Network error while testing key.";
      if (badgeEl) {
        badgeEl.textContent = "Failed";
        badgeEl.classList.remove("is-active", "is-connected");
        badgeEl.classList.add("is-error");
      }
      return { ok: false, line: `${slotName}: ${errMsg}` };
    }
  }

  async function handleTestConnection() {
    const slots = [];
    const pKey = cleanApiKeyValue(els.primaryApiKeyInput.value);
    const bKey = cleanApiKeyValue(els.backupApiKeyInput.value);
    if (pKey) {
      slots.push({
        key: pKey,
        provider: els.primaryProviderSelect.value || "auto",
        badge: els.primarySlotStatus,
        label: "Slot 1",
      });
    }
    if (bKey) {
      slots.push({
        key: bKey,
        provider: els.backupProviderSelect.value || "auto",
        badge: els.backupSlotStatus,
        label: "Slot 2",
      });
    }

    if (!slots.length) {
      showToast("Enter an API key in Slot 1 or Slot 2 first.", true);
      return;
    }

    clearTestDiagnostics();
    els.testConnectionBtn.disabled = true;
    const origLabel = els.testConnectionBtn.textContent;
    els.testConnectionBtn.textContent = "Testing...";

    try {
      const results = [];
      for (const slot of slots) {
        results.push(await testApiSlot(slot.key, slot.provider, slot.badge, slot.label));
      }
      const allOk = results.every((r) => r.ok);
      els.testKeyResult.textContent = results.map((r) => r.line).join("\n");
      els.testKeyResult.classList.toggle("is-ok", allOk);
      els.testKeyResult.classList.toggle("is-error", !allOk);
      els.testKeyResult.hidden = false;
    } finally {
      els.testConnectionBtn.disabled = false;
      els.testConnectionBtn.textContent = origLabel;
    }
  }

  /* -------------------- Agent Mode Management & Starter Prompts -------------------- */
  const MODE_THINKING_LABELS = {
    "General Assistant": "Thinking...",
    "Document RAG": "Searching Knowledge Base...",
    "Data Analyst": "Analyzing Dataset...",
    "Code Architect": "Architecting Solution...",
  };

  const MODE_PLACEHOLDERS = {
    "General Assistant": "Ask CortexAI anything, check live weather, or drop an image...",
    "Document RAG": "Ask a question about your uploaded PDF, TXT, or Markdown files...",
    "Data Analyst": "Ask factual questions or request bar, line, or doughnut charts...",
    "Code Architect": "Request clean code, algorithms, SQL queries, or system architecture...",
  };

  const MOBILE_PLACEHOLDERS = {
    "General Assistant": "Ask CortexAI...",
    "Document RAG": "Ask your docs...",
    "Data Analyst": "Ask about CSV...",
    "Code Architect": "Ask for code...",
  };

  const MODE_QUICK_CHIPS = {
    "General Assistant": [
      { label: "Today's Date & Time", prompt: "What is today's date, day, and current time?" },
      { label: "Live Weather", prompt: "What is the current weather in Mumbai?" },
      { label: "Quick Math", prompt: "Calculate (125 * 8) / 4 + sqrt(144)" },
    ],
    "Document RAG": [
      { label: "Summarize Docs", prompt: "Summarize the uploaded document with key takeaways." },
      { label: "Extract Contacts", prompt: "Who is the main author or contact in the uploaded document?" },
      { label: "Key Findings", prompt: "List the top conclusions from my indexed files." },
    ],
    "Data Analyst": [
      { label: "Highest Metric", prompt: "Which category or row has the highest value in the dataset?" },
      { label: "Correlations", prompt: "What are the strongest feature correlations?" },
      { label: "Overview Charts", prompt: "Show overview charts for distributions and trends." },
    ],
    "Code Architect": [
      { label: "Palindrome (Py)", prompt: "Write a clean Python palindrome checker function." },
      { label: "SQL Aggregation", prompt: "Write a SQL query using GROUP BY and ORDER BY." },
      { label: "Binary Search", prompt: "Write a clean binary search function in Python." },
    ],
  };

  const MODE_STARTER_PROMPTS = {
    "General Assistant": [
      {
        title: "Real-Time Awareness",
        desc: "Check live date, day, time, or live Open-Meteo weather in any city.",
        prompt: "What is today's date, day, and current time?",
      },
      {
        title: "Vision & Image OCR",
        desc: "Drop a screenshot, receipt, or diagram to extract text and analyze visuals.",
        prompt: "What can you analyze when I upload or drag-and-drop an image?",
      },
      {
        title: "Logic & Math Solving",
        desc: "Reason cleanly through word problems, arithmetic, and follow-up turns.",
        prompt: "A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. How much does the ball cost?",
      },
      {
        title: "Multilingual Replies",
        desc: "Ask in English, Hindi, or Hinglish and CortexAI replies in your language.",
        prompt: "Explain how TF-IDF cosine similarity works in 3 concise points.",
      },
    ],
    "Document RAG": [
      {
        title: "Summarize Document",
        desc: "Get a concise Page-1 overview and main takeaways from your uploaded files.",
        prompt: "Summarize the uploaded document with key takeaways and page citations.",
      },
      {
        title: "Extract Key Details",
        desc: "Locate names, dates, skills, or contact details with keyword-boosted scoring.",
        prompt: "Extract the main person, skills, and contact details from the uploaded document.",
      },
      {
        title: "Verify Specific Claims",
        desc: "Run TF-IDF + keyword retrieval across all pages with inline citations.",
        prompt: "What key findings or recommendations are mentioned in the uploaded documents?",
      },
      {
        title: "Cross-Page Synthesis",
        desc: "Synthesize evidence across passages and inspect cosine confidence.",
        prompt: "List the top conclusions supported by my knowledge base files.",
      },
    ],
    "Data Analyst": [
      {
        title: "Exact Factual Lookup",
        desc: "Query exact min, max, sum, mean, or top-performing rows without noise.",
        prompt: "Which row or category has the highest value in the uploaded CSV?",
      },
      {
        title: "Feature Correlations",
        desc: "Identify the strongest positive and negative Pearson correlations.",
        prompt: "What are the strongest feature correlations in the uploaded dataset?",
      },
      {
        title: "Dynamic Doughnut & Bar",
        desc: "Request bar, line, or doughnut charts tailored to specific CSV columns.",
        prompt: "Show overview charts for categorical distribution and numeric trends.",
      },
      {
        title: "Data Quality Audit",
        desc: "Spot missing values, column types, and wide min-max spreads.",
        prompt: "Highlight any missing values, column stats, or data quality issues.",
      },
    ],
    "Code Architect": [
      {
        title: "Clean Idiomatic Code",
        desc: "Generate concise, readable functions and algorithms without over-engineering.",
        prompt: "Write a clean Python function to check if a string is a valid palindrome.",
      },
      {
        title: "Flask REST Endpoint",
        desc: "Design modular API routes with validation and structured JSON responses.",
        prompt: "Show a minimal Flask POST endpoint with JSON validation and error handling.",
      },
      {
        title: "SQL Query Crafting",
        desc: "Build clean aggregations, joins, and indexed analytics queries.",
        prompt: "Write a SQL query to find the top 5 categories by total revenue.",
      },
      {
        title: "System Architecture",
        desc: "Get structured architectural trade-offs when designing full pipelines.",
        prompt: "Design a lightweight RAG microservice architecture suitable for a 512 MB cloud container.",
      },
    ],
  };

  function renderQuickChips(mode) {
    if (!els.quickChips) return;
    els.quickChips.innerHTML = "";
    const chips = MODE_QUICK_CHIPS[mode] || MODE_QUICK_CHIPS["General Assistant"];
    chips.forEach((chip) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "quick-chip";
      btn.textContent = chip.label;
      btn.addEventListener("click", () => {
        setMode(mode);
        sendMessage(chip.prompt);
      });
      els.quickChips.appendChild(btn);
    });
  }

  function renderStarterCards(mode) {
    const cardsConfig = MODE_STARTER_PROMPTS[mode] || MODE_STARTER_PROMPTS["General Assistant"];
    els.starterCards.forEach((card, idx) => {
      const cfg = cardsConfig[idx];
      if (!cfg) return;
      card.dataset.mode = mode;
      card.dataset.prompt = cfg.prompt;
      const badgeEl = card.querySelector(".starter-badge");
      const titleEl = card.querySelector(".starter-title");
      const descEl = card.querySelector(".starter-desc");
      if (badgeEl) badgeEl.textContent = mode;
      if (titleEl) titleEl.textContent = cfg.title;
      if (descEl) descEl.textContent = cfg.desc;
    });
  }

  function updatePlaceholder(mode) {
    const map = isMobileViewport() ? MOBILE_PLACEHOLDERS : MODE_PLACEHOLDERS;
    els.chatInput.placeholder = map[mode] || map["General Assistant"];
  }

  function setMode(mode) {
    state.activeMode = mode;
    els.modePills.forEach((pill) => {
      const active = pill.dataset.mode === mode;
      pill.classList.toggle("is-active", active);
      pill.setAttribute("aria-selected", String(active));
    });
    els.mobileModeBtns.forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.mode === mode);
    });
    if (els.mobileActiveModeBadge) {
      els.mobileActiveModeBadge.textContent = mode;
    }

    renderQuickChips(mode);
    renderStarterCards(mode);
    updatePlaceholder(mode);

    const activeSession = getActiveSession();
    if (activeSession) {
      activeSession.mode = mode;
      saveSessions();
    }
  }

  /* -------------------- Chat Sessions & 3-Dots / Long-Press Menu -------------------- */
  function loadSessions() {
    try {
      const raw = localStorage.getItem(STORAGE_KEYS.SESSIONS);
      state.sessions = raw ? JSON.parse(raw) : [];
    } catch {
      state.sessions = [];
    }

    if (!Array.isArray(state.sessions) || state.sessions.length === 0) {
      createNewSession(false);
    } else {
      const savedActive = localStorage.getItem(STORAGE_KEYS.ACTIVE_SESSION);
      const found = state.sessions.find((s) => s.id === savedActive);
      state.activeSessionId = found ? found.id : state.sessions[0].id;
    }
  }

  function saveSessions() {
    try {
      localStorage.setItem(STORAGE_KEYS.SESSIONS, JSON.stringify(state.sessions));
      if (state.activeSessionId) {
        localStorage.setItem(STORAGE_KEYS.ACTIVE_SESSION, state.activeSessionId);
      }
    } catch {
      // Ignore quota errors
    }
  }

  function getActiveSession() {
    return state.sessions.find((s) => s.id === state.activeSessionId) || null;
  }

  function getOrderedSessions() {
    const pinned = state.sessions.filter((s) => s.pinned);
    const unpinned = state.sessions.filter((s) => !s.pinned);
    return [...pinned, ...unpinned];
  }

  function createNewSession(render = true) {
    stopSpeaking();
    closeSessionContextMenu();
    const session = {
      id: generateId(),
      title: "New Conversation",
      mode: state.activeMode || "General Assistant",
      pinned: false,
      updatedAt: Date.now(),
      messages: [],
    };
    state.sessions.unshift(session);
    state.activeSessionId = session.id;
    saveSessions();
    if (render) {
      renderSessionList();
      renderActiveSession();
      if (isMobileViewport()) closeMobileDrawer();
      els.chatInput.focus();
    }
  }

  function deleteSession(sessionId) {
    state.sessions = state.sessions.filter((s) => s.id !== sessionId);
    if (state.sessions.length === 0) {
      createNewSession(true);
      return;
    }
    if (state.activeSessionId === sessionId) {
      state.activeSessionId = getOrderedSessions()[0].id;
    }
    saveSessions();
    renderSessionList();
    renderActiveSession();
  }

  function exportSessionMarkdown(sessionId) {
    const sess = state.sessions.find((s) => s.id === sessionId);
    if (!sess) return;
    const lines = [`# ${sess.title || "CortexAI Conversation"}`, ""];
    (sess.messages || []).forEach((m) => {
      const speaker = m.role === "user" ? "**You**" : `**CortexAI (${m.mode || "Assistant"})**`;
      lines.push(`${speaker}:\n\n${m.content || ""}\n\n---\n`);
    });
    const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const safeName = (sess.title || "cortexai-chat")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-|-$/g, "");
    a.href = url;
    a.download = `${safeName || "cortexai-chat"}.md`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    showToast("Saved chat transcript (.md).");
  }

  function startInlineRename(sessionId) {
    const li = els.sessionList.querySelector(`[data-session-id="${sessionId}"]`);
    const sess = state.sessions.find((s) => s.id === sessionId);
    if (!li || !sess) return;

    const titleEl = li.querySelector(".session-title");
    if (!titleEl) return;

    const input = document.createElement("input");
    input.type = "text";
    input.className = "session-rename-input";
    input.value = sess.title || "New Conversation";
    titleEl.replaceWith(input);
    input.focus();
    input.select();

    let finished = false;
    const finish = (save) => {
      if (finished) return;
      finished = true;
      if (save) {
        const nextTitle = input.value.trim();
        if (nextTitle) {
          sess.title = nextTitle;
          saveSessions();
        }
      }
      renderSessionList();
    };

    input.addEventListener("click", (e) => e.stopPropagation());
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        finish(true);
      } else if (e.key === "Escape") {
        e.preventDefault();
        finish(false);
      }
    });
    input.addEventListener("blur", () => finish(true));
  }

  function openSessionContextMenu(sessionId, anchorX, anchorY) {
    const sess = state.sessions.find((s) => s.id === sessionId);
    if (!sess) return;
    state.contextSessionId = sessionId;
    els.ctxPinLabel.textContent = sess.pinned ? "Unpin Session" : "Pin Session";
    els.sessionContextMenu.hidden = false;

    const menuRect = els.sessionContextMenu.getBoundingClientRect();
    const x = Math.min(anchorX, window.innerWidth - menuRect.width - 12);
    const y = Math.min(anchorY, window.innerHeight - menuRect.height - 12);
    els.sessionContextMenu.style.left = `${Math.max(10, x)}px`;
    els.sessionContextMenu.style.top = `${Math.max(10, y)}px`;
  }

  function closeSessionContextMenu() {
    els.sessionContextMenu.hidden = true;
    state.contextSessionId = null;
  }

  function renderSessionList() {
    els.sessionList.innerHTML = "";
    const ordered = getOrderedSessions();
    els.sessionCountBadge.textContent = String(ordered.length);

    ordered.forEach((sess) => {
      const li = document.createElement("li");
      li.className = `session-item${sess.id === state.activeSessionId ? " is-active" : ""}`;
      li.dataset.sessionId = sess.id;

      if (sess.pinned) {
        const pinDot = document.createElement("span");
        pinDot.className = "session-pin-dot";
        pinDot.title = "Pinned";
        li.appendChild(pinDot);
      }

      const titleSpan = document.createElement("span");
      titleSpan.className = "session-title";
      titleSpan.textContent = sess.title || "Untitled Chat";

      const menuBtn = document.createElement("button");
      menuBtn.className = "session-menu-btn";
      menuBtn.type = "button";
      menuBtn.title = "Session options";
      menuBtn.setAttribute("aria-label", "Session options");
      menuBtn.innerHTML =
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor"><circle cx="12" cy="5" r="2"/><circle cx="12" cy="12" r="2"/><circle cx="12" cy="19" r="2"/></svg>';

      menuBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const rect = menuBtn.getBoundingClientRect();
        openSessionContextMenu(sess.id, rect.right + 4, rect.bottom + 4);
      });

      // Mobile 500ms long-press gesture for floating context menu
      let pressTimer = null;
      li.addEventListener(
        "touchstart",
        (e) => {
          const touch = e.touches[0];
          const tx = touch ? touch.clientX : 80;
          const ty = touch ? touch.clientY : 120;
          pressTimer = setTimeout(() => {
            state.suppressNextSessionClick = true;
            openSessionContextMenu(sess.id, tx, ty);
          }, 500);
        },
        { passive: true }
      );
      const cancelPress = () => {
        if (pressTimer) {
          clearTimeout(pressTimer);
          pressTimer = null;
        }
      };
      li.addEventListener("touchend", cancelPress, { passive: true });
      li.addEventListener("touchmove", cancelPress, { passive: true });
      li.addEventListener("touchcancel", cancelPress, { passive: true });

      li.addEventListener("click", () => {
        if (state.suppressNextSessionClick) {
          state.suppressNextSessionClick = false;
          return;
        }
        closeSessionContextMenu();
        stopSpeaking();
        state.activeSessionId = sess.id;
        saveSessions();
        renderSessionList();
        renderActiveSession();
        if (isMobileViewport()) closeMobileDrawer();
      });

      li.appendChild(titleSpan);
      li.appendChild(menuBtn);
      els.sessionList.appendChild(li);
    });
  }

  /* -------------------- Knowledge Base Sync, Drag-and-Drop & Image Vision -------------------- */
  async function refreshKnowledgeBase() {
    try {
      const resp = await fetch("/api/documents");
      if (!resp.ok) return;
      const data = await resp.json();
      renderKnowledgeBase(data.documents || []);
    } catch {
      // Silent retry on next interaction
    }
  }

  function renderKnowledgeBase(docs) {
    els.kbCountBadge.textContent = String(docs.length);
    els.kbDocList.innerHTML = "";

    if (!docs.length) {
      const empty = document.createElement("p");
      empty.className = "kb-empty-state";
      empty.innerHTML =
        "Upload <code>.pdf</code>, <code>.txt</code>, <code>.md</code>, <code>.csv</code>, or images to analyze in your session.";
      els.kbDocList.appendChild(empty);
      return;
    }

    docs.forEach((doc) => {
      const card = document.createElement("div");
      card.className = "kb-badge";

      const info = document.createElement("div");
      info.className = "kb-badge-info";

      const name = document.createElement("div");
      name.className = "kb-badge-name";
      name.title = doc.filename;
      name.textContent = doc.filename;

      const meta = document.createElement("div");
      meta.className = "kb-badge-meta";

      const extTag = document.createElement("span");
      extTag.className = "kb-type-tag";
      extTag.textContent = (doc.extension || "").replace(".", "") || "file";

      const detail = document.createElement("span");
      if (doc.file_type === "csv") {
        detail.textContent = `${doc.row_count ?? 0} rows · ${doc.column_count ?? 0} cols`;
      } else if (doc.file_type === "image") {
        detail.textContent = doc.mime_type || "image";
      } else {
        detail.textContent = `${doc.chunk_count ?? 0} chunks · ${doc.pages_processed ?? 1}p`;
      }

      meta.appendChild(extTag);
      meta.appendChild(detail);
      info.appendChild(name);
      info.appendChild(meta);

      const removeBtn = document.createElement("button");
      removeBtn.className = "kb-remove-btn";
      removeBtn.type = "button";
      removeBtn.title = `Remove ${doc.filename}`;
      removeBtn.setAttribute("aria-label", `Remove ${doc.filename}`);
      removeBtn.innerHTML =
        '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M18 6 6 18M6 6l12 12"/></svg>';

      removeBtn.addEventListener("click", () => deleteKnowledgeDoc(doc.doc_id || doc.id, doc.filename));

      card.appendChild(info);
      card.appendChild(removeBtn);
      els.kbDocList.appendChild(card);
    });
  }

  async function deleteKnowledgeDoc(docId, filename) {
    try {
      const resp = await fetch(`/api/documents/${encodeURIComponent(docId)}`, {
        method: "DELETE",
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        showToast(err.error || "Failed to remove file.", true);
        return;
      }
      showToast(`Removed ${filename} from knowledge base.`);
      await refreshKnowledgeBase();
    } catch {
      showToast("Network error while removing document.", true);
    }
  }

  function clearPendingImage() {
    state.pendingImage = null;
    els.imagePreviewBar.hidden = true;
    els.imagePreviewThumb.removeAttribute("src");
  }

  function attachImageForVision(file) {
    if (file.size > MAX_UPLOAD_BYTES) {
      showToast("Image exceeds the 10 MB limit.", true);
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = String(reader.result || "");
      const commaIdx = dataUrl.indexOf(",");
      if (commaIdx === -1) {
        showToast("Unable to read image file.", true);
        return;
      }
      const b64 = dataUrl.slice(commaIdx + 1);
      const mimeType = file.type || "image/png";
      state.pendingImage = {
        filename: file.name,
        mime_type: mimeType,
        data_base64: b64,
        dataUrl,
        sizeBytes: file.size,
      };
      els.imagePreviewThumb.src = dataUrl;
      els.imagePreviewName.textContent = file.name;
      els.imagePreviewSize.textContent = `${formatBytes(file.size)} · Vision OCR`;
      els.imagePreviewBar.hidden = false;
      els.chatInput.focus();
      showToast(`Attached ${file.name} for Vision / OCR.`);
    };
    reader.onerror = () => showToast("Failed to read image file.", true);
    reader.readAsDataURL(file);
  }

  async function handleFileUpload(file) {
    if (!file) return;
    const ext = `.${(file.name.split(".").pop() || "").toLowerCase()}`;
    if (IMAGE_EXTENSIONS.has(ext) || (file.type && file.type.startsWith("image/"))) {
      attachImageForVision(file);
      els.fileInput.value = "";
      return;
    }

    const formData = new FormData();
    formData.append("file", file);

    els.uploadBtn.disabled = true;
    showToast(`Indexing ${file.name}...`);

    try {
      const t0 = performance.now();
      const resp = await fetch("/api/upload", {
        method: "POST",
        body: formData,
      });
      const latencyMs = Math.round(performance.now() - t0);
      const data = await resp.json();

      if (!resp.ok) {
        showToast(data.error || "Upload failed.", true);
        return;
      }

      await refreshKnowledgeBase();
      showToast(`Indexed ${data.filename} (${data.chunk_count} chunks).`);

      if (data.profile && Array.isArray(data.charts)) {
        setMode("Data Analyst");
        appendAssistantCard({
          role: "assistant",
          mode: "Data Analyst",
          engine: "tabular-ml",
          detectedLang: "en-IN",
          latencyMs,
          content: `**CSV Profiling Complete for \`${data.filename}\`**\n\n${data.profile.summary_text}`,
          citations: [],
          charts: data.charts,
        });
      } else {
        setMode("Document RAG");
      }
    } catch {
      showToast("Upload failed due to a network error.", true);
    } finally {
      els.uploadBtn.disabled = false;
      els.fileInput.value = "";
    }
  }

  /* -------------------- Message Rendering, Code Copy, Citations & Charts -------------------- */
  function clearChartInstances() {
    state.chartInstances.forEach((c) => {
      try {
        c.destroy();
      } catch {
        // Ignore cleanup errors
      }
    });
    state.chartInstances = [];
  }

  async function copyTextToClipboard(text) {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch {
        // Fall through to execCommand
      }
    }
    try {
      const helper = document.createElement("textarea");
      helper.value = text;
      helper.setAttribute("readonly", "");
      helper.style.position = "fixed";
      helper.style.opacity = "0";
      document.body.appendChild(helper);
      helper.select();
      const copied = document.execCommand("copy");
      document.body.removeChild(helper);
      return copied;
    } catch {
      return false;
    }
  }

  function enhanceCodeBlocks(container) {
    const pres = container.querySelectorAll("pre");
    pres.forEach((pre) => {
      if (pre.parentElement && pre.parentElement.classList.contains("code-block-wrap")) return;
      const codeEl = pre.querySelector("code");
      if (!codeEl) return;

      if (window.hljs && typeof window.hljs.highlightElement === "function") {
        window.hljs.highlightElement(codeEl);
      }

      const langMatch = codeEl.className.match(/language-([\w-]+)/);
      const langLabel = langMatch ? langMatch[1] : "code";

      const wrap = document.createElement("div");
      wrap.className = "code-block-wrap";

      const header = document.createElement("div");
      header.className = "code-block-header";

      const langSpan = document.createElement("span");
      langSpan.textContent = langLabel;

      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "code-copy-btn";
      copyBtn.textContent = "Copy";

      copyBtn.addEventListener("click", async () => {
        const ok = await copyTextToClipboard(codeEl.textContent || "");
        if (ok) {
          copyBtn.textContent = "Copied!";
          setTimeout(() => {
            copyBtn.textContent = "Copy";
          }, 1600);
        } else {
          showToast("Clipboard permission denied.", true);
        }
      });

      header.appendChild(langSpan);
      header.appendChild(copyBtn);
      pre.parentNode.insertBefore(wrap, pre);
      wrap.appendChild(header);
      wrap.appendChild(pre);
    });
  }

  function renderChartsGrid(charts) {
    if (!Array.isArray(charts) || charts.length === 0) return null;
    if (!window.Chart) return null;

    const grid = document.createElement("div");
    grid.className = "charts-grid";
    const palette = getChartColors();

    charts.forEach((chartCfg) => {
      const card = document.createElement("div");
      card.className = "chart-card";

      const title = document.createElement("h4");
      title.className = "chart-card-title";
      title.textContent = chartCfg.title || "Dataset Chart";

      const wrap = document.createElement("div");
      wrap.className = "chart-canvas-wrap";

      const canvas = document.createElement("canvas");
      wrap.appendChild(canvas);
      card.appendChild(title);
      card.appendChild(wrap);
      grid.appendChild(card);

      const chartType = ["line", "bar", "doughnut"].includes(chartCfg.type) ? chartCfg.type : "bar";
      const isLine = chartType === "line";
      const isDoughnut = chartType === "doughnut";

      const styledDatasets = (chartCfg.datasets || []).map((ds) => ({
        label: ds.label,
        data: ds.data,
        backgroundColor: isDoughnut
          ? palette.doughnutPalette
          : isLine
          ? palette.lineFill
          : palette.barFill,
        borderColor: isDoughnut
          ? "rgba(15, 23, 42, 0.25)"
          : isLine
          ? palette.lineStroke
          : palette.barBorder,
        borderWidth: isLine ? 2.2 : 1.2,
        borderRadius: isLine || isDoughnut ? 0 : 6,
        tension: isLine ? 0.32 : 0,
        fill: isLine,
        pointRadius: isLine ? 2.5 : 0,
      }));

      const options = {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            labels: {
              color: palette.text,
              font: { size: 11 },
            },
          },
        },
      };

      if (!isDoughnut) {
        options.scales = {
          x: {
            ticks: { color: palette.text, maxRotation: 35, font: { size: 10 } },
            grid: { color: palette.grid },
          },
          y: {
            ticks: { color: palette.text, font: { size: 10 } },
            grid: { color: palette.grid },
          },
        };
      }

      const chartInstance = new window.Chart(canvas.getContext("2d"), {
        type: chartType,
        data: {
          labels: chartCfg.labels || [],
          datasets: styledDatasets,
        },
        options,
      });

      state.chartInstances.push(chartInstance);
    });

    return grid;
  }

  function normalizeCitationsForUi(citations) {
    if (!Array.isArray(citations) || citations.length === 0) return [];
    const bestByPage = new Map();
    citations.forEach((cit) => {
      const conf = Number(cit.confidence || 0);
      if (conf < 12) return;
      const key = `${cit.filename || "doc"}::${cit.page ?? 1}`;
      const existing = bestByPage.get(key);
      if (!existing || conf > Number(existing.confidence || 0)) {
        bestByPage.set(key, cit);
      }
    });
    return Array.from(bestByPage.values());
  }

  function renderCitationsDrawer(citations) {
    const filtered = normalizeCitationsForUi(citations);
    if (filtered.length === 0) return null;

    const details = document.createElement("details");
    details.className = "citations-drawer";

    const summary = document.createElement("summary");
    summary.className = "citations-summary";

    const titleSpan = document.createElement("span");
    titleSpan.textContent = `Sources (${filtered.length})`;
    const chevron = document.createElement("span");
    chevron.className = "citations-chevron";
    chevron.textContent = "▾";
    summary.appendChild(titleSpan);
    summary.appendChild(chevron);

    const body = document.createElement("div");
    body.className = "citations-body";

    const chipsRow = document.createElement("div");
    chipsRow.className = "citations-chips-row";
    filtered.forEach((cit) => {
      const chip = document.createElement("span");
      chip.className = "citation-chip";
      const label = document.createElement("span");
      label.textContent = cit.citation;
      const score = document.createElement("span");
      score.className = "citation-score";
      score.textContent = `${cit.confidence}%`;
      chip.appendChild(label);
      chip.appendChild(score);
      chipsRow.appendChild(chip);
    });
    body.appendChild(chipsRow);

    filtered.forEach((cit) => {
      const card = document.createElement("div");
      card.className = "citation-passage-card";

      const head = document.createElement("div");
      head.className = "citation-passage-head";
      const citName = document.createElement("span");
      citName.textContent = cit.citation;
      const citScore = document.createElement("span");
      citScore.className = "citation-score";
      citScore.textContent = `${cit.confidence}% similarity`;
      head.appendChild(citName);
      head.appendChild(citScore);

      const text = document.createElement("p");
      text.className = "citation-passage-text";
      text.textContent = cit.passage;

      card.appendChild(head);
      card.appendChild(text);
      body.appendChild(card);
    });

    details.appendChild(summary);
    details.appendChild(body);
    return details;
  }

  /* -------------------- Humanized Multilingual TTS (speechSynthesis) -------------------- */
  function refreshVoices() {
    if ("speechSynthesis" in window) {
      state.voices = window.speechSynthesis.getVoices() || [];
    }
  }

  function pickNaturalVoice(detectedLang) {
    if (!state.voices.length) refreshVoices();
    const voices = state.voices;
    if (!voices.length) return null;

    const isHindi = detectedLang === "hi-IN";
    const preferredLangs = isHindi ? ["hi-in", "hi"] : ["en-in", "en-us", "en-gb", "en"];

    const matching = voices.filter((v) => {
      const lang = (v.lang || "").toLowerCase();
      return preferredLangs.some((p) => lang.startsWith(p));
    });
    const pool = matching.length ? matching : voices;

    const scoreVoice = (v) => {
      const name = (v.name || "").toLowerCase();
      const lang = (v.lang || "").toLowerCase();
      let score = 0;
      if (name.includes("natural") || name.includes("neural")) score += 50;
      if (name.includes("google")) score += 40;
      if (name.includes("microsoft") && !name.includes("david") && !name.includes("zira")) score += 20;
      if (isHindi && lang.startsWith("hi-in")) score += 15;
      if (!isHindi && lang.startsWith("en-in")) score += 12;
      if (!isHindi && lang.startsWith("en-us")) score += 10;
      return score;
    };

    return pool.slice().sort((a, b) => scoreVoice(b) - scoreVoice(a))[0] || null;
  }

  function stopSpeaking() {
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    if (state.activeSpeechBtn) {
      state.activeSpeechBtn.classList.remove("is-speaking");
      const label = state.activeSpeechBtn.querySelector("span");
      if (label) label.textContent = "Listen";
      state.activeSpeechBtn = null;
    }
  }

  function toggleSpeak(text, btn, detectedLang = "en-IN") {
    if (!("speechSynthesis" in window)) {
      showToast("Text-to-Speech is not supported in this browser.", true);
      return;
    }

    if (state.activeSpeechBtn === btn) {
      stopSpeaking();
      return;
    }

    stopSpeaking();
    const cleaned = stripMarkdownForSpeech(text);
    if (!cleaned) return;

    const utterance = new SpeechSynthesisUtterance(cleaned);
    utterance.lang = detectedLang === "hi-IN" ? "hi-IN" : "en-IN";
    const bestVoice = pickNaturalVoice(utterance.lang);
    if (bestVoice) utterance.voice = bestVoice;
    utterance.rate = 0.96;
    utterance.pitch = 1.02;
    utterance.onend = () => stopSpeaking();
    utterance.onerror = () => stopSpeaking();

    state.activeSpeechBtn = btn;
    btn.classList.add("is-speaking");
    const label = btn.querySelector("span");
    if (label) label.textContent = "Stop";
    window.speechSynthesis.speak(utterance);
  }

  function buildMessageElement(msg, msgIndex = -1) {
    const row = document.createElement("article");
    row.className = `message-row role-${msg.role}`;

    const meta = document.createElement("div");
    meta.className = "message-meta";
    meta.textContent = msg.role === "user" ? "You" : `CortexAI · ${msg.mode || "Assistant"}`;
    row.appendChild(meta);

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    if (msg.role === "user") {
      bubble.textContent = msg.content;
      if (msg.imagePreviewUrl) {
        const thumb = document.createElement("img");
        thumb.className = "message-image-thumb";
        thumb.src = msg.imagePreviewUrl;
        thumb.alt = msg.imageName || "Attached image";
        bubble.appendChild(thumb);
      }
    } else {
      bubble.appendChild(renderMarkdown(msg.content));
      enhanceCodeBlocks(bubble);
    }
    row.appendChild(bubble);

    if (msg.role === "assistant") {
      const chartsGrid = renderChartsGrid(msg.charts);
      if (chartsGrid) row.appendChild(chartsGrid);

      if (Array.isArray(msg.citations) && msg.citations.length > 0) {
        const citationsDrawer = renderCitationsDrawer(msg.citations);
        if (citationsDrawer) row.appendChild(citationsDrawer);
      }

      const telemetry = document.createElement("div");
      telemetry.className = "telemetry-bar";

      const copyRespBtn = document.createElement("button");
      copyRespBtn.type = "button";
      copyRespBtn.className = "copy-response-btn";
      copyRespBtn.title = "Copy full response";
      copyRespBtn.innerHTML =
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg><span>Copy</span>';
      copyRespBtn.addEventListener("click", async () => {
        const ok = await copyTextToClipboard(msg.content || "");
        if (ok) {
          const span = copyRespBtn.querySelector("span");
          span.textContent = "Copied!";
          setTimeout(() => {
            span.textContent = "Copy";
          }, 1500);
        }
      });
      telemetry.appendChild(copyRespBtn);

      const speakBtn = document.createElement("button");
      speakBtn.type = "button";
      speakBtn.className = "speak-btn";
      speakBtn.innerHTML =
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/></svg><span>Listen</span>';
      speakBtn.addEventListener("click", () =>
        toggleSpeak(msg.content, speakBtn, msg.detectedLang || "en-IN")
      );
      telemetry.appendChild(speakBtn);

      const retryBtn = document.createElement("button");
      retryBtn.type = "button";
      retryBtn.className = "retry-btn";
      retryBtn.title = "Regenerate response";
      retryBtn.innerHTML =
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></svg><span>Retry</span>';
      retryBtn.addEventListener("click", () => regenerateMessage(msgIndex, msg));
      telemetry.appendChild(retryBtn);

      row.appendChild(telemetry);
    }

    return row;
  }

  function renderActiveSession() {
    clearChartInstances();
    els.chatFeed.innerHTML = "";
    const session = getActiveSession();
    if (!session) return;

    if (session.mode) {
      setMode(session.mode);
    }

    const hasMessages = session.messages.length > 0;
    els.welcomeScreen.classList.toggle("is-hidden", hasMessages);

    session.messages.forEach((msg, idx) => {
      els.chatFeed.appendChild(buildMessageElement(msg, idx));
    });
    scrollToBottom();
  }

  function appendAssistantCard(msg) {
    const session = getActiveSession();
    if (!session) return;
    session.messages.push(msg);
    const idx = session.messages.length - 1;
    session.updatedAt = Date.now();
    if (session.title === "New Conversation" && msg.content) {
      session.title = msg.content.replace(/[*#`]/g, "").slice(0, 38) || "Dataset Analysis";
    }
    saveSessions();
    renderSessionList();

    els.welcomeScreen.classList.add("is-hidden");
    els.chatFeed.appendChild(buildMessageElement(msg, idx));
    scrollToBottom();
  }

  function showTypingIndicator(mode = state.activeMode) {
    const statusLabel = MODE_THINKING_LABELS[mode] || "Thinking...";
    const row = document.createElement("div");
    row.className = "message-row role-assistant";
    row.id = "typing-indicator-row";

    const meta = document.createElement("div");
    meta.className = "message-meta";
    meta.textContent = `CortexAI · ${mode}`;

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    const wrap = document.createElement("div");
    wrap.className = "typing-indicator-wrap";
    wrap.innerHTML = '<div class="typing-dots"><span></span><span></span><span></span></div>';

    const label = document.createElement("span");
    label.className = "typing-status-text";
    label.textContent = statusLabel;
    wrap.appendChild(label);
    bubble.appendChild(wrap);

    row.appendChild(meta);
    row.appendChild(bubble);
    els.chatFeed.appendChild(row);
    scrollToBottom();
    return row;
  }

  function getClientDatetime() {
    try {
      return new Date().toLocaleString("en-IN", {
        weekday: "long",
        year: "numeric",
        month: "long",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
        timeZoneName: "short",
      });
    } catch {
      return new Date().toString();
    }
  }

  async function requestChatCompletion(message, mode, historyPayload, imagePayload = null) {
    const t0 = performance.now();
    const pKey = cleanApiKeyValue(state.apiSettings.primaryKey);
    const bKey = cleanApiKeyValue(state.apiSettings.backupKey);
    const pProv = detectSlotProvider(state.apiSettings.primaryProvider, pKey);
    const bProv = detectSlotProvider(state.apiSettings.backupProvider, bKey);

    const userSlots = [];
    if (pKey && pProv) userSlots.push({ prov: pProv, key: pKey, rawProv: state.apiSettings.primaryProvider || "auto" });
    if (bKey && bProv) userSlots.push({ prov: bProv, key: bKey, rawProv: state.apiSettings.backupProvider || "auto" });

    const hasBrowserGeminiKey = userSlots.some((s) => s.prov === "gemini");

    const buildBasePayload = (extra = {}) => {
      const payload = {
        message,
        mode,
        history: historyPayload,
        client_datetime: getClientDatetime(),
        ...extra,
      };
      if (imagePayload) {
        payload.image = {
          mime_type: imagePayload.mime_type,
          data_base64: imagePayload.data_base64,
          filename: imagePayload.filename,
        };
      }
      return payload;
    };

    if (hasBrowserGeminiKey) {
      // Prepare RAG citations, CSV charts, Live Weather, and Gemini contents cleanly on backend,
      // then execute Gemini directly from the user's browser (bypassing Render server geo-blocks).
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(buildBasePayload({ client_direct_gemini: true })),
      });
      const data = await resp.json();
      if (!resp.ok || !data.llm_context) {
        return { resp, data, latencyMs: Math.round(performance.now() - t0) };
      }

      const fallbackReasons = [];
      for (const slot of userSlots) {
        if (slot.prov === "gemini") {
          const directRes = await callGeminiDirectInBrowser(slot.key, data.llm_context);
          if (directRes.ok) {
            data.reply = directRes.text;
            data.engine = directRes.model;
            data.fallback_reason = null;
            return { resp, data, latencyMs: Math.round(performance.now() - t0) };
          }
          fallbackReasons.push(`Gemini: ${directRes.error}`);
        } else if (slot.prov === "groq" && !imagePayload) {
          const groqResp = await fetch("/api/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(
              buildBasePayload({
                primary_api_key: slot.key,
                primary_provider: "groq",
                api_key: slot.key,
                provider: "groq",
              })
            ),
          });
          const groqData = await groqResp.json().catch(() => ({}));
          if (groqResp.ok && groqData.engine === "groq") {
            return { resp: groqResp, data: groqData, latencyMs: Math.round(performance.now() - t0) };
          }
          if (groqData.fallback_reason) fallbackReasons.push(groqData.fallback_reason);
        }
      }

      data.engine = "local-nlp";
      if (fallbackReasons.length) {
        data.fallback_reason = fallbackReasons.join(" | ");
      }
      return { resp, data, latencyMs: Math.round(performance.now() - t0) };
    }

    const activeKey = pKey || bKey || undefined;
    const activeProvider = pKey
      ? state.apiSettings.primaryProvider || "auto"
      : bKey
        ? state.apiSettings.backupProvider || "auto"
        : "auto";

    const bodyPayload = buildBasePayload({
      primary_api_key: pKey || undefined,
      primary_provider: state.apiSettings.primaryProvider || "auto",
      backup_api_key: bKey || undefined,
      backup_provider: state.apiSettings.backupProvider || "auto",
      api_key: activeKey,
      provider: activeProvider,
    });

    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(bodyPayload),
    });
    const latencyMs = Math.round(performance.now() - t0);
    const data = await resp.json();
    return { resp, data, latencyMs };
  }

  async function regenerateMessage(assistantIdx, msgRef) {
    if (state.isSending) return;
    const session = getActiveSession();
    if (!session) return;

    const targetIdx =
      assistantIdx >= 0 && session.messages[assistantIdx] === msgRef
        ? assistantIdx
        : session.messages.indexOf(msgRef);
    if (targetIdx === -1) return;

    let userIdx = -1;
    for (let i = targetIdx - 1; i >= 0; i -= 1) {
      if (session.messages[i].role === "user") {
        userIdx = i;
        break;
      }
    }

    const promptText =
      userIdx !== -1
        ? session.messages[userIdx].content
        : "Show overview charts and summary of the uploaded CSV dataset.";
    const modeToUse = msgRef.mode || state.activeMode;

    session.messages =
      userIdx !== -1 ? session.messages.slice(0, userIdx + 1) : session.messages.slice(0, targetIdx);
    saveSessions();
    renderActiveSession();

    const historyEnd = userIdx !== -1 ? userIdx : session.messages.length;
    const historyPayload = session.messages
      .slice(Math.max(0, historyEnd - 8), historyEnd)
      .map((m) => ({ role: m.role, content: m.content }));

    state.isSending = true;
    els.sendBtn.disabled = true;
    const typingRow = showTypingIndicator(modeToUse);

    try {
      const { resp, data, latencyMs } = await requestChatCompletion(
        promptText,
        modeToUse,
        historyPayload
      );
      typingRow.remove();

      if (!resp.ok) {
        showToast(data.error || "Retry request failed.", true);
        return;
      }

      const assistantMsg = {
        role: "assistant",
        content: data.reply || "",
        mode: data.mode || modeToUse,
        engine: data.engine || "local-nlp",
        detectedLang: data.detected_lang || "en-IN",
        citations: data.citations || [],
        charts: data.charts || [],
        latencyMs,
      };

      if (assistantMsg.engine && assistantMsg.engine !== "local-nlp") {
        els.engineIndicator.textContent = assistantMsg.engine;
        els.engineIndicator.title = `Active Engine: ${assistantMsg.engine}`;
      } else {
        els.engineIndicator.textContent = "Local NLP";
        els.engineIndicator.title = data.fallback_reason
          ? `Local NLP (${data.fallback_reason})`
          : "Local NLP Ready";
      }

      session.messages.push(assistantMsg);
      session.updatedAt = Date.now();
      saveSessions();

      els.chatFeed.appendChild(buildMessageElement(assistantMsg, session.messages.length - 1));
      scrollToBottom();
    } catch {
      typingRow.remove();
      showToast("Network error contacting CortexAI server.", true);
    } finally {
      state.isSending = false;
      els.sendBtn.disabled = false;
      els.chatInput.focus();
    }
  }

  /* -------------------- Chat Submission -------------------- */
  async function sendMessage(rawText) {
    const attachedImg = state.pendingImage;
    let message = (rawText || "").trim();
    if (!message && attachedImg) {
      message = "Analyze this image and extract any visible text.";
    }
    if (!message || state.isSending) return;

    const session = getActiveSession();
    if (!session) return;

    state.isSending = true;
    els.sendBtn.disabled = true;

    const userMsg = {
      role: "user",
      content: message,
      mode: state.activeMode,
      imageName: attachedImg ? attachedImg.filename : undefined,
      imagePreviewUrl: attachedImg ? attachedImg.dataUrl : undefined,
    };

    session.messages.push(userMsg);
    const userIdx = session.messages.length - 1;
    if (session.title === "New Conversation") {
      session.title = message.length > 40 ? `${message.slice(0, 40)}...` : message;
    }
    session.updatedAt = Date.now();
    saveSessions();
    renderSessionList();

    els.welcomeScreen.classList.add("is-hidden");
    els.chatFeed.appendChild(buildMessageElement(userMsg, userIdx));
    els.chatInput.value = "";
    clearPendingImage();
    autoResizeTextarea();
    scrollToBottom();

    const typingRow = showTypingIndicator(state.activeMode);
    const historyPayload = session.messages
      .slice(-9, -1)
      .map((m) => ({ role: m.role, content: m.content }));

    try {
      const { resp, data, latencyMs } = await requestChatCompletion(
        message,
        state.activeMode,
        historyPayload,
        attachedImg
      );

      typingRow.remove();

      if (!resp.ok) {
        showToast(data.error || "Chat request failed.", true);
        return;
      }

      const assistantMsg = {
        role: "assistant",
        content: data.reply || "",
        mode: data.mode || state.activeMode,
        engine: data.engine || "local-nlp",
        detectedLang: data.detected_lang || "en-IN",
        citations: data.citations || [],
        charts: data.charts || [],
        latencyMs,
      };

      if (assistantMsg.engine && assistantMsg.engine !== "local-nlp") {
        els.engineIndicator.textContent = assistantMsg.engine;
        els.engineIndicator.title = `Active Engine: ${assistantMsg.engine}`;
      } else {
        els.engineIndicator.textContent = "Local NLP";
        els.engineIndicator.title = data.fallback_reason
          ? `Local NLP (${data.fallback_reason})`
          : "Local NLP Ready";
      }

      session.messages.push(assistantMsg);
      session.updatedAt = Date.now();
      saveSessions();

      els.chatFeed.appendChild(buildMessageElement(assistantMsg, session.messages.length - 1));
      scrollToBottom();
    } catch {
      typingRow.remove();
      showToast("Network error contacting CortexAI server.", true);
    } finally {
      state.isSending = false;
      els.sendBtn.disabled = false;
      els.chatInput.focus();
    }
  }

  /* -------------------- Voice-to-Text (SpeechRecognition) -------------------- */
  function initVoiceInput() {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
      els.micBtn.addEventListener("click", () => {
        showToast("Voice recognition is not supported in this browser.", true);
      });
      return;
    }

    const recognition = new SpeechRec();
    recognition.lang = "en-IN";
    recognition.interimResults = true;
    recognition.continuous = false;
    state.recognition = recognition;

    let baseText = "";

    recognition.onstart = () => {
      state.isRecording = true;
      baseText = els.chatInput.value ? `${els.chatInput.value.trim()} ` : "";
      els.micBtn.classList.add("is-recording");
      els.micBtn.title = "Stop listening";
    };

    recognition.onresult = (event) => {
      let transcript = "";
      for (let i = 0; i < event.results.length; i += 1) {
        transcript += event.results[i][0].transcript;
      }
      els.chatInput.value = `${baseText}${transcript}`.trimStart();
      autoResizeTextarea();
    };

    recognition.onerror = (event) => {
      if (event.error !== "aborted") {
        showToast(`Voice input error: ${event.error}`, true);
      }
    };

    recognition.onend = () => {
      state.isRecording = false;
      els.micBtn.classList.remove("is-recording");
      els.micBtn.title = "Voice input";
    };

    els.micBtn.addEventListener("click", () => {
      if (state.isRecording) {
        recognition.stop();
      } else {
        try {
          recognition.start();
        } catch {
          recognition.stop();
        }
      }
    });
  }

  /* -------------------- Drag & Drop Workspace Handlers -------------------- */
  function bindDragAndDrop() {
    const target = els.mainCanvas;
    target.addEventListener("dragenter", (e) => {
      e.preventDefault();
      state.dragCounter += 1;
      els.dropOverlay.hidden = false;
    });

    target.addEventListener("dragover", (e) => {
      e.preventDefault();
    });

    target.addEventListener("dragleave", (e) => {
      e.preventDefault();
      state.dragCounter = Math.max(0, state.dragCounter - 1);
      if (state.dragCounter === 0) {
        els.dropOverlay.hidden = true;
      }
    });

    target.addEventListener("drop", (e) => {
      e.preventDefault();
      state.dragCounter = 0;
      els.dropOverlay.hidden = true;
      const file = e.dataTransfer?.files?.[0];
      if (file) handleFileUpload(file);
    });
  }

  /* -------------------- Event Listeners & Bootstrap -------------------- */
  function bindEvents() {
    els.themeToggleBtn.addEventListener("click", toggleTheme);
    if (els.mobileThemeBtn) {
      els.mobileThemeBtn.addEventListener("click", toggleTheme);
    }
    els.newChatBtn.addEventListener("click", () => createNewSession(true));

    els.modePills.forEach((pill) => {
      pill.addEventListener("click", () => {
        setMode(pill.dataset.mode);
      });
    });

    els.mobileModeBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        setMode(btn.dataset.mode);
        closeMobileDrawer();
      });
    });

    window.addEventListener("resize", () => updatePlaceholder(state.activeMode));

    els.starterCards.forEach((card) => {
      card.addEventListener("click", () => {
        const mode = card.dataset.mode || "General Assistant";
        const prompt = card.dataset.prompt || "";
        setMode(mode);
        sendMessage(prompt);
      });
    });

    els.chatForm.addEventListener("submit", (e) => {
      e.preventDefault();
      sendMessage(els.chatInput.value);
    });

    els.chatInput.addEventListener("input", autoResizeTextarea);
    els.chatInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage(els.chatInput.value);
      }
    });

    els.uploadBtn.addEventListener("click", () => els.fileInput.click());
    els.fileInput.addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      if (file) handleFileUpload(file);
    });
    els.imagePreviewRemove.addEventListener("click", clearPendingImage);

    // Session 3-Dots Context Menu Actions
    els.ctxRenameBtn.addEventListener("click", () => {
      const id = state.contextSessionId;
      closeSessionContextMenu();
      if (id) startInlineRename(id);
    });

    els.ctxPinBtn.addEventListener("click", () => {
      const id = state.contextSessionId;
      closeSessionContextMenu();
      const sess = state.sessions.find((s) => s.id === id);
      if (sess) {
        sess.pinned = !sess.pinned;
        saveSessions();
        renderSessionList();
      }
    });

    els.ctxExportBtn.addEventListener("click", () => {
      const id = state.contextSessionId;
      closeSessionContextMenu();
      if (id) exportSessionMarkdown(id);
    });

    els.ctxDeleteBtn.addEventListener("click", () => {
      const id = state.contextSessionId;
      closeSessionContextMenu();
      if (id) deleteSession(id);
    });

    document.addEventListener("click", (e) => {
      if (!els.sessionContextMenu.hidden && !els.sessionContextMenu.contains(e.target)) {
        closeSessionContextMenu();
      }
    });

    // Dual-Slot Settings Modal
    els.apiSettingsBtn.addEventListener("click", openSettingsModal);
    els.settingsCloseBtn.addEventListener("click", closeSettingsModal);
    els.settingsModal.addEventListener("click", (e) => {
      if (e.target === els.settingsModal) closeSettingsModal();
    });

    els.primaryEyeBtn.addEventListener("click", () => toggleKeyVisibility(els.primaryApiKeyInput));
    els.backupEyeBtn.addEventListener("click", () => toggleKeyVisibility(els.backupApiKeyInput));

    els.primaryClearBtn.addEventListener("click", () => {
      state.apiSettings.primaryKey = "";
      state.apiSettings.primaryProvider = "auto";
      saveApiSettings();
      clearTestDiagnostics();
      showToast("Cleared Primary API key slot.");
    });

    els.backupClearBtn.addEventListener("click", () => {
      state.apiSettings.backupKey = "";
      state.apiSettings.backupProvider = "auto";
      saveApiSettings();
      clearTestDiagnostics();
      showToast("Cleared Backup API key slot.");
    });

    if (els.testConnectionBtn) {
      els.testConnectionBtn.addEventListener("click", handleTestConnection);
    }

    els.clearAllKeysBtn.addEventListener("click", () => {
      state.apiSettings = {
        primaryProvider: "auto",
        primaryKey: "",
        backupProvider: "auto",
        backupKey: "",
      };
      saveApiSettings();
      clearTestDiagnostics();
      showToast("Cleared both API key slots. Using Local NLP or server .env.");
    });

    els.settingsForm.addEventListener("submit", (e) => {
      e.preventDefault();
      state.apiSettings = {
        primaryProvider: els.primaryProviderSelect.value || "auto",
        primaryKey: cleanApiKeyValue(els.primaryApiKeyInput.value),
        backupProvider: els.backupProviderSelect.value || "auto",
        backupKey: cleanApiKeyValue(els.backupApiKeyInput.value),
      };
      saveApiSettings();
      closeSettingsModal();
      showToast("API failover settings saved locally.");
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeSettingsModal();
        closeSessionContextMenu();
        closeMobileDrawer();
      }
    });
  }

  function init() {
    initTheme();
    initSidebar();
    loadApiSettings();
    loadSessions();
    renderSessionList();
    renderActiveSession();
    initVoiceInput();
    bindDragAndDrop();
    bindEvents();
    refreshVoices();
    if ("speechSynthesis" in window && "onvoiceschanged" in window.speechSynthesis) {
      window.speechSynthesis.onvoiceschanged = refreshVoices;
    }
    refreshKnowledgeBase();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
