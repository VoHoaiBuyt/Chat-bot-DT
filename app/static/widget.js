(function (window, document) {
  "use strict";

  var VERSION = "1.0.0";
  var HOST_ID = "dt-chat-widget-root";
  var GLOBAL_FLAG = "__DT_CHAT_WIDGET_MOUNTED__";

  if (window[GLOBAL_FLAG] || document.getElementById(HOST_ID)) {
    return;
  }

  var capturedScript = document.currentScript;

  var DEFAULTS = {
    title: "DT Food",
    subtitle: "Trợ lý AI hỗ trợ 24/7",
    primary_color: "#0F766E",
    position: "bottom-right",
    avatar_url: "",
    welcome_message:
      "Dạ em chào anh/chị ạ! Em là Trợ lý AI của DT Food, rất vui được hỗ trợ anh/chị. Anh/chị đang cần tư vấn sản phẩm hay thông tin gì ạ?",
    teaser_text: "Cần tư vấn sản phẩm? Nhắn em ngay nhé!",
    placeholder: "Nhập câu hỏi của anh/chị...",
    quick_replies: [
      "Tư vấn sản phẩm nổi bật",
      "Chính sách giao hàng & phí ship",
      "Tôi muốn đặt hàng"
    ],
    support_contacts: {
      hotline: "",
      zalo_url: "",
      messenger_url: "",
      email: ""
    },
    show_sources: false,
    open: false
  };

  var HEX_COLOR_RE = /^#[0-9a-fA-F]{6}$/;
  var memoryStorage = Object.create(null);

  function findWidgetScript() {
    if (capturedScript && capturedScript.tagName === "SCRIPT") {
      return capturedScript;
    }
    var scripts = document.getElementsByTagName("script");
    for (var i = scripts.length - 1; i >= 0; i -= 1) {
      var s = scripts[i];
      var src = s.getAttribute("src") || "";
      if (src.indexOf("/widget/embed.js") !== -1 || src.indexOf("/static/widget.js") !== -1) {
        return s;
      }
    }
    return null;
  }

  function trimTrailingSlashes(url) {
    return String(url || "").trim().replace(/\/+$/, "");
  }

  function detectApiBase(scriptEl) {
    if (scriptEl) {
      var rawSrc = scriptEl.getAttribute("src") || scriptEl.src || "";
      if (rawSrc) {
        try {
          var parsed = new URL(rawSrc, window.location.href);
          if (parsed.protocol === "http:" || parsed.protocol === "https:") {
            return trimTrailingSlashes(parsed.origin);
          }
        } catch (_err) {
          // Ignore malformed script src
        }
      }
    }
    if (window.location && window.location.origin && window.location.origin !== "null") {
      return trimTrailingSlashes(window.location.origin);
    }
    return "";
  }

  function parseBoolean(val) {
    if (typeof val === "boolean") {
      return val;
    }
    if (typeof val === "string") {
      var norm = val.trim().toLowerCase();
      if (norm === "true" || norm === "1" || norm === "yes") {
        return true;
      }
      if (norm === "false" || norm === "0" || norm === "no") {
        return false;
      }
    }
    return undefined;
  }

  function validateHexColor(color) {
    if (typeof color === "string") {
      var trimmed = color.trim();
      if (HEX_COLOR_RE.test(trimmed)) {
        return trimmed;
      }
    }
    return DEFAULTS.primary_color;
  }

  function darkenHex(hex, amount) {
    var clean = validateHexColor(hex).slice(1);
    var r = Math.max(0, parseInt(clean.slice(0, 2), 16) - amount);
    var g = Math.max(0, parseInt(clean.slice(2, 4), 16) - amount);
    var b = Math.max(0, parseInt(clean.slice(4, 6), 16) - amount);
    return (
      "#" +
      [r, g, b]
        .map(function (n) {
          var s = n.toString(16);
          return s.length === 1 ? "0" + s : s;
        })
        .join("")
    );
  }

  function hexToRgba(hex, alpha) {
    var clean = validateHexColor(hex).slice(1);
    var r = parseInt(clean.slice(0, 2), 16);
    var g = parseInt(clean.slice(2, 4), 16);
    var b = parseInt(clean.slice(4, 6), 16);
    return "rgba(" + r + ", " + g + ", " + b + ", " + alpha + ")";
  }

  function sanitizeHttpUrl(value) {
    if (typeof value !== "string") {
      return "";
    }
    var trimmed = value.trim();
    if (!trimmed) {
      return "";
    }
    try {
      var parsed = new URL(trimmed);
      if (parsed.protocol === "http:" || parsed.protocol === "https:") {
        return parsed.href;
      }
    } catch (_err) {
      return "";
    }
    return "";
  }

  function sanitizeTelHref(value) {
    if (typeof value !== "string") {
      return "";
    }
    var trimmed = value.trim();
    if (!trimmed) {
      return "";
    }
    var cleaned = trimmed.replace(/[\s.\-()]/g, "");
    if (/^\+?\d{6,15}$/.test(cleaned)) {
      return "tel:" + cleaned;
    }
    return "";
  }

  function sanitizeMailtoHref(value) {
    if (typeof value !== "string") {
      return "";
    }
    var trimmed = value.trim();
    if (!trimmed) {
      return "";
    }
    if (/^[^\s<>'"@]+@[^\s<>'"@]+\.[^\s<>'"@]+$/.test(trimmed)) {
      return "mailto:" + trimmed;
    }
    return "";
  }

  function sanitizePosition(pos) {
    return pos === "bottom-left" ? "bottom-left" : "bottom-right";
  }

  function sanitizeQuickReplies(list) {
    if (!Array.isArray(list)) {
      return DEFAULTS.quick_replies.slice();
    }
    var out = [];
    var hadPlaceholder = false;
    for (var i = 0; i < list.length && out.length < 8; i += 1) {
      if (typeof list[i] === "string") {
        var s = list[i].trim();
        if (s.toLowerCase() === "string") {
          hadPlaceholder = true;
          continue;
        }
        if (s) {
          out.push(s.slice(0, 120));
        }
      }
    }
    if (out.length === 0 && list.length > 0 && hadPlaceholder) {
      return DEFAULTS.quick_replies.slice();
    }
    return out;
  }

  function sanitizeSupportContacts(raw) {
    var src = raw && typeof raw === "object" ? raw : {};
    return {
      hotline: typeof src.hotline === "string" ? src.hotline.trim() : "",
      zalo_url: sanitizeHttpUrl(src.zalo_url),
      messenger_url: sanitizeHttpUrl(src.messenger_url),
      email: typeof src.email === "string" ? src.email.trim() : ""
    };
  }

  function readWindowConfig() {
    var raw = window.DTChatWidgetConfig;
    if (!raw || typeof raw !== "object") {
      return {};
    }
    var out = {};
    if (typeof raw.apiBase === "string" && raw.apiBase.trim()) {
      out.apiBase = trimTrailingSlashes(raw.apiBase);
    } else if (typeof raw.api_base === "string" && raw.api_base.trim()) {
      out.apiBase = trimTrailingSlashes(raw.api_base);
    }
    if (typeof raw.widgetKey === "string") {
      out.widgetKey = raw.widgetKey.trim();
    } else if (typeof raw.widget_key === "string") {
      out.widgetKey = raw.widget_key.trim();
    }
    if (typeof raw.title === "string" && raw.title.trim()) {
      out.title = raw.title.trim();
    }
    if (typeof raw.subtitle === "string" && raw.subtitle.trim()) {
      out.subtitle = raw.subtitle.trim();
    }
    var color = raw.primaryColor || raw.primary_color;
    if (typeof color === "string" && color.trim()) {
      out.primary_color = color.trim();
    }
    if (typeof raw.position === "string" && raw.position.trim()) {
      out.position = raw.position.trim();
    }
    if (typeof raw.avatarUrl === "string") {
      out.avatar_url = raw.avatarUrl.trim();
    } else if (typeof raw.avatar_url === "string") {
      out.avatar_url = raw.avatar_url.trim();
    }
    if (typeof raw.welcomeMessage === "string") {
      out.welcome_message = raw.welcomeMessage.trim();
    } else if (typeof raw.welcome_message === "string") {
      out.welcome_message = raw.welcome_message.trim();
    }
    if (typeof raw.teaserText === "string") {
      out.teaser_text = raw.teaserText.trim();
    } else if (typeof raw.teaser_text === "string") {
      out.teaser_text = raw.teaser_text.trim();
    }
    if (typeof raw.placeholder === "string" && raw.placeholder.trim()) {
      out.placeholder = raw.placeholder.trim();
    }
    var showSources = parseBoolean(
      raw.showSources !== undefined ? raw.showSources : raw.show_sources
    );
    if (showSources !== undefined) {
      out.show_sources = showSources;
    }
    var openVal = parseBoolean(raw.open);
    if (openVal !== undefined) {
      out.open = openVal;
    }
    if (Array.isArray(raw.quickReplies)) {
      out.quick_replies = raw.quickReplies;
    } else if (Array.isArray(raw.quick_replies)) {
      out.quick_replies = raw.quick_replies;
    }
    if (raw.supportContacts && typeof raw.supportContacts === "object") {
      out.support_contacts = raw.supportContacts;
    } else if (raw.support_contacts && typeof raw.support_contacts === "object") {
      out.support_contacts = raw.support_contacts;
    }
    return out;
  }

  function readDataAttributes(scriptEl) {
    if (!scriptEl) {
      return {};
    }
    var out = {};
    var attr;

    attr = scriptEl.getAttribute("data-api-base");
    if (attr !== null && attr.trim()) {
      out.apiBase = trimTrailingSlashes(attr);
    }

    attr = scriptEl.getAttribute("data-widget-key");
    if (attr !== null) {
      out.widgetKey = attr.trim();
    }

    attr = scriptEl.getAttribute("data-title");
    if (attr !== null && attr.trim()) {
      out.title = attr.trim();
    }

    attr = scriptEl.getAttribute("data-subtitle");
    if (attr !== null && attr.trim()) {
      out.subtitle = attr.trim();
    }

    attr = scriptEl.getAttribute("data-primary-color");
    if (attr !== null && attr.trim()) {
      out.primary_color = attr.trim();
    }

    attr = scriptEl.getAttribute("data-position");
    if (attr !== null && attr.trim()) {
      out.position = attr.trim();
    }

    if (scriptEl.hasAttribute("data-avatar-url")) {
      out.avatar_url = (scriptEl.getAttribute("data-avatar-url") || "").trim();
    }

    if (scriptEl.hasAttribute("data-welcome-message")) {
      attr = (scriptEl.getAttribute("data-welcome-message") || "").trim();
      if (attr) {
        out.welcome_message = attr;
      }
    }

    if (scriptEl.hasAttribute("data-teaser-text")) {
      out.teaser_text = (scriptEl.getAttribute("data-teaser-text") || "").trim();
    }

    attr = scriptEl.getAttribute("data-placeholder");
    if (attr !== null && attr.trim()) {
      out.placeholder = attr.trim();
    }

    attr = scriptEl.getAttribute("data-open");
    if (attr !== null && attr.trim()) {
      var openParsed = parseBoolean(attr);
      if (openParsed !== undefined) {
        out.open = openParsed;
      }
    }

    attr = scriptEl.getAttribute("data-show-sources");
    if (attr !== null && attr.trim()) {
      var sourcesParsed = parseBoolean(attr);
      if (sourcesParsed !== undefined) {
        out.show_sources = sourcesParsed;
      }
    }

    return out;
  }

  function mergeConfig(serverCfg, windowCfg, dataAttrs) {
    var sources = [DEFAULTS, serverCfg || {}, windowCfg || {}, dataAttrs || {}];
    var merged = {};
    for (var i = 0; i < sources.length; i += 1) {
      var src = sources[i];
      if (!src || typeof src !== "object") {
        continue;
      }
      var keys = Object.keys(src);
      for (var j = 0; j < keys.length; j += 1) {
        var key = keys[j];
        if (src[key] !== undefined && src[key] !== null) {
          merged[key] = src[key];
        }
      }
    }

    var mergedSupport = {
      hotline: DEFAULTS.support_contacts.hotline,
      zalo_url: DEFAULTS.support_contacts.zalo_url,
      messenger_url: DEFAULTS.support_contacts.messenger_url,
      email: DEFAULTS.support_contacts.email
    };
    for (var sIdx = 0; sIdx < sources.length; sIdx += 1) {
      var sc = sources[sIdx] && sources[sIdx].support_contacts;
      if (sc && typeof sc === "object") {
        var scKeys = ["hotline", "zalo_url", "messenger_url", "email"];
        for (var kIdx = 0; kIdx < scKeys.length; kIdx += 1) {
          var scKey = scKeys[kIdx];
          if (typeof sc[scKey] === "string") {
            mergedSupport[scKey] = sc[scKey];
          }
        }
      }
    }

    return {
      title: typeof merged.title === "string" && merged.title.trim() ? merged.title.trim() : DEFAULTS.title,
      subtitle:
        typeof merged.subtitle === "string" && merged.subtitle.trim()
          ? merged.subtitle.trim()
          : DEFAULTS.subtitle,
      primary_color: validateHexColor(merged.primary_color),
      position: sanitizePosition(merged.position),
      avatar_url: sanitizeHttpUrl(merged.avatar_url),
      welcome_message:
        typeof merged.welcome_message === "string" && merged.welcome_message.trim()
          ? merged.welcome_message.trim()
          : DEFAULTS.welcome_message,
      teaser_text: typeof merged.teaser_text === "string" ? merged.teaser_text.trim() : DEFAULTS.teaser_text,
      placeholder:
        typeof merged.placeholder === "string" && merged.placeholder.trim()
          ? merged.placeholder.trim()
          : DEFAULTS.placeholder,
      quick_replies: sanitizeQuickReplies(merged.quick_replies),
      support_contacts: sanitizeSupportContacts(mergedSupport),
      show_sources: Boolean(merged.show_sources),
      open: Boolean(merged.open)
    };
  }

  function generateId(prefix) {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return prefix + "_" + window.crypto.randomUUID().replace(/-/g, "");
    }
    var rand = Math.random().toString(36).slice(2, 10);
    var ts = Date.now().toString(36);
    return prefix + "_" + ts + rand;
  }

  function safeStorageGet(key) {
    try {
      return window.localStorage.getItem(key);
    } catch (_err) {
      return Object.prototype.hasOwnProperty.call(memoryStorage, key) ? memoryStorage[key] : null;
    }
  }

  function safeStorageSet(key, val) {
    memoryStorage[key] = val;
    try {
      window.localStorage.setItem(key, val);
    } catch (_err) {
      // In-memory fallback already updated
    }
  }

  function getStorageKey(apiBase, widgetKey) {
    return "dt_chat_widget::" + (apiBase || "relative") + "::" + (widgetKey || "default");
  }

  function loadSession(apiBase, widgetKey) {
    var key = getStorageKey(apiBase, widgetKey);
    var raw = safeStorageGet(key);
    if (raw) {
      try {
        var parsed = JSON.parse(raw);
        if (parsed && typeof parsed === "object" && parsed.user_id && parsed.conversation_id) {
          return {
            user_id: String(parsed.user_id),
            conversation_id: String(parsed.conversation_id),
            session_token: typeof parsed.session_token === "string" ? parsed.session_token : "",
            has_conversation: parsed.has_conversation !== false,
            teaser_dismissed: Boolean(parsed.teaser_dismissed)
          };
        }
      } catch (_err) {
        // Corrupted JSON -> regenerate
      }
    }
    var fresh = {
      user_id: generateId("wuser"),
      conversation_id: generateId("wconv"),
      session_token: "",
      has_conversation: false,
      teaser_dismissed: false
    };
    safeStorageSet(key, JSON.stringify(fresh));
    return fresh;
  }

  function saveSession(apiBase, widgetKey, session) {
    var key = getStorageKey(apiBase, widgetKey);
    safeStorageSet(
      key,
      JSON.stringify({
        user_id: session.user_id,
        conversation_id: session.conversation_id,
        session_token: typeof session.session_token === "string" ? session.session_token : "",
        has_conversation: Boolean(session.has_conversation),
        teaser_dismissed: Boolean(session.teaser_dismissed)
      })
    );
  }

  function buildHeaders(widgetKey, hasBody, sessionToken) {
    var headers = { Accept: "application/json" };
    if (hasBody) {
      headers["Content-Type"] = "application/json";
    }
    if (widgetKey && widgetKey !== "default") {
      headers["X-Widget-Key"] = widgetKey;
    }
    if (sessionToken) {
      headers["X-Visitor-Token"] = sessionToken;
    }
    return headers;
  }

  function trimUrlTrailingPunctuation(rawUrl) {
    var url = rawUrl;
    var suffix = "";
    while (url.length > 0 && /[.,!?;:)\]]/.test(url.charAt(url.length - 1))) {
      var last = url.charAt(url.length - 1);
      if (last === ")" && url.split("(").length === url.split(")").length) {
        break;
      }
      if (last === "]" && url.split("[").length === url.split("]").length) {
        break;
      }
      suffix = last + suffix;
      url = url.slice(0, -1);
    }
    return { url: url, suffix: suffix };
  }

  function createLinkNode(href, label, openNewTab) {
    var a = document.createElement("a");
    a.href = href;
    a.textContent = label;
    if (openNewTab) {
      a.target = "_blank";
      a.rel = "noopener noreferrer";
    }
    return a;
  }

  // Inline tokenizer using pure DOM construction (never uses innerHTML).
  var INLINE_TOKEN_RE =
    /(`[^`\n]+`)|(\[[^\]\n]+\]\((https?:\/\/[^\s)]+)\))|(https?:\/\/[^\s<>'"]+)|(\*\*[^*\n]+?\*\*)|(\*[^*\n]+?\*)|((?:(?:\+84|0)(?:[1-9](?:[\s.\-]?\d){7,9})|(?:1800|1900)(?:[\s.\-]?\d){4,6}))/g;

  function appendInlineNodes(parent, text, allowEmphasis) {
    if (!text) {
      return;
    }
    var regex = new RegExp(INLINE_TOKEN_RE.source, "g");
    var lastIndex = 0;
    var match;

    while ((match = regex.exec(text)) !== null) {
      var index = match.index;
      // Avoid matching a phone number embedded inside an alphanumeric token or price like 100.000
      if (match[7]) {
        var prevChar = index > 0 ? text.charAt(index - 1) : "";
        var nextChar =
          index + match[0].length < text.length ? text.charAt(index + match[0].length) : "";
        if (/[0-9a-zA-Z]/.test(prevChar) || /[0-9a-zA-ZđĐ]/.test(nextChar)) {
          continue;
        }
      }

      if (index > lastIndex) {
        parent.appendChild(document.createTextNode(text.slice(lastIndex, index)));
      }

      if (match[1]) {
        // `inline code`
        var codeEl = document.createElement("code");
        codeEl.textContent = match[1].slice(1, -1);
        parent.appendChild(codeEl);
      } else if (match[2]) {
        // [label](https://...)
        var mdMatch = /^\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)$/.exec(match[2]);
        var validMdUrl = mdMatch ? sanitizeHttpUrl(mdMatch[2]) : "";
        if (validMdUrl) {
          parent.appendChild(createLinkNode(validMdUrl, mdMatch[1], true));
        } else {
          parent.appendChild(document.createTextNode(match[2]));
        }
      } else if (match[4]) {
        // Bare http(s):// URL
        var splitUrl = trimUrlTrailingPunctuation(match[4]);
        var validUrl = sanitizeHttpUrl(splitUrl.url);
        if (validUrl) {
          parent.appendChild(createLinkNode(validUrl, splitUrl.url, true));
          if (splitUrl.suffix) {
            parent.appendChild(document.createTextNode(splitUrl.suffix));
          }
        } else {
          parent.appendChild(document.createTextNode(match[4]));
        }
      } else if (match[5] && allowEmphasis) {
        // **bold**
        var strongEl = document.createElement("strong");
        appendInlineNodes(strongEl, match[5].slice(2, -2), false);
        parent.appendChild(strongEl);
      } else if (match[6] && allowEmphasis) {
        // *italic*
        var emEl = document.createElement("em");
        appendInlineNodes(emEl, match[6].slice(1, -1), false);
        parent.appendChild(emEl);
      } else if (match[7]) {
        // Vietnamese phone number -> tel: link
        var telHref = sanitizeTelHref(match[7]);
        if (telHref) {
          parent.appendChild(createLinkNode(telHref, match[7], false));
        } else {
          parent.appendChild(document.createTextNode(match[7]));
        }
      } else {
        parent.appendChild(document.createTextNode(match[0]));
      }

      lastIndex = regex.lastIndex;
    }

    if (lastIndex < text.length) {
      parent.appendChild(document.createTextNode(text.slice(lastIndex)));
    }
  }

  function renderSafeMarkdown(rawText) {
    var fragment = document.createDocumentFragment();
    var normalized = String(rawText || "").replace(/\r\n?/g, "\n").trim();
    if (!normalized) {
      return fragment;
    }

    var lines = normalized.split("\n");
    var i = 0;

    while (i < lines.length) {
      var line = lines[i];
      if (!line.trim()) {
        i += 1;
        continue;
      }

      // Bullet list (- , * , • )
      if (/^\s*[-*•]\s+/.test(line)) {
        var ul = document.createElement("ul");
        while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
          var ulItem = document.createElement("li");
          appendInlineNodes(ulItem, lines[i].replace(/^\s*[-*•]\s+/, ""), true);
          ul.appendChild(ulItem);
          i += 1;
        }
        fragment.appendChild(ul);
        continue;
      }

      // Numbered list (1. , 2. )
      if (/^\s*\d+[.)]\s+/.test(line)) {
        var ol = document.createElement("ol");
        while (i < lines.length && /^\s*\d+[.)]\s+/.test(lines[i])) {
          var olItem = document.createElement("li");
          appendInlineNodes(olItem, lines[i].replace(/^\s*\d+[.)]\s+/, ""), true);
          ol.appendChild(olItem);
          i += 1;
        }
        fragment.appendChild(ol);
        continue;
      }

      // Paragraph block until blank line or list start
      var p = document.createElement("p");
      var firstInPara = true;
      while (
        i < lines.length &&
        lines[i].trim() &&
        !/^\s*[-*•]\s+/.test(lines[i]) &&
        !/^\s*\d+[.)]\s+/.test(lines[i])
      ) {
        if (!firstInPara) {
          p.appendChild(document.createElement("br"));
        }
        appendInlineNodes(p, lines[i], true);
        firstInPara = false;
        i += 1;
      }
      fragment.appendChild(p);
    }

    return fragment;
  }

  function createSvgIcon(type) {
    var svgNS = "http://www.w3.org/2000/svg";
    var svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "2");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");

    if (type === "chat") {
      var p1 = document.createElementNS(svgNS, "path");
      p1.setAttribute(
        "d",
        "M21 11.5a8.38 8.38 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.38 8.38 0 0 1-3.8-.9L3 21l1.9-5.7a8.38 8.38 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.38 8.38 0 0 1 3.8-.9h.5a8.48 8.48 0 0 1 8 8v.5z"
      );
      svg.appendChild(p1);
    } else if (type === "close") {
      var l1 = document.createElementNS(svgNS, "line");
      l1.setAttribute("x1", "18");
      l1.setAttribute("y1", "6");
      l1.setAttribute("x2", "6");
      l1.setAttribute("y2", "18");
      var l2 = document.createElementNS(svgNS, "line");
      l2.setAttribute("x1", "6");
      l2.setAttribute("y1", "6");
      l2.setAttribute("x2", "18");
      l2.setAttribute("y2", "18");
      svg.appendChild(l1);
      svg.appendChild(l2);
    } else if (type === "reset") {
      var r1 = document.createElementNS(svgNS, "polyline");
      r1.setAttribute("points", "1 4 1 10 7 10");
      var r2 = document.createElementNS(svgNS, "path");
      r2.setAttribute("d", "M3.51 15a9 9 0 1 0 2.13-9.36L1 10");
      svg.appendChild(r1);
      svg.appendChild(r2);
    } else if (type === "send") {
      var s1 = document.createElementNS(svgNS, "line");
      s1.setAttribute("x1", "22");
      s1.setAttribute("y1", "2");
      s1.setAttribute("x2", "11");
      s1.setAttribute("y2", "13");
      var s2 = document.createElementNS(svgNS, "polygon");
      s2.setAttribute("points", "22 2 15 22 11 13 2 9 22 2");
      svg.appendChild(s1);
      svg.appendChild(s2);
    } else if (type === "headset") {
      var h1 = document.createElementNS(svgNS, "path");
      h1.setAttribute("d", "M3 18v-6a9 9 0 0 1 18 0v6");
      var h2 = document.createElementNS(svgNS, "path");
      h2.setAttribute(
        "d",
        "M21 19a2 2 0 0 1-2 2h-1a2 2 0 0 1-2-2v-3a2 2 0 0 1 2-2h3zM3 19a2 2 0 0 0 2 2h1a2 2 0 0 0 2-2v-3a2 2 0 0 0-2-2H3z"
      );
      svg.appendChild(h1);
      svg.appendChild(h2);
    }

    return svg;
  }

  function buildStyles(primaryColor, position) {
    var primary = validateHexColor(primaryColor);
    var primaryHover = darkenHex(primary, 18);
    var primarySoft = hexToRgba(primary, 0.1);
    var primaryBorder = hexToRgba(primary, 0.28);
    var isLeft = position === "bottom-left";
    var sideRule = isLeft ? "left: 20px; right: auto;" : "right: 20px; left: auto;";
    var alignItems = isLeft ? "flex-start" : "flex-end";
    var originCorner = isLeft ? "bottom left" : "bottom right";

    return [
      ":host {",
      "  all: initial;",
      "  --dt-primary: " + primary + ";",
      "  --dt-primary-hover: " + primaryHover + ";",
      "  --dt-primary-soft: " + primarySoft + ";",
      "  --dt-primary-border: " + primaryBorder + ";",
      "  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;",
      "  color: #0F172A;",
      "  line-height: 1.5;",
      "  -webkit-font-smoothing: antialiased;",
      "}",
      "*, *::before, *::after { box-sizing: border-box; }",
      ".dt-root {",
      "  position: fixed;",
      "  bottom: 20px;",
      "  " + sideRule,
      "  z-index: 2147483000;",
      "  display: flex;",
      "  flex-direction: column;",
      "  align-items: " + alignItems + ";",
      "  gap: 12px;",
      "  pointer-events: none;",
      "}",
      ".dt-teaser {",
      "  pointer-events: auto;",
      "  position: relative;",
      "  max-width: 260px;",
      "  background: #FFFFFF;",
      "  color: #0F172A;",
      "  border: 1px solid #E2E8F0;",
      "  border-radius: 14px;",
      "  padding: 10px 30px 10px 14px;",
      "  font-size: 13px;",
      "  font-weight: 500;",
      "  box-shadow: 0 10px 28px rgba(15, 23, 42, 0.14);",
      "  cursor: pointer;",
      "  transition: opacity 0.2s ease, transform 0.2s ease;",
      "}",
      ".dt-teaser[hidden] { display: none; }",
      ".dt-teaser:hover { transform: translateY(-2px); }",
      ".dt-teaser-close {",
      "  position: absolute;",
      "  top: 6px;",
      "  right: 6px;",
      "  width: 20px;",
      "  height: 20px;",
      "  border: none;",
      "  background: transparent;",
      "  color: #64748B;",
      "  border-radius: 50%;",
      "  cursor: pointer;",
      "  display: flex;",
      "  align-items: center;",
      "  justify-content: center;",
      "  padding: 0;",
      "}",
      ".dt-teaser-close:hover { background: #F1F5F9; color: #0F172A; }",
      ".dt-teaser-close svg { width: 12px; height: 12px; }",
      ".dt-launcher {",
      "  pointer-events: auto;",
      "  position: relative;",
      "  width: 56px;",
      "  height: 56px;",
      "  border-radius: 9999px;",
      "  border: none;",
      "  background: var(--dt-primary);",
      "  color: #FFFFFF;",
      "  box-shadow: 0 8px 24px rgba(15, 23, 42, 0.22);",
      "  cursor: pointer;",
      "  display: inline-flex;",
      "  align-items: center;",
      "  justify-content: center;",
      "  transition: transform 0.2s ease, background-color 0.2s ease, box-shadow 0.2s ease;",
      "}",
      ".dt-launcher:hover {",
      "  background: var(--dt-primary-hover);",
      "  transform: scale(1.05);",
      "  box-shadow: 0 12px 28px rgba(15, 23, 42, 0.26);",
      "}",
      ".dt-launcher:focus-visible, .dt-icon-btn:focus-visible, .dt-send-btn:focus-visible, .dt-chip:focus-visible, .dt-retry-btn:focus-visible {",
      "  outline: 2px solid var(--dt-primary);",
      "  outline-offset: 2px;",
      "}",
      ".dt-launcher svg { width: 26px; height: 26px; }",
      ".dt-launcher-icon { display: inline-flex; align-items: center; justify-content: center; }",
      ".dt-badge {",
      "  position: absolute;",
      "  top: -2px;",
      "  right: -2px;",
      "  min-width: 18px;",
      "  height: 18px;",
      "  padding: 0 5px;",
      "  border-radius: 9999px;",
      "  background: #EF4444;",
      "  color: #FFFFFF;",
      "  border: 2px solid #FFFFFF;",
      "  font-size: 11px;",
      "  font-weight: 700;",
      "  display: inline-flex;",
      "  align-items: center;",
      "  justify-content: center;",
      "}",
      ".dt-badge[hidden] { display: none; }",
      ".dt-window {",
      "  pointer-events: none;",
      "  width: 380px;",
      "  height: min(580px, calc(100vh - 104px));",
      "  background: #FFFFFF;",
      "  border-radius: 16px;",
      "  border: 1px solid rgba(15, 23, 42, 0.08);",
      "  box-shadow: 0 20px 50px rgba(15, 23, 42, 0.18);",
      "  display: flex;",
      "  flex-direction: column;",
      "  overflow: hidden;",
      "  opacity: 0;",
      "  visibility: hidden;",
      "  transform: translateY(12px) scale(0.96);",
      "  transform-origin: " + originCorner + ";",
      "  transition: opacity 0.22s ease, transform 0.22s ease, visibility 0.22s ease;",
      "}",
      ".dt-window.is-open {",
      "  pointer-events: auto;",
      "  opacity: 1;",
      "  visibility: visible;",
      "  transform: translateY(0) scale(1);",
      "}",
      ".dt-header {",
      "  background: var(--dt-primary);",
      "  color: #FFFFFF;",
      "  padding: 14px 14px 14px 16px;",
      "  display: flex;",
      "  align-items: center;",
      "  justify-content: space-between;",
      "  gap: 10px;",
      "  flex-shrink: 0;",
      "}",
      ".dt-header-info { display: flex; align-items: center; gap: 10px; min-width: 0; flex: 1; }",
      ".dt-avatar {",
      "  width: 38px;",
      "  height: 38px;",
      "  border-radius: 9999px;",
      "  background: rgba(255, 255, 255, 0.2);",
      "  color: #FFFFFF;",
      "  font-weight: 700;",
      "  font-size: 16px;",
      "  display: inline-flex;",
      "  align-items: center;",
      "  justify-content: center;",
      "  flex-shrink: 0;",
      "  overflow: hidden;",
      "}",
      ".dt-avatar img { width: 100%; height: 100%; object-fit: cover; display: block; }",
      ".dt-header-text { min-width: 0; }",
      ".dt-title {",
      "  font-size: 15px;",
      "  font-weight: 600;",
      "  line-height: 1.25;",
      "  white-space: nowrap;",
      "  overflow: hidden;",
      "  text-overflow: ellipsis;",
      "}",
      ".dt-subtitle {",
      "  display: flex;",
      "  align-items: center;",
      "  gap: 6px;",
      "  font-size: 12px;",
      "  opacity: 0.92;",
      "  white-space: nowrap;",
      "  overflow: hidden;",
      "  text-overflow: ellipsis;",
      "}",
      ".dt-online-dot {",
      "  width: 8px;",
      "  height: 8px;",
      "  border-radius: 9999px;",
      "  background: #22C55E;",
      "  box-shadow: 0 0 0 2px rgba(255, 255, 255, 0.28);",
      "  flex-shrink: 0;",
      "}",
      ".dt-header-actions { display: flex; align-items: center; gap: 4px; flex-shrink: 0; }",
      ".dt-icon-btn {",
      "  width: 32px;",
      "  height: 32px;",
      "  border-radius: 8px;",
      "  border: none;",
      "  background: rgba(255, 255, 255, 0.14);",
      "  color: #FFFFFF;",
      "  cursor: pointer;",
      "  display: inline-flex;",
      "  align-items: center;",
      "  justify-content: center;",
      "  padding: 0;",
      "  transition: background-color 0.15s ease;",
      "}",
      ".dt-icon-btn:hover { background: rgba(255, 255, 255, 0.26); }",
      ".dt-icon-btn svg { width: 17px; height: 17px; }",
      ".dt-messages {",
      "  flex: 1;",
      "  overflow-y: auto;",
      "  padding: 14px;",
      "  background: #F8FAFC;",
      "  display: flex;",
      "  flex-direction: column;",
      "  gap: 10px;",
      "}",
      ".dt-msg-row { display: flex; flex-direction: column; max-width: 86%; }",
      ".dt-msg-row.user { align-self: flex-end; align-items: flex-end; }",
      ".dt-msg-row.assistant { align-self: flex-start; align-items: flex-start; }",
      ".dt-bubble {",
      "  padding: 10px 13px;",
      "  font-size: 13.5px;",
      "  line-height: 1.5;",
      "  word-break: break-word;",
      "}",
      ".dt-msg-row.user .dt-bubble {",
      "  background: var(--dt-primary);",
      "  color: #FFFFFF;",
      "  border-radius: 16px 16px 4px 16px;",
      "  white-space: pre-wrap;",
      "}",
      ".dt-msg-row.assistant .dt-bubble {",
      "  background: #FFFFFF;",
      "  color: #1E293B;",
      "  border: 1px solid #E2E8F0;",
      "  border-radius: 16px 16px 16px 4px;",
      "  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);",
      "}",
      ".dt-bubble p { margin: 0 0 6px 0; }",
      ".dt-bubble p:last-child { margin-bottom: 0; }",
      ".dt-bubble ul, .dt-bubble ol { margin: 4px 0 6px 0; padding-left: 18px; }",
      ".dt-bubble ul:last-child, .dt-bubble ol:last-child { margin-bottom: 0; }",
      ".dt-bubble li { margin: 2px 0; }",
      ".dt-bubble code {",
      "  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;",
      "  font-size: 12px;",
      "  background: #F1F5F9;",
      "  color: #0F172A;",
      "  padding: 1px 5px;",
      "  border-radius: 4px;",
      "}",
      ".dt-bubble a { color: var(--dt-primary); text-decoration: underline; font-weight: 500; }",
      ".dt-sources {",
      "  margin-top: 5px;",
      "  font-size: 11.5px;",
      "  color: #475569;",
      "  background: #F1F5F9;",
      "  border-radius: 8px;",
      "  padding: 4px 8px;",
      "  max-width: 100%;",
      "}",
      ".dt-sources summary { cursor: pointer; font-weight: 500; outline: none; }",
      ".dt-sources ul { margin: 4px 0 2px 0; padding-left: 16px; }",
      ".dt-quick-replies { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 2px; }",
      ".dt-quick-replies[hidden] { display: none; }",
      ".dt-chip {",
      "  border: 1px solid var(--dt-primary-border);",
      "  background: #FFFFFF;",
      "  color: var(--dt-primary);",
      "  border-radius: 9999px;",
      "  padding: 6px 12px;",
      "  font-size: 12.5px;",
      "  font-weight: 500;",
      "  cursor: pointer;",
      "  text-align: left;",
      "  transition: background-color 0.15s ease, color 0.15s ease;",
      "}",
      ".dt-chip:hover { background: var(--dt-primary-soft); }",
      ".dt-typing { display: inline-flex; align-items: center; gap: 5px; padding: 4px 2px; }",
      ".dt-typing span {",
      "  width: 7px;",
      "  height: 7px;",
      "  border-radius: 50%;",
      "  background: #94A3B8;",
      "  animation: dt-bounce 1.2s infinite ease-in-out;",
      "}",
      ".dt-typing span:nth-child(2) { animation-delay: 0.18s; }",
      ".dt-typing span:nth-child(3) { animation-delay: 0.36s; }",
      "@keyframes dt-bounce {",
      "  0%, 80%, 100% { transform: scale(0.65); opacity: 0.5; }",
      "  40% { transform: scale(1); opacity: 1; }",
      "}",
      ".dt-handoff {",
      "  margin: 0 12px 8px 12px;",
      "  padding: 10px 12px;",
      "  border-radius: 12px;",
      "  background: #FFFBEB;",
      "  border: 1px solid #FDE68A;",
      "  color: #78350F;",
      "  font-size: 12.5px;",
      "  flex-shrink: 0;",
      "}",
      ".dt-handoff[hidden] { display: none; }",
      ".dt-handoff-title { display: flex; align-items: center; gap: 6px; font-weight: 600; margin-bottom: 4px; }",
      ".dt-handoff-title svg { width: 15px; height: 15px; flex-shrink: 0; }",
      ".dt-handoff-links { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }",
      ".dt-handoff-link {",
      "  display: inline-flex;",
      "  align-items: center;",
      "  padding: 4px 10px;",
      "  border-radius: 9999px;",
      "  background: #FFFFFF;",
      "  border: 1px solid #FCD34D;",
      "  color: #92400E;",
      "  text-decoration: none;",
      "  font-weight: 600;",
      "  font-size: 12px;",
      "}",
      ".dt-handoff-link:hover { background: #FEF3C7; }",
      ".dt-error {",
      "  margin: 0 12px 8px 12px;",
      "  padding: 8px 12px;",
      "  border-radius: 10px;",
      "  background: #FEF2F2;",
      "  border: 1px solid #FECACA;",
      "  color: #991B1B;",
      "  font-size: 12.5px;",
      "  display: flex;",
      "  align-items: center;",
      "  justify-content: space-between;",
      "  gap: 8px;",
      "  flex-shrink: 0;",
      "}",
      ".dt-error[hidden] { display: none; }",
      ".dt-retry-btn {",
      "  border: 1px solid #FCA5A5;",
      "  background: #FFFFFF;",
      "  color: #991B1B;",
      "  border-radius: 8px;",
      "  padding: 4px 10px;",
      "  font-size: 12px;",
      "  font-weight: 600;",
      "  cursor: pointer;",
      "  flex-shrink: 0;",
      "}",
      ".dt-retry-btn:hover { background: #FEE2E2; }",
      ".dt-unavailable {",
      "  margin: auto;",
      "  text-align: center;",
      "  padding: 20px 16px;",
      "  color: #475569;",
      "  font-size: 13.5px;",
      "  display: flex;",
      "  flex-direction: column;",
      "  align-items: center;",
      "  gap: 10px;",
      "}",
      ".dt-unavailable strong { color: #0F172A; font-size: 14.5px; }",
      ".dt-composer {",
      "  padding: 10px 12px;",
      "  background: #FFFFFF;",
      "  border-top: 1px solid #E2E8F0;",
      "  display: flex;",
      "  align-items: flex-end;",
      "  gap: 8px;",
      "  flex-shrink: 0;",
      "}",
      ".dt-input {",
      "  flex: 1;",
      "  border: 1px solid #CBD5E1;",
      "  border-radius: 12px;",
      "  padding: 8px 12px;",
      "  font-family: inherit;",
      "  font-size: 13.5px;",
      "  line-height: 1.4;",
      "  color: #0F172A;",
      "  background: #F8FAFC;",
      "  resize: none;",
      "  max-height: 96px;",
      "  min-height: 38px;",
      "  overflow-y: auto;",
      "  outline: none;",
      "}",
      ".dt-input:focus { border-color: var(--dt-primary); background: #FFFFFF; }",
      ".dt-input:disabled { opacity: 0.6; cursor: not-allowed; }",
      ".dt-send-btn {",
      "  width: 38px;",
      "  height: 38px;",
      "  border-radius: 12px;",
      "  border: none;",
      "  background: var(--dt-primary);",
      "  color: #FFFFFF;",
      "  cursor: pointer;",
      "  display: inline-flex;",
      "  align-items: center;",
      "  justify-content: center;",
      "  flex-shrink: 0;",
      "  transition: background-color 0.15s ease, opacity 0.15s ease;",
      "}",
      ".dt-send-btn:hover:not(:disabled) { background: var(--dt-primary-hover); }",
      ".dt-send-btn:disabled { opacity: 0.45; cursor: not-allowed; }",
      ".dt-send-btn svg { width: 18px; height: 18px; }",
      "@media (max-width: 480px) {",
      "  .dt-window.is-open {",
      "    position: fixed;",
      "    inset: 0;",
      "    width: 100%;",
      "    height: 100dvh;",
      "    max-height: 100dvh;",
      "    border-radius: 0;",
      "    border: none;",
      "    z-index: 2147483001;",
      "  }",
      "}"
    ].join("\n");
  }

  function initWidget() {
    if (window[GLOBAL_FLAG] || document.getElementById(HOST_ID)) {
      return;
    }
    window[GLOBAL_FLAG] = true;

    var scriptEl = findWidgetScript();
    var autoApiBase = detectApiBase(scriptEl);
    var windowCfg = readWindowConfig();
    var dataAttrs = readDataAttributes(scriptEl);

    var apiBase = trimTrailingSlashes(
      dataAttrs.apiBase || windowCfg.apiBase || autoApiBase
    );
    var widgetKey =
      dataAttrs.widgetKey !== undefined
        ? dataAttrs.widgetKey
        : windowCfg.widgetKey !== undefined
          ? windowCfg.widgetKey
          : "";

    var session = loadSession(apiBase, widgetKey);

    var state = {
      apiBase: apiBase,
      widgetKey: widgetKey,
      config: mergeConfig(null, windowCfg, dataAttrs),
      isOpen: false,
      isSending: false,
      unavailable: false,
      unavailableMessage: "Trợ lý hiện tạm thời không khả dụng. Vui lòng thử lại sau.",
      historyLoaded: false,
      hasRestoredMessages: false,
      shouldRestoreHistory: Boolean(session.has_conversation),
      sessionEpoch: 0,
      hasUserMessage: false,
      escalated: false,
      lastFailedQuestion: "",
      unreadCount: 0,
      destroyed: false,
      pendingOpen: false,
      mounted: false
    };

    var els = {};
    var typingRow = null;
    var documentKeyHandler = null;

    function scrollToBottom() {
      if (els.messages) {
        els.messages.scrollTop = els.messages.scrollHeight;
      }
    }

    function updateUnreadBadge() {
      if (!els.badge) {
        return;
      }
      if (!state.isOpen && state.unreadCount > 0) {
        els.badge.textContent = state.unreadCount > 9 ? "9+" : String(state.unreadCount);
        els.badge.hidden = false;
      } else {
        els.badge.hidden = true;
      }
    }

    function updateTeaserVisibility() {
      if (!els.teaser) {
        return;
      }
      var show =
        !state.isOpen &&
        !state.unavailable &&
        !session.teaser_dismissed &&
        Boolean(state.config.teaser_text);
      els.teaser.hidden = !show;
    }

    function updateComposerState() {
      if (!els.input || !els.sendBtn) {
        return;
      }
      var disabled = state.unavailable;
      els.input.disabled = disabled;
      els.input.placeholder = state.config.placeholder;
      var hasText = Boolean(els.input.value && els.input.value.trim());
      els.sendBtn.disabled = disabled || state.isSending || !hasText;
    }

    function autoResizeInput() {
      if (!els.input) {
        return;
      }
      els.input.style.height = "auto";
      var nextHeight = Math.min(96, Math.max(38, els.input.scrollHeight));
      els.input.style.height = nextHeight + "px";
    }

    function dismissTeaserPermanently() {
      if (!session.teaser_dismissed) {
        session.teaser_dismissed = true;
        saveSession(state.apiBase, state.widgetKey, session);
      }
      updateTeaserVisibility();
    }

    function hideError() {
      state.lastFailedQuestion = "";
      if (els.errorBox) {
        els.errorBox.hidden = true;
      }
    }

    function showError(message, failedQuestion) {
      state.lastFailedQuestion = failedQuestion || "";
      if (!els.errorBox || !els.errorText || !els.retryBtn) {
        return;
      }
      els.errorText.textContent = message;
      els.retryBtn.hidden = !state.lastFailedQuestion;
      els.errorBox.hidden = false;
    }

    function renderHandoffBanner() {
      if (!els.handoff) {
        return;
      }
      if (!state.escalated) {
        els.handoff.hidden = true;
        return;
      }
      els.handoff.textContent = "";

      var titleRow = document.createElement("div");
      titleRow.className = "dt-handoff-title";
      titleRow.appendChild(createSvgIcon("headset"));
      var titleText = document.createElement("span");
      titleText.textContent = "Đã gửi yêu cầu hỗ trợ tới nhân viên";
      titleRow.appendChild(titleText);
      els.handoff.appendChild(titleRow);

      var contacts = state.config.support_contacts || {};
      var links = [];

      var telHref = sanitizeTelHref(contacts.hotline);
      if (telHref) {
        links.push({ label: "Hotline: " + contacts.hotline, href: telHref, newTab: false });
      }
      var zaloHref = sanitizeHttpUrl(contacts.zalo_url);
      if (zaloHref) {
        links.push({ label: "Chat Zalo", href: zaloHref, newTab: true });
      }
      var msgHref = sanitizeHttpUrl(contacts.messenger_url);
      if (msgHref) {
        links.push({ label: "Messenger", href: msgHref, newTab: true });
      }
      var mailHref = sanitizeMailtoHref(contacts.email);
      if (mailHref) {
        links.push({ label: contacts.email, href: mailHref, newTab: false });
      }

      if (links.length > 0) {
        var linksWrap = document.createElement("div");
        linksWrap.className = "dt-handoff-links";
        for (var i = 0; i < links.length; i += 1) {
          var a = createLinkNode(links[i].href, links[i].label, links[i].newTab);
          a.className = "dt-handoff-link";
          linksWrap.appendChild(a);
        }
        els.handoff.appendChild(linksWrap);
      } else {
        var note = document.createElement("div");
        note.textContent =
          "Yêu cầu đã được ghi nhận. Nhân viên DT Food sẽ sớm kiểm tra và liên hệ hỗ trợ anh/chị ạ.";
        els.handoff.appendChild(note);
      }

      els.handoff.hidden = false;
    }

    function appendMessageBubble(role, content, sources) {
      if (!els.messages) {
        return;
      }
      var row = document.createElement("div");
      row.className = "dt-msg-row " + (role === "user" ? "user" : "assistant");

      var bubble = document.createElement("div");
      bubble.className = "dt-bubble";

      if (role === "user") {
        bubble.textContent = String(content || "");
      } else {
        bubble.appendChild(renderSafeMarkdown(content));
      }
      row.appendChild(bubble);

      if (
        role !== "user" &&
        state.config.show_sources &&
        Array.isArray(sources) &&
        sources.length > 0
      ) {
        var details = document.createElement("details");
        details.className = "dt-sources";
        var summary = document.createElement("summary");
        summary.textContent = "Nguồn tham khảo (" + sources.length + ")";
        details.appendChild(summary);
        var ul = document.createElement("ul");
        for (var i = 0; i < sources.length; i += 1) {
          var src = sources[i];
          if (src && src.title) {
            var li = document.createElement("li");
            var label = String(src.title);
            if (src.item_type) {
              label += " [" + String(src.item_type) + "]";
            }
            li.textContent = label;
            ul.appendChild(li);
          }
        }
        details.appendChild(ul);
        row.appendChild(details);
      }

      els.messages.appendChild(row);
      scrollToBottom();
    }

    function showTypingIndicator() {
      if (!els.messages || typingRow) {
        return;
      }
      var row = document.createElement("div");
      row.className = "dt-msg-row assistant";
      var bubble = document.createElement("div");
      bubble.className = "dt-bubble";
      var dots = document.createElement("div");
      dots.className = "dt-typing";
      dots.setAttribute("aria-label", "Đang nhập");
      for (var i = 0; i < 3; i += 1) {
        dots.appendChild(document.createElement("span"));
      }
      bubble.appendChild(dots);
      row.appendChild(bubble);
      typingRow = row;
      els.messages.appendChild(row);
      scrollToBottom();
    }

    function hideTypingIndicator() {
      if (typingRow && typingRow.parentNode) {
        typingRow.parentNode.removeChild(typingRow);
      }
      typingRow = null;
    }

    function updateQuickRepliesVisibility() {
      if (!els.quickReplies) {
        return;
      }
      var shouldShow =
        !state.unavailable &&
        !state.hasUserMessage &&
        Array.isArray(state.config.quick_replies) &&
        state.config.quick_replies.length > 0;
      els.quickReplies.hidden = !shouldShow;
    }

    function renderQuickReplies() {
      if (!els.quickReplies) {
        return;
      }
      els.quickReplies.textContent = "";
      var replies = state.config.quick_replies || [];
      for (var i = 0; i < replies.length; i += 1) {
        (function (text) {
          var btn = document.createElement("button");
          btn.type = "button";
          btn.className = "dt-chip";
          btn.textContent = text;
          btn.addEventListener("click", function () {
            sendMessage(text);
          });
          els.quickReplies.appendChild(btn);
        })(replies[i]);
      }
      updateQuickRepliesVisibility();
    }

    function renderUnavailableState() {
      if (!els.messages) {
        return;
      }
      els.messages.textContent = "";
      var box = document.createElement("div");
      box.className = "dt-unavailable";

      var title = document.createElement("strong");
      title.textContent = "Trợ lý tạm thời chưa sẵn sàng";
      box.appendChild(title);

      var msg = document.createElement("div");
      msg.textContent = state.unavailableMessage;
      box.appendChild(msg);

      var retry = document.createElement("button");
      retry.type = "button";
      retry.className = "dt-retry-btn";
      retry.textContent = "Thử lại";
      retry.addEventListener("click", function () {
        loadServerConfig();
      });
      box.appendChild(retry);

      els.messages.appendChild(box);
      updateQuickRepliesVisibility();
      updateComposerState();
    }

    function renderInitialMessages(historyMessages) {
      if (!els.messages) {
        return;
      }
      els.messages.textContent = "";
      typingRow = null;

      if (state.unavailable) {
        renderUnavailableState();
        return;
      }

      if (state.config.welcome_message) {
        appendMessageBubble("assistant", state.config.welcome_message);
      }

      var hasUser = false;
      if (Array.isArray(historyMessages) && historyMessages.length > 0) {
        for (var i = 0; i < historyMessages.length; i += 1) {
          var item = historyMessages[i];
          if (!item || !item.content) {
            continue;
          }
          var role = item.role === "user" ? "user" : "assistant";
          if (role === "user") {
            hasUser = true;
          }
          appendMessageBubble(role, item.content);
        }
      }

      state.hasUserMessage = hasUser;
      els.quickReplies = document.createElement("div");
      els.quickReplies.className = "dt-quick-replies";
      els.messages.appendChild(els.quickReplies);
      renderQuickReplies();
      scrollToBottom();
    }

    function applyConfigToUi() {
      if (!state.mounted) {
        return;
      }
      els.style.textContent = buildStyles(state.config.primary_color, state.config.position);
      els.title.textContent = state.config.title;
      els.subtitleText.textContent = state.config.subtitle;

      els.avatar.textContent = "";
      if (state.config.avatar_url) {
        var img = document.createElement("img");
        img.src = state.config.avatar_url;
        img.alt = state.config.title;
        img.addEventListener("error", function () {
          els.avatar.textContent = state.config.title.charAt(0).toUpperCase() || "D";
        });
        els.avatar.appendChild(img);
      } else {
        els.avatar.textContent = state.config.title.charAt(0).toUpperCase() || "D";
      }

      els.teaserText.textContent = state.config.teaser_text;
      updateTeaserVisibility();
      updateComposerState();
      renderHandoffBanner();
      if (!state.hasUserMessage && !state.hasRestoredMessages) {
        renderInitialMessages([]);
      }
    }

    function restoreHistoryIfNeeded() {
      if (state.historyLoaded || state.unavailable || !state.shouldRestoreHistory) {
        return Promise.resolve();
      }
      if (!state.apiBase || !session.session_token) {
        return Promise.resolve();
      }
      var epoch = state.sessionEpoch;
      var convId = session.conversation_id;
      var userId = session.user_id;
      var url =
        state.apiBase +
        "/v1/widget/conversations/" +
        encodeURIComponent(convId) +
        "?user_id=" +
        encodeURIComponent(userId);

      state.historyLoaded = true;

      return fetch(url, {
        method: "GET",
        headers: buildHeaders(state.widgetKey, false, session.session_token)
      })
        .then(function (res) {
          if (res.status === 401 || res.status === 403) {
            if (!state.destroyed && state.sessionEpoch === epoch) {
              session.conversation_id = generateId("wconv");
              session.session_token = "";
              session.has_conversation = false;
              saveSession(state.apiBase, state.widgetKey, session);
            }
            return null;
          }
          if (!res.ok) {
            return null;
          }
          return res.json();
        })
        .then(function (data) {
          if (state.destroyed || state.sessionEpoch !== epoch || !data) {
            return;
          }
          if (Array.isArray(data.messages) && data.messages.length > 0) {
            state.hasRestoredMessages = true;
            renderInitialMessages(data.messages);
          }
        })
        .catch(function (err) {
          console.warn("[DTChatWidget] Could not restore conversation history:", err);
        });
    }

    function loadServerConfig() {
      if (!state.apiBase) {
        console.warn("[DTChatWidget] Missing apiBase URL; unable to load widget config.");
        state.unavailable = true;
        if (state.mounted) {
          renderUnavailableState();
        }
        return Promise.resolve(false);
      }

      var url = state.apiBase + "/v1/widget/config";
      return fetch(url, {
        method: "GET",
        headers: buildHeaders(state.widgetKey, false)
      })
        .then(function (res) {
          if (!res.ok) {
            throw new Error("HTTP " + res.status);
          }
          return res.json();
        })
        .then(function (serverCfg) {
          if (state.destroyed) {
            return false;
          }
          state.unavailable = false;
          state.config = mergeConfig(serverCfg, windowCfg, dataAttrs);
          applyConfigToUi();
          if (state.isOpen) {
            restoreHistoryIfNeeded();
          } else if (state.config.open || state.pendingOpen) {
            state.pendingOpen = false;
            openPopup();
          } else if (state.config.welcome_message && !session.teaser_dismissed) {
            state.unreadCount = 1;
            updateUnreadBadge();
          }
          return true;
        })
        .catch(function (err) {
          console.warn("[DTChatWidget] Failed to load widget config:", err);
          if (state.destroyed) {
            return false;
          }
          state.unavailable = true;
          applyConfigToUi();
          renderUnavailableState();
          if (state.config.open || state.pendingOpen) {
            state.pendingOpen = false;
            openPopup();
          }
          return false;
        });
    }

    function sendMessage(rawText, options) {
      var opts = options || {};
      var text = typeof rawText === "string" ? rawText.trim() : "";
      if (!text || state.isSending || state.unavailable || state.destroyed) {
        return Promise.resolve(null);
      }

      if (!state.apiBase) {
        showError("Không thể kết nối máy chủ trò chuyện.", text);
        return Promise.resolve(null);
      }

      hideError();

      if (!opts.isRetry) {
        state.hasUserMessage = true;
        updateQuickRepliesVisibility();
        appendMessageBubble("user", text);
        if (els.input && !opts.keepInput) {
          els.input.value = "";
          autoResizeInput();
        }
      }

      var hadPriorSession = Boolean(session.has_conversation || session.session_token);
      session.has_conversation = true;
      saveSession(state.apiBase, state.widgetKey, session);

      state.isSending = true;
      updateComposerState();
      showTypingIndicator();

      var epoch = state.sessionEpoch;
      var payload = {
        user_id: session.user_id,
        conversation_id: session.conversation_id,
        question: text
      };

      return fetch(state.apiBase + "/v1/widget/chat", {
        method: "POST",
        headers: buildHeaders(state.widgetKey, true, session.session_token),
        body: JSON.stringify(payload)
      })
        .then(function (res) {
          if (!res.ok) {
            if (
              (res.status === 401 || res.status === 403) &&
              !opts._retriedAuth &&
              hadPriorSession
            ) {
              return res
                .json()
                .catch(function () {
                  return {};
                })
                .then(function (body) {
                  var detail =
                    body && typeof body.detail === "string" ? body.detail.trim() : "";
                  var fatalDetails = [
                    "Widget is disabled",
                    "Origin not allowed for this widget",
                    "Widget key required"
                  ];
                  if (fatalDetails.indexOf(detail) === -1) {
                    if (state.destroyed || state.sessionEpoch !== epoch) {
                      return { __dtSkip: true };
                    }
                    session.conversation_id = generateId("wconv");
                    session.session_token = "";
                    session.has_conversation = false;
                    saveSession(state.apiBase, state.widgetKey, session);
                    hideTypingIndicator();
                    state.isSending = false;
                    updateComposerState();
                    return {
                      __dtAuthRetry: true,
                      result: sendMessage(text, { isRetry: true, _retriedAuth: true })
                    };
                  }
                  var fatalErrMsg =
                    "Không thể gửi tin nhắn lúc này (mã lỗi " + res.status + ").";
                  var fatalErr = new Error(fatalErrMsg);
                  fatalErr.userMessage = fatalErrMsg;
                  throw fatalErr;
                });
            }
            var errMsg =
              res.status === 429
                ? "Anh/chị gửi hơi nhanh, vui lòng đợi một chút rồi thử lại ạ."
                : "Không thể gửi tin nhắn lúc này (mã lỗi " + res.status + ").";
            var err = new Error(errMsg);
            err.userMessage = errMsg;
            throw err;
          }
          return res.json();
        })
        .then(function (data) {
          if (data && data.__dtAuthRetry) {
            return data.result;
          }
          if (data && data.__dtSkip) {
            return null;
          }
          if (state.destroyed || state.sessionEpoch !== epoch) {
            return null;
          }
          hideTypingIndicator();
          state.isSending = false;
          updateComposerState();

          if (data && typeof data.session_token === "string" && data.session_token) {
            session.session_token = data.session_token;
            saveSession(state.apiBase, state.widgetKey, session);
          }

          if (data && data.answer) {
            appendMessageBubble("assistant", data.answer, data.sources);
          }

          if (data) {
            var handoffStatus =
              typeof data.handoff_status === "string"
                ? data.handoff_status.trim().toLowerCase()
                : "";
            if (
              handoffStatus === "closed" ||
              handoffStatus === "cancelled" ||
              handoffStatus === "resolved" ||
              (data.escalated === false && state.escalated && Boolean(handoffStatus))
            ) {
              state.escalated = false;
              renderHandoffBanner();
            } else if (data.escalated) {
              state.escalated = true;
              renderHandoffBanner();
            }
          }

          if (!state.isOpen) {
            state.unreadCount += 1;
            updateUnreadBadge();
          }

          return data;
        })
        .catch(function (err) {
          if (state.destroyed || state.sessionEpoch !== epoch) {
            return null;
          }
          hideTypingIndicator();
          state.isSending = false;
          updateComposerState();
          var message =
            (err && err.userMessage) ||
            "Kết nối gián đoạn, vui lòng kiểm tra mạng và thử lại.";
          showError(message, text);
          return null;
        });
    }

    function openPopup() {
      if (state.destroyed) {
        return;
      }
      if (!state.mounted) {
        state.pendingOpen = true;
        return;
      }
      state.isOpen = true;
      state.unreadCount = 0;
      dismissTeaserPermanently();
      updateUnreadBadge();

      els.window.classList.add("is-open");
      els.window.setAttribute("aria-hidden", "false");
      els.launcher.setAttribute("aria-label", "Đóng cửa sổ chat");
      els.launcherIcon.textContent = "";
      els.launcherIcon.appendChild(createSvgIcon("close"));

      restoreHistoryIfNeeded();
      if (!state.unavailable && els.input) {
        setTimeout(function () {
          if (state.isOpen && els.input && !els.input.disabled) {
            els.input.focus();
          }
        }, 60);
      }
    }

    function closePopup() {
      if (state.destroyed || !state.mounted) {
        return;
      }
      state.isOpen = false;
      els.window.classList.remove("is-open");
      els.window.setAttribute("aria-hidden", "true");
      els.launcher.setAttribute("aria-label", "Mở trợ lý chat");
      els.launcherIcon.textContent = "";
      els.launcherIcon.appendChild(createSvgIcon("chat"));
      updateTeaserVisibility();
    }

    function togglePopup() {
      if (state.isOpen) {
        closePopup();
      } else {
        openPopup();
      }
    }

    function resetConversation() {
      if (state.destroyed) {
        return;
      }
      state.sessionEpoch += 1;
      state.isSending = false;
      state.hasUserMessage = false;
      state.historyLoaded = true;
      state.hasRestoredMessages = false;
      state.shouldRestoreHistory = false;
      state.escalated = false;
      hideTypingIndicator();
      hideError();

      session.conversation_id = generateId("wconv");
      session.session_token = "";
      session.has_conversation = false;
      saveSession(state.apiBase, state.widgetKey, session);

      renderHandoffBanner();
      renderInitialMessages([]);
      updateComposerState();
    }

    function mountDom() {
      if (state.destroyed || state.mounted || document.getElementById(HOST_ID)) {
        return;
      }
      var parent = document.body || document.documentElement;
      if (!parent) {
        return;
      }

      var host = document.createElement("div");
      host.id = HOST_ID;
      var shadow = host.attachShadow({ mode: "open" });

      els.host = host;
      els.shadow = shadow;

      els.style = document.createElement("style");
      els.style.textContent = buildStyles(state.config.primary_color, state.config.position);
      shadow.appendChild(els.style);

      var root = document.createElement("div");
      root.className = "dt-root";
      els.root = root;

      // Popup window
      var win = document.createElement("section");
      win.className = "dt-window";
      win.setAttribute("role", "dialog");
      win.setAttribute("aria-label", state.config.title);
      win.setAttribute("aria-hidden", "true");
      els.window = win;

      // Header
      var header = document.createElement("header");
      header.className = "dt-header";

      var headerInfo = document.createElement("div");
      headerInfo.className = "dt-header-info";

      var avatar = document.createElement("div");
      avatar.className = "dt-avatar";
      els.avatar = avatar;

      var headerText = document.createElement("div");
      headerText.className = "dt-header-text";

      var title = document.createElement("div");
      title.className = "dt-title";
      els.title = title;

      var subtitle = document.createElement("div");
      subtitle.className = "dt-subtitle";
      var onlineDot = document.createElement("span");
      onlineDot.className = "dt-online-dot";
      var subtitleText = document.createElement("span");
      els.subtitleText = subtitleText;
      subtitle.appendChild(onlineDot);
      subtitle.appendChild(subtitleText);

      headerText.appendChild(title);
      headerText.appendChild(subtitle);
      headerInfo.appendChild(avatar);
      headerInfo.appendChild(headerText);

      var headerActions = document.createElement("div");
      headerActions.className = "dt-header-actions";

      var resetBtn = document.createElement("button");
      resetBtn.type = "button";
      resetBtn.className = "dt-icon-btn";
      resetBtn.title = "Tạo hội thoại mới";
      resetBtn.setAttribute("aria-label", "Tạo hội thoại mới");
      resetBtn.appendChild(createSvgIcon("reset"));
      resetBtn.addEventListener("click", resetConversation);

      var closeBtn = document.createElement("button");
      closeBtn.type = "button";
      closeBtn.className = "dt-icon-btn";
      closeBtn.title = "Đóng";
      closeBtn.setAttribute("aria-label", "Đóng");
      closeBtn.appendChild(createSvgIcon("close"));
      closeBtn.addEventListener("click", closePopup);

      headerActions.appendChild(resetBtn);
      headerActions.appendChild(closeBtn);
      header.appendChild(headerInfo);
      header.appendChild(headerActions);
      win.appendChild(header);

      // Messages area
      var messages = document.createElement("div");
      messages.className = "dt-messages";
      messages.setAttribute("role", "log");
      messages.setAttribute("aria-live", "polite");
      els.messages = messages;
      win.appendChild(messages);

      // Handoff banner
      var handoff = document.createElement("div");
      handoff.className = "dt-handoff";
      handoff.hidden = true;
      els.handoff = handoff;
      win.appendChild(handoff);

      // Error box
      var errorBox = document.createElement("div");
      errorBox.className = "dt-error";
      errorBox.hidden = true;
      var errorText = document.createElement("span");
      var retryBtn = document.createElement("button");
      retryBtn.type = "button";
      retryBtn.className = "dt-retry-btn";
      retryBtn.textContent = "Thử lại";
      retryBtn.addEventListener("click", function () {
        if (state.lastFailedQuestion) {
          sendMessage(state.lastFailedQuestion, { isRetry: true });
        }
      });
      errorBox.appendChild(errorText);
      errorBox.appendChild(retryBtn);
      els.errorBox = errorBox;
      els.errorText = errorText;
      els.retryBtn = retryBtn;
      win.appendChild(errorBox);

      // Composer
      var composer = document.createElement("div");
      composer.className = "dt-composer";

      var input = document.createElement("textarea");
      input.className = "dt-input";
      input.rows = 1;
      input.setAttribute("aria-label", "Nhập câu hỏi");
      input.addEventListener("input", function () {
        autoResizeInput();
        updateComposerState();
      });
      input.addEventListener("keydown", function (e) {
        if (e.key === "Escape") {
          e.preventDefault();
          closePopup();
          return;
        }
        if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
          e.preventDefault();
          sendMessage(input.value);
        }
      });
      els.input = input;

      var sendBtn = document.createElement("button");
      sendBtn.type = "button";
      sendBtn.className = "dt-send-btn";
      sendBtn.setAttribute("aria-label", "Gửi tin nhắn");
      sendBtn.appendChild(createSvgIcon("send"));
      sendBtn.addEventListener("click", function () {
        sendMessage(input.value);
      });
      els.sendBtn = sendBtn;

      composer.appendChild(input);
      composer.appendChild(sendBtn);
      win.appendChild(composer);

      // Teaser tooltip
      var teaser = document.createElement("div");
      teaser.className = "dt-teaser";
      teaser.hidden = true;
      var teaserText = document.createElement("span");
      var teaserClose = document.createElement("button");
      teaserClose.type = "button";
      teaserClose.className = "dt-teaser-close";
      teaserClose.setAttribute("aria-label", "Đóng gợi ý");
      teaserClose.appendChild(createSvgIcon("close"));
      teaserClose.addEventListener("click", function (e) {
        e.stopPropagation();
        dismissTeaserPermanently();
      });
      teaser.addEventListener("click", function () {
        openPopup();
      });
      teaser.appendChild(teaserText);
      teaser.appendChild(teaserClose);
      els.teaser = teaser;
      els.teaserText = teaserText;

      // Launcher button
      var launcher = document.createElement("button");
      launcher.type = "button";
      launcher.className = "dt-launcher";
      launcher.setAttribute("aria-label", "Mở trợ lý chat");
      var launcherIcon = document.createElement("span");
      launcherIcon.className = "dt-launcher-icon";
      launcherIcon.appendChild(createSvgIcon("chat"));
      launcher.appendChild(launcherIcon);
      launcher.addEventListener("click", togglePopup);

      var badge = document.createElement("span");
      badge.className = "dt-badge";
      badge.hidden = true;
      launcher.appendChild(badge);

      els.launcher = launcher;
      els.launcherIcon = launcherIcon;
      els.badge = badge;

      root.appendChild(win);
      root.appendChild(teaser);
      root.appendChild(launcher);
      shadow.appendChild(root);
      parent.appendChild(host);

      documentKeyHandler = function (e) {
        if (e.key === "Escape" && state.isOpen) {
          closePopup();
        }
      };
      document.addEventListener("keydown", documentKeyHandler);

      state.mounted = true;
      applyConfigToUi();
      if (state.unavailable) {
        renderUnavailableState();
      }
      if (state.pendingOpen || state.config.open) {
        state.pendingOpen = false;
        openPopup();
      }
    }

    function destroyWidget() {
      if (state.destroyed) {
        return;
      }
      state.destroyed = true;
      state.isOpen = false;
      state.mounted = false;
      if (documentKeyHandler) {
        document.removeEventListener("keydown", documentKeyHandler);
        documentKeyHandler = null;
      }
      if (els.host && els.host.parentNode) {
        els.host.parentNode.removeChild(els.host);
      } else {
        var existing = document.getElementById(HOST_ID);
        if (existing && existing.parentNode) {
          existing.parentNode.removeChild(existing);
        }
      }
      window[GLOBAL_FLAG] = false;
    }

    var configReady = loadServerConfig();

    if (document.body) {
      mountDom();
    } else {
      document.addEventListener("DOMContentLoaded", mountDom, { once: true });
    }

    window.DTChatWidget = {
      version: VERSION,
      open: function () {
        openPopup();
      },
      close: function () {
        closePopup();
      },
      toggle: function () {
        togglePopup();
      },
      reset: function () {
        resetConversation();
      },
      send: function (text) {
        if (typeof text !== "string" || !text.trim()) {
          return Promise.resolve(null);
        }
        return configReady.then(function () {
          if (state.destroyed) {
            return null;
          }
          if (!state.isOpen) {
            openPopup();
          }
          return sendMessage(text, { keepInput: true });
        });
      },
      isOpen: function () {
        return Boolean(state.isOpen);
      },
      destroy: function () {
        destroyWidget();
      }
    };
  }

  initWidget();
})(window, document);
