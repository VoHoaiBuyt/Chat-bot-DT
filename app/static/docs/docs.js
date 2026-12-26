/* DT Chatbot API Studio - Zero-dependency OpenAPI 3.x / 3.1 Engine */
(function () {
  "use strict";

  // ---------------------------------------------------------------------------
  // Constants
  // ---------------------------------------------------------------------------
  var STORAGE_THEME_KEY = "dt_api_studio_theme";
  var STORAGE_AUTH_KEY = "dt_api_studio_auth";
  var HTTP_METHODS = ["get", "post", "put", "patch", "delete", "head", "options"];

  var LONG_STRING_FIELDS = {
    content: true,
    description: true,
    welcome_message: true,
    teaser_text: true,
    question: true,
    reason: true,
    notes: true,
    message: true,
    answer: true,
    system_prompt: true,
    prompt: true,
  };

  var SAMPLE_MAP = {
    title: "Chính sách đổi trả DT Food",
    content:
      "Khách hàng được đổi trả sản phẩm lỗi trong vòng 7 ngày kể từ khi nhận hàng nếu còn nguyên tem niêm phong và hóa đơn mua hàng.",
    item_type: "policy",
    category: "chinh-sach",
    tags: ["chinh-sach", "doi-tra"],
    source: "manual",
    is_active: true,
    user_id: "khach_01",
    conversation_id: "conv_demo_01",
    question: "Cho em hỏi giá mật ong hoa nhãn?",
    name: "Widget Trang chủ",
    subtitle: "Trợ lý AI hỗ trợ 24/7",
    primary_color: "#0F766E",
    position: "bottom-right",
    avatar_url: "https://sieuthidt.vn/assets/bot-avatar.png",
    welcome_message:
      "Xin chào! Em là trợ lý AI của DT Food. Anh/chị cần tư vấn sản phẩm nào ạ?",
    teaser_text: "Cần tư vấn sản phẩm? Nhắn em ngay nhé!",
    placeholder: "Nhập câu hỏi của anh/chị...",
    allowed_origins: ["https://sieuthidt.vn"],
    quick_replies: ["Tư vấn sản phẩm", "Kiểm tra đơn hàng"],
    show_sources: false,
    hotline: "0901234567",
    zalo_url: "https://zalo.me/0901234567",
    messenger_url: "https://m.me/sieuthidt",
    email: "hotro@sieuthidt.vn",
    label: "Key quản trị",
    staff_id: "nhanvien_01",
    closed_by: "nhanvien_01",
    reason: "Đã tư vấn và giải đáp xong cho khách hàng",
    limit: 20,
    offset: 0,
    window_hours: 24,
  };

  // ---------------------------------------------------------------------------
  // State
  // ---------------------------------------------------------------------------
  var state = {
    spec: null,
    openapiUrl: "/openapi.json",
    endpoints: [],
    endpointByHash: new Map(),
    selectedEndpoint: null,
    tagGroupsCollapsed: new Set(),
    auth: { scheme: "bearer", key: "" },
    paramValues: {},
    bodyMode: "form", // "form" | "json"
    bodyObj: {},
    bodyHasError: false,
    bodySchema: null,
    isPartialUpdate: false,
    abortController: null,
    lastResponse: null,
    schemaNames: [],
    selectedSchemaName: null,
    widgetKeyCache: "",
  };

  var dom = {};

  // ---------------------------------------------------------------------------
  // DOM helpers & Security
  // ---------------------------------------------------------------------------
  function $(id) {
    return document.getElementById(id);
  }

  function el(tag, attrs, children) {
    var node = document.createElement(tag);
    if (attrs) {
      var keys = Object.keys(attrs);
      for (var i = 0; i < keys.length; i++) {
        var k = keys[i];
        var v = attrs[k];
        if (v === undefined || v === null || v === false) continue;
        if (k === "className") {
          node.className = String(v);
        } else if (k === "textContent") {
          node.textContent = String(v);
        } else if (k === "dataset" && typeof v === "object") {
          var dkeys = Object.keys(v);
          for (var j = 0; j < dkeys.length; j++) {
            node.dataset[dkeys[j]] = String(v[dkeys[j]]);
          }
        } else if (k.indexOf("on") === 0 && typeof v === "function") {
          node.addEventListener(k.slice(2).toLowerCase(), v);
        } else if (v === true) {
          node.setAttribute(k, "");
        } else {
          node.setAttribute(k, String(v));
        }
      }
    }
    if (children !== undefined && children !== null) {
      if (Array.isArray(children)) {
        for (var c = 0; c < children.length; c++) {
          if (children[c] !== null && children[c] !== undefined && children[c] !== false) {
            node.appendChild(
              typeof children[c] === "string"
                ? document.createTextNode(children[c])
                : children[c]
            );
          }
        }
      } else {
        node.appendChild(
          typeof children === "string" ? document.createTextNode(children) : children
        );
      }
    }
    return node;
  }

  function clearNode(node) {
    if (!node) return;
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function normalizeText(str) {
    if (!str) return "";
    return String(str)
      .toLowerCase()
      .normalize("NFD")
      .replace(/[\u0300-\u036f]/g, "")
      .replace(/đ/g, "d");
  }

  function deepClone(obj) {
    if (obj === null || typeof obj !== "object") return obj;
    try {
      return JSON.parse(JSON.stringify(obj));
    } catch (_err) {
      return obj;
    }
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes < 0) return "0 B";
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(2) + " MB";
  }

  function getCodeTarget(node) {
    if (!node) return null;
    if (node.tagName === "CODE") return node;
    var inner = node.querySelector("code");
    return inner || node;
  }

  // Safe JSON syntax highlighter (single-pass regex over escaped JSON text)
  var JSON_TOKEN_RE =
    /(&quot;(?:\\.|[^&\\]|&(?!quot;))*?&quot;(?=\s*:))|(&quot;(?:\\.|[^&\\]|&(?!quot;))*?&quot;)|(\btrue\b|\bfalse\b)|(\bnull\b)|(-?\d+(?:\.\d+)?(?:[eE][+\-]?\d+)?)/g;

  function highlightJsonString(rawJson) {
    var escaped = escapeHtml(rawJson);
    return escaped.replace(
      JSON_TOKEN_RE,
      function (match, key, str, bool, nul, num) {
        if (key) return '<span class="json-key">' + key + "</span>";
        if (str) return '<span class="json-string">' + str + "</span>";
        if (bool) return '<span class="json-boolean">' + bool + "</span>";
        if (nul) return '<span class="json-null">' + nul + "</span>";
        if (num) return '<span class="json-number">' + num + "</span>";
        return match;
      }
    );
  }

  function renderHighlightedJson(targetEl, value) {
    var target = getCodeTarget(targetEl);
    if (!target) return;
    var text =
      typeof value === "string" ? value : JSON.stringify(value, null, 2);
    target.innerHTML = highlightJsonString(text);
  }

  // ---------------------------------------------------------------------------
  // Toast notifications
  // ---------------------------------------------------------------------------
  function showToast(message, type) {
    if (!dom.toastContainer) return;
    var kind = type === "error" || type === "success" ? type : "info";
    var toast = el("div", {
      className: "toast toast-" + kind,
      role: "status",
      textContent: message,
    });
    dom.toastContainer.appendChild(toast);
    window.setTimeout(function () {
      toast.style.opacity = "0";
      toast.style.transition = "opacity 0.2s ease";
      window.setTimeout(function () {
        if (toast.parentNode) toast.parentNode.removeChild(toast);
      }, 220);
    }, 3000);
  }

  function copyToClipboard(text, successMsg) {
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(text).then(
        function () {
          showToast(successMsg || "Đã sao chép", "success");
        },
        function () {
          fallbackCopy(text, successMsg);
        }
      );
    } else {
      fallbackCopy(text, successMsg);
    }
  }

  function fallbackCopy(text, successMsg) {
    var ta = el("textarea", {
      value: text,
      style: "position:fixed;top:-9999px;left:-9999px;opacity:0;",
    });
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
      showToast(successMsg || "Đã sao chép", "success");
    } catch (_err) {
      showToast("Không thể sao chép vào clipboard", "error");
    }
    document.body.removeChild(ta);
  }

  // ---------------------------------------------------------------------------
  // Theme & Auth Persistence
  // ---------------------------------------------------------------------------
  function applyTheme(theme) {
    var mode = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", mode);
    try {
      window.localStorage.setItem(STORAGE_THEME_KEY, mode);
    } catch (_err) {
      /* ignore storage errors */
    }
    if (dom.btnThemeToggle) {
      var label =
        mode === "dark"
          ? "Chuyển sang giao diện sáng"
          : "Chuyển sang giao diện tối";
      dom.btnThemeToggle.setAttribute("aria-label", label);
      dom.btnThemeToggle.setAttribute("title", label);
      dom.btnThemeToggle.setAttribute("aria-pressed", mode === "dark" ? "true" : "false");
      if (!dom.btnThemeToggle.querySelector("svg")) {
        dom.btnThemeToggle.textContent = mode === "dark" ? "☀️ Sáng" : "🌙 Tối";
      }
    }
  }

  function initTheme() {
    var saved = "light";
    try {
      saved =
        window.localStorage.getItem(STORAGE_THEME_KEY) ||
        document.documentElement.getAttribute("data-theme") ||
        "light";
    } catch (_err) {
      saved = document.documentElement.getAttribute("data-theme") || "light";
    }
    applyTheme(saved);
  }

  function loadAuth() {
    try {
      var raw = window.localStorage.getItem(STORAGE_AUTH_KEY);
      if (raw) {
        var parsed = JSON.parse(raw);
        if (parsed && typeof parsed === "object") {
          state.auth.scheme = parsed.scheme === "apikey" ? "apikey" : "bearer";
          state.auth.key = typeof parsed.key === "string" ? parsed.key : "";
        }
      }
    } catch (_err) {
      state.auth = { scheme: "bearer", key: "" };
    }
    if (dom.authScheme) dom.authScheme.value = state.auth.scheme;
    if (dom.authKeyInput) dom.authKeyInput.value = state.auth.key;
    syncAuthUiState();
    if (!state.auth.key) {
      setAuthBadge("empty", "Chưa có key");
    } else {
      setAuthBadge("empty", "Đã lưu • Chưa kiểm tra");
    }
  }

  function saveAuth() {
    try {
      window.localStorage.setItem(STORAGE_AUTH_KEY, JSON.stringify(state.auth));
    } catch (_err) {
      /* ignore */
    }
  }

  function setAuthBadge(badgeState, text) {
    if (!dom.authStatusBadge) return;
    dom.authStatusBadge.setAttribute("data-state", badgeState);
    dom.authStatusBadge.textContent = text;
  }

  function syncAuthUiState() {
    if (dom.btnAuthClear) {
      dom.btnAuthClear.hidden = !state.auth.key.trim();
    }
  }

  function getAuthHeaderObj() {
    var key = (state.auth.key || "").trim();
    if (!key) return null;
    if (state.auth.scheme === "apikey") {
      return { name: "X-API-Key", value: key };
    }
    return { name: "Authorization", value: "Bearer " + key };
  }

  function verifyAuthKey() {
    var key = (dom.authKeyInput ? dom.authKeyInput.value : state.auth.key).trim();
    state.auth.scheme =
      dom.authScheme && dom.authScheme.value === "apikey" ? "apikey" : "bearer";
    state.auth.key = key;
    saveAuth();
    syncAuthUiState();

    if (!key) {
      setAuthBadge("empty", "Chưa có key");
      showToast("Vui lòng nhập API Key trước khi kiểm tra", "info");
      if (dom.authKeyInput) dom.authKeyInput.focus();
      return;
    }

    setAuthBadge("checking", "Đang kiểm tra...");
    if (dom.btnAuthVerify) dom.btnAuthVerify.disabled = true;

    var headers = { Accept: "application/json" };
    if (state.auth.scheme === "apikey") {
      headers["X-API-Key"] = key;
    } else {
      headers["Authorization"] = "Bearer " + key;
    }

    window
      .fetch("/v1/auth/keys", {
        method: "GET",
        headers: headers,
      })
      .then(function (resp) {
        if (resp.ok) {
          return resp
            .json()
            .catch(function () {
              return {};
            })
            .then(function (data) {
              var teamLabel = (data && data.team_id) || "OK";
              setAuthBadge("valid", "Hợp lệ • " + teamLabel);
              showToast("Xác thực thành công: " + teamLabel, "success");
            });
        }
        if (resp.status === 401 || resp.status === 403) {
          setAuthBadge("invalid", "Key không hợp lệ");
          showToast("API Key không hợp lệ (" + resp.status + ")", "error");
          return;
        }
        setAuthBadge("error", "Lỗi (" + resp.status + ")");
        showToast("Không thể kiểm tra key (HTTP " + resp.status + ")", "error");
      })
      .catch(function () {
        setAuthBadge("error", "Lỗi kết nối");
        showToast("Lỗi kết nối khi kiểm tra API Key", "error");
      })
      .finally(function () {
        if (dom.btnAuthVerify) dom.btnAuthVerify.disabled = false;
      });
  }

  // ---------------------------------------------------------------------------
  // OpenAPI 3.x / 3.1 Schema Resolution
  // ---------------------------------------------------------------------------
  function lookupRef(ref) {
    if (!ref || typeof ref !== "string" || ref.charAt(0) !== "#") return null;
    if (!state.spec) return null;
    var parts = ref.slice(2).split("/");
    var cur = state.spec;
    for (var i = 0; i < parts.length; i++) {
      var seg = parts[i].replace(/~1/g, "/").replace(/~0/g, "~");
      if (cur && typeof cur === "object" && seg in cur) {
        cur = cur[seg];
      } else {
        return null;
      }
    }
    return cur;
  }

  function refName(ref) {
    if (!ref || typeof ref !== "string") return "";
    var parts = ref.split("/");
    return parts[parts.length - 1] || ref;
  }

  function resolveSchema(rawSchema, seen) {
    if (!rawSchema || typeof rawSchema !== "object") return {};
    var visited = seen ? new Set(seen) : new Set();
    var current = rawSchema;
    var nullable = Boolean(current.nullable);
    var outerMeta = {};

    // Preserve wrapper metadata (description, default, title, example) when unwrapping $ref/anyOf
    function captureMeta(obj) {
      if (!obj || typeof obj !== "object") return;
      var metaKeys = [
        "title",
        "description",
        "default",
        "example",
        "examples",
        "maxLength",
        "minLength",
        "minimum",
        "maximum",
        "pattern",
        "format",
        "enum",
      ];
      for (var i = 0; i < metaKeys.length; i++) {
        var mk = metaKeys[i];
        if (outerMeta[mk] === undefined && obj[mk] !== undefined) {
          outerMeta[mk] = obj[mk];
        }
      }
    }

    var guard = 0;
    while (current && typeof current === "object" && guard < 20) {
      guard++;
      captureMeta(current);
      if (current.nullable) nullable = true;

      if (current.$ref) {
        if (visited.has(current.$ref)) {
          return Object.assign({ _circularRef: refName(current.$ref), nullable: nullable }, outerMeta);
        }
        visited.add(current.$ref);
        var target = lookupRef(current.$ref);
        if (!target) {
          return Object.assign({ _unresolvedRef: refName(current.$ref), nullable: nullable }, outerMeta);
        }
        current = Object.assign({}, target);
        if (!current._refName) {
          current._refName = refName(rawSchema.$ref || "");
        }
        continue;
      }

      // OpenAPI 3.1 type array e.g. ["string", "null"]
      if (Array.isArray(current.type)) {
        var nonNullTypes = current.type.filter(function (t) {
          return t !== "null";
        });
        if (current.type.indexOf("null") !== -1) nullable = true;
        current = Object.assign({}, current, {
          type: nonNullTypes.length === 1 ? nonNullTypes[0] : nonNullTypes[0] || "string",
        });
      }

      // Handle anyOf / oneOf nullable unions
      var union = Array.isArray(current.anyOf)
        ? current.anyOf
        : Array.isArray(current.oneOf)
        ? current.oneOf
        : null;
      if (union) {
        var hasNull = false;
        var branches = [];
        for (var u = 0; u < union.length; u++) {
          var br = union[u];
          if (br && br.type === "null") {
            hasNull = true;
          } else if (br) {
            branches.push(br);
          }
        }
        if (hasNull) nullable = true;
        if (branches.length === 1) {
          current = branches[0];
          continue;
        }
        if (branches.length > 1) {
          // Pick first non-null branch while preserving union info
          var merged = Object.assign({}, current, {
            _unionBranches: branches,
            nullable: nullable,
          });
          current = Object.assign({}, branches[0], { _unionBranches: branches });
          if (branches[0].$ref) {
            if (visited.has(branches[0].$ref)) break;
            visited.add(branches[0].$ref);
            var bTarget = lookupRef(branches[0].$ref);
            if (bTarget) {
              current = Object.assign({}, bTarget, {
                _refName: refName(branches[0].$ref),
                _unionBranches: branches,
              });
            }
          }
          // Merge meta and stop unwrapping further unions
          Object.assign(merged, current);
          current = merged;
          break;
        }
      }

      // Handle allOf merge
      if (Array.isArray(current.allOf) && current.allOf.length > 0) {
        var mergedProps = {};
        var mergedReq = [];
        var base = {};
        for (var a = 0; a < current.allOf.length; a++) {
          var part = resolveSchema(current.allOf[a], visited);
          Object.assign(base, part);
          if (part.properties) {
            Object.assign(mergedProps, part.properties);
          }
          if (Array.isArray(part.required)) {
            for (var r = 0; r < part.required.length; r++) {
              if (mergedReq.indexOf(part.required[r]) === -1) {
                mergedReq.push(part.required[r]);
              }
            }
          }
        }
        if (Object.keys(mergedProps).length > 0) {
          base.properties = Object.assign(mergedProps, current.properties || {});
          base.type = base.type || "object";
        }
        if (mergedReq.length > 0) {
          base.required = mergedReq;
        }
        current = Object.assign(base, outerMeta);
        break;
      }

      break;
    }

    var result = Object.assign({}, current);
    var mKeys = Object.keys(outerMeta);
    for (var k = 0; k < mKeys.length; k++) {
      var key = mKeys[k];
      if (key === "description" || key === "default" || key === "example" || key === "examples" || key === "title") {
        result[key] = outerMeta[key];
      } else if (result[key] === undefined) {
        result[key] = outerMeta[key];
      }
    }
    if (nullable) result.nullable = true;
    if (!result.type && result.properties) result.type = "object";
    if (!result.type && result.items) result.type = "array";
    if (rawSchema && rawSchema.$ref && !result._refName) {
      result._refName = refName(rawSchema.$ref);
    }
    return result;
  }

  function formatSchemaType(rawSchema, seen) {
    if (!rawSchema || typeof rawSchema !== "object") return "any";
    if (rawSchema.$ref) {
      var name = refName(rawSchema.$ref);
      var target = lookupRef(rawSchema.$ref);
      if (target && target.enum) {
        return name + " (enum)";
      }
      return name;
    }
    var schema = resolveSchema(rawSchema, seen);
    var suffix = schema.nullable ? " | null" : "";
    if (schema._circularRef) return schema._circularRef + suffix;
    if (schema._unresolvedRef) return schema._unresolvedRef + suffix;
    if (Array.isArray(schema._unionBranches) && schema._unionBranches.length > 1) {
      var names = schema._unionBranches.map(function (b) {
        return formatSchemaType(b, seen);
      });
      if (schema.nullable) names.push("null");
      return names.join(" | ");
    }
    if (Array.isArray(schema.enum)) {
      return "enum(" + schema.enum.map(String).join(" | ") + ")" + suffix;
    }
    if (schema.type === "array") {
      var itemType = schema.items ? formatSchemaType(schema.items, seen) : "any";
      return "array<" + itemType + ">" + suffix;
    }
    if (schema._refName) {
      return schema._refName + suffix;
    }
    if (schema.type === "object") {
      if (schema.additionalProperties && !schema.properties) {
        var valType =
          typeof schema.additionalProperties === "object"
            ? formatSchemaType(schema.additionalProperties, seen)
            : "any";
        return "object<" + valType + ">" + suffix;
      }
      return "object" + suffix;
    }
    var base = schema.type || "any";
    if (schema.format) base += " (" + schema.format + ")";
    return base + suffix;
  }

  function isHexColorField(name, schema) {
    var lower = String(name || "").toLowerCase();
    if (lower.indexOf("color") !== -1) return true;
    if (
      schema &&
      typeof schema.default === "string" &&
      /^#[0-9a-fA-F]{6}$/.test(schema.default)
    ) {
      return true;
    }
    return false;
  }

  function isLongStringField(name, schema) {
    var lower = String(name || "").toLowerCase();
    if (LONG_STRING_FIELDS[lower]) return true;
    if (schema && typeof schema.maxLength === "number" && schema.maxLength > 120) {
      return true;
    }
    return false;
  }

  function isStringArraySchema(schema) {
    if (!schema || schema.type !== "array") return false;
    if (!schema.items) return false;
    var itemSchema = resolveSchema(schema.items);
    return itemSchema.type === "string" || Array.isArray(itemSchema.enum);
  }

  // ---------------------------------------------------------------------------
  // Sample value generator
  // ---------------------------------------------------------------------------
  function generateSampleValue(fieldName, rawSchema, depth, seen) {
    var d = depth || 0;
    if (d > 4) return null;
    if (rawSchema && rawSchema.$ref) {
      var visited = seen ? new Set(seen) : new Set();
      if (visited.has(rawSchema.$ref)) return {};
      visited.add(rawSchema.$ref);
      seen = visited;
    }
    var schema = resolveSchema(rawSchema, seen);
    var lower = String(fieldName || "").toLowerCase();

    if (schema.example !== undefined && schema.example !== null) {
      return deepClone(schema.example);
    }
    if (Array.isArray(schema.examples) && schema.examples.length > 0 && schema.examples[0] !== null) {
      return deepClone(schema.examples[0]);
    }
    if (Object.prototype.hasOwnProperty.call(SAMPLE_MAP, lower)) {
      var candidate = deepClone(SAMPLE_MAP[lower]);
      if (Array.isArray(schema.enum) && schema.enum.indexOf(candidate) === -1) {
        return schema.enum[0];
      }
      if (schema.type === "string" && typeof candidate === "string") return candidate;
      if (schema.type === "boolean" && typeof candidate === "boolean") return candidate;
      if ((schema.type === "integer" || schema.type === "number") && typeof candidate === "number") {
        return candidate;
      }
      if (schema.type === "array" && Array.isArray(candidate)) return candidate;
    }
    if (schema.default !== undefined && schema.default !== null) {
      if (typeof schema.default !== "string" || schema.default.trim() !== "") {
        return deepClone(schema.default);
      }
    }
    if (Array.isArray(schema.enum) && schema.enum.length > 0) {
      return schema.enum[0];
    }
    if (schema.type === "boolean") return true;
    if (schema.type === "integer") {
      return typeof schema.minimum === "number" ? Math.ceil(schema.minimum) : 1;
    }
    if (schema.type === "number") {
      return typeof schema.minimum === "number" ? schema.minimum : 1.0;
    }
    if (schema.type === "array") {
      if (isStringArraySchema(schema)) {
        return ["mau-1", "mau-2"];
      }
      if (schema.items) {
        return [generateSampleValue(fieldName, schema.items, d + 1, seen)];
      }
      return [];
    }
    if (schema.type === "object" || schema.properties) {
      var obj = {};
      var props = schema.properties || {};
      var keys = Object.keys(props);
      for (var i = 0; i < keys.length; i++) {
        var pk = keys[i];
        obj[pk] = generateSampleValue(pk, props[pk], d + 1, seen);
      }
      return obj;
    }
    if (isHexColorField(fieldName, schema)) return "#0F766E";
    if (schema.format === "email" || lower.indexOf("email") !== -1) {
      return "hotro@sieuthidt.vn";
    }
    if (schema.format === "uri" || lower.indexOf("url") !== -1) {
      return "https://sieuthidt.vn";
    }
    return "Giá trị mẫu";
  }

  // ---------------------------------------------------------------------------
  // Endpoint extraction & Auth detection
  // ---------------------------------------------------------------------------
  function makeEndpointHash(method, path) {
    var slug = String(path || "")
      .replace(/^\/+/, "")
      .replace(/\//g, "-")
      .replace(/[^a-zA-Z0-9\-_{}]/g, "");
    return "#/" + method.toLowerCase() + "/" + (slug || "root");
  }

  function detectAuthKind(operation, path) {
    if (String(path || "").indexOf("/v1/widget/") === 0) {
      return "widget";
    }
    var sec =
      operation.security !== undefined
        ? operation.security
        : state.spec && state.spec.security;
    if (Array.isArray(sec)) {
      if (sec.length === 0) return "public";
      for (var i = 0; i < sec.length; i++) {
        var req = sec[i];
        if (!req || typeof req !== "object") continue;
        var names = Object.keys(req);
        for (var j = 0; j < names.length; j++) {
          var n = names[j];
          if (n === "BearerAuth" || n === "ApiKeyAuth") return "team";
          var schemes =
            state.spec &&
            state.spec.components &&
            state.spec.components.securitySchemes;
          if (schemes && schemes[n]) {
            var s = schemes[n];
            if (s.type === "http" && s.scheme === "bearer") return "team";
            if (s.type === "apiKey") return "team";
          }
        }
      }
      return "team";
    }
    return "public";
  }

  function getEffectiveParams(ep) {
    var params = Array.isArray(ep.parameters) ? ep.parameters.slice() : [];
    // FastAPI reads X-Widget-Key from request.headers for public widget routes
    if (ep.authKind === "widget") {
      var hasWidgetHeader = params.some(function (p) {
        return (
          p &&
          p.in === "header" &&
          String(p.name || "").toLowerCase() === "x-widget-key"
        );
      });
      if (!hasWidgetHeader) {
        params.unshift({
          name: "X-Widget-Key",
          in: "header",
          required: false,
          description:
            "Khóa công khai của Widget (ưu tiên hơn query param widget_key).",
          schema: { type: "string" },
        });
      }
    }
    return params;
  }

  function getRequestJsonSchema(operation) {
    if (!operation || !operation.requestBody) return null;
    var rb = operation.requestBody;
    if (rb.$ref) rb = lookupRef(rb.$ref) || rb;
    if (!rb.content) return null;
    var jsonContent =
      rb.content["application/json"] || rb.content["application/*+json"];
    if (!jsonContent || !jsonContent.schema) return null;
    return resolveSchema(jsonContent.schema);
  }

  function parseEndpointsFromSpec(spec) {
    var list = [];
    var hashMap = new Map();
    var paths = spec.paths || {};
    var pathKeys = Object.keys(paths);

    for (var i = 0; i < pathKeys.length; i++) {
      var path = pathKeys[i];
      var pathItem = paths[path];
      if (!pathItem || typeof pathItem !== "object") continue;
      var sharedParams = Array.isArray(pathItem.parameters)
        ? pathItem.parameters
        : [];

      for (var m = 0; m < HTTP_METHODS.length; m++) {
        var method = HTTP_METHODS[m];
        var op = pathItem[method];
        if (!op || typeof op !== "object") continue;

        var rawParams = sharedParams.concat(
          Array.isArray(op.parameters) ? op.parameters : []
        );
        var resolvedParams = rawParams
          .map(function (p) {
            return p && p.$ref ? lookupRef(p.$ref) || p : p;
          })
          .filter(Boolean);

        var tag =
          Array.isArray(op.tags) && op.tags.length > 0 ? op.tags[0] : "Khác";
        var hash = makeEndpointHash(method, path);
        if (hashMap.has(hash)) {
          var idx = 2;
          while (hashMap.has(hash + "-" + idx)) idx++;
          hash = hash + "-" + idx;
        }

        var ep = {
          id: method + " " + path,
          hash: hash,
          method: method.toUpperCase(),
          methodLower: method,
          path: path,
          tag: tag,
          tags: Array.isArray(op.tags) && op.tags.length > 0 ? op.tags : ["Khác"],
          summary: op.summary || path,
          description: op.description || "",
          operation: op,
          parameters: resolvedParams,
          authKind: detectAuthKind(op, path),
          bodySchema: getRequestJsonSchema(op),
          requestBodyRequired: Boolean(
            op.requestBody && op.requestBody.required
          ),
          searchText: normalizeText(
            [
              method,
              path,
              tag,
              op.summary || "",
              op.description || "",
              op.operationId || "",
            ].join(" ")
          ),
        };
        list.push(ep);
        hashMap.set(hash, ep);
      }
    }

    state.endpoints = list;
    state.endpointByHash = hashMap;
  }

  function getOrderedTagGroups(endpoints) {
    var specTagOrder = [];
    if (state.spec && Array.isArray(state.spec.tags)) {
      for (var i = 0; i < state.spec.tags.length; i++) {
        var t = state.spec.tags[i];
        if (t && t.name) specTagOrder.push(t.name);
      }
    }
    var grouped = new Map();
    for (var e = 0; e < endpoints.length; e++) {
      var ep = endpoints[e];
      if (!grouped.has(ep.tag)) grouped.set(ep.tag, []);
      grouped.get(ep.tag).push(ep);
    }

    var result = [];
    for (var s = 0; s < specTagOrder.length; s++) {
      var name = specTagOrder[s];
      if (grouped.has(name)) {
        result.push({ name: name, items: grouped.get(name) });
        grouped.delete(name);
      }
    }
    grouped.forEach(function (items, name) {
      result.push({ name: name, items: items });
    });
    return result;
  }

  // ---------------------------------------------------------------------------
  // Sidebar rendering & mobile drawer
  // ---------------------------------------------------------------------------
  function setMobileSidebarOpen(isOpen) {
    if (!dom.sidebar) return;
    if (isOpen) {
      dom.sidebar.classList.add("open");
      if (dom.sidebarBackdrop) dom.sidebarBackdrop.hidden = false;
      if (dom.btnSidebarToggle) dom.btnSidebarToggle.setAttribute("aria-expanded", "true");
    } else {
      dom.sidebar.classList.remove("open");
      if (dom.sidebarBackdrop) dom.sidebarBackdrop.hidden = true;
      if (dom.btnSidebarToggle) dom.btnSidebarToggle.setAttribute("aria-expanded", "false");
    }
  }

  function renderSidebar() {
    if (!dom.endpointNav) return;
    clearNode(dom.endpointNav);

    var rawQuery = dom.endpointSearch ? dom.endpointSearch.value.trim() : "";
    var query = normalizeText(rawQuery);
    var filtered = query
      ? state.endpoints.filter(function (ep) {
          return ep.searchText.indexOf(query) !== -1;
        })
      : state.endpoints;

    if (filtered.length === 0) {
      dom.endpointNav.appendChild(
        el("div", {
          className: "form-hint",
          style: "padding: 16px 12px; text-align: center;",
          textContent: "Không tìm thấy API phù hợp.",
        })
      );
      return;
    }

    var groups = getOrderedTagGroups(filtered);
    for (var g = 0; g < groups.length; g++) {
      (function (group) {
        var isCollapsed = !query && state.tagGroupsCollapsed.has(group.name);
        var groupEl = el("div", {
          className: "nav-group" + (isCollapsed ? " collapsed" : ""),
        });

        var headerBtn = el(
          "button",
          {
            type: "button",
            className: "nav-group-header",
            "aria-expanded": isCollapsed ? "false" : "true",
            onclick: function () {
              if (state.tagGroupsCollapsed.has(group.name)) {
                state.tagGroupsCollapsed.delete(group.name);
              } else {
                state.tagGroupsCollapsed.add(group.name);
              }
              renderSidebar();
            },
          },
          [
            el("span", { textContent: group.name }),
            el("span", {
              className: "nav-group-count",
              textContent: String(group.items.length),
            }),
          ]
        );

        var itemsWrap = el("div", {
          className: "nav-group-items",
          hidden: isCollapsed,
        });

        for (var i = 0; i < group.items.length; i++) {
          (function (ep) {
            var isActive =
              state.selectedEndpoint && state.selectedEndpoint.hash === ep.hash;
            var itemBtn = el(
              "button",
              {
                type: "button",
                className: "nav-item" + (isActive ? " active" : ""),
                dataset: { hash: ep.hash },
                onclick: function () {
                  selectEndpoint(ep, true);
                  setMobileSidebarOpen(false);
                },
              },
              [
                el("span", {
                  className: "method-badge method-" + ep.methodLower,
                  textContent: ep.method,
                }),
                el("span", {
                  className: "nav-item-label",
                  textContent: ep.summary || ep.path,
                  title: ep.method + " " + ep.path,
                }),
              ]
            );
            itemsWrap.appendChild(itemBtn);
          })(group.items[i]);
        }

        groupEl.appendChild(headerBtn);
        groupEl.appendChild(itemsWrap);
        dom.endpointNav.appendChild(groupEl);
      })(groups[g]);
    }
  }

  // ---------------------------------------------------------------------------
  // Endpoint selection & initialization
  // ---------------------------------------------------------------------------
  function initEndpointInputs(ep) {
    state.paramValues = {};
    var params = getEffectiveParams(ep);
    for (var i = 0; i < params.length; i++) {
      var p = params[i];
      var pSchema = resolveSchema(p.schema || {});
      var key = p.in + ":" + p.name;
      if (p.in === "header" && String(p.name).toLowerCase() === "x-widget-key") {
        state.paramValues[key] = state.widgetKeyCache || "";
      } else if (pSchema.default !== undefined && pSchema.default !== null) {
        state.paramValues[key] = String(pSchema.default);
      } else if (p.required && pSchema.example !== undefined) {
        state.paramValues[key] = String(pSchema.example);
      } else {
        state.paramValues[key] = "";
      }
    }

    state.bodySchema = ep.bodySchema;
    state.isPartialUpdate = ep.method === "PUT" || ep.method === "PATCH";
    state.bodyHasError = false;
    state.bodyObj = {};

    if (ep.bodySchema && ep.bodySchema.properties) {
      var reqList = Array.isArray(ep.bodySchema.required)
        ? ep.bodySchema.required
        : [];
      // Populate required fields by default on non-partial requests
      if (!state.isPartialUpdate) {
        for (var r = 0; r < reqList.length; r++) {
          var rk = reqList[r];
          var propSchema = resolveSchema(ep.bodySchema.properties[rk] || {});
          if (propSchema.default !== undefined && propSchema.default !== null) {
            state.bodyObj[rk] = deepClone(propSchema.default);
          } else if (propSchema.type === "boolean") {
            state.bodyObj[rk] = false;
          } else if (propSchema.type === "array") {
            state.bodyObj[rk] = [];
          } else if (propSchema.type === "object" || propSchema.properties) {
            state.bodyObj[rk] = {};
          } else if (Array.isArray(propSchema.enum) && propSchema.enum.length > 0) {
            state.bodyObj[rk] = propSchema.enum[0];
          } else {
            state.bodyObj[rk] = "";
          }
        }
      }
      state.bodyMode = "form";
    } else if (ep.bodySchema) {
      state.bodyMode = "json";
    } else {
      state.bodyMode = "form";
    }
  }

  function selectEndpoint(ep, updateHash) {
    if (!ep) return;
    if (state.abortController) {
      state.abortController.abort();
      state.abortController = null;
    }

    state.selectedEndpoint = ep;
    if (updateHash && window.location.hash !== ep.hash) {
      window.location.hash = ep.hash;
    }

    // Ensure its tag group is expanded
    state.tagGroupsCollapsed.delete(ep.tag);

    initEndpointInputs(ep);

    // Show workspace
    if (dom.studioLoading) dom.studioLoading.hidden = true;
    if (dom.studioError) dom.studioError.hidden = true;
    if (dom.endpointWorkspace) dom.endpointWorkspace.hidden = false;

    // Header card
    if (dom.epMethodBadge) {
      dom.epMethodBadge.className = "method-badge method-" + ep.methodLower;
      dom.epMethodBadge.textContent = ep.method;
    }
    if (dom.epPath) dom.epPath.textContent = ep.path;
    if (dom.epSummary) dom.epSummary.textContent = ep.summary || ep.path;
    if (dom.epDescription) {
      dom.epDescription.textContent = ep.description || "";
      dom.epDescription.hidden = !ep.description;
    }
    if (dom.epAuthBadge) {
      if (ep.authKind === "team") {
        dom.epAuthBadge.textContent = "Yêu cầu API Key";
        dom.epAuthBadge.setAttribute("data-auth", "team");
      } else if (ep.authKind === "widget") {
        dom.epAuthBadge.textContent = "Widget Key";
        dom.epAuthBadge.setAttribute("data-auth", "widget");
      } else {
        dom.epAuthBadge.textContent = "Công khai";
        dom.epAuthBadge.setAttribute("data-auth", "public");
      }
    }

    renderParamsSection(ep);
    renderBodySection(ep);
    renderEndpointSchema(ep);
    resetResponsePanel();
    updateCurlPreview();
    renderSidebar();
  }

  // ---------------------------------------------------------------------------
  // Parameters section
  // ---------------------------------------------------------------------------
  function renderParamsSection(ep) {
    if (!dom.paramsSection || !dom.paramsContainer) return;
    var params = getEffectiveParams(ep);
    clearNode(dom.paramsContainer);

    if (params.length === 0) {
      dom.paramsSection.hidden = true;
      return;
    }
    dom.paramsSection.hidden = false;

    for (var i = 0; i < params.length; i++) {
      (function (param) {
        var pSchema = resolveSchema(param.schema || {});
        var stateKey = param.in + ":" + param.name;
        var currentVal =
          state.paramValues[stateKey] !== undefined
            ? state.paramValues[stateKey]
            : "";

        var row = el("div", { className: "param-row" });

        var labelWrap = el("div", { className: "form-label" }, [
          el("span", { textContent: param.name }),
          param.required
            ? el("span", { className: "required-star", textContent: " *" })
            : null,
          el("span", {
            className: "form-hint",
            style: "margin-left: 6px;",
            textContent:
              param.in + " • " + formatSchemaType(param.schema || {}),
          }),
        ]);

        var control;
        if (Array.isArray(pSchema.enum) && pSchema.enum.length > 0) {
          control = el("select", { className: "form-select" });
          if (!param.required) {
            control.appendChild(
              el("option", { value: "", textContent: "-- Chọn giá trị --" })
            );
          }
          for (var e = 0; e < pSchema.enum.length; e++) {
            var optVal = String(pSchema.enum[e]);
            var opt = el("option", { value: optVal, textContent: optVal });
            if (currentVal === optVal) opt.selected = true;
            control.appendChild(opt);
          }
          control.addEventListener("change", function () {
            state.paramValues[stateKey] = control.value;
            updateCurlPreview();
          });
        } else if (pSchema.type === "boolean") {
          control = el("select", { className: "form-select" }, [
            el("option", { value: "", textContent: "-- Mặc định --" }),
            el("option", { value: "true", textContent: "true" }),
            el("option", { value: "false", textContent: "false" }),
          ]);
          control.value = currentVal;
          control.addEventListener("change", function () {
            state.paramValues[stateKey] = control.value;
            updateCurlPreview();
          });
        } else {
          var inputType =
            pSchema.type === "integer" || pSchema.type === "number"
              ? "number"
              : "text";
          control = el("input", {
            type: inputType,
            className: "form-input",
            placeholder:
              param.description ||
              (pSchema.default !== undefined
                ? "Mặc định: " + String(pSchema.default)
                : "Nhập " + param.name + "..."),
          });
          if (pSchema.type === "number") control.setAttribute("step", "any");
          control.value = currentVal;
          control.addEventListener("input", function () {
            state.paramValues[stateKey] = control.value;
            if (
              param.in === "header" &&
              String(param.name).toLowerCase() === "x-widget-key"
            ) {
              state.widgetKeyCache = control.value;
            }
            updateCurlPreview();
          });
        }

        row.appendChild(labelWrap);
        row.appendChild(control);
        if (param.description) {
          row.appendChild(
            el("div", {
              className: "form-hint",
              textContent: param.description,
            })
          );
        }
        dom.paramsContainer.appendChild(row);
      })(params[i]);
    }
  }

  // ---------------------------------------------------------------------------
  // Dual-Mode Request Body Editor (Form <-> JSON)
  // ---------------------------------------------------------------------------
  function renderBodySection(ep) {
    if (!dom.bodySection) return;
    if (!ep.bodySchema) {
      dom.bodySection.hidden = true;
      return;
    }
    dom.bodySection.hidden = false;

    var canUseForm = Boolean(ep.bodySchema.properties);
    if (dom.btnModeForm) {
      dom.btnModeForm.disabled = !canUseForm;
    }
    if (!canUseForm) {
      state.bodyMode = "json";
    }

    syncBodyJsonInput();
    applyBodyMode(state.bodyMode);
  }

  function applyBodyMode(mode) {
    if (mode === "form" && state.bodyHasError) {
      showToast(
        "JSON chưa hợp lệ. Vui lòng sửa lỗi trước khi chuyển về Form.",
        "error"
      );
      return;
    }
    if (mode === "form" && (!state.bodySchema || !state.bodySchema.properties)) {
      mode = "json";
    }
    state.bodyMode = mode;

    if (dom.btnModeForm) {
      dom.btnModeForm.classList.toggle("active", mode === "form");
    }
    if (dom.btnModeJson) {
      dom.btnModeJson.classList.toggle("active", mode === "json");
    }
    if (dom.bodyFormContainer) {
      dom.bodyFormContainer.hidden = mode !== "form";
    }
    if (dom.bodyJsonContainer) {
      dom.bodyJsonContainer.hidden = mode !== "json";
    }

    if (mode === "form") {
      renderBodyForm();
    } else {
      syncBodyJsonInput();
    }
  }

  function syncBodyJsonInput() {
    if (!dom.bodyJsonInput) return;
    dom.bodyJsonInput.value = JSON.stringify(state.bodyObj, null, 2);
    state.bodyHasError = false;
    if (dom.bodyJsonError) {
      dom.bodyJsonError.hidden = true;
      dom.bodyJsonError.textContent = "";
    }
  }

  function onBodyObjectMutated() {
    syncBodyJsonInput();
    updateCurlPreview();
  }

  function renderBodyForm() {
    if (!dom.bodyFormContainer) return;
    clearNode(dom.bodyFormContainer);
    if (!state.bodySchema || !state.bodySchema.properties) return;

    var grid = renderSchemaFormFields(
      state.bodySchema,
      state.bodyObj,
      state.isPartialUpdate,
      onBodyObjectMutated,
      0
    );
    dom.bodyFormContainer.appendChild(grid);
  }

  function createChipEditor(values, onChange) {
    var items = Array.isArray(values)
      ? values.map(function (v) {
          return String(v);
        })
      : [];

    var wrap = el("div", { className: "chip-editor" });
    var input = el("input", {
      type: "text",
      className: "chip-input",
      placeholder: "Nhập giá trị rồi nhấn Enter hoặc dấu phẩy...",
    });

    function renderChips() {
      var existing = wrap.querySelectorAll(".chip-item");
      for (var i = 0; i < existing.length; i++) {
        wrap.removeChild(existing[i]);
      }
      for (var j = 0; j < items.length; j++) {
        (function (idx, text) {
          var chip = el("span", { className: "chip-item" }, [
            el("span", { textContent: text }),
            el("button", {
              type: "button",
              className: "chip-remove",
              "aria-label": "Xóa " + text,
              textContent: "×",
              onclick: function (ev) {
                ev.stopPropagation();
                items.splice(idx, 1);
                renderChips();
                onChange(items.slice());
              },
            }),
          ]);
          wrap.insertBefore(chip, input);
        })(j, items[j]);
      }
    }

    function commitInputText() {
      var raw = input.value;
      if (!raw || !raw.trim()) {
        input.value = "";
        return;
      }
      var parts = raw.split(",");
      var changed = false;
      for (var i = 0; i < parts.length; i++) {
        var cleaned = parts[i].trim();
        if (cleaned) {
          items.push(cleaned);
          changed = true;
        }
      }
      input.value = "";
      if (changed) {
        renderChips();
        onChange(items.slice());
      }
    }

    input.addEventListener("keydown", function (ev) {
      if (ev.key === "Enter" || ev.key === ",") {
        ev.preventDefault();
        commitInputText();
      } else if (ev.key === "Backspace" && !input.value && items.length > 0) {
        items.pop();
        renderChips();
        onChange(items.slice());
      }
    });

    input.addEventListener("blur", function () {
      commitInputText();
    });

    wrap.addEventListener("click", function () {
      input.focus();
    });

    wrap.appendChild(input);
    renderChips();
    return wrap;
  }

  function renderSchemaFormFields(schema, targetObj, isPartial, onMutate, depth) {
    var grid = el("div", { className: "form-grid" });
    var props = schema.properties || {};
    var propNames = Object.keys(props);
    var requiredSet = new Set(Array.isArray(schema.required) ? schema.required : []);

    for (var i = 0; i < propNames.length; i++) {
      (function (propName) {
        var rawProp = props[propName];
        var propSchema = resolveSchema(rawProp);
        var isRequired = !isPartial && requiredSet.has(propName);
        var isPresent = Object.prototype.hasOwnProperty.call(targetObj, propName);
        var currentVal = isPresent ? targetObj[propName] : undefined;

        var isNestedObj =
          (propSchema.type === "object" || Boolean(propSchema.properties)) &&
          Boolean(propSchema.properties) &&
          depth < 2;
        var isWide =
          isNestedObj ||
          isLongStringField(propName, propSchema) ||
          isStringArraySchema(propSchema) ||
          propSchema.type === "array" ||
          propSchema.type === "object";

        var fieldEl = el("div", {
          className: "form-field" + (isWide ? " form-field-full" : ""),
        });

        // Optional toggle checkbox (not shown on required fields, and not used for 3-state optional booleans in partial mode)
        var useThreeStateBool =
          propSchema.type === "boolean" && isPartial && !isRequired;
        var optCheckbox = null;

        function setIncluded(checked) {
          if (optCheckbox) optCheckbox.checked = checked;
          fieldEl.classList.toggle("field-omitted", !isRequired && !checked);
        }

        var labelRow = el("div", { className: "form-label" });

        if (!isRequired && !useThreeStateBool) {
          optCheckbox = el("input", {
            type: "checkbox",
            title: "Bao gồm trường này trong dữ liệu gửi đi",
            "aria-label": "Gửi trường " + propName,
          });
          optCheckbox.checked = isPresent;
          labelRow.appendChild(
            el("label", { className: "optional-toggle" }, [optCheckbox])
          );
        }

        labelRow.appendChild(el("span", { textContent: propName }));
        if (isRequired) {
          labelRow.appendChild(
            el("span", { className: "required-star", textContent: " *" })
          );
        }

        labelRow.appendChild(
          el("span", {
            className: "form-hint",
            style: "margin-left: auto;",
            textContent: formatSchemaType(rawProp),
          })
        );
        fieldEl.appendChild(labelRow);

        if (!isRequired && !useThreeStateBool && !isPresent) {
          fieldEl.classList.add("field-omitted");
        }

        function assignValue(val) {
          targetObj[propName] = val;
          setIncluded(true);
          onMutate();
        }

        function removeValue() {
          delete targetObj[propName];
          setIncluded(false);
          onMutate();
        }

        function defaultValueForField() {
          if (propSchema.default !== undefined && propSchema.default !== null) {
            return deepClone(propSchema.default);
          }
          if (Array.isArray(propSchema.enum) && propSchema.enum.length > 0) {
            return propSchema.enum[0];
          }
          if (propSchema.type === "boolean") return true;
          if (propSchema.type === "integer" || propSchema.type === "number") {
            return typeof propSchema.minimum === "number" ? propSchema.minimum : 0;
          }
          if (propSchema.type === "array") return [];
          if (propSchema.type === "object" || propSchema.properties) return {};
          if (isHexColorField(propName, propSchema)) return "#0F766E";
          return "";
        }

        // Handle optional checkbox toggle
        if (optCheckbox) {
          optCheckbox.addEventListener("change", function () {
            if (optCheckbox.checked) {
              if (!Object.prototype.hasOwnProperty.call(targetObj, propName)) {
                targetObj[propName] = defaultValueForField();
              }
              fieldEl.classList.remove("field-omitted");
              onMutate();
              // Re-render form so nested/toggle controls stay visually aligned
              if (isNestedObj || propSchema.type === "boolean") {
                renderBodyForm();
              }
            } else {
              removeValue();
            }
          });
        }

        // Control rendering by schema type
        if (useThreeStateBool) {
          var triSel = el("select", { className: "form-select" }, [
            el("option", { value: "__omit__", textContent: "Không thay đổi" }),
            el("option", { value: "true", textContent: "true (Bật)" }),
            el("option", { value: "false", textContent: "false (Tắt)" }),
          ]);
          triSel.value = !isPresent
            ? "__omit__"
            : currentVal
            ? "true"
            : "false";
          triSel.addEventListener("change", function () {
            if (triSel.value === "__omit__") {
              delete targetObj[propName];
            } else {
              targetObj[propName] = triSel.value === "true";
            }
            onMutate();
          });
          fieldEl.appendChild(triSel);
        } else if (propSchema.type === "boolean") {
          var boolChecked = isPresent
            ? Boolean(currentVal)
            : Boolean(propSchema.default);
          var switchInput = el("input", {
            type: "checkbox",
            className: "toggle-switch",
            "aria-label": propName,
          });
          switchInput.checked = boolChecked;
          var stateText = el("span", {
            className: "form-hint",
            textContent: isPresent
              ? boolChecked
                ? "true (Bật)"
                : "false (Tắt)"
              : "Mặc định: " + String(boolChecked),
          });
          var switchRow = el(
            "div",
            { style: "display:flex;align-items:center;gap:10px;min-height:36px;" },
            [switchInput, stateText]
          );
          switchInput.addEventListener("change", function () {
            stateText.textContent = switchInput.checked
              ? "true (Bật)"
              : "false (Tắt)";
            assignValue(switchInput.checked);
          });
          fieldEl.appendChild(switchRow);
        } else if (Array.isArray(propSchema.enum) && propSchema.enum.length > 0) {
          var sel = el("select", { className: "form-select" });
          if (!isRequired) {
            sel.appendChild(
              el("option", {
                value: "__omit__",
                textContent:
                  propSchema.default !== undefined
                    ? "-- Mặc định (" + String(propSchema.default) + ") --"
                    : "-- Không gửi --",
              })
            );
          }
          for (var eIdx = 0; eIdx < propSchema.enum.length; eIdx++) {
            var eVal = propSchema.enum[eIdx];
            var opt = el("option", {
              value: String(eVal),
              textContent: String(eVal),
            });
            if (isPresent && currentVal === eVal) opt.selected = true;
            sel.appendChild(opt);
          }
          if (!isPresent && !isRequired) sel.value = "__omit__";
          sel.addEventListener("change", function () {
            if (sel.value === "__omit__") {
              removeValue();
            } else {
              var matched = propSchema.enum.find(function (ev) {
                return String(ev) === sel.value;
              });
              assignValue(matched !== undefined ? matched : sel.value);
            }
          });
          fieldEl.appendChild(sel);
        } else if (propSchema.type === "integer" || propSchema.type === "number") {
          var numInput = el("input", {
            type: "number",
            className: "form-input",
            placeholder:
              propSchema.default !== undefined
                ? "Mặc định: " + String(propSchema.default)
                : "Nhập số...",
          });
          if (propSchema.type === "number") numInput.setAttribute("step", "any");
          if (propSchema.minimum !== undefined)
            numInput.setAttribute("min", String(propSchema.minimum));
          if (propSchema.maximum !== undefined)
            numInput.setAttribute("max", String(propSchema.maximum));
          if (isPresent && currentVal !== null && currentVal !== undefined) {
            numInput.value = String(currentVal);
          }
          numInput.addEventListener("input", function () {
            var raw = numInput.value.trim();
            if (raw === "") {
              if (!isRequired) removeValue();
              return;
            }
            var parsed =
              propSchema.type === "integer" ? parseInt(raw, 10) : parseFloat(raw);
            if (!Number.isNaN(parsed)) {
              assignValue(parsed);
            }
          });
          fieldEl.appendChild(numInput);
        } else if (isHexColorField(propName, propSchema)) {
          var hexVal =
            isPresent && typeof currentVal === "string" && currentVal
              ? currentVal
              : typeof propSchema.default === "string" &&
                /^#[0-9a-fA-F]{6}$/.test(propSchema.default)
              ? propSchema.default
              : "#0F766E";
          var colorPicker = el("input", {
            type: "color",
            value: /^#[0-9a-fA-F]{6}$/.test(hexVal) ? hexVal : "#0F766E",
            "aria-label": "Chọn màu cho " + propName,
          });
          var colorText = el("input", {
            type: "text",
            className: "form-input",
            placeholder: propSchema.default || "#0F766E",
            value: isPresent && typeof currentVal === "string" ? currentVal : "",
          });
          colorPicker.addEventListener("input", function () {
            var val = colorPicker.value.toUpperCase();
            colorText.value = val;
            assignValue(val);
          });
          colorText.addEventListener("input", function () {
            var val = colorText.value.trim();
            if (/^#[0-9a-fA-F]{6}$/.test(val)) {
              colorPicker.value = val;
            }
            if (val === "" && !isRequired) {
              removeValue();
            } else {
              assignValue(val);
            }
          });
          fieldEl.appendChild(
            el("div", { className: "color-field" }, [colorPicker, colorText])
          );
        } else if (isStringArraySchema(propSchema)) {
          var chipEditor = createChipEditor(
            isPresent && Array.isArray(currentVal) ? currentVal : [],
            function (nextItems) {
              assignValue(nextItems);
            }
          );
          fieldEl.appendChild(chipEditor);
        } else if (isNestedObj) {
          var childObj =
            isPresent && currentVal && typeof currentVal === "object" && !Array.isArray(currentVal)
              ? currentVal
              : {};
          var nestedBox = el("div", { className: "nested-group" });
          var nestedGrid = renderSchemaFormFields(
            propSchema,
            childObj,
            isPartial,
            function () {
              if (Object.keys(childObj).length > 0 || (optCheckbox && optCheckbox.checked)) {
                assignValue(childObj);
              } else if (!isRequired) {
                removeValue();
              } else {
                onMutate();
              }
            },
            depth + 1
          );
          nestedBox.appendChild(nestedGrid);
          fieldEl.appendChild(nestedBox);
        } else if (propSchema.type === "array" || propSchema.type === "object") {
          var miniJson = el("textarea", {
            className: "form-textarea",
            spellcheck: "false",
            rows: "3",
            placeholder:
              propSchema.type === "array" ? '["item1", "item2"]' : '{"key": "value"}',
          });
          if (isPresent && currentVal !== undefined) {
            miniJson.value = JSON.stringify(currentVal, null, 2);
          }
          var miniErr = el("div", { className: "inline-error", hidden: true });
          miniJson.addEventListener("input", function () {
            var raw = miniJson.value.trim();
            if (!raw) {
              miniErr.hidden = true;
              if (!isRequired) removeValue();
              return;
            }
            try {
              var parsed = JSON.parse(raw);
              miniErr.hidden = true;
              assignValue(parsed);
            } catch (_err) {
              miniErr.hidden = false;
              miniErr.textContent = "JSON không hợp lệ";
            }
          });
          fieldEl.appendChild(miniJson);
          fieldEl.appendChild(miniErr);
        } else if (isLongStringField(propName, propSchema)) {
          var ta = el("textarea", {
            className: "form-textarea",
            rows: "3",
            placeholder:
              propSchema.default
                ? "Mặc định: " + String(propSchema.default)
                : propSchema.description || "Nhập " + propName + "...",
          });
          if (isPresent && typeof currentVal === "string") {
            ta.value = currentVal;
          }
          ta.addEventListener("input", function () {
            if (ta.value === "" && !isRequired) {
              removeValue();
            } else {
              assignValue(ta.value);
            }
          });
          fieldEl.appendChild(ta);
        } else {
          var txt = el("input", {
            type: "text",
            className: "form-input",
            placeholder:
              propSchema.default
                ? "Mặc định: " + String(propSchema.default)
                : propSchema.description || "Nhập " + propName + "...",
          });
          if (isPresent && currentVal !== null && currentVal !== undefined) {
            txt.value = String(currentVal);
          }
          txt.addEventListener("input", function () {
            if (txt.value === "" && !isRequired) {
              removeValue();
            } else {
              assignValue(txt.value);
            }
          });
          fieldEl.appendChild(txt);
        }

        if (propSchema.description) {
          fieldEl.appendChild(
            el("div", {
              className: "form-hint",
              textContent: propSchema.description,
            })
          );
        }

        grid.appendChild(fieldEl);
      })(propNames[i]);
    }

    return grid;
  }

  function fillSampleBody() {
    if (!state.bodySchema) return;
    var sample = generateSampleValue("", state.bodySchema, 0, new Set());
    if (sample && typeof sample === "object") {
      state.bodyObj = sample;
    } else {
      state.bodyObj = {};
    }
    syncBodyJsonInput();
    if (state.bodyMode === "form") {
      renderBodyForm();
    }
    updateCurlPreview();
    showToast("Đã điền dữ liệu mẫu tiếng Việt", "info");
  }

  function formatBodyJson() {
    if (!dom.bodyJsonInput) return;
    var raw = dom.bodyJsonInput.value.trim();
    if (!raw) {
      dom.bodyJsonInput.value = "{}";
      state.bodyObj = {};
      state.bodyHasError = false;
      if (dom.bodyJsonError) dom.bodyJsonError.hidden = true;
      updateCurlPreview();
      return;
    }
    try {
      var parsed = JSON.parse(raw);
      dom.bodyJsonInput.value = JSON.stringify(parsed, null, 2);
      state.bodyObj = parsed;
      state.bodyHasError = false;
      if (dom.bodyJsonError) dom.bodyJsonError.hidden = true;
      updateCurlPreview();
      showToast("Đã định dạng JSON", "success");
    } catch (err) {
      state.bodyHasError = true;
      if (dom.bodyJsonError) {
        dom.bodyJsonError.hidden = false;
        dom.bodyJsonError.textContent = "JSON không hợp lệ: " + err.message;
      }
      showToast("Không thể định dạng vì JSON bị lỗi", "error");
    }
  }

  function clearBody() {
    state.bodyObj = {};
    syncBodyJsonInput();
    if (state.bodyMode === "form") {
      renderBodyForm();
    }
    updateCurlPreview();
  }

  // ---------------------------------------------------------------------------
  // Request URL / Header Builder & Live cURL Generator
  // ---------------------------------------------------------------------------
  function buildRequestDetails(ep, maskAuth) {
    var path = ep.path;
    var missingRequiredPath = [];
    var queryPairs = [];
    var headers = {};
    var params = getEffectiveParams(ep);

    for (var i = 0; i < params.length; i++) {
      var p = params[i];
      var key = p.in + ":" + p.name;
      var val = (
        state.paramValues[key] !== undefined ? String(state.paramValues[key]) : ""
      ).trim();

      if (p.in === "path") {
        if (!val) {
          if (p.required) missingRequiredPath.push(p.name);
        } else {
          path = path.replace(
            "{" + p.name + "}",
            encodeURIComponent(val)
          );
        }
      } else if (p.in === "query") {
        if (val !== "") {
          queryPairs.push(
            encodeURIComponent(p.name) + "=" + encodeURIComponent(val)
          );
        }
      } else if (p.in === "header") {
        if (val !== "") {
          headers[p.name] = val;
        }
      }
    }

    if (ep.authKind === "team") {
      var authHeader = getAuthHeaderObj();
      if (authHeader) {
        if (maskAuth) {
          headers[authHeader.name] =
            state.auth.scheme === "apikey" ? "<API_KEY>" : "Bearer <API_KEY>";
        } else {
          headers[authHeader.name] = authHeader.value;
        }
      }
    }

    var queryStr = queryPairs.length > 0 ? "?" + queryPairs.join("&") : "";
    var relativeUrl = path + queryStr;
    var fullUrl = window.location.origin + relativeUrl;

    var hasBody =
      Boolean(ep.bodySchema) && ep.method !== "GET" && ep.method !== "HEAD";
    var bodyStr = null;
    if (hasBody) {
      headers["Content-Type"] = "application/json";
      bodyStr =
        state.bodyMode === "json" && dom.bodyJsonInput
          ? dom.bodyJsonInput.value.trim() || "{}"
          : JSON.stringify(state.bodyObj, null, 2);
    }

    return {
      relativeUrl: relativeUrl,
      fullUrl: fullUrl,
      headers: headers,
      hasBody: hasBody,
      bodyStr: bodyStr,
      missingRequiredPath: missingRequiredPath,
    };
  }

  function shellSingleQuote(str) {
    return "'" + String(str).replace(/'/g, "'\\''") + "'";
  }

  function updateCurlPreview() {
    if (!dom.curlCode || !state.selectedEndpoint) return;
    var mask = dom.curlMaskToggle ? dom.curlMaskToggle.checked : true;
    var req = buildRequestDetails(state.selectedEndpoint, mask);
    var lines = [
      "curl -X " +
        state.selectedEndpoint.method +
        " " +
        shellSingleQuote(req.fullUrl),
    ];

    var headerKeys = Object.keys(req.headers);
    for (var i = 0; i < headerKeys.length; i++) {
      var hk = headerKeys[i];
      lines.push(
        "  -H " + shellSingleQuote(hk + ": " + req.headers[hk])
      );
    }
    if (req.hasBody && req.bodyStr) {
      var compactBody = req.bodyStr;
      try {
        compactBody = JSON.stringify(JSON.parse(req.bodyStr));
      } catch (_err) {
        /* keep raw */
      }
      lines.push("  -d " + shellSingleQuote(compactBody));
    }

    var target = getCodeTarget(dom.curlCode);
    if (target) target.textContent = lines.join(" \\\n");
  }

  // ---------------------------------------------------------------------------
  // Request execution & Response panel
  // ---------------------------------------------------------------------------
  function resetResponsePanel() {
    state.lastResponse = null;
    if (dom.responseEmpty) dom.responseEmpty.hidden = false;
    if (dom.responseResult) dom.responseResult.hidden = true;
    if (dom.respHelperBanner) {
      dom.respHelperBanner.hidden = true;
      dom.respHelperBanner.textContent = "";
    }
    if (dom.btnAbort) dom.btnAbort.hidden = true;
    if (dom.btnExecute) dom.btnExecute.disabled = false;
    selectResponseSubtab("pretty");
  }

  function statusBadgeClass(status) {
    if (status >= 200 && status < 300) return "status-2xx";
    if (status >= 300 && status < 400) return "status-3xx";
    if (status >= 400 && status < 500) return "status-4xx";
    if (status >= 500) return "status-5xx";
    return "status-err";
  }

  function setHelperBanner(msg) {
    if (!dom.respHelperBanner) return;
    if (!msg) {
      dom.respHelperBanner.hidden = true;
      dom.respHelperBanner.textContent = "";
      return;
    }
    dom.respHelperBanner.hidden = false;
    dom.respHelperBanner.textContent = msg;
  }

  function executeCurrentRequest() {
    var ep = state.selectedEndpoint;
    if (!ep) return;

    if (ep.bodySchema && state.bodyHasError) {
      showToast("Vui lòng sửa lỗi JSON trước khi gửi yêu cầu", "error");
      return;
    }

    var req = buildRequestDetails(ep, false);
    if (req.missingRequiredPath.length > 0) {
      showToast(
        "Thiếu tham số đường dẫn bắt buộc: " + req.missingRequiredPath.join(", "),
        "error"
      );
      return;
    }

    if (req.hasBody && state.bodyMode === "json") {
      try {
        JSON.parse(req.bodyStr || "{}");
      } catch (err) {
        state.bodyHasError = true;
        if (dom.bodyJsonError) {
          dom.bodyJsonError.hidden = false;
          dom.bodyJsonError.textContent = "JSON không hợp lệ: " + err.message;
        }
        showToast("JSON body không hợp lệ", "error");
        return;
      }
    }

    if (state.abortController) {
      state.abortController.abort();
    }
    state.abortController = new AbortController();

    if (dom.btnExecute) dom.btnExecute.disabled = true;
    if (dom.btnAbort) dom.btnAbort.hidden = false;
    selectMainTab("response");

    var fetchOpts = {
      method: ep.method,
      headers: req.headers,
      signal: state.abortController.signal,
    };
    if (req.hasBody) {
      fetchOpts.body = req.bodyStr;
    }

    var start = performance.now();
    window
      .fetch(req.relativeUrl, fetchOpts)
      .then(function (resp) {
        var elapsed = Math.round(performance.now() - start);
        var contentType = (resp.headers.get("content-type") || "").toLowerCase();
        var headerEntries = [];
        resp.headers.forEach(function (v, k) {
          headerEntries.push([k, v]);
        });
        headerEntries.sort(function (a, b) {
          return a[0].localeCompare(b[0]);
        });

        var isEmptyBody =
          ep.method === "HEAD" || resp.status === 204 || resp.status === 304;
        var bodyPromise = isEmptyBody
          ? Promise.resolve(new ArrayBuffer(0))
          : resp.arrayBuffer();

        return bodyPromise.then(function (buffer) {
          var byteLen = buffer.byteLength;
          var rawText = isEmptyBody
            ? ""
            : new TextDecoder("utf-8").decode(buffer);
          displayResponse({
            ok: resp.ok,
            status: resp.status,
            statusText: resp.statusText,
            elapsed: elapsed,
            bytes: byteLen,
            contentType: contentType,
            headers: headerEntries,
            rawText: rawText,
            isEmptyBody: isEmptyBody,
            endpointPath: ep.path,
            endpointMethod: ep.method,
          });
        });
      })
      .catch(function (err) {
        var elapsed = Math.round(performance.now() - start);
        var isAbort = err && err.name === "AbortError";
        displayResponse({
          ok: false,
          status: 0,
          statusText: isAbort ? "Đã hủy" : "Lỗi mạng",
          elapsed: elapsed,
          bytes: 0,
          contentType: "text/plain",
          headers: [],
          rawText: isAbort
            ? "Yêu cầu đã được hủy bởi người dùng."
            : String((err && err.message) || err),
          isEmptyBody: false,
          isError: true,
          isAbort: isAbort,
          endpointPath: ep.path,
          endpointMethod: ep.method,
        });
      })
      .finally(function () {
        state.abortController = null;
        if (dom.btnExecute) dom.btnExecute.disabled = false;
        if (dom.btnAbort) dom.btnAbort.hidden = true;
      });
  }

  function displayResponse(res) {
    state.lastResponse = res;
    if (dom.responseEmpty) dom.responseEmpty.hidden = true;
    if (dom.responseResult) dom.responseResult.hidden = false;

    if (dom.respStatusBadge) {
      dom.respStatusBadge.className = "status-badge " + statusBadgeClass(res.status);
      dom.respStatusBadge.textContent = res.status
        ? res.status + (res.statusText ? " " + res.statusText : "")
        : res.statusText || "ERROR";
    }
    if (dom.respTime) dom.respTime.textContent = res.elapsed + " ms";
    if (dom.respSize) dom.respSize.textContent = formatBytes(res.bytes);

    // Helper guidance banner
    if (res.isAbort) {
      setHelperBanner("Đã hủy yêu cầu.");
    } else if (res.isError) {
      setHelperBanner(
        "Không thể kết nối tới máy chủ. Kiểm tra server đang chạy và thử lại."
      );
    } else if (res.status === 401 || res.status === 403) {
      setHelperBanner(
        'Thiếu hoặc sai API Key. Hãy nhập key hợp lệ ở thanh xác thực phía trên rồi bấm "Kiểm tra".'
      );
    } else if (res.status === 422) {
      setHelperBanner(
        "Dữ liệu gửi lên chưa hợp lệ (422). Hãy kiểm tra lại các trường bắt buộc và định dạng trong Form/JSON."
      );
    } else if (res.status === 404) {
      setHelperBanner(
        "Không tìm thấy tài nguyên (404). Hãy kiểm tra lại ID hoặc đường dẫn."
      );
    } else if (res.status === 429) {
      setHelperBanner(
        "Đã vượt giới hạn tần suất yêu cầu (429). Vui lòng thử lại sau ít phút."
      );
    } else {
      setHelperBanner("");
    }

    var prettyTarget = getCodeTarget(dom.respBodyPretty);
    var rawTarget = getCodeTarget(dom.respBodyRaw);

    if (res.isEmptyBody) {
      var emptyMsg = "(Không có nội dung phản hồi)";
      if (prettyTarget) prettyTarget.textContent = emptyMsg;
      if (rawTarget) rawTarget.textContent = emptyMsg;
    } else {
      if (rawTarget) rawTarget.textContent = res.rawText;

      var parsedJson = null;
      var looksJson =
        res.contentType.indexOf("json") !== -1 ||
        /^\s*[\[{]/.test(res.rawText);
      if (looksJson && res.rawText) {
        try {
          parsedJson = JSON.parse(res.rawText);
        } catch (_err) {
          parsedJson = null;
        }
      }

      if (parsedJson !== null) {
        res.prettyText = JSON.stringify(parsedJson, null, 2);
        renderHighlightedJson(dom.respBodyPretty, res.prettyText);
      } else {
        res.prettyText = res.rawText;
        if (prettyTarget) prettyTarget.textContent = res.rawText;
      }
    }

    // Response headers table
    if (dom.respHeadersTable) {
      var tbody =
        dom.respHeadersTable.tagName === "TABLE"
          ? dom.respHeadersTable.querySelector("tbody") || dom.respHeadersTable
          : dom.respHeadersTable;
      clearNode(tbody);
      if (res.headers.length === 0) {
        tbody.appendChild(
          el("tr", null, [
            el("td", {
              colspan: "2",
              className: "form-hint",
              textContent: "Không có header phản hồi.",
            }),
          ])
        );
      } else {
        for (var i = 0; i < res.headers.length; i++) {
          tbody.appendChild(
            el("tr", null, [
              el("td", { className: "header-name", textContent: res.headers[i][0] }),
              el("td", { className: "header-value", textContent: res.headers[i][1] }),
            ])
          );
        }
      }
    }

    selectResponseSubtab("pretty");
  }

  function downloadLastResponse() {
    if (!state.lastResponse) return;
    var res = state.lastResponse;
    var ext = "txt";
    var mime = res.contentType || "text/plain;charset=utf-8";
    if (mime.indexOf("json") !== -1) {
      ext = "json";
    } else if (mime.indexOf("javascript") !== -1) {
      ext = "js";
    }
    var safeName = (res.endpointMethod + "_" + res.endpointPath)
      .replace(/[^a-zA-Z0-9]+/g, "_")
      .replace(/^_+|_+$/g, "")
      .toLowerCase();
    var blob = new Blob([res.prettyText || res.rawText || ""], { type: mime });
    var url = URL.createObjectURL(blob);
    var a = el("a", {
      href: url,
      download: (safeName || "response") + "." + ext,
    });
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    window.setTimeout(function () {
      URL.revokeObjectURL(url);
    }, 500);
  }

  // ---------------------------------------------------------------------------
  // Tabs
  // ---------------------------------------------------------------------------
  function selectMainTab(tab) {
    var map = [
      { key: "response", btn: dom.tabBtnResponse, panel: dom.tabPanelResponse },
      { key: "curl", btn: dom.tabBtnCurl, panel: dom.tabPanelCurl },
      { key: "schema", btn: dom.tabBtnSchema, panel: dom.tabPanelSchema },
    ];
    for (var i = 0; i < map.length; i++) {
      var active = map[i].key === tab;
      if (map[i].btn) {
        map[i].btn.classList.toggle("active", active);
        map[i].btn.setAttribute("aria-selected", active ? "true" : "false");
      }
      if (map[i].panel) {
        map[i].panel.hidden = !active;
      }
    }
  }

  function selectResponseSubtab(tab) {
    var map = [
      { key: "pretty", btn: dom.subtabPretty, panel: dom.respBodyPretty },
      { key: "raw", btn: dom.subtabRaw, panel: dom.respBodyRaw },
      { key: "headers", btn: dom.subtabHeaders, panel: dom.respHeadersTable },
    ];
    for (var i = 0; i < map.length; i++) {
      var active = map[i].key === tab;
      if (map[i].btn) {
        map[i].btn.classList.toggle("active", active);
      }
      if (map[i].panel) {
        map[i].panel.hidden = !active;
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Schema Table Viewer (Endpoint tab & Global Models Modal)
  // ---------------------------------------------------------------------------
  function buildSchemaTable(rawSchema) {
    var schema = resolveSchema(rawSchema);
    var props = schema.properties || {};
    var propNames = Object.keys(props);
    if (propNames.length === 0) {
      return el("div", {
        className: "form-hint",
        textContent:
          "Kiểu dữ liệu: " +
          formatSchemaType(rawSchema) +
          (schema.description ? " — " + schema.description : ""),
      });
    }

    var reqSet = new Set(Array.isArray(schema.required) ? schema.required : []);
    var table = el("table", { className: "schema-table" });
    table.appendChild(
      el("thead", null, [
        el("tr", null, [
          el("th", { textContent: "Trường" }),
          el("th", { textContent: "Kiểu" }),
          el("th", { textContent: "Bắt buộc" }),
          el("th", { textContent: "Mặc định" }),
          el("th", { textContent: "Mô tả" }),
        ]),
      ])
    );

    var tbody = el("tbody");
    for (var i = 0; i < propNames.length; i++) {
      var pk = propNames[i];
      var ps = resolveSchema(props[pk]);
      var defText =
        ps.default !== undefined ? JSON.stringify(ps.default) : "—";
      tbody.appendChild(
        el("tr", null, [
          el("td", null, [el("code", { textContent: pk })]),
          el("td", null, [
            el("span", {
              className: "form-hint",
              textContent: formatSchemaType(props[pk]),
            }),
          ]),
          el("td", { textContent: reqSet.has(pk) ? "Có" : "Không" }),
          el("td", null, [el("code", { textContent: defText })]),
          el("td", { textContent: ps.description || "" }),
        ])
      );
    }
    table.appendChild(tbody);
    return table;
  }

  function renderEndpointSchema(ep) {
    if (!dom.endpointSchemaContainer) return;
    clearNode(dom.endpointSchemaContainer);

    var hasAny = false;
    var op = ep.operation;

    // Request Body schema
    if (op.requestBody && op.requestBody.content && op.requestBody.content["application/json"]) {
      hasAny = true;
      var reqRawSchema = op.requestBody.content["application/json"].schema;
      var reqSec = el("div", { className: "schema-section" }, [
        el("h4", {
          textContent: "Request Body (" + formatSchemaType(reqRawSchema) + ")",
        }),
        buildSchemaTable(reqRawSchema),
      ]);
      dom.endpointSchemaContainer.appendChild(reqSec);
    }

    // Responses schema
    var responses = op.responses || {};
    var codes = Object.keys(responses).sort();
    if (codes.length > 0) {
      hasAny = true;
      var respHeading = el("h4", {
        style: "margin-top: 16px;",
        textContent: "Responses",
      });
      dom.endpointSchemaContainer.appendChild(respHeading);

      for (var i = 0; i < codes.length; i++) {
        var code = codes[i];
        var respObj = responses[code] || {};
        var sec = el("div", { className: "schema-section" });
        var codeNum = parseInt(code, 10) || 0;
        sec.appendChild(
          el(
            "div",
            {
              style:
                "display:flex;align-items:center;gap:8px;margin-bottom:8px;",
            },
            [
              el("span", {
                className: "status-badge " + statusBadgeClass(codeNum),
                textContent: code,
              }),
              el("span", {
                className: "form-hint",
                textContent: respObj.description || "",
              }),
            ]
          )
        );
        var jsonResp =
          respObj.content && respObj.content["application/json"]
            ? respObj.content["application/json"].schema
            : null;
        if (jsonResp) {
          sec.appendChild(buildSchemaTable(jsonResp));
        }
        dom.endpointSchemaContainer.appendChild(sec);
      }
    }

    if (!hasAny) {
      dom.endpointSchemaContainer.appendChild(
        el("div", {
          className: "form-hint",
          textContent: "Endpoint này không khai báo schema chi tiết.",
        })
      );
    }
  }

  // ---------------------------------------------------------------------------
  // Global Schemas / Models Modal
  // ---------------------------------------------------------------------------
  function openSchemasModal() {
    if (!dom.schemasModal) return;
    dom.schemasModal.hidden = false;
    renderSchemasList();
    if (state.selectedSchemaName) {
      renderSchemaDetail(state.selectedSchemaName);
    } else if (state.schemaNames.length > 0) {
      renderSchemaDetail(state.schemaNames[0]);
    }
    if (dom.schemasSearch) dom.schemasSearch.focus();
  }

  function closeSchemasModal() {
    if (!dom.schemasModal) return;
    dom.schemasModal.hidden = true;
  }

  function renderSchemasList() {
    if (!dom.schemasList) return;
    clearNode(dom.schemasList);
    var q = normalizeText(dom.schemasSearch ? dom.schemasSearch.value.trim() : "");
    var filtered = q
      ? state.schemaNames.filter(function (name) {
          return normalizeText(name).indexOf(q) !== -1;
        })
      : state.schemaNames;

    if (filtered.length === 0) {
      dom.schemasList.appendChild(
        el("div", {
          className: "form-hint",
          style: "padding: 12px;",
          textContent: "Không tìm thấy model phù hợp.",
        })
      );
      return;
    }

    for (var i = 0; i < filtered.length; i++) {
      (function (name) {
        var btn = el("button", {
          type: "button",
          className:
            "schema-list-item" + (state.selectedSchemaName === name ? " active" : ""),
          textContent: name,
          onclick: function () {
            renderSchemaDetail(name);
            renderSchemasList();
          },
        });
        dom.schemasList.appendChild(btn);
      })(filtered[i]);
    }
  }

  function renderSchemaDetail(name) {
    if (!dom.schemasDetail || !state.spec) return;
    var all = (state.spec.components && state.spec.components.schemas) || {};
    var raw = all[name];
    if (!raw) return;

    state.selectedSchemaName = name;
    clearNode(dom.schemasDetail);

    var resolved = resolveSchema(raw);
    dom.schemasDetail.appendChild(el("h3", { textContent: name }));
    if (resolved.description) {
      dom.schemasDetail.appendChild(
        el("p", {
          className: "form-hint",
          style: "margin-bottom: 12px;",
          textContent: resolved.description,
        })
      );
    }

    var sec = el("div", { className: "schema-section" });
    sec.appendChild(buildSchemaTable(raw));
    dom.schemasDetail.appendChild(sec);

    var sample = generateSampleValue(name, raw, 0, new Set());
    var samplePre = el("pre", { className: "code-block" }, [el("code")]);
    renderHighlightedJson(samplePre, JSON.stringify(sample, null, 2));
    dom.schemasDetail.appendChild(
      el("div", { className: "schema-section" }, [
        el("h4", { textContent: "JSON mẫu" }),
        samplePre,
      ])
    );
  }

  // ---------------------------------------------------------------------------
  // Loading OpenAPI Spec
  // ---------------------------------------------------------------------------
  function showLoadError(msg) {
    if (dom.studioLoading) dom.studioLoading.hidden = true;
    if (dom.endpointWorkspace) dom.endpointWorkspace.hidden = true;
    if (dom.studioError) {
      dom.studioError.hidden = false;
      clearNode(dom.studioError);
      dom.studioError.appendChild(
        el("strong", { textContent: "Không thể tải đặc tả OpenAPI" })
      );
      dom.studioError.appendChild(el("p", { textContent: msg }));
      dom.studioError.appendChild(
        el("button", {
          type: "button",
          className: "btn btn-primary",
          textContent: "Thử lại",
          onclick: loadSpec,
        })
      );
    }
  }

  function loadSpec() {
    if (dom.studioLoading) dom.studioLoading.hidden = false;
    if (dom.studioError) dom.studioError.hidden = true;

    window
      .fetch(state.openapiUrl, { headers: { Accept: "application/json" } })
      .then(function (resp) {
        if (!resp.ok) {
          throw new Error("HTTP " + resp.status + " " + resp.statusText);
        }
        return resp.json();
      })
      .then(function (spec) {
        state.spec = spec;
        if (dom.appTitle && spec.info && spec.info.title && !dom.root.dataset.appTitle) {
          dom.appTitle.textContent = spec.info.title;
        }
        if (dom.appVersion && spec.info && spec.info.version && !dom.root.dataset.appVersion) {
          dom.appVersion.textContent = "v" + spec.info.version;
        }

        var schemasObj =
          (spec.components && spec.components.schemas) || {};
        state.schemaNames = Object.keys(schemasObj).sort();

        parseEndpointsFromSpec(spec);

        if (state.endpoints.length === 0) {
          showLoadError("Đặc tả OpenAPI không chứa endpoint nào.");
          return;
        }

        var initialHash = window.location.hash;
        var initialEp = state.endpointByHash.get(initialHash) || state.endpoints[0];
        selectEndpoint(initialEp, false);
      })
      .catch(function (err) {
        showLoadError(
          "Không thể tải " + state.openapiUrl + ": " + String((err && err.message) || err)
        );
      });
  }

  // ---------------------------------------------------------------------------
  // Event Wiring & Bootstrap
  // ---------------------------------------------------------------------------
  function cacheDom() {
    dom.root = $("api-studio-root");
    dom.btnSidebarToggle = $("btn-sidebar-toggle");
    dom.appTitle = $("app-title");
    dom.appVersion = $("app-version");
    dom.btnOpenSchemas = $("btn-open-schemas");
    dom.linkOpenapiJson = $("link-openapi-json");
    dom.authBar = $("auth-bar");
    dom.authScheme = $("auth-scheme");
    dom.authKeyInput = $("auth-key-input");
    dom.btnAuthToggleVis = $("btn-auth-toggle-vis");
    dom.btnAuthVerify = $("btn-auth-verify");
    dom.btnAuthClear = $("btn-auth-clear");
    dom.authStatusBadge = $("auth-status-badge");
    dom.btnThemeToggle = $("btn-theme-toggle");

    dom.sidebar = $("studio-sidebar");
    dom.sidebarBackdrop = $("sidebar-backdrop");
    dom.endpointSearch = $("endpoint-search");
    dom.endpointNav = $("endpoint-nav");

    dom.studioMain = $("studio-main");
    dom.studioLoading = $("studio-loading");
    dom.studioError = $("studio-error");
    dom.endpointWorkspace = $("endpoint-workspace");

    dom.epMethodBadge = $("ep-method-badge");
    dom.epPath = $("ep-path");
    dom.btnCopyPath = $("btn-copy-path");
    dom.epAuthBadge = $("ep-auth-badge");
    dom.epSummary = $("ep-summary");
    dom.epDescription = $("ep-description");

    dom.paramsSection = $("params-section");
    dom.paramsContainer = $("params-container");
    dom.bodySection = $("body-section");
    dom.btnModeForm = $("btn-mode-form");
    dom.btnModeJson = $("btn-mode-json");
    dom.btnFillSample = $("btn-fill-sample");
    dom.btnFormatJson = $("btn-format-json");
    dom.btnClearBody = $("btn-clear-body");
    dom.bodyFormContainer = $("body-form-container");
    dom.bodyJsonContainer = $("body-json-container");
    dom.bodyJsonInput = $("body-json-input");
    dom.bodyJsonError = $("body-json-error");

    dom.btnExecute = $("btn-execute");
    dom.btnAbort = $("btn-abort");
    dom.btnResetRequest = $("btn-reset-request");
    dom.requestShortcutHint = $("request-shortcut-hint");

    dom.tabBtnResponse = $("tab-btn-response");
    dom.tabBtnCurl = $("tab-btn-curl");
    dom.tabBtnSchema = $("tab-btn-schema");
    dom.tabPanelResponse = $("tab-panel-response");
    dom.tabPanelCurl = $("tab-panel-curl");
    dom.tabPanelSchema = $("tab-panel-schema");

    dom.responseEmpty = $("response-empty");
    dom.responseResult = $("response-result");
    dom.respStatusBadge = $("resp-status-badge");
    dom.respTime = $("resp-time");
    dom.respSize = $("resp-size");
    dom.btnCopyResponse = $("btn-copy-response");
    dom.btnDownloadResponse = $("btn-download-response");
    dom.respHelperBanner = $("resp-helper-banner");
    dom.subtabPretty = $("subtab-pretty");
    dom.subtabRaw = $("subtab-raw");
    dom.subtabHeaders = $("subtab-headers");
    dom.respBodyPretty = $("resp-body-pretty");
    dom.respBodyRaw = $("resp-body-raw");
    dom.respHeadersTable = $("resp-headers-table");

    dom.curlMaskToggle = $("curl-mask-toggle");
    dom.btnCopyCurl = $("btn-copy-curl");
    dom.curlCode = $("curl-code");

    dom.endpointSchemaContainer = $("endpoint-schema-container");

    dom.schemasModal = $("schemas-modal");
    dom.btnCloseSchemas = $("btn-close-schemas");
    dom.schemasSearch = $("schemas-search");
    dom.schemasList = $("schemas-list");
    dom.schemasDetail = $("schemas-detail");

    dom.toastContainer = $("toast-container");
  }

  function bindEvents() {
    // Theme toggle
    if (dom.btnThemeToggle) {
      dom.btnThemeToggle.addEventListener("click", function () {
        var current = document.documentElement.getAttribute("data-theme");
        applyTheme(current === "dark" ? "light" : "dark");
      });
    }

    // Mobile sidebar drawer
    if (dom.btnSidebarToggle) {
      dom.btnSidebarToggle.addEventListener("click", function () {
        var isOpen = dom.sidebar && dom.sidebar.classList.contains("open");
        setMobileSidebarOpen(!isOpen);
      });
    }
    if (dom.sidebarBackdrop) {
      dom.sidebarBackdrop.addEventListener("click", function () {
        setMobileSidebarOpen(false);
      });
    }

    // Auth bar
    if (dom.authScheme) {
      dom.authScheme.addEventListener("change", function () {
        state.auth.scheme =
          dom.authScheme.value === "apikey" ? "apikey" : "bearer";
        saveAuth();
        updateCurlPreview();
      });
    }
    if (dom.authKeyInput) {
      dom.authKeyInput.addEventListener("input", function () {
        state.auth.key = dom.authKeyInput.value;
        saveAuth();
        syncAuthUiState();
        if (!state.auth.key.trim()) {
          setAuthBadge("empty", "Chưa có key");
        } else {
          setAuthBadge("empty", "Đã lưu • Chưa kiểm tra");
        }
        updateCurlPreview();
      });
      dom.authKeyInput.addEventListener("keydown", function (ev) {
        if (ev.key === "Enter") {
          ev.preventDefault();
          verifyAuthKey();
        }
      });
    }
    if (dom.btnAuthToggleVis) {
      dom.btnAuthToggleVis.addEventListener("click", function () {
        if (!dom.authKeyInput) return;
        var show = dom.authKeyInput.type === "password";
        dom.authKeyInput.type = show ? "text" : "password";
        dom.btnAuthToggleVis.setAttribute(
          "aria-label",
          show ? "Ẩn API Key" : "Hiện API Key"
        );
        dom.btnAuthToggleVis.setAttribute(
          "title",
          show ? "Ẩn API Key" : "Hiện API Key"
        );
        if (!dom.btnAuthToggleVis.querySelector("svg")) {
          dom.btnAuthToggleVis.textContent = show ? "Ẩn" : "Hiện";
        }
      });
    }
    if (dom.btnAuthVerify) {
      dom.btnAuthVerify.addEventListener("click", verifyAuthKey);
    }
    if (dom.btnAuthClear) {
      dom.btnAuthClear.addEventListener("click", function () {
        state.auth.key = "";
        if (dom.authKeyInput) dom.authKeyInput.value = "";
        saveAuth();
        syncAuthUiState();
        setAuthBadge("empty", "Chưa có key");
        updateCurlPreview();
        showToast("Đã xóa API Key đã lưu", "info");
      });
    }

    // Sidebar search
    if (dom.endpointSearch) {
      dom.endpointSearch.addEventListener("input", renderSidebar);
    }

    // Copy endpoint path
    if (dom.btnCopyPath) {
      dom.btnCopyPath.addEventListener("click", function () {
        if (!state.selectedEndpoint) return;
        copyToClipboard(
          state.selectedEndpoint.path,
          "Đã sao chép đường dẫn " + state.selectedEndpoint.path
        );
      });
    }

    // Body editor mode & toolbar
    if (dom.btnModeForm) {
      dom.btnModeForm.addEventListener("click", function () {
        applyBodyMode("form");
      });
    }
    if (dom.btnModeJson) {
      dom.btnModeJson.addEventListener("click", function () {
        applyBodyMode("json");
      });
    }
    if (dom.btnFillSample) {
      dom.btnFillSample.addEventListener("click", fillSampleBody);
    }
    if (dom.btnFormatJson) {
      dom.btnFormatJson.addEventListener("click", formatBodyJson);
    }
    if (dom.btnClearBody) {
      dom.btnClearBody.addEventListener("click", clearBody);
    }
    if (dom.bodyJsonInput) {
      dom.bodyJsonInput.addEventListener("input", function () {
        var raw = dom.bodyJsonInput.value.trim();
        if (!raw) {
          state.bodyObj = {};
          state.bodyHasError = false;
          if (dom.bodyJsonError) dom.bodyJsonError.hidden = true;
          updateCurlPreview();
          return;
        }
        try {
          var parsed = JSON.parse(raw);
          state.bodyObj = parsed;
          state.bodyHasError = false;
          if (dom.bodyJsonError) {
            dom.bodyJsonError.hidden = true;
            dom.bodyJsonError.textContent = "";
          }
          updateCurlPreview();
        } catch (err) {
          state.bodyHasError = true;
          if (dom.bodyJsonError) {
            dom.bodyJsonError.hidden = false;
            dom.bodyJsonError.textContent = "JSON không hợp lệ: " + err.message;
          }
        }
      });
    }

    // Request actions
    if (dom.btnExecute) {
      dom.btnExecute.addEventListener("click", executeCurrentRequest);
    }
    if (dom.btnAbort) {
      dom.btnAbort.addEventListener("click", function () {
        if (state.abortController) {
          state.abortController.abort();
        }
      });
    }
    if (dom.btnResetRequest) {
      dom.btnResetRequest.addEventListener("click", function () {
        if (!state.selectedEndpoint) return;
        initEndpointInputs(state.selectedEndpoint);
        renderParamsSection(state.selectedEndpoint);
        renderBodySection(state.selectedEndpoint);
        resetResponsePanel();
        updateCurlPreview();
        showToast("Đã đặt lại biểu mẫu yêu cầu", "info");
      });
    }

    // Main tabs
    if (dom.tabBtnResponse) {
      dom.tabBtnResponse.addEventListener("click", function () {
        selectMainTab("response");
      });
    }
    if (dom.tabBtnCurl) {
      dom.tabBtnCurl.addEventListener("click", function () {
        updateCurlPreview();
        selectMainTab("curl");
      });
    }
    if (dom.tabBtnSchema) {
      dom.tabBtnSchema.addEventListener("click", function () {
        selectMainTab("schema");
      });
    }

    // Response subtabs & actions
    if (dom.subtabPretty) {
      dom.subtabPretty.addEventListener("click", function () {
        selectResponseSubtab("pretty");
      });
    }
    if (dom.subtabRaw) {
      dom.subtabRaw.addEventListener("click", function () {
        selectResponseSubtab("raw");
      });
    }
    if (dom.subtabHeaders) {
      dom.subtabHeaders.addEventListener("click", function () {
        selectResponseSubtab("headers");
      });
    }
    if (dom.btnCopyResponse) {
      dom.btnCopyResponse.addEventListener("click", function () {
        if (!state.lastResponse) return;
        copyToClipboard(
          state.lastResponse.prettyText || state.lastResponse.rawText || "",
          "Đã sao chép phản hồi"
        );
      });
    }
    if (dom.btnDownloadResponse) {
      dom.btnDownloadResponse.addEventListener("click", downloadLastResponse);
    }

    // cURL controls
    if (dom.curlMaskToggle) {
      dom.curlMaskToggle.checked = true;
      dom.curlMaskToggle.addEventListener("change", updateCurlPreview);
    }
    if (dom.btnCopyCurl) {
      dom.btnCopyCurl.addEventListener("click", function () {
        var target = getCodeTarget(dom.curlCode);
        if (!target) return;
        copyToClipboard(target.textContent || "", "Đã sao chép lệnh cURL");
      });
    }

    // Schemas modal
    if (dom.btnOpenSchemas) {
      dom.btnOpenSchemas.addEventListener("click", openSchemasModal);
    }
    if (dom.btnCloseSchemas) {
      dom.btnCloseSchemas.addEventListener("click", closeSchemasModal);
    }
    if (dom.schemasModal) {
      dom.schemasModal.addEventListener("click", function (ev) {
        if (
          ev.target === dom.schemasModal ||
          (ev.target && ev.target.classList && ev.target.classList.contains("modal-backdrop"))
        ) {
          closeSchemasModal();
        }
      });
    }
    if (dom.schemasSearch) {
      dom.schemasSearch.addEventListener("input", renderSchemasList);
    }

    // Deep-link hash navigation
    window.addEventListener("hashchange", function () {
      var target = state.endpointByHash.get(window.location.hash);
      if (target && (!state.selectedEndpoint || target.hash !== state.selectedEndpoint.hash)) {
        selectEndpoint(target, false);
      }
    });

    // Global keyboard shortcuts
    document.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape") {
        if (dom.schemasModal && !dom.schemasModal.hidden) {
          closeSchemasModal();
          return;
        }
        setMobileSidebarOpen(false);
        return;
      }
      if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") {
        if (dom.schemasModal && !dom.schemasModal.hidden) return;
        if (state.selectedEndpoint) {
          ev.preventDefault();
          executeCurrentRequest();
        }
      }
    });
  }

  function init() {
    cacheDom();
    if (!dom.root) return;
    state.openapiUrl = dom.root.dataset.openapiUrl || "/openapi.json";
    initTheme();
    loadAuth();
    bindEvents();
    loadSpec();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
