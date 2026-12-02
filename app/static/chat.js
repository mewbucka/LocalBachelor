/* LocalBachelor — Grounded & Assisted Streaming Chat UI (roadmap 5.4, 5.5).
   Dependency-free vanilla JS (no Node build). Renders safe Markdown, streams
   SSE events (reasoning -> token -> citations -> done | error), supports both
   reasoning_content and <think>...</think> blocks inside a smooth collapsible
   accordion, re-renders provisional [S<n>]/[W<n>] markers into clickable
   validated pills or flagged invalid badges, syncs conversations in the left
   sidebar project tree, guards language reload during streaming, and opens
   the centered document chunk viewer modal. */

(function () {
  "use strict";

  var CHAT_MODE_STORAGE_KEY = "lb_chat_mode";
  var AUTO_SCROLL_THRESHOLD_PX = 56;
  var CONTEXT_UPDATE_INTERVAL_MS = 150;
  var FALLBACK_SYSTEM_TOKENS = 180;
  var COMPOSER_MAX_HEIGHT_PX = 180;
  var STREAM_MAX_FADE_SPANS = 48;
  var STREAM_COLLAPSE_SPAN_BATCH = 24;

  function prefersReducedMotion() {
    return Boolean(
      window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches
    );
  }

  // Lightweight multilingual token estimator: Cyrillic/non-ASCII ~0.48 tok/char, ASCII ~0.25 tok/char.
  function estimateTokensFloat(text) {
    if (!text) return 0;
    var s = String(text);
    var total = 0;
    for (var i = 0; i < s.length; i++) {
      total += s.charCodeAt(i) > 127 ? 0.48 : 0.25;
    }
    return total;
  }

  function estimateTokensClient(text) {
    if (!text) return 0;
    return Math.ceil(estimateTokensFloat(text));
  }

  function escapeHtml(text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  // Strictly O(n) <think>...</think> splitter (zero backtracking regexes).
  function extractThinkTags(rawText) {
    var text = String(rawText || "");
    var lower = text.toLowerCase();
    var firstOpen = lower.indexOf("<think>");
    if (firstOpen === -1) {
      return { reasoning: "", answer: text };
    }
    var reasoningParts = [];
    var answerParts = [];
    var pos = 0;
    while (pos < text.length) {
      var openIdx = lower.indexOf("<think>", pos);
      if (openIdx === -1) {
        answerParts.push(text.slice(pos));
        break;
      }
      if (openIdx > pos) {
        answerParts.push(text.slice(pos, openIdx));
      }
      var innerStart = openIdx + 7;
      var closeIdx = lower.indexOf("</think>", innerStart);
      if (closeIdx === -1) {
        var tail = text.slice(innerStart).trim();
        if (tail) reasoningParts.push(tail);
        pos = text.length;
        break;
      }
      var block = text.slice(innerStart, closeIdx).trim();
      if (block) reasoningParts.push(block);
      pos = closeIdx + 8;
    }
    return {
      reasoning: reasoningParts.join("\n\n").trim(),
      answer: answerParts.join("").replace(/^\s+/, "")
    };
  }

  function buildCitationPillHtml(marker, citMap, provisional) {
    if (provisional || !citMap) {
      return (
        '<span class="lb-cite-pill lb-cite-provisional" data-marker="' +
        escapeHtml(marker) +
        '">' +
        escapeHtml(marker) +
        "</span>"
      );
    }
    var info = citMap[marker];
    if (info && info.status === "valid" && info.source_id && info.chunk_id) {
      var titleParts = [window._("chat.citation.valid_title")];
      if (info.source_title) titleParts.push(info.source_title);
      if (info.page) titleParts.push("p." + info.page);
      return (
        '<button type="button" class="lb-cite-pill lb-cite-valid" ' +
        'data-marker="' + escapeHtml(marker) + '" ' +
        'data-source-id="' + escapeHtml(String(info.source_id)) + '" ' +
        'data-chunk-id="' + escapeHtml(String(info.chunk_id)) + '" ' +
        'data-source-title="' + escapeHtml(info.source_title || "") + '" ' +
        'title="' + escapeHtml(titleParts.join(" — ")) + '">' +
        escapeHtml(marker) +
        "</button>"
      );
    }
    return (
      '<span class="lb-cite-pill lb-cite-invalid" ' +
      'data-marker="' + escapeHtml(marker) + '" ' +
      'title="' + escapeHtml(window._("chat.citation.invalid_title")) + '">' +
      escapeHtml(marker) +
      " !</span>"
    );
  }

  function isWordChar(code) {
    return (
      (code >= 48 && code <= 57) ||
      (code >= 65 && code <= 90) ||
      (code >= 97 && code <= 122) ||
      code > 127
    );
  }

  // Strictly O(1)-bounded linear parser for [S1], [S1, S2], [W1] citation groups.
  function parseCitationGroupAt(s, start) {
    var maxEnd = Math.min(s.length, start + 128);
    var closeIdx = -1;
    for (var j = start + 1; j < maxEnd; j++) {
      var ch = s.charAt(j);
      if (ch === "]") {
        closeIdx = j;
        break;
      }
      if (
        ch !== "S" &&
        ch !== "W" &&
        ch !== "," &&
        ch !== ";" &&
        ch !== " " &&
        ch !== "\t" &&
        (ch < "0" || ch > "9")
      ) {
        return null;
      }
    }
    if (closeIdx === -1 || closeIdx === start + 1) return null;
    var inner = s.slice(start + 1, closeIdx);
    var parts = inner.split(/[,;]/);
    var markers = [];
    for (var k = 0; k < parts.length; k++) {
      var token = parts[k].trim();
      if (!token) return null;
      var prefix = token.charAt(0);
      if (prefix !== "S" && prefix !== "W") return null;
      if (token.length < 2) return null;
      for (var d = 1; d < token.length; d++) {
        var c = token.charAt(d);
        if (c < "0" || c > "9") return null;
      }
      markers.push(token);
    }
    return markers.length ? { markers: markers, end: closeIdx + 1 } : null;
  }

  // Linear-time inline Markdown renderer (zero catastrophic backtracking).
  function renderInlineEscaped(s, citMap, provisional, depth) {
    var out = [];
    var i = 0;
    var n = s.length;
    var noMoreBacktick = false;
    var noMoreDoubleStar = false;
    var noMoreStar = false;
    var noMoreDoubleUnder = false;
    var noMoreUnder = false;
    var noMoreLink = false;

    while (i < n) {
      var ch = s.charAt(i);

      // 1. Inline code span `...`
      if (ch === "`" && !noMoreBacktick) {
        var closeTick = s.indexOf("`", i + 1);
        if (closeTick !== -1) {
          if (closeTick > i + 1) {
            out.push("<code>" + s.slice(i + 1, closeTick) + "</code>");
            i = closeTick + 1;
            continue;
          }
        } else {
          noMoreBacktick = true;
        }
      }

      // 2. Citation markers [S1], [S1, S2], [W1] or safe Markdown links [text](https://...)
      if (ch === "[") {
        var citeGroup = parseCitationGroupAt(s, i);
        if (citeGroup) {
          var pills = [];
          for (var cIdx = 0; cIdx < citeGroup.markers.length; cIdx++) {
            pills.push(buildCitationPillHtml(citeGroup.markers[cIdx], citMap, provisional));
          }
          out.push(pills.join(" "));
          i = citeGroup.end;
          continue;
        }
        if (!noMoreLink && depth < 2) {
          var closeBracket = s.indexOf("]", i + 1);
          if (closeBracket === -1) {
            noMoreLink = true;
          } else if (s.charAt(closeBracket + 1) === "(") {
            var closeParen = s.indexOf(")", closeBracket + 2);
            if (closeParen !== -1) {
              var label = s.slice(i + 1, closeBracket);
              var url = s.slice(closeBracket + 2, closeParen).trim();
              if (
                label &&
                url &&
                url.indexOf(" ") === -1 &&
                (url.indexOf("https://") === 0 || url.indexOf("http://") === 0)
              ) {
                out.push(
                  '<a href="' +
                    url +
                    '" target="_blank" rel="noopener noreferrer">' +
                    renderInlineEscaped(label, citMap, provisional, depth + 1) +
                    "</a>"
                );
                i = closeParen + 1;
                continue;
              }
            } else {
              noMoreLink = true;
            }
          }
        }
      }

      // 3. Bold **...** and italic *...*
      if (ch === "*" && depth < 3) {
        if (s.charAt(i + 1) === "*" && !noMoreDoubleStar) {
          var closeBold = s.indexOf("**", i + 2);
          if (closeBold !== -1) {
            if (closeBold > i + 2) {
              out.push(
                "<strong>" +
                  renderInlineEscaped(s.slice(i + 2, closeBold), citMap, provisional, depth + 1) +
                  "</strong>"
              );
              i = closeBold + 2;
              continue;
            }
          } else {
            noMoreDoubleStar = true;
          }
        } else if (s.charAt(i + 1) !== "*" && !noMoreStar) {
          var closeStar = s.indexOf("*", i + 1);
          if (closeStar !== -1) {
            if (closeStar > i + 1 && s.charAt(i + 1) !== " ") {
              out.push(
                "<em>" +
                  renderInlineEscaped(s.slice(i + 1, closeStar), citMap, provisional, depth + 1) +
                  "</em>"
              );
              i = closeStar + 1;
              continue;
            }
          } else {
            noMoreStar = true;
          }
        }
      }

      // 4. Bold __...__ and italic _..._ (word-boundary guarded to preserve snake_case)
      if (ch === "_" && depth < 3) {
        var prevIsWord = i > 0 && isWordChar(s.charCodeAt(i - 1));
        if (!prevIsWord) {
          if (s.charAt(i + 1) === "_" && !noMoreDoubleUnder) {
            var closeDU = s.indexOf("__", i + 2);
            if (closeDU !== -1) {
              var afterDU = closeDU + 2 < n && isWordChar(s.charCodeAt(closeDU + 2));
              if (closeDU > i + 2 && !afterDU) {
                out.push(
                  "<strong>" +
                    renderInlineEscaped(s.slice(i + 2, closeDU), citMap, provisional, depth + 1) +
                    "</strong>"
                );
                i = closeDU + 2;
                continue;
              }
            } else {
              noMoreDoubleUnder = true;
            }
          } else if (s.charAt(i + 1) !== "_" && !noMoreUnder) {
            var closeU = s.indexOf("_", i + 1);
            if (closeU !== -1) {
              var afterU = closeU + 1 < n && isWordChar(s.charCodeAt(closeU + 1));
              if (closeU > i + 1 && s.charAt(i + 1) !== " " && !afterU) {
                out.push(
                  "<em>" +
                    renderInlineEscaped(s.slice(i + 1, closeU), citMap, provisional, depth + 1) +
                    "</em>"
                );
                i = closeU + 1;
                continue;
              }
            } else {
              noMoreUnder = true;
            }
          }
        }
      }

      out.push(ch);
      i += 1;
    }
    return out.join("");
  }

  function renderInline(raw, citMap, provisional) {
    // Escape HTML first so user/LLM text can never inject tags or scripts.
    return renderInlineEscaped(escapeHtml(raw), citMap, provisional, 0);
  }

  function parseHeadingLine(line) {
    var hashes = 0;
    while (hashes < 4 && hashes < line.length && line.charAt(hashes) === "#") {
      hashes += 1;
    }
    if (hashes > 0 && hashes < line.length && line.charAt(hashes) === " ") {
      var idx = hashes;
      while (idx < line.length && line.charAt(idx) === " ") idx += 1;
      return { level: hashes, text: line.slice(idx) };
    }
    return null;
  }

  function parseUnorderedListLine(line) {
    var idx = 0;
    while (idx < line.length && (line.charAt(idx) === " " || line.charAt(idx) === "\t")) {
      idx += 1;
    }
    if (idx + 1 < line.length) {
      var marker = line.charAt(idx);
      if (
        (marker === "-" || marker === "*" || marker === "•") &&
        (line.charAt(idx + 1) === " " || line.charAt(idx + 1) === "\t")
      ) {
        var textIdx = idx + 1;
        while (
          textIdx < line.length &&
          (line.charAt(textIdx) === " " || line.charAt(textIdx) === "\t")
        ) {
          textIdx += 1;
        }
        return line.slice(textIdx);
      }
    }
    return null;
  }

  function parseOrderedListLine(line) {
    var idx = 0;
    while (idx < line.length && (line.charAt(idx) === " " || line.charAt(idx) === "\t")) {
      idx += 1;
    }
    var digitStart = idx;
    while (idx < line.length && line.charAt(idx) >= "0" && line.charAt(idx) <= "9") {
      idx += 1;
    }
    if (
      idx > digitStart &&
      idx + 1 < line.length &&
      line.charAt(idx) === "." &&
      (line.charAt(idx + 1) === " " || line.charAt(idx + 1) === "\t")
    ) {
      var textIdx = idx + 1;
      while (
        textIdx < line.length &&
        (line.charAt(textIdx) === " " || line.charAt(textIdx) === "\t")
      ) {
        textIdx += 1;
      }
      return line.slice(textIdx);
    }
    return null;
  }

  function isTableSeparatorLine(line) {
    var trimmed = line.trim();
    if (trimmed.indexOf("|") === -1 || trimmed.indexOf("-") === -1) return false;
    for (var j = 0; j < trimmed.length; j++) {
      var c = trimmed.charAt(j);
      if (c !== "|" && c !== "-" && c !== ":" && c !== " " && c !== "\t") {
        return false;
      }
    }
    return true;
  }

  function splitTableRow(line) {
    var trimmed = line.trim();
    if (trimmed.charAt(0) === "|") trimmed = trimmed.slice(1);
    if (trimmed.length && trimmed.charAt(trimmed.length - 1) === "|") {
      trimmed = trimmed.slice(0, -1);
    }
    return trimmed.split("|").map(function (cell) {
      return cell.trim();
    });
  }

  function renderMarkdown(rawText, citations, provisional) {
    var citMap = null;
    if (!provisional && Array.isArray(citations)) {
      citMap = {};
      citations.forEach(function (c) {
        if (c && c.marker) citMap[c.marker] = c;
      });
    }

    var text = String(rawText || "").replace(/\r\n/g, "\n");
    var lines = text.split("\n");
    var html = [];
    var inCode = false;
    var codeLines = [];
    var listTag = null;
    var paraLines = [];

    function flushPara() {
      if (!paraLines.length) return;
      html.push(
        "<p>" +
          paraLines
            .map(function (ln) {
              return renderInline(ln, citMap, provisional);
            })
            .join("<br>") +
          "</p>"
      );
      paraLines = [];
    }

    function closeList() {
      if (!listTag) return;
      html.push("</" + listTag + ">");
      listTag = null;
    }

    for (var i = 0; i < lines.length; i++) {
      var line = lines[i];
      var trimmed = line.trim();
      if (trimmed.indexOf("```") === 0) {
        if (inCode) {
          html.push("<pre><code>" + escapeHtml(codeLines.join("\n")) + "</code></pre>");
          codeLines = [];
          inCode = false;
        } else {
          flushPara();
          closeList();
          inCode = true;
        }
        continue;
      }
      if (inCode) {
        codeLines.push(line);
        continue;
      }
      if (!trimmed) {
        flushPara();
        closeList();
        continue;
      }
      var heading = parseHeadingLine(line);
      if (heading) {
        flushPara();
        closeList();
        var lvl = Math.min(heading.level + 2, 6);
        html.push(
          "<h" + lvl + ">" + renderInline(heading.text, citMap, provisional) + "</h" + lvl + ">"
        );
        continue;
      }
      if (line.charAt(0) === ">") {
        flushPara();
        closeList();
        var qText = line.charAt(1) === " " ? line.slice(2) : line.slice(1);
        html.push("<blockquote>" + renderInline(qText, citMap, provisional) + "</blockquote>");
        continue;
      }
      if (
        trimmed.indexOf("|") !== -1 &&
        i + 1 < lines.length &&
        isTableSeparatorLine(lines[i + 1])
      ) {
        flushPara();
        closeList();
        var headers = splitTableRow(line);
        html.push(
          "<table><thead><tr>" +
            headers
              .map(function (h) {
                return "<th>" + renderInline(h, citMap, provisional) + "</th>";
              })
              .join("") +
            "</tr></thead><tbody>"
        );
        i += 2;
        while (i < lines.length && lines[i].trim() && lines[i].indexOf("|") !== -1) {
          var rowCells = splitTableRow(lines[i]);
          html.push(
            "<tr>" +
              rowCells
                .map(function (cell) {
                  return "<td>" + renderInline(cell, citMap, provisional) + "</td>";
                })
                .join("") +
              "</tr>"
          );
          i += 1;
        }
        i -= 1;
        html.push("</tbody></table>");
        continue;
      }
      var ulText = parseUnorderedListLine(line);
      if (ulText !== null) {
        flushPara();
        if (listTag !== "ul") {
          closeList();
          listTag = "ul";
          html.push("<ul>");
        }
        html.push("<li>" + renderInline(ulText, citMap, provisional) + "</li>");
        continue;
      }
      var olText = parseOrderedListLine(line);
      if (olText !== null) {
        flushPara();
        if (listTag !== "ol") {
          closeList();
          listTag = "ol";
          html.push("<ol>");
        }
        html.push("<li>" + renderInline(olText, citMap, provisional) + "</li>");
        continue;
      }
      closeList();
      paraLines.push(line);
    }

    if (inCode) {
      html.push("<pre><code>" + escapeHtml(codeLines.join("\n")) + "</code></pre>");
    }
    flushPara();
    closeList();
    return html.join("");
  }

  function compareCitationMarkers(a, b) {
    var sa = String(a || "");
    var sb = String(b || "");
    var pa = sa.charAt(0);
    var pb = sb.charAt(0);
    var ra = pa === "S" ? 0 : pa === "W" ? 1 : 2;
    var rb = pb === "S" ? 0 : pb === "W" ? 1 : 2;
    if (ra !== rb) return ra - rb;
    var na = parseInt(sa.slice(1), 10);
    var nb = parseInt(sb.slice(1), 10);
    if (!Number.isNaN(na) && !Number.isNaN(nb) && na !== nb) {
      return na - nb;
    }
    return sa < sb ? -1 : sa > sb ? 1 : 0;
  }

  // O(tail) scanner: finds the furthest complete Markdown block boundary
  // (blank line outside code fences, or closed fenced code block) so completed
  // blocks can be frozen as DOM nodes and never re-rendered during streaming.
  function findCommittedMarkdownEnd(text, startIdx) {
    var pos = startIdx;
    var n = text.length;
    var inCode = false;
    var hasContent = false;
    var lastBoundary = startIdx;

    while (pos < n) {
      var nl = text.indexOf("\n", pos);
      if (nl === -1) break;
      var line = text.slice(pos, nl);
      var trimmed = line.trim();

      if (trimmed.indexOf("```") === 0) {
        if (inCode) {
          inCode = false;
          hasContent = false;
          lastBoundary = nl + 1;
        } else {
          if (hasContent) {
            lastBoundary = pos;
          }
          inCode = true;
          hasContent = true;
        }
        pos = nl + 1;
        continue;
      }

      if (inCode) {
        pos = nl + 1;
        continue;
      }

      if (!trimmed) {
        if (hasContent) {
          lastBoundary = nl + 1;
          hasContent = false;
        }
        pos = nl + 1;
        continue;
      }

      hasContent = true;
      pos = nl + 1;
    }

    return lastBoundary;
  }

  function hasMarkdownSyntaxChar(str) {
    for (var i = 0; i < str.length; i++) {
      var c = str.charAt(i);
      if (
        c === "\n" ||
        c === "*" ||
        c === "_" ||
        c === "`" ||
        c === "[" ||
        c === "]" ||
        c === "(" ||
        c === ")" ||
        c === "<" ||
        c === ">" ||
        c === "#" ||
        c === "|"
      ) {
        return true;
      }
    }
    return false;
  }

  // Adaptive per-frame character drain so 60–100 t/s streams stay smooth
  // without lagging behind or flashing large blocks.
  function computeAdaptiveDrainChars(backlogLen, dtMs) {
    if (backlogLen <= 0) return 0;
    if (prefersReducedMotion() || backlogLen > 2000) return backlogLen;
    var scale = Math.min(3, Math.max(0.5, (dtMs || 16.67) / 16.67));
    var rate = backlogLen > 160 ? 0.45 : backlogLen > 24 ? 0.32 : 0.28;
    var base = Math.max(2, Math.ceil(backlogLen * rate * scale));
    return Math.min(backlogLen, base);
  }

  function modeLabel(mode) {
    if (mode === "assisted") return window._("chat.mode.assisted");
    if (mode === "web") return window._("chat.mode.web");
    return window._("chat.mode.sources_only");
  }

  function formatSeconds(ms) {
    var sec = Math.max(0.1, ms / 1000);
    var suffix = window._("chat.time_sec_suffix");
    return (sec < 10 ? sec.toFixed(1) : Math.round(sec).toString()) + suffix;
  }

  function createChevronSvg() {
    var ns = "http://www.w3.org/2000/svg";
    var svg = document.createElementNS(ns, "svg");
    svg.setAttribute("class", "lb-reasoning-chevron");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("width", "14");
    svg.setAttribute("height", "14");
    svg.setAttribute("viewBox", "0 0 16 16");
    svg.setAttribute("fill", "none");
    var path = document.createElementNS(ns, "path");
    path.setAttribute("d", "M4.5 6.25L8 9.75l3.5-3.5");
    path.setAttribute("stroke", "currentColor");
    path.setAttribute("stroke-width", "1.5");
    path.setAttribute("stroke-linecap", "round");
    path.setAttribute("stroke-linejoin", "round");
    svg.appendChild(path);
    return svg;
  }

  function createTrashSvg() {
    var ns = "http://www.w3.org/2000/svg";
    var svg = document.createElementNS(ns, "svg");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("width", "13");
    svg.setAttribute("height", "13");
    svg.setAttribute("viewBox", "0 0 16 16");
    svg.setAttribute("fill", "none");
    var path = document.createElementNS(ns, "path");
    path.setAttribute(
      "d",
      "M2.75 4.25h10.5M6 4.25V3a1 1 0 0 1 1-1h2a1 1 0 0 1 1 1v1.25m1.5 0-.55 8.1a1.5 1.5 0 0 1-1.5 1.4H6.55a1.5 1.5 0 0 1-1.5-1.4L4.5 4.25"
    );
    path.setAttribute("stroke", "currentColor");
    path.setAttribute("stroke-width", "1.35");
    path.setAttribute("stroke-linecap", "round");
    path.setAttribute("stroke-linejoin", "round");
    svg.appendChild(path);
    return svg;
  }

  function initChatWorkspace() {
    var root = document.getElementById("lb-chat-workspace");
    if (!root) return;

    var projectId = Number(root.dataset.projectId);
    var activeConversationId = root.dataset.conversationId
      ? Number(root.dataset.conversationId)
      : null;
    var activeCompactedUpToId = root.dataset.compactedUpTo
      ? Number(root.dataset.compactedUpTo)
      : null;
    function readStoredMode() {
      try {
        if (window.localStorage) {
          var saved = window.localStorage.getItem(CHAT_MODE_STORAGE_KEY);
          if (saved === "sources_only" || saved === "assisted") {
            return saved;
          }
        }
      } catch (_e) {}
      return null;
    }

    function persistMode(mode) {
      if (mode !== "sources_only" && mode !== "assisted") return;
      try {
        if (window.localStorage) {
          window.localStorage.setItem(CHAT_MODE_STORAGE_KEY, mode);
        }
      } catch (_e) {}
    }

    var serverDefaultMode =
      root.dataset.defaultMode === "sources_only" || root.dataset.defaultMode === "assisted"
        ? root.dataset.defaultMode
        : "assisted";
    var activeMode = readStoredMode() || serverDefaultMode;
    var showTelemetryFooter = root.dataset.showTelemetry !== "false";
    var isStreaming = false;
    var isCompacting = false;
    var activeStreamAbort = null;
    var streamGenerationToken = 0;

    var scrollEl = document.getElementById("lb-chat-scroll") || document.getElementById("lb-chat-thread");
    var scrollBottomBtn = document.getElementById("lb-scroll-to-bottom");
    var threadEl = document.getElementById("lb-chat-thread");
    var emptyEl = document.getElementById("lb-chat-empty");
    var formEl = document.getElementById("lb-chat-form");
    var inputEl = document.getElementById("lb-chat-input");
    var sendBtn = document.getElementById("lb-chat-send");
    var stopBtn = document.getElementById("lb-chat-stop");
    var attachBtn = document.getElementById("lb-chat-attach-btn");
    var attachInput = document.getElementById("lb-chat-attach-input");
    var pendingAttachmentsEl = document.getElementById("lb-pending-attachments");
    var budgetWarningEl = document.getElementById("lb-composer-budget-warning");
    var statusEl = document.getElementById("lb-chat-status");
    var sidebarChatListEl = document.getElementById("lb-sidebar-chat-list");
    var sidebarNewChatBtn = document.getElementById("lb-sidebar-new-chat");
    var notesToggleEl = document.getElementById("lb-chat-include-notes");
    var reasoningControlEl = document.getElementById("lb-reasoning-control");
    var reasoningSelectEl = document.getElementById("lb-reasoning-effort");

    // Agora-style context usage meter & popover elements.
    var ctxWrapEl = document.getElementById("lb-context-meter-wrap");
    var ctxPillBtn = document.getElementById("lb-context-pill");
    var ctxRingFill = document.getElementById("lb-context-ring-fill");
    var ctxPctEl = document.getElementById("lb-context-pct");
    var ctxPopoverEl = document.getElementById("lb-context-popover");
    var ctxPopTokensEl = document.getElementById("lb-context-pop-tokens");
    var ctxPopPctEl = document.getElementById("lb-context-pop-pct");
    var ctxSegbarEl = document.getElementById("lb-context-segbar");
    var ctxBreakdownEl = document.getElementById("lb-context-breakdown");
    var ctxAttachmentsRowEl = document.getElementById("lb-ctx-row-attachments");
    var ctxCompactBtn = document.getElementById("lb-context-compact-btn");
    var RING_CIRCUMFERENCE = 2 * Math.PI * 7.5;

    var initialDataNode = document.getElementById("lb-chat-initial-messages");
    var initialMessages = [];
    if (initialDataNode) {
      try {
        initialMessages = JSON.parse(initialDataNode.textContent || "[]");
      } catch (_e) {
        initialMessages = [];
      }
    }

    var initialContextNode = document.getElementById("lb-chat-initial-context");
    var currentContextUsage = null;
    if (initialContextNode) {
      try {
        currentContextUsage = JSON.parse(initialContextNode.textContent || "null");
      } catch (_e) {
        currentContextUsage = null;
      }
    }
    var defaultBudget =
      currentContextUsage && typeof currentContextUsage.budget === "number"
        ? currentContextUsage.budget
        : 65536;
    var defaultReserved =
      currentContextUsage && typeof currentContextUsage.reserved === "number"
        ? currentContextUsage.reserved
        : Math.min(4096, Math.floor(defaultBudget / 4));
    var defaultSystemTokens =
      currentContextUsage &&
      currentContextUsage.breakdown &&
      typeof currentContextUsage.breakdown.system === "number" &&
      currentContextUsage.breakdown.system > 0
        ? currentContextUsage.breakdown.system
        : FALLBACK_SYSTEM_TOKENS;
    var draftTokensEstimate = 0;
    var streamingTokensFloat = 0;
    var pendingAttachments = [];
    var sendingAttachmentsTokens = 0;
    var inFlightAttachmentUploads = 0;
    var contextThrottleTimer = null;
    var lastContextRenderTs = 0;

    function pendingAttachmentsTokens() {
      var total = 0;
      for (var i = 0; i < pendingAttachments.length; i++) {
        total += Math.max(0, Number(pendingAttachments[i].token_estimate) || 0);
      }
      return total;
    }

    function buildEmptyConversationUsage() {
      var sysT = defaultSystemTokens;
      var reserved = defaultReserved;
      var used = sysT;
      var free = Math.max(0, defaultBudget - used - reserved);
      var pct = Math.min(100, Math.round((used / Math.max(1, defaultBudget)) * 1000) / 10);
      return {
        budget: defaultBudget,
        used: used,
        free: free,
        reserved: reserved,
        percent: pct,
        can_compact: false,
        compacted_up_to_message_id: null,
        has_compaction_summary: false,
        breakdown: {
          system: sysT,
          sources: 0,
          notes: 0,
          messages: 0,
          reserved: reserved,
          free: free
        }
      };
    }

    function formatCompactTokens(n) {
      var val = Math.max(0, Number(n) || 0);
      if (val >= 1000000) {
        return (val / 1000000).toFixed(2).replace(/\.?0+$/, "") + "M";
      }
      if (val >= 1000) {
        return (val / 1000).toFixed(1).replace(/\.0$/, "") + "K";
      }
      return String(Math.round(val));
    }

    function updateCompactButtonState() {
      if (!ctxCompactBtn) return;
      var canCompact = Boolean(
        activeConversationId &&
          currentContextUsage &&
          currentContextUsage.can_compact &&
          !isStreaming &&
          !isCompacting
      );
      ctxCompactBtn.disabled = !canCompact;
    }

    function renderEffectiveContextUsage() {
      var base = currentContextUsage || buildEmptyConversationUsage();
      var bd = base.breakdown || {};
      var budget = Math.max(1, Number(base.budget) || defaultBudget);
      var sysT = Math.max(0, Number(bd.system) || 0);
      var srcT = Math.max(0, Number(bd.sources) || 0);
      var attT =
        Math.max(0, Number(bd.attachments) || 0) +
        pendingAttachmentsTokens() +
        Math.max(0, sendingAttachmentsTokens);
      var notesT = Math.max(0, Number(bd.notes) || 0);
      var reserved = Math.max(
        0,
        typeof bd.reserved === "number"
          ? bd.reserved
          : typeof base.reserved === "number"
          ? base.reserved
          : defaultReserved
      );
      var liveDelta = Math.max(0, draftTokensEstimate) + Math.ceil(Math.max(0, streamingTokensFloat));
      var msgT = Math.max(0, Number(bd.messages) || 0) + liveDelta;
      var used = sysT + srcT + attT + notesT + msgT;
      var free = Math.max(0, budget - used - reserved);
      var rawPct = (used / budget) * 100;
      var pct = Math.min(100, Math.max(0, Math.round(rawPct * 10) / 10));
      var pctDisplay = pct >= 10 ? Math.round(pct) + "%" : pct.toFixed(1).replace(/\.0$/, "") + "%";
      var exceedsBudget = used + reserved > budget;
      var hardOverBudget = used > budget;

      if (ctxPctEl) ctxPctEl.textContent = pctDisplay;
      if (ctxRingFill) {
        var offset = RING_CIRCUMFERENCE * (1 - pct / 100);
        ctxRingFill.setAttribute("stroke-dasharray", RING_CIRCUMFERENCE.toFixed(2));
        ctxRingFill.setAttribute("stroke-dashoffset", offset.toFixed(2));
      }
      if (ctxPillBtn) {
        ctxPillBtn.classList.toggle("is-warn", !hardOverBudget && (pct >= 70 || exceedsBudget));
        ctxPillBtn.classList.toggle("is-danger", pct >= 90 || hardOverBudget);
      }
      if (budgetWarningEl) {
        budgetWarningEl.hidden = !exceedsBudget;
      }
      if (ctxPopTokensEl) {
        ctxPopTokensEl.textContent =
          "~" +
          formatCompactTokens(used) +
          " / " +
          formatCompactTokens(budget) +
          " " +
          window._("chat.context.tokens_unit");
      }
      if (ctxPopPctEl) ctxPopPctEl.textContent = pctDisplay;

      var effBd = {
        system: sysT,
        sources: srcT,
        attachments: attT,
        notes: notesT,
        messages: msgT,
        reserved: reserved,
        free: free
      };
      ["system", "sources", "attachments", "notes", "messages", "reserved"].forEach(function (segKey) {
        var val = Math.max(0, Number(effBd[segKey]) || 0);
        if (ctxSegbarEl) {
          var segEl = ctxSegbarEl.querySelector('[data-seg="' + segKey + '"]');
          if (segEl) {
            var widthPct = Math.min(100, (val / budget) * 100);
            segEl.style.width = widthPct.toFixed(2) + "%";
          }
        }
      });

      if (ctxAttachmentsRowEl) {
        ctxAttachmentsRowEl.hidden = attT <= 0;
      }
      if (ctxBreakdownEl) {
        ["system", "sources", "attachments", "notes", "messages", "reserved", "free"].forEach(function (k) {
          var el = ctxBreakdownEl.querySelector('[data-val="' + k + '"]');
          if (el) {
            el.textContent = formatCompactTokens(effBd[k] || 0);
          }
        });
      }
      updateCompactButtonState();
    }

    function cancelContextThrottle() {
      if (contextThrottleTimer !== null) {
        window.clearTimeout(contextThrottleTimer);
        contextThrottleTimer = null;
      }
    }

    function scheduleContextUsageUpdate() {
      var now = Date.now();
      var elapsed = now - lastContextRenderTs;
      if (elapsed >= CONTEXT_UPDATE_INTERVAL_MS) {
        cancelContextThrottle();
        lastContextRenderTs = now;
        renderEffectiveContextUsage();
      } else if (contextThrottleTimer === null) {
        contextThrottleTimer = window.setTimeout(function () {
          contextThrottleTimer = null;
          lastContextRenderTs = Date.now();
          renderEffectiveContextUsage();
        }, CONTEXT_UPDATE_INTERVAL_MS - elapsed);
      }
    }

    function renderContextUsage(usage) {
      if (!usage || typeof usage !== "object") return;
      currentContextUsage = usage;
      if (typeof usage.budget === "number" && usage.budget > 0) {
        defaultBudget = usage.budget;
      }
      if (typeof usage.reserved === "number" && usage.reserved >= 0) {
        defaultReserved = usage.reserved;
      }
      if (
        usage.breakdown &&
        typeof usage.breakdown.system === "number" &&
        usage.breakdown.system > 0
      ) {
        defaultSystemTokens = usage.breakdown.system;
      }
      if (typeof usage.compacted_up_to_message_id === "number") {
        activeCompactedUpToId = usage.compacted_up_to_message_id;
        root.dataset.compactedUpTo = String(activeCompactedUpToId);
      } else if (usage.compacted_up_to_message_id === null) {
        activeCompactedUpToId = null;
        root.dataset.compactedUpTo = "";
      }
      renderEffectiveContextUsage();
    }

    function setContextPopoverOpen(open) {
      if (!ctxPopoverEl || !ctxPillBtn) return;
      ctxPopoverEl.hidden = !open;
      ctxPillBtn.setAttribute("aria-expanded", open ? "true" : "false");
    }

    function refreshContextUsage() {
      if (!activeConversationId) {
        renderContextUsage(buildEmptyConversationUsage());
        return;
      }
      var qs =
        "?mode=" +
        encodeURIComponent(activeMode) +
        "&include_notes=" +
        (notesToggleEl && notesToggleEl.checked ? "true" : "false");
      fetch("/api/conversations/" + encodeURIComponent(activeConversationId) + "/context" + qs)
        .then(function (res) {
          return res.ok ? res.json() : null;
        })
        .then(function (data) {
          if (data) renderContextUsage(data);
        })
        .catch(function () {});
    }

    if (ctxPillBtn && ctxPopoverEl) {
      ctxPillBtn.addEventListener("click", function (ev) {
        ev.stopPropagation();
        var willOpen = ctxPopoverEl.hidden;
        setContextPopoverOpen(willOpen);
        if (willOpen) {
          renderEffectiveContextUsage();
          if (activeConversationId && !isStreaming) {
            refreshContextUsage();
          }
        }
      });
      document.addEventListener("click", function (ev) {
        if (!ctxPopoverEl.hidden && ctxWrapEl && !ctxWrapEl.contains(ev.target)) {
          setContextPopoverOpen(false);
        }
      });
      document.addEventListener("keydown", function (ev) {
        if (ev.key === "Escape" && !ctxPopoverEl.hidden) {
          setContextPopoverOpen(false);
        }
      });
    }

    function revealReasoningSelector() {
      if (reasoningControlEl && reasoningControlEl.hidden) {
        reasoningControlEl.hidden = false;
        root.dataset.supportsReasoning = "true";
      }
    }

    function insertCompactionDividerAfter(messageId) {
      if (!threadEl) return;
      threadEl.querySelectorAll(".lb-compaction-divider").forEach(function (el) {
        el.remove();
      });
      if (!messageId) return;
      var target = threadEl.querySelector(
        '.lb-chat-msg[data-message-id="' + String(messageId) + '"]'
      );
      if (!target) return;
      var divider = document.createElement("div");
      divider.className = "lb-compaction-divider";
      divider.setAttribute("role", "separator");
      var span = document.createElement("span");
      span.textContent = window._("chat.context.compacted_divider");
      divider.appendChild(span);
      target.insertAdjacentElement("afterend", divider);
    }

    if (ctxCompactBtn) {
      ctxCompactBtn.addEventListener("click", function () {
        if (!activeConversationId || isStreaming || isCompacting) return;
        isCompacting = true;
        updateCompactButtonState();
        setStatus(window._("chat.context.compacting"), "");
        fetch("/api/conversations/" + encodeURIComponent(activeConversationId) + "/compact", {
          method: "POST",
          headers: { "X-CSRF-Token": window._csrfToken() }
        })
          .then(function (res) {
            return res.json().catch(function () { return {}; }).then(function (data) {
              return { ok: res.ok, data: data };
            });
          })
          .then(function (result) {
            if (result.ok && result.data) {
              if (result.data.compacted_up_to_message_id) {
                activeCompactedUpToId = Number(result.data.compacted_up_to_message_id);
                root.dataset.compactedUpTo = String(activeCompactedUpToId);
                insertCompactionDividerAfter(activeCompactedUpToId);
              }
              if (result.data.context_usage) {
                renderContextUsage(result.data.context_usage);
              }
              setStatus(window._("chat.context.compacted_status"), "ok");
            } else {
              setStatus(
                (result.data && result.data.detail) || window._("chat.context.compact_failed"),
                "error"
              );
            }
          })
          .catch(function () {
            setStatus(window._("chat.context.compact_failed"), "error");
          })
          .finally(function () {
            isCompacting = false;
            updateCompactButtonState();
          });
      });
    }

    if (notesToggleEl) {
      notesToggleEl.addEventListener("change", refreshContextUsage);
    }

    var isAutoScrollPinned = true;
    var scrollRafId = null;

    function distanceFromBottom() {
      if (!scrollEl) return 0;
      return scrollEl.scrollHeight - scrollEl.scrollTop - scrollEl.clientHeight;
    }

    function updateScrollToBottomBtn() {
      if (!scrollBottomBtn) return;
      scrollBottomBtn.hidden = !(isStreaming && !isAutoScrollPinned);
    }

    function syncAutoScrollPin() {
      if (!scrollEl) return;
      var dist = distanceFromBottom();
      isAutoScrollPinned = dist <= AUTO_SCROLL_THRESHOLD_PX;
      updateScrollToBottomBtn();
    }

    function scheduleAutoScroll() {
      if (!isAutoScrollPinned || !scrollEl || scrollRafId !== null) return;
      var raf =
        typeof window.requestAnimationFrame === "function"
          ? window.requestAnimationFrame
          : function (cb) { return window.setTimeout(cb, 16); };
      scrollRafId = raf(function () {
        scrollRafId = null;
        if (!isAutoScrollPinned || !scrollEl) return;
        scrollEl.scrollTop = scrollEl.scrollHeight;
        updateScrollToBottomBtn();
      });
    }

    function scrollToBottom(opts) {
      if (!scrollEl) return;
      var force = Boolean(opts && opts.force);
      var smooth = Boolean(opts && opts.smooth) && !prefersReducedMotion();
      if (force) {
        isAutoScrollPinned = true;
        updateScrollToBottomBtn();
      } else if (!isAutoScrollPinned) {
        return;
      }
      if (smooth && typeof scrollEl.scrollTo === "function") {
        scrollEl.scrollTo({
          top: scrollEl.scrollHeight,
          behavior: "smooth"
        });
      } else {
        scrollEl.scrollTop = scrollEl.scrollHeight;
      }
    }

    if (scrollEl) {
      scrollEl.addEventListener("scroll", syncAutoScrollPin, { passive: true });
      scrollEl.addEventListener(
        "wheel",
        function (ev) {
          if (ev && ev.deltaY < 0 && distanceFromBottom() > AUTO_SCROLL_THRESHOLD_PX) {
            isAutoScrollPinned = false;
            updateScrollToBottomBtn();
          } else {
            window.requestAnimationFrame(syncAutoScrollPin);
          }
        },
        { passive: true }
      );
      scrollEl.addEventListener(
        "touchmove",
        function () {
          window.requestAnimationFrame(syncAutoScrollPin);
        },
        { passive: true }
      );
    }

    if (scrollBottomBtn) {
      scrollBottomBtn.addEventListener("click", function () {
        isAutoScrollPinned = true;
        updateScrollToBottomBtn();
        scrollToBottom({ force: true, smooth: false });
      });
    }

    function setStatus(text, state) {
      if (!statusEl) return;
      statusEl.textContent = text || "";
      statusEl.className = "lb-settings-status" + (state ? " lb-status-" + state : "");
    }

    function setStreamingState(active) {
      isStreaming = Boolean(active);
      if (sendBtn) {
        sendBtn.hidden = isStreaming;
        sendBtn.disabled = isStreaming;
      }
      if (stopBtn) {
        stopBtn.hidden = !isStreaming;
        stopBtn.disabled = !isStreaming;
      }
      if (inputEl) {
        inputEl.disabled = isStreaming;
      }
      if (attachBtn) {
        attachBtn.disabled = isStreaming;
      }
      if (typeof window.lbSetStreaming === "function") {
        window.lbSetStreaming(isStreaming);
      }
      updateCompactButtonState();
      updateScrollToBottomBtn();
    }

    function setConversationGenerating(convId, generating) {
      if (!sidebarChatListEl || !convId) return;
      var item = sidebarChatListEl.querySelector(
        '.lb-sidebar-chat-item[data-conversation-id="' + String(convId) + '"]'
      );
      if (item) {
        item.classList.toggle("is-generating", Boolean(generating));
      }
    }

    function detachActiveStream() {
      streamGenerationToken += 1;
      if (activeStreamAbort) {
        try {
          activeStreamAbort.abort();
        } catch (_e) {}
        activeStreamAbort = null;
      }
      if (isStreaming) {
        setStreamingState(false);
        setStatus("", "");
      }
    }

    function formatTelemetryText(telemetry) {
      if (!telemetry || typeof telemetry !== "object") return "";
      var tpsUnit = window._("chat.telemetry.tps_unit");
      var parts = [];
      if (typeof telemetry.gen_tps === "number" && telemetry.gen_tps > 0) {
        parts.push(telemetry.gen_tps.toFixed(1) + " " + tpsUnit);
      }
      if (typeof telemetry.prompt_tps === "number" && telemetry.prompt_tps > 0) {
        parts.push(telemetry.prompt_tps.toFixed(1) + " " + tpsUnit);
      } else if (typeof telemetry.ttft_s === "number" && telemetry.ttft_s >= 0) {
        parts.push(
          window._("chat.telemetry.ttft_label") +
            " " +
            telemetry.ttft_s.toFixed(1) +
            window._("chat.time_sec_suffix")
        );
      }
      return parts.join(" • ");
    }

    function renderTelemetryFooter(el, telemetry) {
      if (!el) return;
      if (!showTelemetryFooter) {
        el.textContent = "";
        el.hidden = true;
        return;
      }
      var text = formatTelemetryText(telemetry);
      if (!text) {
        el.textContent = "";
        el.hidden = true;
        return;
      }
      el.textContent = text;
      el.title = window._("chat.telemetry.tooltip");
      el.hidden = false;
    }

    function bindCitationClicks(container) {
      container.querySelectorAll(".lb-cite-valid, .lb-source-chip").forEach(function (btn) {
        btn.addEventListener("click", function () {
          var sid = btn.dataset.sourceId;
          var cid = btn.dataset.chunkId || null;
          var title = btn.dataset.sourceTitle || "";
          if (sid && typeof window.lbOpenChunkViewer === "function") {
            window.lbOpenChunkViewer(sid, cid, title);
          }
        });
      });
    }

    function renderUsedSources(footerEl, sources) {
      if (!footerEl) return;
      footerEl.textContent = "";
      if (!Array.isArray(sources) || !sources.length) {
        footerEl.hidden = true;
        return;
      }
      footerEl.hidden = false;
      var label = document.createElement("span");
      label.className = "lb-used-sources-label";
      label.textContent = window._("chat.used_sources") + ":";
      footerEl.appendChild(label);

      sources.forEach(function (src) {
        var chip = document.createElement("button");
        chip.type = "button";
        chip.className = "lb-source-chip";
        chip.dataset.sourceId = String(src.source_id);
        if (src.chunk_id) chip.dataset.chunkId = String(src.chunk_id);
        chip.dataset.sourceTitle = src.source_title || "";
        var markersList =
          Array.isArray(src.markers) && src.markers.length
            ? src.markers.slice().sort(compareCitationMarkers)
            : src.marker
            ? [src.marker]
            : [];
        var prefix = markersList.length ? "[" + markersList.join(", ") + "] " : "";
        chip.textContent = prefix + (src.source_title || "");
        footerEl.appendChild(chip);
      });
      bindCitationClicks(footerEl);
    }

    function createReasoningBlock(initialReasoning, opts) {
      var isThinking = Boolean(opts && opts.thinking);
      var block = document.createElement("div");
      block.className = "lb-reasoning-block" + (isThinking ? " is-thinking" : "");
      block.dataset.open = "false";
      block.hidden = !initialReasoning && !isThinking;

      var toggle = document.createElement("button");
      toggle.type = "button";
      toggle.className = "lb-reasoning-toggle";
      toggle.setAttribute("aria-expanded", "false");

      var spinner = document.createElement("span");
      spinner.className = "lb-thinking-dot";
      spinner.setAttribute("aria-hidden", "true");
      toggle.appendChild(spinner);

      var labelEl = document.createElement("span");
      labelEl.className = "lb-reasoning-label";
      labelEl.textContent = isThinking
        ? window._("chat.thinking")
        : window._("chat.reasoning.title");
      toggle.appendChild(labelEl);

      var metaEl = document.createElement("span");
      metaEl.className = "lb-reasoning-meta";
      metaEl.hidden = true;
      toggle.appendChild(metaEl);

      toggle.appendChild(createChevronSvg());

      var collapse = document.createElement("div");
      collapse.className = "lb-reasoning-collapse";

      var inner = document.createElement("div");
      inner.className = "lb-reasoning-inner";

      var contentEl = document.createElement("div");
      contentEl.className = "lb-reasoning-content";
      var reasoningTextNode = document.createTextNode(initialReasoning || "");
      contentEl.appendChild(reasoningTextNode);

      inner.appendChild(contentEl);
      collapse.appendChild(inner);
      block.appendChild(toggle);
      block.appendChild(collapse);

      var userToggled = false;
      function setOpen(open) {
        block.dataset.open = open ? "true" : "false";
        toggle.setAttribute("aria-expanded", open ? "true" : "false");
        toggle.title = open ? window._("chat.reasoning.hide") : window._("chat.reasoning.show");
      }
      setOpen(false);

      toggle.addEventListener("click", function () {
        userToggled = true;
        setOpen(block.dataset.open !== "true");
      });

      function appendReasoning(chunk) {
        if (chunk) {
          reasoningTextNode.appendData(chunk);
        }
      }

      function setReasoningText(fullText) {
        reasoningTextNode.data = fullText || "";
      }

      return {
        el: block,
        toggle: toggle,
        labelEl: labelEl,
        metaEl: metaEl,
        contentEl: contentEl,
        textNode: reasoningTextNode,
        appendReasoning: appendReasoning,
        setReasoningText: setReasoningText,
        setOpen: setOpen,
        wasUserToggled: function () { return userToggled; }
      };
    }

    function createThinkingIndicator(mode) {
      var wrap = document.createElement("div");
      wrap.className = "lb-thinking-indicator";
      wrap.setAttribute("role", "status");
      wrap.setAttribute("aria-live", "polite");

      var ring = document.createElement("span");
      ring.className = "lb-thinking-spinner";
      ring.setAttribute("aria-hidden", "true");
      wrap.appendChild(ring);

      var textEl = document.createElement("span");
      textEl.className = "lb-thinking-shimmer";
      textEl.textContent =
        mode === "sources_only"
          ? window._("chat.analyzing_sources")
          : window._("chat.thinking");
      wrap.appendChild(textEl);

      var timerEl = document.createElement("span");
      timerEl.className = "lb-thinking-timer";
      timerEl.textContent = "";
      wrap.appendChild(timerEl);

      return {
        el: wrap,
        textEl: textEl,
        timerEl: timerEl
      };
    }

    function createMessageElement(msg, opts) {
      var provisional = Boolean(opts && opts.provisional);
      var animate = Boolean(opts && opts.animate);
      var article = document.createElement("article");
      article.className =
        "lb-chat-msg lb-msg " +
        (msg.role === "user" ? "lb-chat-msg-user" : "lb-chat-msg-assistant") +
        (animate ? " lb-msg-enter" : "");
      if (animate) {
        article.addEventListener(
          "animationend",
          function () {
            article.classList.remove("lb-msg-enter");
          },
          { once: true }
        );
      }
      if (msg.id) article.dataset.messageId = String(msg.id);

      var head = document.createElement("div");
      head.className = "lb-chat-msg-head";

      var roleSpan = document.createElement("span");
      roleSpan.className = "lb-chat-role";
      roleSpan.textContent =
        msg.role === "user" ? window._("chat.role.user") : window._("chat.role.assistant");
      head.appendChild(roleSpan);

      var modeBadge = document.createElement("span");
      modeBadge.className = "lb-mode-badge lb-mode-" + (msg.mode || "sources_only");
      modeBadge.textContent = modeLabel(msg.mode || "sources_only");
      head.appendChild(modeBadge);

      var warnBadge = document.createElement("span");
      warnBadge.className = "lb-cite-warning-badge";
      warnBadge.textContent = window._("chat.citation.invalid_warning");
      var hasInvalid =
        !provisional &&
        Array.isArray(msg.citations) &&
        msg.citations.some(function (c) {
          return c && c.status === "invalid";
        });
      warnBadge.hidden = !hasInvalid;
      head.appendChild(warnBadge);

      var actionsWrap = document.createElement("div");
      actionsWrap.className = "lb-chat-msg-actions";
      head.appendChild(actionsWrap);

      article.appendChild(head);

      // Extract reasoning from either msg.reasoning or inline <think> tags.
      var reasoningText = typeof msg.reasoning === "string" ? msg.reasoning.trim() : "";
      var answerText = msg.content || "";
      if (msg.role === "assistant" && !reasoningText && answerText) {
        var split = extractThinkTags(answerText);
        if (split.reasoning) {
          reasoningText = split.reasoning;
          answerText = split.answer;
        }
      }

      var thinkingNodes = null;
      var reasoningNodes = null;
      if (msg.role === "assistant") {
        if (provisional) {
          thinkingNodes = createThinkingIndicator(msg.mode || "sources_only");
          article.appendChild(thinkingNodes.el);
        }
        reasoningNodes = createReasoningBlock(reasoningText, { thinking: false });
        article.appendChild(reasoningNodes.el);
      }

      if (msg.role === "user" && Array.isArray(msg.attachments) && msg.attachments.length) {
        var attWrap = document.createElement("div");
        attWrap.className = "lb-msg-attachments";
        msg.attachments.forEach(function (att) {
          if (!att || !att.filename) return;
          var chip = document.createElement("span");
          chip.className = "lb-msg-attachment-chip";
          var nameEl = document.createElement("strong");
          nameEl.textContent = att.filename;
          chip.appendChild(nameEl);
          if (typeof att.token_estimate === "number" && att.token_estimate > 0) {
            var metaEl = document.createElement("span");
            metaEl.textContent =
              "(~" +
              formatCompactTokens(att.token_estimate) +
              " " +
              window._("chat.context.tokens_unit") +
              ")";
            chip.appendChild(metaEl);
          }
          attWrap.appendChild(chip);
        });
        article.appendChild(attWrap);
      }

      var body = document.createElement("div");
      body.className = "lb-chat-body lb-msg-body";
      if (msg.role === "user") {
        body.textContent = answerText;
      } else {
        body.innerHTML = renderMarkdown(answerText, msg.citations || [], provisional);
        bindCitationClicks(body);
      }
      article.appendChild(body);

      var footer = document.createElement("div");
      footer.className = "lb-used-sources";
      footer.hidden = true;
      article.appendChild(footer);
      if (msg.role === "assistant" && !provisional) {
        renderUsedSources(footer, msg.sources || []);
      }

      var telemetryEl = null;
      if (msg.role === "assistant") {
        telemetryEl = document.createElement("div");
        telemetryEl.className = "lb-telemetry-footer";
        telemetryEl.hidden = true;
        article.appendChild(telemetryEl);
        var telData =
          msg.telemetry ||
          (msg.provenance && typeof msg.provenance === "object" ? msg.provenance.telemetry : null);
        if (!provisional && telData) {
          renderTelemetryFooter(telemetryEl, telData);
        }
      }

      // Task 5.5: "Save answer" button on persisted assistant messages (preserves citations).
      if (msg.role === "assistant" && !provisional && msg.id) {
        attachSaveAnswerButton(actionsWrap, msg);
      }

      return {
        el: article,
        body: body,
        footer: footer,
        telemetryEl: telemetryEl,
        warnBadge: warnBadge,
        actionsWrap: actionsWrap,
        thinkingNodes: thinkingNodes,
        reasoningNodes: reasoningNodes
      };
    }

    function attachSaveAnswerButton(actionsWrap, msg) {
      if (!actionsWrap || !msg || !msg.id) return;
      if (actionsWrap.querySelector(".lb-save-note-btn")) return;
      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = "lb-btn lb-btn-subtle lb-btn-compact lb-save-note-btn";
      btn.textContent = window._("notes.save_answer");
      btn.addEventListener("click", function () {
        btn.disabled = true;
        fetch("/api/notes", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-CSRF-Token": window._csrfToken()
          },
          body: JSON.stringify({
            project_id: projectId,
            message_id: msg.id
          })
        })
          .then(function (res) {
            if (res.ok) {
              btn.textContent = window._("notes.saved_badge");
            } else {
              btn.disabled = false;
            }
          })
          .catch(function () {
            btn.disabled = false;
          });
      });
      actionsWrap.appendChild(btn);
    }

    function renderThread(messages) {
      if (!threadEl) return;
      threadEl.textContent = "";
      if (!messages || !messages.length) {
        if (emptyEl) emptyEl.hidden = false;
        return;
      }
      if (emptyEl) emptyEl.hidden = true;
      messages.forEach(function (m) {
        var rendered = createMessageElement(m, { provisional: false, animate: false });
        threadEl.appendChild(rendered.el);
      });
      if (activeCompactedUpToId) {
        insertCompactionDividerAfter(activeCompactedUpToId);
      }
      scrollToBottom({ force: true, smooth: false });
    }

    function syncModeButtons(mode) {
      root.querySelectorAll(".lb-mode-btn").forEach(function (btn) {
        var isSelected = btn.dataset.mode === mode;
        btn.classList.toggle("is-active", isSelected);
        btn.setAttribute("aria-pressed", isSelected ? "true" : "false");
      });
    }

    function setMode(mode, opts) {
      var normalized = mode === "sources_only" || mode === "assisted" ? mode : "assisted";
      activeMode = normalized;
      if (!opts || opts.persist !== false) {
        persistMode(normalized);
      }
      syncModeButtons(normalized);
      if (!opts || opts.refresh !== false) {
        refreshContextUsage();
      }
    }

    root.querySelectorAll(".lb-mode-btn").forEach(function (btn) {
      btn.addEventListener("click", function () {
        setMode(btn.dataset.mode || "sources_only", { persist: true, refresh: true });
      });
    });

    // Apply restored localStorage mode (or server default) to buttons immediately.
    syncModeButtons(activeMode);

    function syncConversationUrl(convId) {
      if (!window.history || typeof window.history.replaceState !== "function") return;
      try {
        var url = new URL(window.location.href);
        if (convId) {
          url.searchParams.set("conversation", String(convId));
        } else {
          url.searchParams.delete("conversation");
        }
        window.history.replaceState(null, "", url.pathname + url.search + url.hash);
      } catch (_e) {}
    }

    function setActiveSidebarConversation(convId) {
      if (!sidebarChatListEl) return;
      sidebarChatListEl.querySelectorAll(".lb-sidebar-chat-item").forEach(function (item) {
        var isAct = convId !== null && Number(item.dataset.conversationId) === convId;
        item.classList.toggle("is-active", isAct);
        var btn = item.querySelector(".lb-sidebar-chat-btn");
        if (btn) {
          btn.setAttribute("aria-current", isAct ? "true" : "false");
        }
      });
    }

    function fetchActiveRuns() {
      if (typeof window.lbRefreshActiveRuns === "function") {
        return window.lbRefreshActiveRuns();
      }
      return fetch("/api/runs/active")
        .then(function (res) {
          return res.ok ? res.json() : { conversation_ids: [], project_ids: [] };
        })
        .catch(function () {
          return { conversation_ids: [], project_ids: [] };
        });
    }

    function loadConversationMessages(convId) {
      return Promise.all([
        fetch("/api/conversations/" + encodeURIComponent(convId) + "/messages").then(function (res) {
          return res.ok ? res.json() : [];
        }),
        fetch(
          "/api/conversations/" +
            encodeURIComponent(convId) +
            "/context?mode=" +
            encodeURIComponent(activeMode) +
            "&include_notes=" +
            (notesToggleEl && notesToggleEl.checked ? "true" : "false")
        ).then(function (res) {
          return res.ok ? res.json() : null;
        })
      ]).then(function (results) {
        if (activeConversationId !== convId) return null;
        var msgs = results[0] || [];
        var ctxData = results[1];
        if (ctxData) {
          renderContextUsage(ctxData);
        }
        renderThread(msgs);
        return msgs;
      });
    }

    function selectConversation(convId) {
      if (isStreaming) {
        // Detach only the client SSE reader; background generation keeps running on server.
        detachActiveStream();
      }
      cancelContextThrottle();
      streamingTokensFloat = 0;
      activeConversationId = convId;
      activeCompactedUpToId = null;
      root.dataset.conversationId = convId ? String(convId) : "";
      root.dataset.compactedUpTo = "";
      activeMode = readStoredMode() || serverDefaultMode;
      syncModeButtons(activeMode);
      setActiveSidebarConversation(convId);
      syncConversationUrl(convId);
      if (!convId) {
        renderThread([]);
        refreshContextUsage();
        fetchActiveRuns();
        return;
      }
      Promise.all([loadConversationMessages(convId), fetchActiveRuns()]).then(function (results) {
        if (activeConversationId !== convId) return;
        var activeData = results[1] || {};
        var activeConvs = Array.isArray(activeData.conversation_ids)
          ? activeData.conversation_ids
          : [];
        if (activeConvs.indexOf(convId) !== -1) {
          attachToConversationStream(convId);
        }
      });
    }

    function deleteConversation(convId, title) {
      if (!convId) return;
      var deletingId = Number(convId);
      var confirmPromise =
        typeof window.lbConfirm === "function"
          ? window.lbConfirm({
              title: window._("chat.delete_conversation"),
              message: window._("chat.delete_confirm"),
              targetName: title || "",
              confirmLabel: window._("chat.delete_conversation")
            })
          : Promise.resolve(window.confirm(window._("chat.delete_confirm")));
      confirmPromise.then(function (confirmed) {
        if (!confirmed) return;
        if (activeConversationId === deletingId && isStreaming) {
          detachActiveStream();
        }
        fetch("/api/conversations/" + encodeURIComponent(deletingId), {
          method: "DELETE",
          headers: { "X-CSRF-Token": window._csrfToken() }
        }).then(function (res) {
          if (!res.ok) return;
          if (sidebarChatListEl) {
            var item = sidebarChatListEl.querySelector(
              '.lb-sidebar-chat-item[data-conversation-id="' + deletingId + '"]'
            );
            if (item) item.remove();
            if (activeConversationId === deletingId) {
              var nextItem = sidebarChatListEl.querySelector(".lb-sidebar-chat-item");
              if (nextItem) {
                selectConversation(Number(nextItem.dataset.conversationId));
              } else {
                selectConversation(null);
              }
            }
          } else if (activeConversationId === deletingId) {
            selectConversation(null);
          }
          fetchActiveRuns();
        });
      });
    }

    function bindSidebarChatItem(item) {
      var cid = Number(item.dataset.conversationId);
      var chatBtn = item.querySelector(".lb-sidebar-chat-btn");
      var delBtn = item.querySelector(".lb-sidebar-chat-delete");
      if (chatBtn) {
        chatBtn.addEventListener("click", function () {
          selectConversation(cid);
        });
      }
      if (delBtn) {
        delBtn.addEventListener("click", function (ev) {
          ev.preventDefault();
          ev.stopPropagation();
          deleteConversation(cid, delBtn.dataset.conversationTitle || (chatBtn ? chatBtn.title : ""));
        });
      }
    }

    function upsertSidebarConversation(convId, title) {
      if (!sidebarChatListEl) return;
      var cid = Number(convId);
      var existing = sidebarChatListEl.querySelector(
        '.lb-sidebar-chat-item[data-conversation-id="' + cid + '"]'
      );
      if (existing) {
        var existingBtn = existing.querySelector(".lb-sidebar-chat-btn");
        var existingLabel = existing.querySelector(".lb-nav-label-truncate");
        var existingDel = existing.querySelector(".lb-sidebar-chat-delete");
        if (existingLabel) existingLabel.textContent = title;
        if (existingBtn) existingBtn.title = title;
        if (existingDel) existingDel.dataset.conversationTitle = title;
        setActiveSidebarConversation(cid);
        return;
      }

      var li = document.createElement("li");
      li.className = "lb-sidebar-chat-item is-active";
      li.dataset.conversationId = String(cid);

      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = "lb-sidebar-chat-btn";
      btn.dataset.conversationId = String(cid);
      btn.setAttribute("aria-current", "true");
      btn.title = title;

      var dot = document.createElement("span");
      dot.className = "lb-activity-dot lb-chat-activity-dot";
      dot.setAttribute("aria-hidden", "true");
      dot.title = window._("chat.generating_indicator");
      btn.appendChild(dot);

      var span = document.createElement("span");
      span.className = "lb-nav-label-truncate";
      span.textContent = title;
      btn.appendChild(span);

      var delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "lb-sidebar-chat-delete";
      delBtn.dataset.conversationId = String(cid);
      delBtn.dataset.conversationTitle = title;
      delBtn.setAttribute("aria-label", window._("chat.delete_conversation"));
      delBtn.title = window._("chat.delete_conversation");
      delBtn.appendChild(createTrashSvg());

      li.appendChild(btn);
      li.appendChild(delBtn);
      bindSidebarChatItem(li);

      sidebarChatListEl.insertBefore(li, sidebarChatListEl.firstChild);
      setActiveSidebarConversation(cid);
    }

    if (sidebarChatListEl) {
      sidebarChatListEl.querySelectorAll(".lb-sidebar-chat-item").forEach(bindSidebarChatItem);
    }

    if (sidebarNewChatBtn) {
      sidebarNewChatBtn.addEventListener("click", function () {
        selectConversation(null);
        if (inputEl) inputEl.focus();
      });
    }

    async function consumeSseStream(res, assistantState, assistantNodes, streamToken, opts) {
      var isReconnect = Boolean(opts && opts.reconnect);
      var targetConvId = opts && opts.conversationId ? Number(opts.conversationId) : activeConversationId;
      var startedAt = Date.now();
      var reasoningFinished = false;
      var reasoningStarted = false;
      var hasInlineThink = false;
      var pendingRevealBuffer = "";
      var revealedRawContent = "";
      var committedAnswerOffset = 0;
      var committedAnswerPrefix = "";
      var lastActiveMarkdown = "";
      var activeBlockEl = null;
      var streamRafId = null;
      var lastRevealTs = 0;
      var finalFlushed = false;
      var timerHandle = window.setInterval(function () {
        if (streamToken !== streamGenerationToken) return;
        var elapsed = Date.now() - startedAt;
        var label = formatSeconds(elapsed);
        if (assistantNodes.thinkingNodes && !assistantNodes.thinkingNodes.el.hidden) {
          assistantNodes.thinkingNodes.timerEl.textContent = label;
        }
        if (
          assistantNodes.reasoningNodes &&
          !assistantNodes.reasoningNodes.el.hidden &&
          !reasoningFinished
        ) {
          assistantNodes.reasoningNodes.metaEl.textContent = label;
          assistantNodes.reasoningNodes.metaEl.hidden = false;
        }
      }, 200);

      function cancelStreamReveal() {
        if (streamRafId !== null) {
          if (typeof window.cancelAnimationFrame === "function") {
            window.cancelAnimationFrame(streamRafId);
          } else {
            window.clearTimeout(streamRafId);
          }
          streamRafId = null;
        }
      }

      function ensureActiveBlockEl() {
        if (!activeBlockEl) {
          activeBlockEl = document.createElement("div");
          activeBlockEl.className = "lb-stream-active";
          assistantNodes.body.appendChild(activeBlockEl);
        }
        return activeBlockEl;
      }

      function collapseOldFadeSpans(container) {
        if (!container) return;
        var spans = container.querySelectorAll(":scope > .lb-stream-fade");
        if (spans.length <= STREAM_MAX_FADE_SPANS) return;
        var count = Math.min(STREAM_COLLAPSE_SPAN_BATCH, spans.length);
        var merged = "";
        var first = spans[0];
        for (var k = 0; k < count; k++) {
          merged += spans[k].textContent || "";
          if (k > 0) {
            spans[k].remove();
          }
        }
        if (first.previousSibling && first.previousSibling.nodeType === 3) {
          first.previousSibling.appendData(merged);
          first.remove();
        } else {
          first.replaceWith(document.createTextNode(merged));
        }
      }

      function findAppendableLeaf(container) {
        if (!container) return null;
        var last = container.lastElementChild;
        if (!last) return null;
        var tag = last.tagName;
        if (tag === "P" || tag === "BLOCKQUOTE" || tag === "H3" || tag === "H4" || tag === "H5" || tag === "H6") {
          return last;
        }
        if ((tag === "UL" || tag === "OL") && last.lastElementChild && last.lastElementChild.tagName === "LI") {
          return last.lastElementChild;
        }
        return null;
      }

      function renderStreamingAnswer(rawAnswerText, addedDelta) {
        var answerText = String(rawAnswerText || "").replace(/\r\n/g, "\n");
        if (!answerText) {
          if (activeBlockEl) {
            activeBlockEl.textContent = "";
          }
          lastActiveMarkdown = "";
          return;
        }

        if (
          committedAnswerOffset > 0 &&
          answerText.slice(0, committedAnswerOffset) !== committedAnswerPrefix
        ) {
          assistantNodes.body.textContent = "";
          committedAnswerOffset = 0;
          committedAnswerPrefix = "";
          activeBlockEl = null;
          lastActiveMarkdown = "";
        }

        var activeEl = ensureActiveBlockEl();
        var nextCommitEnd = findCommittedMarkdownEnd(answerText, committedAnswerOffset);
        if (nextCommitEnd > committedAnswerOffset) {
          var committedSlice = answerText.slice(committedAnswerOffset, nextCommitEnd);
          var tmp = document.createElement("div");
          tmp.innerHTML = renderMarkdown(committedSlice, [], true);
          var animateCommitted = !lastActiveMarkdown;
          while (tmp.firstChild) {
            var node = tmp.firstChild;
            if (animateCommitted && node.nodeType === 1) {
              node.classList.add("lb-stream-fade");
            }
            assistantNodes.body.insertBefore(node, activeEl);
          }
          committedAnswerOffset = nextCommitEnd;
          committedAnswerPrefix = answerText.slice(0, nextCommitEnd);
          activeEl.textContent = "";
          lastActiveMarkdown = "";
        }

        var trailing = answerText.slice(committedAnswerOffset);
        if (!trailing) {
          activeEl.textContent = "";
          lastActiveMarkdown = "";
          return;
        }

        if (
          lastActiveMarkdown &&
          addedDelta &&
          trailing === lastActiveMarkdown + addedDelta &&
          trailing.indexOf("```") === -1 &&
          !hasMarkdownSyntaxChar(addedDelta)
        ) {
          var leaf = findAppendableLeaf(activeEl);
          if (leaf) {
            var fadeSpan = document.createElement("span");
            fadeSpan.className = "lb-stream-fade";
            fadeSpan.textContent = addedDelta;
            leaf.appendChild(fadeSpan);
            collapseOldFadeSpans(leaf);
            lastActiveMarkdown = trailing;
            return;
          }
        }

        var prevChildCount = activeEl.children.length;
        activeEl.innerHTML = renderMarkdown(trailing, [], true);
        if (
          activeEl.lastElementChild &&
          (prevChildCount === 0 || activeEl.children.length > prevChildCount)
        ) {
          activeEl.lastElementChild.classList.add("lb-stream-fade");
        }
        lastActiveMarkdown = trailing;
      }

      function stepStreamReveal(nowTs) {
        streamRafId = null;
        if (streamToken !== streamGenerationToken) return;
        if (!pendingRevealBuffer) return;

        var ts = typeof nowTs === "number" ? nowTs : Date.now();
        var dt = lastRevealTs ? Math.max(8, Math.min(64, ts - lastRevealTs)) : 16.67;
        lastRevealTs = ts;

        var take = computeAdaptiveDrainChars(pendingRevealBuffer.length, dt);
        if (take < pendingRevealBuffer.length) {
          var code = pendingRevealBuffer.charCodeAt(take - 1);
          if (code >= 0xd800 && code <= 0xdbff) {
            take += 1;
          }
        }
        var slice = pendingRevealBuffer.slice(0, take);
        pendingRevealBuffer = pendingRevealBuffer.slice(take);
        revealedRawContent += slice;

        var answerText = revealedRawContent;
        var addedForAnswer = slice;
        if (hasInlineThink) {
          var parsed = extractThinkTags(revealedRawContent);
          if (parsed.reasoning && assistantNodes.reasoningNodes) {
            revealReasoningSelector();
            var merged = assistantState.reasoning
              ? assistantState.reasoning + "\n" + parsed.reasoning
              : parsed.reasoning;
            assistantNodes.reasoningNodes.el.hidden = false;
            assistantNodes.reasoningNodes.setReasoningText(merged);
          }
          answerText = parsed.answer;
          addedForAnswer = "";
        }

        renderStreamingAnswer(answerText, addedForAnswer);
        scheduleAutoScroll();

        if (pendingRevealBuffer.length > 0) {
          scheduleStreamReveal();
        }
      }

      function scheduleStreamReveal() {
        if (streamRafId !== null || !pendingRevealBuffer) return;
        var raf =
          typeof window.requestAnimationFrame === "function"
            ? window.requestAnimationFrame
            : function (cb) { return window.setTimeout(cb, 16); };
        streamRafId = raf(stepStreamReveal);
      }

      function flushFinalMarkdown(citationsList) {
        cancelStreamReveal();
        pendingRevealBuffer = "";
        revealedRawContent = assistantState.content;
        committedAnswerOffset = 0;
        committedAnswerPrefix = "";
        lastActiveMarkdown = "";
        activeBlockEl = null;
        finalFlushed = true;

        var answerText = assistantState.content;
        if (hasInlineThink) {
          var parsed = extractThinkTags(assistantState.content);
          if (parsed.reasoning && assistantNodes.reasoningNodes) {
            revealReasoningSelector();
            var merged = assistantState.reasoning
              ? assistantState.reasoning + "\n" + parsed.reasoning
              : parsed.reasoning;
            assistantNodes.reasoningNodes.el.hidden = false;
            assistantNodes.reasoningNodes.setReasoningText(merged);
            assistantNodes.reasoningNodes.el.classList.remove("is-thinking");
            assistantNodes.reasoningNodes.labelEl.textContent = window._("chat.reasoning.title");
            if (!assistantNodes.reasoningNodes.wasUserToggled()) {
              assistantNodes.reasoningNodes.setOpen(false);
            }
          }
          answerText = parsed.answer;
        }
        assistantNodes.body.innerHTML = renderMarkdown(
          answerText,
          citationsList || [],
          false
        );
        bindCitationClicks(assistantNodes.body);
        scheduleAutoScroll();
      }

      function stopThinkingPhase(finalizing) {
        if (assistantNodes.thinkingNodes) {
          assistantNodes.thinkingNodes.el.hidden = true;
        }
        if (assistantNodes.reasoningNodes && !reasoningFinished && assistantState.reasoning) {
          reasoningFinished = true;
          var elapsed = Date.now() - startedAt;
          assistantNodes.reasoningNodes.el.classList.remove("is-thinking");
          assistantNodes.reasoningNodes.labelEl.textContent = window._("chat.reasoning.title");
          assistantNodes.reasoningNodes.metaEl.textContent = formatSeconds(elapsed);
          assistantNodes.reasoningNodes.metaEl.hidden = false;
          if (!assistantNodes.reasoningNodes.wasUserToggled()) {
            assistantNodes.reasoningNodes.setOpen(false);
          }
        }
        if (finalizing && timerHandle) {
          window.clearInterval(timerHandle);
          timerHandle = null;
        }
      }

      try {
        var headerConvId = res.headers ? res.headers.get("X-Conversation-Id") : null;
        if (headerConvId && !Number.isNaN(Number(headerConvId))) {
          targetConvId = Number(headerConvId);
          if (streamToken === streamGenerationToken) {
            activeConversationId = targetConvId;
            root.dataset.conversationId = String(targetConvId);
            syncConversationUrl(targetConvId);
            setConversationGenerating(targetConvId, true);
          }
        }

        var reader = res.body.getReader();
        var decoder = new TextDecoder("utf-8");
        var pending = "";

        while (true) {
          var chunk = await reader.read();
          if (streamToken !== streamGenerationToken) break;
          if (chunk.done) break;
          pending += decoder.decode(chunk.value, { stream: true });

          var frames = pending.split("\n\n");
          pending = frames.pop() || "";

          for (var i = 0; i < frames.length; i++) {
            if (streamToken !== streamGenerationToken) break;
            var frame = frames[i];
            if (!frame.trim()) continue;
            var evName = "message";
            var dataLines = [];
            frame.split("\n").forEach(function (ln) {
              if (ln.indexOf("event:") === 0) {
                evName = ln.slice(6).trim();
              } else if (ln.indexOf("data:") === 0) {
                dataLines.push(ln.slice(5).trim());
              }
            });
            if (!dataLines.length) continue;
            var evData = JSON.parse(dataLines.join("\n"));

            if (evName === "status") {
              if (evData.detail) {
                setStatus(evData.detail, evData.status === "compacted" ? "ok" : "");
              }
              if (evData.status === "compacted" && evData.compacted_up_to_message_id) {
                activeCompactedUpToId = Number(evData.compacted_up_to_message_id);
                root.dataset.compactedUpTo = String(activeCompactedUpToId);
                insertCompactionDividerAfter(activeCompactedUpToId);
              }
            } else if (evName === "reasoning") {
              var rDelta = evData.delta || "";
              revealReasoningSelector();
              assistantState.reasoning += rDelta;
              streamingTokensFloat += estimateTokensFloat(rDelta);
              scheduleContextUsageUpdate();
              if (assistantNodes.thinkingNodes) {
                assistantNodes.thinkingNodes.el.hidden = true;
              }
              if (assistantNodes.reasoningNodes) {
                if (!reasoningStarted) {
                  reasoningStarted = true;
                  assistantNodes.reasoningNodes.el.hidden = false;
                  assistantNodes.reasoningNodes.el.classList.add("is-thinking");
                  assistantNodes.reasoningNodes.labelEl.textContent = window._("chat.thinking");
                }
                assistantNodes.reasoningNodes.appendReasoning(rDelta);
              }
              scheduleAutoScroll();
            } else if (evName === "token") {
              var tDelta = evData.delta || "";
              stopThinkingPhase(false);
              assistantState.content += tDelta;
              pendingRevealBuffer += tDelta.replace(/\r\n/g, "\n");
              finalFlushed = false;
              if (!hasInlineThink && tDelta.indexOf("<") !== -1) {
                if (assistantState.content.toLowerCase().indexOf("<think>") !== -1) {
                  hasInlineThink = true;
                }
              }
              streamingTokensFloat += estimateTokensFloat(tDelta);
              scheduleContextUsageUpdate();
              scheduleStreamReveal();
            } else if (evName === "citations") {
              stopThinkingPhase(true);
              assistantState.id = evData.message_id || null;
              assistantState.citations = evData.citations || [];
              assistantState.sources = evData.sources || [];
              assistantNodes.el.dataset.messageId = assistantState.id
                ? String(assistantState.id)
                : "";
              flushFinalMarkdown(assistantState.citations);
              renderUsedSources(assistantNodes.footer, assistantState.sources);
              assistantNodes.warnBadge.hidden = !Boolean(evData.has_invalid);
              attachSaveAnswerButton(assistantNodes.actionsWrap, assistantState);
            } else if (evName === "done") {
              stopThinkingPhase(true);
              cancelContextThrottle();
              streamingTokensFloat = 0;
              sendingAttachmentsTokens = 0;
              if (!finalFlushed || pendingRevealBuffer.length > 0) {
                flushFinalMarkdown(assistantState.citations);
              }
              if (evData.idle && isReconnect) {
                assistantNodes.el.remove();
                if (targetConvId) {
                  setConversationGenerating(targetConvId, false);
                  loadConversationMessages(targetConvId);
                }
                setStatus("", "");
                setStreamingState(false);
                return;
              }
              if (evData.empty) {
                assistantNodes.el.remove();
              }
              if (evData.conversation_id) {
                activeConversationId = Number(evData.conversation_id);
                targetConvId = activeConversationId;
                root.dataset.conversationId = String(activeConversationId);
                if (evData.conversation_title) {
                  upsertSidebarConversation(activeConversationId, evData.conversation_title);
                }
                syncConversationUrl(activeConversationId);
                setConversationGenerating(activeConversationId, false);
              }
              var doneTelemetry =
                evData.telemetry ||
                (evData.provenance && typeof evData.provenance === "object"
                  ? evData.provenance.telemetry
                  : null);
              if (doneTelemetry && assistantNodes.telemetryEl) {
                renderTelemetryFooter(assistantNodes.telemetryEl, doneTelemetry);
              }
              if (evData.context_usage) {
                renderContextUsage(evData.context_usage);
              } else {
                renderEffectiveContextUsage();
              }
              setStatus(evData.stopped ? window._("chat.stopped") : "", "");
              setStreamingState(false);
              scheduleAutoScroll();
            } else if (evName === "error") {
              stopThinkingPhase(true);
              cancelStreamReveal();
              cancelContextThrottle();
              streamingTokensFloat = 0;
              sendingAttachmentsTokens = 0;
              if (assistantState.content) {
                flushFinalMarkdown(assistantState.citations);
              } else {
                assistantNodes.el.remove();
              }
              if (targetConvId) {
                setConversationGenerating(targetConvId, false);
              }
              renderEffectiveContextUsage();
              setStatus(evData.detail || window._("chat.error.provider_failed"), "error");
              setStreamingState(false);
            }
          }
        }
      } catch (err) {
        if (err && err.name === "AbortError") {
          return;
        }
        if (streamToken === streamGenerationToken) {
          stopThinkingPhase(true);
          cancelStreamReveal();
          cancelContextThrottle();
          streamingTokensFloat = 0;
          sendingAttachmentsTokens = 0;
          if (assistantState.content) {
            flushFinalMarkdown(assistantState.citations);
          } else {
            assistantNodes.el.remove();
          }
          renderEffectiveContextUsage();
          setStatus(window._("chat.error.provider_failed"), "error");
        }
      } finally {
        cancelStreamReveal();
        if (timerHandle) {
          window.clearInterval(timerHandle);
          timerHandle = null;
        }
        if (streamToken === streamGenerationToken) {
          cancelContextThrottle();
          streamingTokensFloat = 0;
          sendingAttachmentsTokens = 0;
          activeStreamAbort = null;
          setStreamingState(false);
          renderEffectiveContextUsage();
          if (inputEl) {
            inputEl.focus();
          }
          fetchActiveRuns();
        }
      }
    }

    async function attachToConversationStream(convId) {
      if (!convId || isStreaming) return;
      var myToken = ++streamGenerationToken;
      activeStreamAbort = typeof AbortController === "function" ? new AbortController() : null;
      isAutoScrollPinned = true;
      streamingTokensFloat = 0;
      setStreamingState(true);
      setConversationGenerating(convId, true);
      setStatus("", "");
      if (emptyEl) emptyEl.hidden = true;

      var assistantState = {
        id: null,
        role: "assistant",
        content: "",
        reasoning: "",
        mode: activeMode,
        citations: [],
        sources: []
      };
      var assistantNodes = createMessageElement(assistantState, { provisional: true, animate: false });
      threadEl.appendChild(assistantNodes.el);
      scrollToBottom({ force: true, smooth: false });

      try {
        var fetchOpts = { method: "GET" };
        if (activeStreamAbort) fetchOpts.signal = activeStreamAbort.signal;
        var res = await fetch(
          "/api/conversations/" + encodeURIComponent(convId) + "/stream",
          fetchOpts
        );
        if (myToken !== streamGenerationToken) return;
        if (!res.ok || !res.body) {
          assistantNodes.el.remove();
          setStreamingState(false);
          setConversationGenerating(convId, false);
          return;
        }
        await consumeSseStream(res, assistantState, assistantNodes, myToken, {
          reconnect: true,
          conversationId: convId
        });
      } catch (err) {
        if (err && err.name === "AbortError") return;
        if (myToken === streamGenerationToken) {
          assistantNodes.el.remove();
          setStreamingState(false);
          setConversationGenerating(convId, false);
        }
      }
    }

    function renderPendingAttachments() {
      if (!pendingAttachmentsEl) return;
      pendingAttachmentsEl.textContent = "";
      if (!pendingAttachments.length) {
        pendingAttachmentsEl.hidden = true;
        return;
      }
      pendingAttachmentsEl.hidden = false;
      pendingAttachments.forEach(function (att) {
        var chip = document.createElement("span");
        chip.className = "lb-attachment-chip";
        chip.dataset.attachmentId = String(att.id);

        var nameEl = document.createElement("span");
        nameEl.className = "lb-attachment-chip-name";
        nameEl.textContent = att.filename;
        nameEl.title = att.filename;
        chip.appendChild(nameEl);

        var metaEl = document.createElement("span");
        metaEl.className = "lb-attachment-chip-meta";
        metaEl.textContent =
          "(~" +
          formatCompactTokens(att.token_estimate) +
          " " +
          window._("chat.context.tokens_unit") +
          ")";
        chip.appendChild(metaEl);

        var removeBtn = document.createElement("button");
        removeBtn.type = "button";
        removeBtn.className = "lb-attachment-chip-remove";
        removeBtn.setAttribute("aria-label", window._("chat.attachments.remove"));
        removeBtn.title = window._("chat.attachments.remove");
        removeBtn.textContent = window._("ui.close_symbol");
        removeBtn.addEventListener("click", function () {
          removePendingAttachment(att.id);
        });
        chip.appendChild(removeBtn);

        pendingAttachmentsEl.appendChild(chip);
      });
    }

    function removePendingAttachment(attachmentId) {
      var targetId = Number(attachmentId);
      pendingAttachments = pendingAttachments.filter(function (a) {
        return Number(a.id) !== targetId;
      });
      renderPendingAttachments();
      renderEffectiveContextUsage();
      fetch("/api/chat-attachments/" + encodeURIComponent(targetId), {
        method: "DELETE",
        headers: { "X-CSRF-Token": window._csrfToken() }
      }).catch(function () {});
    }

    async function uploadAttachmentFile(file) {
      if (!file || isStreaming) return;
      inFlightAttachmentUploads += 1;
      setStatus(window._("chat.attachments.uploading"), "");
      var formData = new FormData();
      formData.append("file", file, file.name);
      try {
        var res = await fetch(
          "/api/projects/" + encodeURIComponent(projectId) + "/chat-attachments",
          {
            method: "POST",
            headers: { "X-CSRF-Token": window._csrfToken() },
            body: formData
          }
        );
        var data = await res.json().catch(function () {
          return {};
        });
        if (!res.ok || !data || !data.id) {
          setStatus(
            (data && data.detail) || window._("chat.attachments.error.upload"),
            "error"
          );
          return;
        }
        pendingAttachments.push({
          id: Number(data.id),
          filename: data.filename || file.name,
          token_estimate: Number(data.token_estimate) || 0,
          char_count: Number(data.char_count) || 0
        });
        renderPendingAttachments();
        renderEffectiveContextUsage();
        if (inFlightAttachmentUploads <= 1) {
          setStatus("", "");
        }
      } catch (_err) {
        setStatus(window._("chat.attachments.error.upload"), "error");
      } finally {
        inFlightAttachmentUploads = Math.max(0, inFlightAttachmentUploads - 1);
      }
    }

    function uploadAttachmentFiles(fileList) {
      if (!fileList || !fileList.length) return;
      for (var i = 0; i < fileList.length; i++) {
        uploadAttachmentFile(fileList[i]);
      }
    }

    if (attachBtn && attachInput) {
      attachBtn.addEventListener("click", function () {
        if (isStreaming) return;
        attachInput.click();
      });
      attachInput.addEventListener("change", function () {
        if (attachInput.files && attachInput.files.length) {
          uploadAttachmentFiles(attachInput.files);
          attachInput.value = "";
        }
      });
    }

    if (formEl) {
      var dragDepth = 0;
      formEl.addEventListener("dragenter", function (ev) {
        if (isStreaming) return;
        ev.preventDefault();
        dragDepth += 1;
        formEl.classList.add("is-drag-over");
      });
      formEl.addEventListener("dragover", function (ev) {
        if (isStreaming) return;
        ev.preventDefault();
      });
      formEl.addEventListener("dragleave", function (ev) {
        ev.preventDefault();
        dragDepth = Math.max(0, dragDepth - 1);
        if (dragDepth === 0) {
          formEl.classList.remove("is-drag-over");
        }
      });
      formEl.addEventListener("drop", function (ev) {
        ev.preventDefault();
        dragDepth = 0;
        formEl.classList.remove("is-drag-over");
        if (isStreaming) return;
        if (ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files.length) {
          uploadAttachmentFiles(ev.dataTransfer.files);
        }
      });
    }

    async function sendChatMessage(text) {
      if (isStreaming || !text.trim()) return;
      var myToken = ++streamGenerationToken;
      activeStreamAbort = typeof AbortController === "function" ? new AbortController() : null;
      isAutoScrollPinned = true;
      draftTokensEstimate = 0;
      var sentAttachments = pendingAttachments.slice();
      var attachmentIds = sentAttachments.map(function (a) {
        return a.id;
      });
      sendingAttachmentsTokens = pendingAttachmentsTokens();
      pendingAttachments = [];
      renderPendingAttachments();
      streamingTokensFloat = estimateTokensFloat(text) + 8;
      setStreamingState(true);
      renderEffectiveContextUsage();
      setStatus("", "");

      if (emptyEl) emptyEl.hidden = true;
      var userMsg = {
        role: "user",
        content: text,
        mode: activeMode,
        attachments: sentAttachments
      };
      var userNodes = createMessageElement(userMsg, { provisional: false, animate: true });
      threadEl.appendChild(userNodes.el);

      var assistantState = {
        id: null,
        role: "assistant",
        content: "",
        reasoning: "",
        mode: activeMode,
        citations: [],
        sources: []
      };
      var assistantNodes = createMessageElement(assistantState, { provisional: true, animate: true });
      threadEl.appendChild(assistantNodes.el);
      scrollToBottom({ force: true, smooth: false });

      try {
        var reasoningEffort =
          reasoningControlEl && !reasoningControlEl.hidden && reasoningSelectEl
            ? reasoningSelectEl.value || "auto"
            : "auto";
        var payload = {
          project_id: projectId,
          conversation_id: activeConversationId,
          message: text,
          mode: activeMode,
          include_notes: Boolean(notesToggleEl && notesToggleEl.checked),
          attachment_ids: attachmentIds,
          reasoning_effort: reasoningEffort
        };
        var fetchOpts = {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-CSRF-Token": window._csrfToken()
          },
          body: JSON.stringify(payload)
        };
        if (activeStreamAbort) fetchOpts.signal = activeStreamAbort.signal;
        var res = await fetch("/api/chat", fetchOpts);
        if (myToken !== streamGenerationToken) return;

        if (!res.ok || !res.body) {
          var errData = await res.json().catch(function () {
            return {};
          });
          assistantNodes.el.remove();
          if (res.status === 409) {
            userNodes.el.remove();
          }
          if (sentAttachments.length) {
            pendingAttachments = sentAttachments.concat(pendingAttachments);
            renderPendingAttachments();
          }
          sendingAttachmentsTokens = 0;
          streamingTokensFloat = 0;
          renderEffectiveContextUsage();
          setStatus(errData.detail || window._("chat.error.provider_failed"), "error");
          setStreamingState(false);
          return;
        }

        if (activeConversationId) {
          setConversationGenerating(activeConversationId, true);
        }
        await consumeSseStream(res, assistantState, assistantNodes, myToken, {
          reconnect: false,
          conversationId: activeConversationId
        });
      } catch (err) {
        if (err && err.name === "AbortError") return;
        if (myToken === streamGenerationToken) {
          assistantNodes.el.remove();
          if (sentAttachments.length) {
            pendingAttachments = sentAttachments.concat(pendingAttachments);
            renderPendingAttachments();
          }
          sendingAttachmentsTokens = 0;
          streamingTokensFloat = 0;
          renderEffectiveContextUsage();
          setStatus(window._("chat.error.provider_failed"), "error");
          setStreamingState(false);
        }
      }
    }

    if (stopBtn) {
      stopBtn.addEventListener("click", function () {
        if (!isStreaming || !activeConversationId) return;
        stopBtn.disabled = true;
        setStatus(window._("chat.stopping"), "");
        fetch("/api/conversations/" + encodeURIComponent(activeConversationId) + "/stop", {
          method: "POST",
          headers: { "X-CSRF-Token": window._csrfToken() }
        })
          .then(function () {
            fetchActiveRuns();
          })
          .catch(function () {
            if (isStreaming) stopBtn.disabled = false;
          });
      });
    }

    function autoResizeComposerInput() {
      if (!inputEl) return;
      inputEl.style.height = "auto";
      if (!inputEl.value) {
        inputEl.style.height = "";
        return;
      }
      var nextHeight = Math.min(inputEl.scrollHeight, COMPOSER_MAX_HEIGHT_PX);
      inputEl.style.height = nextHeight + "px";
    }

    if (formEl && inputEl) {
      autoResizeComposerInput();
      inputEl.addEventListener("input", function () {
        autoResizeComposerInput();
        draftTokensEstimate = estimateTokensClient(inputEl.value);
        renderEffectiveContextUsage();
      });
      formEl.addEventListener("submit", function (ev) {
        ev.preventDefault();
        if (isStreaming) return;
        var val = inputEl.value;
        if (!val.trim()) return;
        inputEl.value = "";
        autoResizeComposerInput();
        draftTokensEstimate = 0;
        sendChatMessage(val);
      });
      inputEl.addEventListener("keydown", function (ev) {
        if (ev.key === "Enter" && !ev.shiftKey) {
          ev.preventDefault();
          if (isStreaming) return;
          var val = inputEl.value;
          if (!val.trim()) return;
          inputEl.value = "";
          autoResizeComposerInput();
          draftTokensEstimate = 0;
          sendChatMessage(val);
        }
      });
    }

    renderThread(initialMessages);
    if (currentContextUsage) {
      renderContextUsage(currentContextUsage);
    } else {
      refreshContextUsage();
    }
    fetchActiveRuns().then(function (data) {
      var activeConvs = data && Array.isArray(data.conversation_ids) ? data.conversation_ids : [];
      if (activeConversationId && activeConvs.indexOf(activeConversationId) !== -1) {
        attachToConversationStream(activeConversationId);
      }
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initChatWorkspace);
  } else {
    initChatWorkspace();
  }
})();
