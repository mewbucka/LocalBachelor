/* LocalBachelor — Grounded & Assisted Streaming Chat UI (roadmap 5.4, 5.5).
   Dependency-free vanilla JS (no Node build). Renders safe Markdown, streams
   SSE events (reasoning -> token -> citations -> done | error), supports both
   reasoning_content and <think>...</think> blocks inside a smooth collapsible
   accordion, re-renders provisional [S<n>]/[W<n>] markers into clickable
   validated pills or flagged invalid badges, and links directly to the
   right-pane document chunk viewer. */

(function () {
  "use strict";

  var MARKER_GROUP_RE = /\[([SW]\d+(?:\s*[,;]\s*[SW]\d+)*)\]/g;
  var SINGLE_MARKER_RE = /[SW]\d+/g;
  var THINK_BLOCK_RE = /<think>([\s\S]*?)(?:<\/think>|$)/gi;

  function prefersReducedMotion() {
    return Boolean(
      window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches
    );
  }

  function escapeHtml(text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function extractThinkTags(rawText) {
    var text = String(rawText || "");
    if (text.toLowerCase().indexOf("<think>") === -1) {
      return { reasoning: "", answer: text };
    }
    var parts = [];
    var answer = text.replace(THINK_BLOCK_RE, function (_m, inner) {
      if (inner && inner.trim()) parts.push(inner.trim());
      return "";
    });
    return {
      reasoning: parts.join("\n\n").trim(),
      answer: answer.replace(/^\s+/, "")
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

  function renderInline(raw, citMap, provisional) {
    // 1. Escape HTML first so user/LLM text can never inject tags or scripts.
    var s = escapeHtml(raw);
    // 2. Inline code spans (preserve verbatim, do not parse citations inside code).
    var codeSlots = [];
    s = s.replace(/`([^`\n]+)`/g, function (_m, inner) {
      var idx = codeSlots.length;
      codeSlots.push("<code>" + inner + "</code>");
      return "\u0000CODE" + idx + "\u0000";
    });
    // 3. Bold & italic.
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    // 4. Citation markers [S1], [S1, S2], [W1].
    s = s.replace(MARKER_GROUP_RE, function (_m, inner) {
      var found = inner.match(SINGLE_MARKER_RE) || [];
      return found
        .map(function (mk) {
          return buildCitationPillHtml(mk, citMap, provisional);
        })
        .join(" ");
    });
    // 5. Restore inline code spans.
    s = s.replace(/\u0000CODE(\d+)\u0000/g, function (_m, idx) {
      return codeSlots[Number(idx)] || "";
    });
    return s;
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
      if (line.trim().indexOf("```") === 0) {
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
      if (!line.trim()) {
        flushPara();
        closeList();
        continue;
      }
      var headingMatch = line.match(/^(#{1,4})\s+(.*)$/);
      if (headingMatch) {
        flushPara();
        closeList();
        var lvl = Math.min(headingMatch[1].length + 2, 6);
        html.push(
          "<h" + lvl + ">" + renderInline(headingMatch[2], citMap, provisional) + "</h" + lvl + ">"
        );
        continue;
      }
      var quoteMatch = line.match(/^>\s?(.*)$/);
      if (quoteMatch) {
        flushPara();
        closeList();
        html.push("<blockquote>" + renderInline(quoteMatch[1], citMap, provisional) + "</blockquote>");
        continue;
      }
      var ulMatch = line.match(/^\s*[-*•]\s+(.*)$/);
      if (ulMatch) {
        flushPara();
        if (listTag !== "ul") {
          closeList();
          listTag = "ul";
          html.push("<ul>");
        }
        html.push("<li>" + renderInline(ulMatch[1], citMap, provisional) + "</li>");
        continue;
      }
      var olMatch = line.match(/^\s*\d+\.\s+(.*)$/);
      if (olMatch) {
        flushPara();
        if (listTag !== "ol") {
          closeList();
          listTag = "ol";
          html.push("<ol>");
        }
        html.push("<li>" + renderInline(olMatch[1], citMap, provisional) + "</li>");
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

  function initChatWorkspace() {
    var root = document.getElementById("lb-chat-workspace");
    if (!root) return;

    var projectId = Number(root.dataset.projectId);
    var activeConversationId = root.dataset.conversationId
      ? Number(root.dataset.conversationId)
      : null;
    var activeMode = "sources_only";

    var scrollEl = document.getElementById("lb-chat-scroll") || document.getElementById("lb-chat-thread");
    var threadEl = document.getElementById("lb-chat-thread");
    var emptyEl = document.getElementById("lb-chat-empty");
    var formEl = document.getElementById("lb-chat-form");
    var inputEl = document.getElementById("lb-chat-input");
    var sendBtn = document.getElementById("lb-chat-send");
    var statusEl = document.getElementById("lb-chat-status");
    var convListEl = document.getElementById("lb-conv-list");
    var newConvBtn = document.getElementById("lb-conv-new");
    var deleteConvBtn = document.getElementById("lb-conv-delete");
    var notesToggleEl = document.getElementById("lb-chat-include-notes");

    var initialDataNode = document.getElementById("lb-chat-initial-messages");
    var initialMessages = [];
    if (initialDataNode) {
      try {
        initialMessages = JSON.parse(initialDataNode.textContent || "[]");
      } catch (_e) {
        initialMessages = [];
      }
    }

    function isNearBottom() {
      if (!scrollEl) return true;
      var distance = scrollEl.scrollHeight - scrollEl.scrollTop - scrollEl.clientHeight;
      return distance < 120;
    }

    function scrollToBottom(opts) {
      if (!scrollEl) return;
      var force = Boolean(opts && opts.force);
      var smooth = Boolean(opts && opts.smooth) && !prefersReducedMotion();
      if (!force && !isNearBottom()) return;
      if (typeof scrollEl.scrollTo === "function") {
        scrollEl.scrollTo({
          top: scrollEl.scrollHeight,
          behavior: smooth ? "smooth" : "auto"
        });
      } else {
        scrollEl.scrollTop = scrollEl.scrollHeight;
      }
    }

    function setStatus(text, state) {
      if (!statusEl) return;
      statusEl.textContent = text || "";
      statusEl.className = "lb-settings-status" + (state ? " lb-status-" + state : "");
    }

    function updateDeleteButtonVisibility() {
      if (deleteConvBtn) {
        deleteConvBtn.hidden = !activeConversationId;
      }
    }

    function bindCitationClicks(container) {
      container.querySelectorAll(".lb-cite-valid, .lb-source-chip").forEach(function (btn) {
        btn.addEventListener("click", function () {
          var sid = btn.dataset.sourceId;
          var cid = btn.dataset.chunkId;
          var title = btn.dataset.sourceTitle || "";
          if (sid && cid && typeof window.lbOpenChunkViewer === "function") {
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
        chip.textContent = (src.marker ? "[" + src.marker + "] " : "") + (src.source_title || "");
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
      if (initialReasoning) {
        contentEl.textContent = initialReasoning;
      }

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

      return {
        el: block,
        toggle: toggle,
        labelEl: labelEl,
        metaEl: metaEl,
        contentEl: contentEl,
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
        "lb-chat-msg " +
        (msg.role === "user" ? "lb-chat-msg-user" : "lb-chat-msg-assistant") +
        (animate ? " lb-msg-enter" : "");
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

      var body = document.createElement("div");
      body.className = "lb-chat-body";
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

      // Task 5.5: "Save answer" button on persisted assistant messages (preserves citations).
      if (msg.role === "assistant" && !provisional && msg.id) {
        attachSaveAnswerButton(actionsWrap, msg);
      }

      return {
        el: article,
        body: body,
        footer: footer,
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
      scrollToBottom({ force: true, smooth: false });
    }

    function setMode(mode) {
      activeMode = mode;
      root.querySelectorAll(".lb-mode-btn").forEach(function (btn) {
        btn.setAttribute("aria-pressed", btn.dataset.mode === mode ? "true" : "false");
      });
    }

    root.querySelectorAll(".lb-mode-btn").forEach(function (btn) {
      btn.addEventListener("click", function () {
        setMode(btn.dataset.mode || "sources_only");
      });
    });

    function selectConversation(convId) {
      activeConversationId = convId;
      root.dataset.conversationId = convId ? String(convId) : "";
      updateDeleteButtonVisibility();
      if (convListEl) {
        convListEl.querySelectorAll(".lb-conv-pill").forEach(function (btn) {
          var isAct = Number(btn.dataset.conversationId) === convId;
          btn.setAttribute("aria-pressed", isAct ? "true" : "false");
        });
      }
      if (!convId) {
        renderThread([]);
        return;
      }
      fetch("/api/conversations/" + encodeURIComponent(convId) + "/messages")
        .then(function (res) {
          return res.ok ? res.json() : [];
        })
        .then(function (msgs) {
          renderThread(msgs);
        });
    }

    function appendConversationPill(convId, title) {
      if (!convListEl) return;
      var existing = convListEl.querySelector(
        '.lb-conv-pill[data-conversation-id="' + convId + '"]'
      );
      if (existing) {
        existing.textContent = title;
        existing.title = title;
        existing.setAttribute("aria-pressed", "true");
        return;
      }
      convListEl.querySelectorAll(".lb-conv-pill").forEach(function (b) {
        b.setAttribute("aria-pressed", "false");
      });
      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = "lb-conv-pill";
      btn.dataset.conversationId = String(convId);
      btn.setAttribute("aria-pressed", "true");
      btn.textContent = title;
      btn.title = title;
      btn.addEventListener("click", function () {
        selectConversation(convId);
      });
      convListEl.insertBefore(btn, convListEl.firstChild);
    }

    if (convListEl) {
      convListEl.querySelectorAll(".lb-conv-pill").forEach(function (btn) {
        btn.addEventListener("click", function () {
          selectConversation(Number(btn.dataset.conversationId));
        });
      });
    }

    if (newConvBtn) {
      newConvBtn.addEventListener("click", function () {
        selectConversation(null);
        if (inputEl) inputEl.focus();
      });
    }

    if (deleteConvBtn) {
      deleteConvBtn.addEventListener("click", function () {
        if (!activeConversationId) return;
        var deletingId = activeConversationId;
        var activePill = convListEl
          ? convListEl.querySelector('.lb-conv-pill[data-conversation-id="' + deletingId + '"]')
          : null;
        var confirmPromise =
          typeof window.lbConfirm === "function"
            ? window.lbConfirm({
                title: window._("chat.delete_conversation"),
                message: window._("chat.delete_confirm"),
                targetName: activePill ? activePill.textContent : "",
                confirmLabel: window._("chat.delete_conversation")
              })
            : Promise.resolve(window.confirm(window._("chat.delete_confirm")));
        confirmPromise.then(function (confirmed) {
          if (!confirmed) return;
          fetch("/api/conversations/" + encodeURIComponent(deletingId), {
            method: "DELETE",
            headers: { "X-CSRF-Token": window._csrfToken() }
          }).then(function (res) {
            if (!res.ok) return;
            if (convListEl) {
              var pill = convListEl.querySelector(
                '.lb-conv-pill[data-conversation-id="' + deletingId + '"]'
              );
              if (pill) pill.remove();
              var nextPill = convListEl.querySelector(".lb-conv-pill");
              if (nextPill) {
                selectConversation(Number(nextPill.dataset.conversationId));
              } else {
                selectConversation(null);
              }
            }
          });
        });
      });
    }

    async function sendChatMessage(text) {
      if (!text.trim()) return;
      if (sendBtn) sendBtn.disabled = true;
      if (inputEl) inputEl.disabled = true;
      setStatus("", "");

      if (emptyEl) emptyEl.hidden = true;
      var userMsg = { role: "user", content: text, mode: activeMode };
      threadEl.appendChild(createMessageElement(userMsg, { provisional: false, animate: true }).el);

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
      scrollToBottom({ force: true, smooth: true });

      var startedAt = Date.now();
      var reasoningFinished = false;
      var timerHandle = window.setInterval(function () {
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
        var payload = {
          project_id: projectId,
          conversation_id: activeConversationId,
          message: text,
          mode: activeMode,
          include_notes: Boolean(notesToggleEl && notesToggleEl.checked)
        };
        var res = await fetch("/api/chat", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-CSRF-Token": window._csrfToken()
          },
          body: JSON.stringify(payload)
        });

        if (!res.ok || !res.body) {
          var errData = await res.json().catch(function () {
            return {};
          });
          assistantNodes.el.remove();
          setStatus(errData.detail || window._("chat.error.provider_failed"), "error");
          return;
        }

        var reader = res.body.getReader();
        var decoder = new TextDecoder("utf-8");
        var pending = "";

        while (true) {
          var chunk = await reader.read();
          if (chunk.done) break;
          pending += decoder.decode(chunk.value, { stream: true });

          var frames = pending.split("\n\n");
          pending = frames.pop() || "";

          for (var i = 0; i < frames.length; i++) {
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

            if (evName === "reasoning") {
              assistantState.reasoning += evData.delta || "";
              if (assistantNodes.thinkingNodes) {
                assistantNodes.thinkingNodes.el.hidden = true;
              }
              if (assistantNodes.reasoningNodes) {
                assistantNodes.reasoningNodes.el.hidden = false;
                assistantNodes.reasoningNodes.el.classList.add("is-thinking");
                assistantNodes.reasoningNodes.labelEl.textContent = window._("chat.thinking");
                assistantNodes.reasoningNodes.contentEl.textContent = assistantState.reasoning;
              }
              scrollToBottom({ force: false, smooth: false });
            } else if (evName === "token") {
              stopThinkingPhase(false);
              assistantState.content += evData.delta || "";
              var parsedLive = extractThinkTags(assistantState.content);
              if (parsedLive.reasoning && assistantNodes.reasoningNodes) {
                var merged = assistantState.reasoning
                  ? assistantState.reasoning + "\n" + parsedLive.reasoning
                  : parsedLive.reasoning;
                assistantNodes.reasoningNodes.el.hidden = false;
                assistantNodes.reasoningNodes.contentEl.textContent = merged;
              }
              assistantNodes.body.innerHTML = renderMarkdown(
                parsedLive.answer,
                [],
                true
              );
              scrollToBottom({ force: false, smooth: false });
            } else if (evName === "citations") {
              stopThinkingPhase(true);
              assistantState.id = evData.message_id || null;
              assistantState.citations = evData.citations || [];
              assistantState.sources = evData.sources || [];
              assistantNodes.el.dataset.messageId = assistantState.id
                ? String(assistantState.id)
                : "";
              var parsedFinal = extractThinkTags(assistantState.content);
              if (parsedFinal.reasoning && assistantNodes.reasoningNodes) {
                var mergedFinal = assistantState.reasoning
                  ? assistantState.reasoning + "\n" + parsedFinal.reasoning
                  : parsedFinal.reasoning;
                assistantNodes.reasoningNodes.el.hidden = false;
                assistantNodes.reasoningNodes.contentEl.textContent = mergedFinal;
                assistantNodes.reasoningNodes.el.classList.remove("is-thinking");
                assistantNodes.reasoningNodes.labelEl.textContent = window._("chat.reasoning.title");
                if (!assistantNodes.reasoningNodes.wasUserToggled()) {
                  assistantNodes.reasoningNodes.setOpen(false);
                }
              }
              assistantNodes.body.innerHTML = renderMarkdown(
                parsedFinal.answer,
                assistantState.citations,
                false
              );
              bindCitationClicks(assistantNodes.body);
              renderUsedSources(assistantNodes.footer, assistantState.sources);
              assistantNodes.warnBadge.hidden = !Boolean(evData.has_invalid);
              attachSaveAnswerButton(assistantNodes.actionsWrap, assistantState);
              scrollToBottom({ force: false, smooth: true });
            } else if (evName === "done") {
              stopThinkingPhase(true);
              if (evData.conversation_id) {
                activeConversationId = Number(evData.conversation_id);
                root.dataset.conversationId = String(activeConversationId);
                updateDeleteButtonVisibility();
                appendConversationPill(
                  activeConversationId,
                  evData.conversation_title || window._("chat.untitled")
                );
              }
              setStatus("", "");
            } else if (evName === "error") {
              stopThinkingPhase(true);
              assistantNodes.el.remove();
              setStatus(evData.detail || window._("chat.error.provider_failed"), "error");
            }
          }
        }
      } catch (_err) {
        stopThinkingPhase(true);
        assistantNodes.el.remove();
        setStatus(window._("chat.error.provider_failed"), "error");
      } finally {
        if (timerHandle) {
          window.clearInterval(timerHandle);
          timerHandle = null;
        }
        if (sendBtn) sendBtn.disabled = false;
        if (inputEl) {
          inputEl.disabled = false;
          inputEl.focus();
        }
      }
    }

    if (formEl && inputEl) {
      formEl.addEventListener("submit", function (ev) {
        ev.preventDefault();
        var val = inputEl.value;
        if (!val.trim()) return;
        inputEl.value = "";
        sendChatMessage(val);
      });
      inputEl.addEventListener("keydown", function (ev) {
        if (ev.key === "Enter" && !ev.shiftKey) {
          ev.preventDefault();
          var val = inputEl.value;
          if (!val.trim()) return;
          inputEl.value = "";
          sendChatMessage(val);
        }
      });
    }

    updateDeleteButtonVisibility();
    renderThread(initialMessages);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initChatWorkspace);
  } else {
    initChatWorkspace();
  }
})();
