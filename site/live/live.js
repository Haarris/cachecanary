// Phone page for the AI Tinkerers live demo. Everything is built with textContent, never
// innerHTML, so nothing a person types can run as code.
(function () {
  "use strict";
  var $ = function (id) { return document.getElementById(id); };
  var store = {
    get: function (k) { try { return localStorage.getItem(k); } catch (e) { return null; } },
    set: function (k, v) { try { localStorage.setItem(k, v); } catch (e) {} },
  };
  var params = new URLSearchParams(location.search);
  var previewKey = params.get("preview") || (function () { try { return sessionStorage.getItem("live_preview"); } catch (e) { return null; } })();
  if (params.get("preview")) { try { sessionStorage.setItem("live_preview", params.get("preview")); } catch (e) {} }

  var state = { name: store.get("live_name") || "", questions: [], left: null, busy: false };

  function headers(extra) {
    var h = extra || {};
    if (previewKey) h["x-live-preview"] = previewKey;
    return h;
  }
  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = text;
    return e;
  }
  function show(id) {
    ["loading", "closed", "name-screen", "chat"].forEach(function (s) { $(s).hidden = s !== id; });
  }
  function fmtMs(ms) { return ms >= 1000 ? (ms / 1000).toFixed(1) + " s" : Math.round(ms) + " ms"; }
  function fmtCents(usd) {
    var c = usd * 100;
    return (c < 0.01 ? c.toFixed(4) : c < 1 ? c.toFixed(3) : c.toFixed(2)) + "¢";
  }
  function fmtNum(n) { return Number(n || 0).toLocaleString("en-US"); }
  function scrollDown() { window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" }); }

  var REASONS = {
    closed: "The live demo is closed right now.",
    device: "You’ve used all your questions. Thanks for playing! Look at the big screen.",
    cap: "The room has asked so many questions that we hit tonight’s limit. Thank you!",
    busy: "Your last question is still running. Give it a few seconds.",
    error: "The model was busy for a moment. Tap a question to try again. This one didn’t count.",
    origin: "Please open cachecanary.com/live directly.",
  };

  function renderQuestions() {
    var box = $("questions");
    box.textContent = "";
    state.questions.forEach(function (q) {
      var b = el("button", null, q.label);
      b.type = "button";
      b.disabled = state.busy || state.left === 0;
      b.addEventListener("click", function () { ask(q); });
      box.appendChild(b);
    });
    var note = $("picker-note");
    if (state.left === 0) note.textContent = "That’s all your questions. Thanks!";
    else if (state.left !== null) note.textContent = "Pick another question. " + state.left + " left.";
    else note.textContent = "Pick a question. You get " + state.perDevice + ".";
  }

  function renderInside(r) {
    var box = el("div", "inside");
    box.appendChild(el("h2", null, "What happened inside"));
    var t = r.totals;
    box.appendChild(el("p", "sum", t.modelCalls + " model calls · " + t.toolCalls + " tool calls · " + fmtNum(t.inputTokens + t.outputTokens) + " tokens · " + fmtCents(t.cost) + " · " + fmtMs(t.ms)));
    var total = Math.max(1, t.ms);
    var list = el("ol", "steps");
    r.steps.forEach(function (s) {
      var li = el("li", "step " + s.kind + (s.error ? " err" : ""));
      li.appendChild(el("span", "ico", s.kind === "model" ? "AI" : "fn"));
      li.appendChild(el("span", "nm", s.kind === "model" ? s.name : s.name + "()"));
      li.appendChild(el("span", "ms", fmtMs(s.ms)));
      var bar = el("div", "bar");
      var fill = el("span");
      fill.style.left = (100 * s.at / total).toFixed(2) + "%";
      fill.style.width = Math.max(0.6, 100 * s.ms / total).toFixed(2) + "%";
      bar.appendChild(fill);
      li.appendChild(bar);
      var d;
      if (s.kind === "model") {
        d = fmtNum(s.inTok) + " in · " + fmtNum(s.outTok) + " out · " + fmtCents(s.cost) + (s.stop === "tool_use" ? " · asked for tools" : " · wrote the answer");
        if (s.retries) d += " · retried " + s.retries + "×";
      } else {
        d = JSON.stringify(s.args || {}) + (s.error ? " → error" : "");
      }
      li.appendChild(el("span", "detail mono", d));
      list.appendChild(li);
    });
    box.appendChild(list);
    box.appendChild(el("p", "foot", "This run is now a trace in Langfuse, under your name. Look at the big screen."));
    return box;
  }

  function ask(q) {
    if (state.busy) return;
    state.busy = true;
    renderQuestions();
    var thread = $("thread");
    thread.appendChild(el("div", "bubble user", q.label));
    var working = $("t-working").content.firstElementChild.cloneNode(true);
    thread.appendChild(working);
    scrollDown();
    var t0 = Date.now();
    var tick = setInterval(function () { working.querySelector(".elapsed").textContent = ((Date.now() - t0) / 1000).toFixed(1) + " s"; }, 100);

    var ctl = new AbortController();
    var timer = setTimeout(function () { ctl.abort(); }, 60000);
    fetch("/api/live/run", {
      method: "POST",
      headers: headers({ "content-type": "application/json" }),
      body: JSON.stringify({ name: state.name, questionId: q.id }),
      credentials: "same-origin",
      signal: ctl.signal,
    })
      .then(function (res) { return res.json().catch(function () { return { ok: false, reason: "error" }; }); })
      .catch(function () { return { ok: false, reason: "network" }; })
      .then(function (r) {
        clearInterval(tick);
        clearTimeout(timer);
        working.remove();
        state.busy = false;
        if (r && r.ok) {
          thread.appendChild(el("div", "bubble agent", r.answer));
          thread.appendChild(renderInside(r));
          state.left = r.left;
        } else {
          var reason = (r && r.reason) || "error";
          var msg = REASONS[reason] || (reason === "network" ? "No connection. Check your wifi and tap a question again." : REASONS.error);
          thread.appendChild(el("div", "bubble note error", msg));
          if (reason === "device" || reason === "cap") state.left = 0;
          if (reason === "closed") { show("closed"); return; }
        }
        renderQuestions();
        scrollDown();
      });
  }

  function startChat() {
    show("chat");
    var thread = $("thread");
    if (!thread.childElementCount) {
      // Greet with a clean first word only; the server makes the final call on what the wall shows.
      var first = (state.name.split(/\s+/)[0] || "").replace(/[^\p{L}'’-]/gu, "");
      var hi = first && first.length <= 20 && first === state.name.split(/\s+/)[0] ? "Hi " + first.charAt(0).toUpperCase() + first.slice(1) + "." : "Hi.";
      thread.appendChild(el("div", "bubble agent", hi + " Pick a question and I’ll answer it with tools. Then you’ll see every step I took."));
    }
    renderQuestions();
  }

  $("name-form").addEventListener("submit", function (e) {
    e.preventDefault();
    var v = $("name").value.trim();
    if (!v) return;
    state.name = v.slice(0, 40);
    store.set("live_name", state.name);
    startChat();
  });

  fetch("/api/live/status", { headers: headers(), credentials: "same-origin" })
    .then(function (r) { return r.json(); })
    .then(function (s) {
      state.questions = s.questions || [];
      state.perDevice = s.perDevice || 3;
      if (!s.open) {
        var opens = Date.parse(s.opens);
        if (opens && opens > Date.now()) $("closed-note").textContent = "It opens on " + new Date(opens).toLocaleDateString("en-GB", { day: "numeric", month: "short" }) + ", for the AI Tinkerers Islamabad meetup.";
        show("closed");
        return;
      }
      if (state.name) { startChat(); } else { show("name-screen"); $("name").focus(); }
    })
    .catch(function () {
      show("closed");
      $("closed-note").textContent = "Can’t reach the server. Check your connection and reload.";
    });
})();
