// Projector wall for the AI Tinkerers live demo. Polls every 2 seconds; textContent only.
(function () {
  "use strict";
  var $ = function (id) { return document.getElementById(id); };
  var preview = new URLSearchParams(location.search).get("preview");
  var SHORT = { brief: "Company brief", umbrella: "Umbrella check", travel: "Fly or drive" };
  var seen = new Set();
  var first = true;

  function fmtNum(n) { return Number(n || 0).toLocaleString("en-US"); }
  function fmtMs(ms) { return ms ? (ms / 1000).toFixed(1) + " s" : "–"; }
  function el(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }
  function line(r) { return SHORT[r.qid] + " · " + r.model_calls + " model calls · " + r.tool_calls + " tool calls · " + fmtNum(r.tokens) + " tokens"; }

  function render(d) {
    var t = d.totals;
    $("v-runs").textContent = fmtNum(t.runs);
    $("v-people").textContent = fmtNum(t.people);
    $("v-model").textContent = fmtNum(t.model_calls);
    $("v-tool").textContent = fmtNum(t.tool_calls);
    $("v-tokens").textContent = fmtNum(t.tokens);
    $("v-avg").textContent = fmtMs(t.avg_ms);
    $("running").textContent = t.running + " · " + t.failed;
    if (d.slowest) { $("slow-who").textContent = d.slowest.name + " · " + fmtMs(d.slowest.ms); $("slow-what").textContent = line(d.slowest); }
    if (d.priciest) { $("cost-who").textContent = d.priciest.name + " · " + fmtNum(d.priciest.tokens) + " tokens"; $("cost-what").textContent = line(d.priciest); }
    var ul = $("runs");
    if (!d.recent.length) return;
    ul.textContent = "";
    d.recent.forEach(function (r) {
      var key = r.name + r.ended;
      var li = el("li", !first && !seen.has(key) ? "fresh" : "");
      seen.add(key);
      li.appendChild(el("span", "n", r.name));
      li.appendChild(el("span", null, SHORT[r.qid] || r.qid));
      li.appendChild(el("span", null, r.model_calls + " AI · " + r.tool_calls + " tools"));
      li.appendChild(el("span", null, fmtMs(r.ms)));
      ul.appendChild(li);
    });
    first = false;
  }

  // Designed at 1920x1080; shrink to fit smaller projector or laptop screens.
  function fit() {
    var s = Math.min(1, window.innerWidth / 1920, window.innerHeight / 1080);
    document.querySelector(".wallwrap").style.zoom = s < 1 ? String(s) : "";
  }
  fit();
  window.addEventListener("resize", fit);

  function poll() {
    fetch("/api/live/wall", { headers: preview ? { "x-live-preview": preview } : {}, cache: "no-store" })
      .then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); })
      .then(function (d) { render(d); $("status").textContent = preview ? "preview" : "live"; })
      .catch(function () { $("status").textContent = "reconnecting…"; })
      .then(function () { setTimeout(poll, 2000); });
  }
  poll();
})();
