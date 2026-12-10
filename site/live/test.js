// Old model vs new model, run live on stage. Fires one request per (question, model, run),
// all at once, and fills the grid as answers come back. textContent only.
(function () {
  "use strict";
  var $ = function (id) { return document.getElementById(id); };
  var params = new URLSearchParams(location.search);
  var key = params.get("preview");
  try {
    if (key) sessionStorage.setItem("live_preview", key);
    else key = sessionStorage.getItem("live_preview");
  } catch (e) {}
  var plan = null;
  var results = {};
  var running = false;
  var TIMEOUT_MS = 90000;

  function el(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }
  function cellId(c, m, r) { return "c-" + c + "-" + m.replace(/[^a-z0-9]/gi, "") + "-" + r; }
  function cents(usd) { return (usd * 100).toFixed(usd * 100 < 0.1 ? 3 : 2) + "¢"; }
  function pad(n) { return String(n).padStart(2, "0"); }
  function batchNow() {
    var d = new Date(Date.now() + 5 * 3600000); // Pakistan time, no daylight saving
    return d.getUTCFullYear() + "-" + pad(d.getUTCMonth() + 1) + "-" + pad(d.getUTCDate()) + " " + pad(d.getUTCHours()) + ":" + pad(d.getUTCMinutes()) + ":" + pad(d.getUTCSeconds());
  }
  function headers() { var h = { "content-type": "application/json" }; if (key) h["x-live-preview"] = key; return h; }

  function buildGrid() {
    var t = $("grid");
    t.textContent = "";
    var head = el("tr");
    head.appendChild(el("th", "q", "Question"));
    plan.models.forEach(function (m) {
      for (var r = 1; r <= plan.repeats; r++) head.appendChild(el("th", "m", m.label + " · run " + r));
    });
    t.appendChild(head);
    plan.cases.forEach(function (c) {
      var tr = el("tr");
      var th = el("th", "q");
      th.appendChild(el("span", null, c.short));
      if (c.trick) th.appendChild(el("span", "trick", "trick"));
      th.title = c.label;
      tr.appendChild(th);
      plan.models.forEach(function (m) {
        for (var r = 1; r <= plan.repeats; r++) {
          var td = el("td", "cell idle", "·");
          td.id = cellId(c.id, m.id, r);
          td.dataset.k = c.id + "|" + m.id + "|" + r;
          td.tabIndex = 0;
          td.addEventListener("click", function () { show(this.dataset.k); });
          td.addEventListener("keydown", function (e) { if (e.key === "Enter") show(this.dataset.k); });
          tr.appendChild(td);
        }
      });
      t.appendChild(tr);
    });
  }

  function show(k) {
    var x = results[k];
    if (!x) return;
    var c = plan.cases.filter(function (q) { return q.id === x.caseId; })[0];
    var m = plan.models.filter(function (q) { return q.id === x.modelId; })[0];
    $("detail").hidden = false;
    $("d-head").textContent = (x.pass ? "PASS" : "FAIL") + " · " + m.label + " · run " + x.rep + " · " + c.label;
    $("d-head").className = "dhead " + (x.pass ? "ok" : "bad");
    $("d-why").textContent = x.why + (c.expect ? "   (passes if: " + c.expect + ")" : "");
    $("d-ans").textContent = x.answer || "(no answer)";
    Array.prototype.forEach.call(document.querySelectorAll(".cell.sel"), function (e) { e.classList.remove("sel"); });
    var td = document.getElementById(cellId(x.caseId, x.modelId, x.rep));
    if (td) td.classList.add("sel");
  }

  function totals(done) {
    var box = $("totals");
    box.textContent = "";
    var per = plan.models.map(function (m) {
      var xs = Object.keys(results).map(function (k) { return results[k]; }).filter(function (x) { return x.modelId === m.id; });
      var ok = xs.filter(function (x) { return !x.error; });
      return {
        m: m, n: xs.length, pass: xs.filter(function (x) { return x.pass; }).length,
        cost: ok.length ? ok.reduce(function (a, x) { return a + x.cost; }, 0) / ok.length : 0,
        ms: ok.length ? ok.reduce(function (a, x) { return a + x.ms; }, 0) / ok.length : 0,
      };
    });
    per.forEach(function (p) {
      var t = el("div", "tile");
      t.appendChild(el("div", "k big", p.m.label));
      t.appendChild(el("div", "v", p.n ? p.pass + " / " + p.n + " passed" : "not run yet"));
      t.appendChild(el("div", "k", "cost per job " + (p.n ? cents(p.cost) : "–") + " · average " + (p.ms ? (p.ms / 1000).toFixed(1) + " s" : "–")));
      box.appendChild(t);
    });
    if (done && per.length === 2 && per[0].cost > 0 && per[1].cost > 0) {
      var ratio = per[0].cost / per[1].cost;
      $("status").textContent = "done · " + per[1].m.label + " is " + (ratio >= 1 ? ratio.toFixed(1) + "x cheaper" : (1 / ratio).toFixed(1) + "x dearer") + " per job than " + per[0].m.label;
    }
  }

  function runOne(job, batch) {
    var ctrl = typeof AbortController === "function" ? new AbortController() : null;
    var timer = ctrl ? setTimeout(function () { ctrl.abort(); }, TIMEOUT_MS) : null;
    return fetch("/api/live/test", {
      method: "POST", headers: headers(), cache: "no-store", signal: ctrl ? ctrl.signal : undefined,
      body: JSON.stringify({ caseId: job.caseId, modelId: job.modelId, rep: job.rep, batch: batch }),
    })
      .then(function (r) { return r.json().catch(function () { return { ok: false, reason: "http " + r.status }; }); })
      .catch(function () { return { ok: false, reason: "network" }; })
      .then(function (d) {
        if (timer) clearTimeout(timer);
        var k = job.caseId + "|" + job.modelId + "|" + job.rep;
        var x = d && d.ok ? d : { caseId: job.caseId, modelId: job.modelId, rep: job.rep, pass: false, error: true, why: "request failed (" + ((d && d.reason) || "unknown") + ")", answer: "", cost: 0, ms: 0 };
        results[k] = x;
        var td = document.getElementById(cellId(job.caseId, job.modelId, job.rep));
        if (td) {
          td.className = "cell " + (x.error ? "err" : x.pass ? "ok" : "bad");
          td.textContent = x.error ? "!" : x.pass ? "✓" : "✗";
          td.title = x.why;
        }
        totals(false);
      });
  }

  function go() {
    if (running || !plan) return;
    running = true;
    results = {};
    $("go").disabled = true;
    $("go").textContent = "Running…";
    $("detail").hidden = true;
    if (plan.langfuse) { $("lf").href = plan.langfuse + "/items"; $("lf").textContent = "The test set in Langfuse"; }
    buildGrid();
    var jobs = [];
    plan.cases.forEach(function (c) { plan.models.forEach(function (m) { for (var r = 1; r <= plan.repeats; r++) jobs.push({ caseId: c.id, modelId: m.id, rep: r }); }); });
    jobs.forEach(function (j) { var td = document.getElementById(cellId(j.caseId, j.modelId, j.rep)); td.className = "cell wait"; td.textContent = "…"; });
    var batch = batchNow();
    var t0 = Date.now();
    $("status").textContent = "running " + jobs.length + " answers…";
    Promise.all(jobs.map(function (j) { return runOne(j, batch); })).then(function () {
      running = false;
      $("go").disabled = false;
      $("go").textContent = "Run it again";
      totals(true);
      if (!/done/.test($("status").textContent)) $("status").textContent = "done";
      $("status").textContent += " · " + ((Date.now() - t0) / 1000).toFixed(0) + " s";
      // Open the first answer the old model got wrong: that's the story.
      var oldId = plan.models[0].id;
      var firstFail = jobs.filter(function (j) { var x = results[j.caseId + "|" + j.modelId + "|" + j.rep]; return j.modelId === oldId && x && !x.pass && !x.error; })[0];
      if (firstFail) show(firstFail.caseId + "|" + firstFail.modelId + "|" + firstFail.rep);
      compareLink();
    });
  }

  // After a run: open Langfuse's side-by-side view of this run, old model (run 1) against new model (run 1).
  function compareLink() {
    if (!plan.langfuseCompare) return;
    var expFor = function (modelId) {
      var k = Object.keys(results).filter(function (k) { var x = results[k]; return x.modelId === modelId && x.rep === 1 && x.experimentId; })[0];
      return k ? results[k].experimentId : null;
    };
    var oldExp = expFor(plan.models[0].id);
    var newExp = expFor(plan.models[plan.models.length - 1].id);
    if (!oldExp || !newExp) return;
    $("lf").href = plan.langfuseCompare + "?baseline=" + encodeURIComponent(oldExp) + "&c=" + encodeURIComponent(newExp);
    $("lf").textContent = "Compare old vs new in Langfuse";
  }

  // Designed at 1920x1080; shrink to fit smaller projector or laptop screens.
  function fit() {
    var s = Math.min(1, window.innerWidth / 1920, window.innerHeight / 1080);
    document.querySelector(".wallwrap").style.zoom = s < 1 ? String(s) : "";
  }
  fit();
  window.addEventListener("resize", fit);

  fetch("/api/live/test/plan", { headers: headers(), cache: "no-store" })
    .then(function (r) { if (r.status === 403) throw new Error("key"); if (!r.ok) throw new Error(String(r.status)); return r.json(); })
    .then(function (p) {
      plan = p;
      buildGrid();
      totals(false);
      $("status").textContent = "ready";
      $("go").disabled = false;
      if (p.langfuse) { $("lf").href = p.langfuse + "/items"; $("lf").textContent = "The test set in Langfuse"; $("lf").hidden = false; }
    })
    .catch(function (e) {
      $("status").textContent = e.message === "key" ? "needs the stage link (with its key)" : "couldn't load, refresh the page";
    });
  $("go").addEventListener("click", go);
})();
