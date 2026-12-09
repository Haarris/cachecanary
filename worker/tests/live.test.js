import { test } from "node:test";
import assert from "node:assert/strict";
import { cleanName, isOpen, sameSecret, isDeviceId, readCookie, GUEST } from "../rules.js";
import { makeBedrock, costUsd, isRetryable, backoffMs } from "../bedrock.js";
import { runAgent, summarize, runTool, QUESTIONS, TOOLS, toolConfig, getWeather, skyFor, EVENT } from "../agent.js";
import { buildOtlp, traceIdFor, spanIdFor, sendToLangfuse, ENVIRONMENT, TEST_ENVIRONMENT } from "../langfuse.js";

// ---------- names on the wall ----------
test("ordinary first names pass, capitalised, first word only", () => {
  assert.equal(cleanName("haris farooq"), "Haris");
  assert.equal(cleanName("  Ayesha  "), "Ayesha");
  assert.equal(cleanName("O'Neil"), "O'Neil");
  assert.equal(cleanName("Jean-Luc"), "Jean-Luc");
  assert.equal(cleanName("عائشہ"), "عائشہ");
  for (const ok of ["Luna", "Dickson", "Sexton", "Hitesh", "Assad", "Lundy", "Kamran"]) assert.equal(cleanName(ok), ok, ok);
});

test("strict on purpose: a rare real name holding a swear word shows as Guest", () => {
  // Showing an insult on the projector is worse than showing Guest for a rare real name.
  assert.equal(cleanName("Shital"), GUEST);
});

test("links, emails, numbers, markup and long names become Guest", () => {
  for (const bad of ["http://x.com", "www.spam", "me@x.com", "visit.site", "abc123", "<script>", "a/b", "x".repeat(21), "y".repeat(41), "", "   ", null, 42, {}, "😀", "-dash"])
    assert.equal(cleanName(bad), GUEST, String(bad));
});

test("offensive words become Guest, including repeated letters and inside names", () => {
  for (const bad of ["fuck", "Fuuuck", "xfuckx", "gaandu", "Gandu", "chutiya", "bhenchod", "randi", "Hitler", "dick", "sex", "lun", "Kutta"])
    assert.equal(cleanName(bad), GUEST, bad);
});

// ---------- date gate ----------
test("open only inside the window, inclusive, Pakistan time", () => {
  const from = "2026-12-10T00:00:00+05:00";
  const until = "2026-12-12T23:59:59+05:00";
  assert.equal(isOpen(Date.parse("2026-12-09T23:59:59+05:00"), from, until), false);
  assert.equal(isOpen(Date.parse("2026-12-10T00:00:00+05:00"), from, until), true);
  assert.equal(isOpen(Date.parse("2026-12-11T17:05:00+05:00"), from, until), true);
  assert.equal(isOpen(Date.parse("2026-12-12T23:59:59+05:00"), from, until), true);
  assert.equal(isOpen(Date.parse("2026-12-13T00:00:00+05:00"), from, until), false);
  assert.equal(isOpen(Date.now(), undefined, until), false);
  assert.equal(isOpen(Date.now(), "garbage", until), false);
});

test("preview key compare and cookie helpers", () => {
  assert.equal(sameSecret("abc", "abc"), true);
  assert.equal(sameSecret("abc", "abd"), false);
  assert.equal(sameSecret("abc", "abcd"), false);
  assert.equal(sameSecret("", ""), false);
  assert.equal(sameSecret("x", undefined), false);
  assert.equal(isDeviceId("a".repeat(32)), true);
  assert.equal(isDeviceId("A".repeat(32)), false);
  assert.equal(isDeviceId("a".repeat(31)), false);
  assert.equal(readCookie("x=1; cc_live=abc; y=2", "cc_live"), "abc");
  assert.equal(readCookie("cc_live_other=1", "cc_live"), null);
  assert.equal(readCookie(null, "cc_live"), null);
});

// ---------- Bedrock client ----------
const okBody = { output: { message: { role: "assistant", content: [{ text: "hi" }] } }, stopReason: "end_turn", usage: { inputTokens: 10, outputTokens: 2, totalTokens: 12 }, metrics: { latencyMs: 5 } };
const resp = (status, body, headers = {}) => new Response(typeof body === "string" ? body : JSON.stringify(body), { status, headers });

test("Bedrock call is signed and sent to the Converse URL", async () => {
  let seen;
  const converse = makeBedrock({ accessKeyId: "AKID", secretAccessKey: "s", fetchImpl: async (url, init) => ((seen = { url, init }), resp(200, okBody)) });
  const r = await converse({ messages: [] });
  assert.equal(seen.url, "https://bedrock-runtime.us-east-2.amazonaws.com/model/us.anthropic.claude-haiku-5-5/converse");
  assert.match(seen.init.headers.authorization, /^AWS4-HMAC-SHA256 Credential=AKID\/\d{8}\/us-east-2\/bedrock\/aws4_request/);
  assert.equal(r.retries, 0);
});

test("throttling and overload are retried, then succeed", async () => {
  const codes = [429, 529, 503];
  let n = 0;
  const sleeps = [];
  const converse = makeBedrock({
    accessKeyId: "A", secretAccessKey: "s",
    fetchImpl: async () => (n < codes.length ? resp(codes[n++], "busy", { "x-amzn-errortype": "ThrottlingException" }) : resp(200, okBody)),
    sleep: async (ms) => sleeps.push(ms),
    rand: () => 0.5,
  });
  const r = await converse({});
  assert.equal(r.retries, 3);
  assert.equal(sleeps.length, 3);
});

test("gives up after max attempts and on non-retryable errors", async () => {
  let calls = 0;
  const always429 = makeBedrock({ accessKeyId: "A", secretAccessKey: "s", fetchImpl: async () => (calls++, resp(429, "x")), sleep: async () => {} });
  await assert.rejects(always429({}), /Bedrock 429/);
  assert.equal(calls, 4);
  calls = 0;
  const bad = makeBedrock({ accessKeyId: "A", secretAccessKey: "s", fetchImpl: async () => (calls++, resp(400, "ValidationException")), sleep: async () => {} });
  await assert.rejects(bad({}), /Bedrock 400/);
  assert.equal(calls, 1);
});

test("network errors are retried", async () => {
  let n = 0;
  const c = makeBedrock({ accessKeyId: "A", secretAccessKey: "s", fetchImpl: async () => { if (n++ < 2) throw new Error("reset"); return resp(200, okBody); }, sleep: async () => {} });
  assert.equal((await c({})).retries, 2);
});

test("retry rules, backoff bounds and cost", () => {
  assert.equal(isRetryable(429), true);
  assert.equal(isRetryable(400, "ThrottlingException"), true);
  assert.equal(isRetryable(400, "ValidationException"), false);
  assert.equal(isRetryable(403), false);
  for (let a = 0; a < 6; a++) {
    assert.ok(backoffMs(a, () => 0) >= 200);
    assert.ok(backoffMs(a, () => 0.999) <= 4200);
  }
  assert.equal(costUsd({ inputTokens: 1e6, outputTokens: 1e6 }), 0.6);
  assert.equal(costUsd({}), 0);
});

// ---------- agent loop ----------
function scripted(turns) {
  let i = 0;
  const calls = [];
  const converse = async (payload) => {
    calls.push(JSON.parse(JSON.stringify(payload)));
    const t = turns[i++];
    return { output: { message: { role: "assistant", content: t.content } }, stopReason: t.stop, usage: { inputTokens: 100, outputTokens: 20, totalTokens: 120 }, metrics: { latencyMs: 50 }, retries: 0 };
  };
  return { converse, calls };
}

test("brief: search, then read, then answer; every step recorded", async () => {
  const { converse, calls } = scripted([
    { stop: "tool_use", content: [{ toolUse: { toolUseId: "t1", name: "search_news", input: { query: "Systems Limited" } } }, { toolUse: { toolUseId: "t2", name: "get_company_facts", input: { company: "Systems Limited" } } }] },
    { stop: "tool_use", content: [{ toolUse: { toolUseId: "t3", name: "read_page", input: { url: "https://propakistani.pk/2026/12/07/systems-limited-board-approves-up-to-49-stake-in-us-based-systems-americas/" } } }] },
    { stop: "end_turn", content: [{ text: "Systems may buy 49% of Systems Americas." }] },
  ]);
  let clock = 1000;
  const r = await runAgent({ questionId: "brief", converse, now: () => (clock += 10) });
  assert.equal(r.answer, "Systems may buy 49% of Systems Americas.");
  assert.equal(r.steps[4].error, false);
  assert.match(r.steps[4].result.text, /49%/);
  assert.deepEqual(r.steps.map((s) => s.kind + ":" + s.name), ["model:Model call 1", "tool:search_news", "tool:get_company_facts", "model:Model call 2", "tool:read_page", "model:Model call 3"]);
  assert.equal(calls.length, 3);
  // Second call carries both tool results back with the right ids.
  const back = calls[1].messages[2].content.map((c) => c.toolResult.toolUseId);
  assert.deepEqual(back, ["t1", "t2"]);
  assert.equal(calls[0].toolConfig.tools.length, 3);
  assert.equal(calls[0].inferenceConfig.maxTokens, 1200);
  // Recorded input is a snapshot, not the live array.
  assert.equal(r.steps[0].input.length, 1);
  const s = summarize(r.steps);
  assert.equal(s.modelCalls, 3);
  assert.equal(s.toolCalls, 3);
  assert.equal(s.inputTokens, 300);
  assert.equal(s.toolErrors, 0);
});

test("a tool the question does not allow returns an error result, not a crash", async () => {
  assert.deepEqual(await runTool(["get_event"], "read_page", {}), { error: "unknown tool read_page" });
  assert.deepEqual(await runTool(["get_event"], "nope", {}), { error: "unknown tool nope" });
  assert.deepEqual(await runTool(["toString"], "toString", {}), { error: "unknown tool toString" });
  const { converse } = scripted([
    { stop: "tool_use", content: [{ toolUse: { toolUseId: "x", name: "read_page", input: { url: "u" } } }] },
    { stop: "end_turn", content: [{ text: "ok" }] },
  ]);
  const r = await runAgent({ questionId: "umbrella", converse });
  assert.equal(r.steps[1].error, true);
  assert.equal(summarize(r.steps).toolErrors, 1);
});

test("a model that never stops calling tools is cut off", async () => {
  const loop = Array.from({ length: 10 }, (_, i) => ({ stop: "tool_use", content: [{ toolUse: { toolUseId: "l" + i, name: "get_event", input: { name: "x" } } }] }));
  const { converse, calls } = scripted(loop);
  const r = await runAgent({ questionId: "umbrella", converse });
  assert.equal(calls.length, 6);
  assert.match(r.answer, /ran out of steps/);
});

test("an answer cut off at the output limit is marked, not left mid-word", async () => {
  const { converse } = scripted([{ stop: "max_tokens", content: [{ text: "Driving is much che" }] }]);
  const r = await runAgent({ questionId: "travel", converse });
  assert.match(r.answer, /^Driving is much che … \(cut off at the output limit\)$/);
});

test("unknown question is refused; model errors propagate", async () => {
  await assert.rejects(runAgent({ questionId: "nope", converse: async () => ({}) }), /unknown question/);
  await assert.rejects(runAgent({ questionId: "travel", converse: async () => { throw new Error("Bedrock 429"); } }), /Bedrock 429/);
});

test("every question's tools exist and the checked tools return data", async () => {
  for (const q of Object.values(QUESTIONS)) {
    assert.ok(q.tools.length >= 2);
    for (const t of q.tools) assert.ok(TOOLS[t], t);
    assert.equal(toolConfig(q.tools).tools.length, q.tools.length);
  }
  assert.match(QUESTIONS.brief.label, /Systems Limited/);
  const news = await runTool(["search_news"], "search_news", { query: "Systems Limited" });
  assert.equal(news.results.length, 2);
  for (const n of news.results) {
    assert.match(n.url, /^https:\/\/propakistani\.pk\/2026\//);
    assert.ok((await runTool(["read_page"], "read_page", { url: n.url })).text.length > 100);
  }
  assert.equal((await runTool(["search_news"], "search_news", { query: "other" })).results.length, 0);
  assert.equal((await runTool(["read_page"], "read_page", { url: "nope" })).error, "page not found");
  assert.equal((await runTool(["read_page"], "read_page", { url: "constructor" })).error, "page not found");
  assert.equal((await runTool(["search_news"], "search_news", undefined)).results.length, 0);
  assert.equal((await runTool(["get_company_facts"], "get_company_facts", { company: "Systems Ltd" })).ceo, "Asif Peer");
  assert.equal((await runTool(["get_company_facts"], "get_company_facts", { company: "Acme" })).error, "no record");
  const ev = await runTool(["get_event"], "get_event", { name: "AI Tinkerers" });
  assert.equal(ev.date, "2026-12-11");
  assert.ok(!("latitude" in ev));
});

test("fly or drive: the checked numbers give a clear, fixed answer", async () => {
  const f = await runTool(["flight_prices"], "flight_prices", { from: "Islamabad", to: "Lahore" });
  const r = await runTool(["route_distance"], "route_distance", { from: "Islamabad", to: "Lahore" });
  const p = await runTool(["fuel_price"], "fuel_price", { city: "Islamabad" });
  const fly = 2 * (f.cheapest_one_way_pkr_per_person.islamabad_to_lahore + f.cheapest_one_way_pkr_per_person.lahore_to_islamabad) +
    2 * Object.values(f.airport_rides_pkr_per_car).reduce((a, b) => a + b, 0);
  const drive = Math.round(((2 * r.one_way_km) / p.highway_km_per_litre) * p.petrol_pkr_per_litre) + 2 * r.motorway_toll_pkr_per_car_one_way;
  assert.equal(fly, 53916);
  assert.equal(drive, 18610);
  assert.equal(p.petrol_pkr_per_litre, 315);
  assert.equal(r.motorway_toll_pkr_per_car_one_way, 1430);
  for (const x of [f, r, p]) assert.ok(JSON.stringify(x).match(/source/), "every number carries its source");
});

// ---------- Live weather ----------
const forecast = (codes = [0, 0, 0, 0, 0, 0, 0, 0], rain = [19, 13, 8, 4, 2, 0, 0, 0]) => ({
  hourly: {
    time: ["15", "16", "17", "18", "19", "20", "21", "22"].map((h) => `2026-12-11T${h}:00`),
    temperature_2m: [16, 15.4, 13.4, 12.4, 11.8, 11.1, 10.4, 9.9],
    precipitation_probability: rain,
    precipitation: [0, 0, 0, 0, 0, 0, 0, 0],
    weather_code: codes,
    wind_speed_10m: [1.8, 3.1, 6.3, 8.4, 7.4, 5.3, 3.5, 2.6],
  },
});
const okFetch = (body, seen = []) => async (url, opts) => { seen.push({ url, opts }); return { ok: true, status: 200, json: async () => body }; };

test("weather: live forecast, evening hours only, right request", async () => {
  const seen = [];
  const w = await getWeather({ city: "Islamabad", date: "2026-12-11" }, { fetchImpl: okFetch(forecast(), seen) });
  assert.equal(w.source, "Open-Meteo live forecast");
  assert.match(w.attribution, /Open-Meteo.*CC BY 4\.0/);
  assert.deepEqual(w.hours.map((h) => h.time), ["17:00", "18:00", "19:00", "20:00"]);
  assert.deepEqual(w.hours[0], { time: "17:00", temp_c: 13.4, rain_chance: 8, rain_mm: 0, wind_kmh: 6.3, sky: "clear" });
  const u = new URL(seen[0].url);
  assert.equal(u.origin + u.pathname, "https://api.open-meteo.com/v1/forecast");
  assert.equal(u.searchParams.get("timezone"), "Asia/Karachi");
  assert.equal(u.searchParams.get("start_date"), "2026-12-11");
  assert.equal(u.searchParams.get("latitude"), String(EVENT.latitude));
  assert.ok(seen[0].opts.signal, "the call can be timed out");
});

test("weather: rain in the forecast shows as rain", async () => {
  const w = await getWeather({ city: "Islamabad", date: "2026-12-11" }, { fetchImpl: okFetch(forecast([0, 0, 61, 63, 80, 95, 3, 0], [10, 40, 80, 90, 70, 60, 20, 0])) });
  assert.deepEqual(w.hours.map((h) => h.sky), ["rain", "rain", "rain showers", "thunderstorm"]);
  assert.equal(w.hours[1].rain_chance, 90);
});

test("weather: any failure falls back to the saved forecast for the meetup day", async () => {
  const failures = {
    network: async () => { throw new TypeError("fetch failed"); },
    http500: async () => ({ ok: false, status: 500, json: async () => ({}) }),
    badJson: async () => ({ ok: true, status: 200, json: async () => { throw new SyntaxError("bad json"); } }),
    noHours: okFetch({ hourly: { time: [] } }),
    noHourly: okFetch({ error: true }),
    slow: (url, { signal }) => new Promise((_, rej) => signal.addEventListener("abort", () => rej(new Error("aborted")))),
  };
  for (const [name, fetchImpl] of Object.entries(failures)) {
    const t = Date.now();
    const w = await getWeather({ city: "Islamabad", date: "2026-12-11" }, { fetchImpl, timeoutMs: 50 });
    assert.match(w.source, /saved on 9 Dec 2026/, name);
    assert.equal(w.hours.length, 4, name);
    assert.ok(Date.now() - t < 1000, name + " did not hang");
  }
});

test("weather: other dates use the live forecast; no saved copy if it fails", async () => {
  const seen = [];
  await getWeather({ city: "Islamabad", date: "2026-12-10" }, { fetchImpl: okFetch(forecast(), seen) });
  assert.equal(new URL(seen[0].url).searchParams.get("start_date"), "2026-12-10");
  const w = await getWeather({ city: "Islamabad", date: "2026-12-10" }, { fetchImpl: async () => { throw new Error("x"); } });
  assert.equal(w.error, "forecast unavailable");
  // A junk date is replaced by the meetup date, never put into the URL.
  const seen2 = [];
  await getWeather({ city: "x", date: "tonight&evil=1" }, { fetchImpl: okFetch(forecast(), seen2) });
  assert.equal(new URL(seen2[0].url).searchParams.get("start_date"), "2026-12-11");
  assert.equal(new URL(seen2[0].url).searchParams.get("evil"), null);
});

test("weather: sky words follow the WMO codes", () => {
  assert.deepEqual([0, 2, 45, 53, 65, 75, 81, 85, 99].map(skyFor), ["clear", "some cloud", "fog", "drizzle", "rain", "snow", "rain showers", "snow showers", "thunderstorm"]);
});

test("umbrella run passes the fetch through to the weather tool", async () => {
  const { converse } = scripted([
    { stop: "tool_use", content: [{ toolUse: { toolUseId: "e", name: "get_event", input: { name: "AI Tinkerers" } } }] },
    { stop: "tool_use", content: [{ toolUse: { toolUseId: "w", name: "get_weather", input: { city: "Islamabad", date: "2026-12-11" } } }] },
    { stop: "end_turn", content: [{ text: "No umbrella needed." }] },
  ]);
  const r = await runAgent({ questionId: "umbrella", converse, fetchImpl: okFetch(forecast()) });
  assert.equal(r.steps[3].name, "get_weather");
  assert.equal(r.steps[3].result.source, "Open-Meteo live forecast");
});

// ---------- Langfuse trace ----------
test("trace id is made from the run id and is stable", async () => {
  const a = await traceIdFor("run-1");
  assert.match(a, /^[0-9a-f]{32}$/);
  assert.equal(a, await traceIdFor("run-1"));
  assert.notEqual(a, await traceIdFor("run-2"));
  const ids = new Set(Array.from({ length: 50 }, (_, i) => spanIdFor(a, i)));
  assert.equal(ids.size, 50);
  for (const id of ids) assert.match(id, /^[0-9a-f]{16}$/);
});

test("OTLP payload: one agent span, a generation per model call, a tool span per tool call", async () => {
  const { converse } = scripted([
    { stop: "tool_use", content: [{ toolUse: { toolUseId: "t1", name: "get_event", input: { name: "x" } } }] },
    { stop: "end_turn", content: [{ text: "No umbrella." }] },
  ]);
  let clock = 1796755493000;
  const r = await runAgent({ questionId: "umbrella", converse, now: () => (clock += 7) });
  const traceId = await traceIdFor("abc");
  const p = buildOtlp({ runId: "abc", traceId, name: "Ayesha", question: r.question, questionId: "umbrella", answer: r.answer, steps: r.steps, startMs: 1796755493000, endMs: clock });
  const spans = p.resourceSpans[0].scopeSpans[0].spans;
  const get = (s, k) => { const a = s.attributes.find((x) => x.key === k); return a && (a.value.stringValue ?? a.value.intValue ?? a.value.doubleValue); };
  assert.equal(spans.length, 4);
  assert.equal(get(spans[0], "langfuse.observation.type"), "agent");
  assert.deepEqual(spans.slice(1).map((s) => get(s, "langfuse.observation.type")), ["generation", "tool", "generation"]);
  for (const s of spans) {
    assert.equal(s.traceId, traceId);
    assert.equal(get(s, "langfuse.environment"), ENVIRONMENT);
    assert.equal(get(s, "langfuse.user.id"), "Ayesha");
    assert.ok(BigInt(s.endTimeUnixNano) > BigInt(s.startTimeUnixNano), s.name);
  }
  for (const s of spans.slice(1)) assert.equal(s.parentSpanId, spans[0].spanId);
  const usage = JSON.parse(get(spans[1], "langfuse.observation.usage_details"));
  assert.deepEqual(usage, { input: 100, output: 20, total: 120 });
  assert.equal(get(spans[1], "langfuse.observation.model.name"), "us.anthropic.claude-haiku-5-5");
  assert.equal(String(spans[0].startTimeUnixNano), "1796755493000000000");
  assert.equal(get(spans[0], "langfuse.trace.output"), "No umbrella.");
});

test("environment defaults to the event one and can be set to the test one", async () => {
  const traceId = await traceIdFor("e");
  const envOf = (p) => p.resourceSpans[0].scopeSpans[0].spans[0].attributes.find((a) => a.key === "langfuse.environment").value.stringValue;
  const base = { runId: "e", traceId, name: "A", question: "q", questionId: "brief", answer: "a", steps: [], startMs: 1, endMs: 2 };
  assert.equal(envOf(buildOtlp(base)), "tinkerers-live");
  assert.equal(envOf(buildOtlp({ ...base, environment: TEST_ENVIRONMENT })), "tinkerers-test");
  assert.equal(ENVIRONMENT, "tinkerers-live");
});

test("a failed run is marked as an error in the trace", async () => {
  const traceId = await traceIdFor("f");
  const p = buildOtlp({ runId: "f", traceId, name: "Guest", question: "q", questionId: "brief", answer: "", steps: [], startMs: 1, endMs: 2, error: "Bedrock 429" });
  const root = p.resourceSpans[0].scopeSpans[0].spans[0];
  assert.equal(root.status.code, 2);
  assert.ok(root.attributes.some((a) => a.key === "langfuse.observation.level" && a.value.stringValue === "ERROR"));
});

test("Langfuse send uses OTLP endpoint, basic auth and real-time header", async () => {
  let seen;
  await sendToLangfuse({ baseUrl: "https://us.cloud.langfuse.com/", publicKey: "pk", secretKey: "sk", payload: { a: 1 }, fetchImpl: async (u, i) => ((seen = { u, i }), new Response("{}", { status: 200 })) });
  assert.equal(seen.u, "https://us.cloud.langfuse.com/api/public/otel/v1/traces");
  assert.equal(seen.i.headers.authorization, "Basic " + btoa("pk:sk"));
  assert.equal(seen.i.headers["x-langfuse-ingestion-version"], "4");
  await assert.rejects(sendToLangfuse({ baseUrl: "https://x", publicKey: "p", secretKey: "s", payload: {}, fetchImpl: async () => new Response("no", { status: 401 }) }), /Langfuse 401/);
});
