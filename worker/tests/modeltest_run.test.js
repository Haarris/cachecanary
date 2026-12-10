// The live model test runner: request checks, the Bedrock call, and what it sends to Langfuse.
// Bedrock, Open-Meteo and Langfuse are all fakes here; nothing leaves the machine.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { runTestItem, validateTestRequest, runNameFor } from "../modeltest_run.js";
import { MODEL_ID, OLD_MODEL_ID } from "../bedrock.js";
import { spanIdFor, experimentIdFor } from "../langfuse.js";

const ENV = {
  AWS_ACCESS_KEY_ID: "AKIDEXAMPLE", AWS_SECRET_ACCESS_KEY: "secret", AWS_REGION: "us-east-2",
  LANGFUSE_BASE_URL: "https://lf.example", LANGFUSE_PUBLIC_KEY: "pk", LANGFUSE_SECRET_KEY: "sk",
  LANGFUSE_PROJECT_ID: "proj1", LANGFUSE_TEST_DATASET_ID: "ds1",
};
const BATCH = "2026-12-11 17:06:30";

// A fake network: scripted Bedrock turns, a fixed forecast, and a Langfuse that records what it got.
function fakeNet({ turns, bedrockStatus = 200, langfuseStatus = 200 }) {
  const sent = { otlp: [], scores: [], bedrockUrls: [] };
  let i = 0;
  const fetchImpl = async (url, opts = {}) => {
    const u = String(url);
    if (u.includes("bedrock-runtime")) {
      sent.bedrockUrls.push(u);
      if (bedrockStatus !== 200) return new Response("ValidationException", { status: bedrockStatus, headers: { "x-amzn-errortype": "ValidationException" } });
      const t = turns[i++];
      return Response.json({ output: { message: { role: "assistant", content: t.content } }, stopReason: t.stop, usage: { inputTokens: 1000, outputTokens: 200, totalTokens: 1200 }, metrics: { latencyMs: 40 } });
    }
    if (u.includes("open-meteo")) return Response.json({ hourly: { time: ["2026-12-11T17:00"], temperature_2m: [13], precipitation_probability: [5], precipitation: [0], weather_code: [0], wind_speed_10m: [6] } });
    if (u.endsWith("/api/public/otel/v1/traces")) { sent.otlp.push({ headers: opts.headers, body: JSON.parse(opts.body) }); return new Response("{}", { status: langfuseStatus }); }
    if (u.endsWith("/api/public/scores")) { sent.scores.push(JSON.parse(opts.body)); return new Response("{}", { status: langfuseStatus }); }
    throw new Error("unexpected fetch " + u);
  };
  return { fetchImpl, sent };
}

const travelTurns = (answer) => [
  { stop: "tool_use", content: [{ toolUse: { toolUseId: "a", name: "flight_prices", input: { from: "Islamabad", to: "Lahore" } } }, { toolUse: { toolUseId: "b", name: "route_distance", input: { from: "Islamabad", to: "Lahore" } } }, { toolUse: { toolUseId: "c", name: "fuel_price", input: { city: "Islamabad" } } }] },
  { stop: "end_turn", content: [{ text: answer }] },
];
const attrsOf = (span) => Object.fromEntries(span.attributes.map((a) => [a.key, Object.values(a.value)[0]]));

test("request checks: only known cases, models, repeats and a proper batch time", () => {
  const ok = { caseId: "travel", modelId: OLD_MODEL_ID, rep: 1, batch: BATCH };
  assert.equal(validateTestRequest(ok), null);
  assert.equal(validateTestRequest({ ...ok, modelId: MODEL_ID, rep: 2 }), null);
  assert.equal(validateTestRequest({ ...ok, caseId: "toString" }), "bad_case");
  assert.equal(validateTestRequest({ ...ok, caseId: "nope" }), "bad_case");
  assert.equal(validateTestRequest({ ...ok, modelId: "us.anthropic.claude-opus-5-5" }), "bad_model", "no other (dearer) model can be called");
  assert.equal(validateTestRequest({ ...ok, rep: 3 }), "bad_rep");
  assert.equal(validateTestRequest({ ...ok, rep: 0 }), "bad_rep");
  assert.equal(validateTestRequest({ ...ok, rep: "1" }), "bad_rep");
  assert.equal(validateTestRequest({ ...ok, batch: "now" }), "bad_batch");
  assert.equal(validateTestRequest({ ...ok, batch: BATCH + "\n" }), "bad_batch");
  assert.equal(validateTestRequest(null), "bad_case");
  assert.equal(validateTestRequest(undefined), "bad_case");
});

test("one item: runs on the chosen model, scores it, records it as a dataset experiment", async () => {
  const { fetchImpl, sent } = fakeNet({ turns: travelTurns("Driving is cheaper: about 18,610 PKR against about 53,916 PKR to fly.") });
  const r = await runTestItem({ caseId: "travel", modelId: OLD_MODEL_ID, rep: 2, batch: BATCH }, ENV, { fetchImpl });
  assert.equal(await r.sent, 200);
  const it = r.item;
  assert.equal(it.pass, true);
  assert.equal(it.modelCalls, 2);
  assert.equal(it.toolCalls, 3);
  assert.equal(it.runName, "Live test 2026-12-11 17:06:30 · Haiku 4.5 · run 2");
  // Haiku 4.5 prices: 2 calls x (1000 in x $1 + 200 out x $5) per 1M.
  assert.ok(Math.abs(it.cost - 0.004) < 1e-12, String(it.cost));
  assert.ok(sent.bedrockUrls.every((u) => u.includes(encodeURIComponent(OLD_MODEL_ID))));

  // Trace: every span carries the experiment, as the Langfuse SDK writes it.
  assert.equal(sent.otlp.length, 1);
  assert.equal(sent.otlp[0].headers["x-langfuse-ingestion-version"], "4");
  const spans = sent.otlp[0].body.resourceSpans[0].scopeSpans[0].spans;
  const expectedId = createHash("sha256").update(JSON.stringify(["langfuse-experiment-v1", "proj1", "ds1", it.runName])).digest("hex").slice(0, 16);
  assert.equal(await experimentIdFor({ projectId: "proj1", datasetId: "ds1", runName: it.runName }), expectedId);
  assert.equal(it.experimentId, expectedId, "the page needs it to open the compare view");
  const root = spans[0];
  for (const s of spans) {
    const a = attrsOf(s);
    assert.equal(a["langfuse.environment"], "sdk-experiment");
    assert.equal(a["langfuse.experiment.id"], expectedId);
    assert.equal(a["langfuse.experiment.name"], it.runName);
    assert.equal(a["langfuse.experiment.dataset.id"], "ds1");
    assert.equal(a["langfuse.experiment.item.id"], "tinkerers-travel");
    assert.equal(a["langfuse.experiment.item.root_observation_id"], root.spanId);
    assert.equal(a["langfuse.trace.name"], "model-test");
  }
  const ra = attrsOf(root);
  assert.match(ra["langfuse.experiment.item.expected_output"], /18,610/);
  assert.equal(ra["langfuse.observation.input"], "Islamabad to Lahore and back for 2 people: is flying or driving cheaper?");
  assert.equal(attrsOf(spans[1])["langfuse.observation.model.name"], OLD_MODEL_ID);
  assert.ok(!("langfuse.experiment.item.expected_output" in attrsOf(spans[1])), "expected output only on the root");
  // Cost split so Langfuse's breakdown shows input and output, at Haiku 4.5 prices: 1000 in x $1, 200 out x $5 per 1M.
  const cd = JSON.parse(attrsOf(spans[1])["langfuse.observation.cost_details"]);
  assert.ok(Math.abs(cd.input - 0.001) < 1e-12, JSON.stringify(cd));
  assert.ok(Math.abs(cd.output - 0.001) < 1e-12, JSON.stringify(cd));
  assert.ok(Math.abs(cd.total - (cd.input + cd.output)) < 1e-12, JSON.stringify(cd));

  // Score: on the root observation, 1 for a pass, with the reason.
  assert.equal(sent.scores.length, 1);
  const sc = sent.scores[0];
  assert.deepEqual({ ...sc, comment: undefined }, { dataType: "NUMERIC", traceId: it.traceId, observationId: spanIdFor(it.traceId, 0), name: "code_check", value: 1, comment: undefined, environment: "sdk-experiment" });
  assert.match(sc.comment, /18,610/);
});

test("a wrong answer scores 0 with the reason", async () => {
  const { fetchImpl, sent } = fakeNet({ turns: travelTurns("Flying is cheaper: 45,916 PKR against 56,100 PKR to drive.") });
  const r = await runTestItem({ caseId: "travel", modelId: MODEL_ID, rep: 1, batch: BATCH }, ENV, { fetchImpl });
  await r.sent;
  assert.equal(r.item.pass, false);
  assert.equal(sent.scores[0].value, 0);
  assert.match(sent.scores[0].comment, /didn't say driving/);
});

test("a Bedrock error is a failed item, still traced, never a crash", async () => {
  const { fetchImpl, sent } = fakeNet({ turns: [], bedrockStatus: 400 });
  const r = await runTestItem({ caseId: "umbrella", modelId: MODEL_ID, rep: 1, batch: BATCH }, ENV, { fetchImpl });
  await r.sent;
  assert.equal(r.item.pass, false);
  assert.equal(r.item.error, true);
  assert.match(r.item.why, /the run failed: Bedrock 400/);
  assert.equal(sent.otlp.length, 1);
  assert.equal(attrsOf(sent.otlp[0].body.resourceSpans[0].scopeSpans[0].spans[0])["langfuse.observation.level"], "ERROR");
  assert.equal(sent.scores[0].value, 0);
});

test("Langfuse down: the result still comes back; the send reports failure", async () => {
  const { fetchImpl } = fakeNet({ turns: travelTurns("Driving is cheaper: 18,610 vs 53,916 PKR."), langfuseStatus: 503 });
  const r = await runTestItem({ caseId: "travel", modelId: MODEL_ID, rep: 1, batch: BATCH }, ENV, { fetchImpl });
  assert.equal(r.item.pass, true);
  assert.equal(await r.sent, "failed");
});

test("no Langfuse settings: runs anyway, sends nothing", async () => {
  const { fetchImpl, sent } = fakeNet({ turns: travelTurns("Driving is cheaper: 18,610 vs 53,916 PKR.") });
  const r = await runTestItem({ caseId: "travel", modelId: MODEL_ID, rep: 1, batch: BATCH }, { ...ENV, LANGFUSE_TEST_DATASET_ID: "" }, { fetchImpl });
  assert.equal(await r.sent, "skipped");
  assert.equal(sent.otlp.length, 0);
  assert.equal(r.item.experimentId, null);
  assert.equal(r.item.pass, true);
});

test("each model and run is its own experiment; same name gives the same id", async () => {
  const names = [OLD_MODEL_ID, MODEL_ID].flatMap((m) => [1, 2].map((rep) => runNameFor(BATCH, m, rep)));
  assert.equal(new Set(names).size, 4);
  const ids = await Promise.all(names.map((runName) => experimentIdFor({ projectId: "p", datasetId: "d", runName })));
  assert.equal(new Set(ids).size, 4);
  assert.equal(await experimentIdFor({ projectId: "p", datasetId: "d", runName: names[0] }), ids[0]);
  for (const id of ids) assert.match(id, /^[0-9a-f]{16}$/);
});
