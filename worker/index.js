// cachecanary.com Worker. /api/live/* runs the AI Tinkerers live demo; everything else is
// the static site in site/, served exactly as before.
import { makeBedrock, MODEL_ID } from "./bedrock.js";
import { QUESTIONS, runAgent, summarize } from "./agent.js";
import { buildOtlp, sendToLangfuse, traceIdFor, ENVIRONMENT, TEST_ENVIRONMENT } from "./langfuse.js";
import { cleanName, isOpen, sameSecret, isDeviceId, readCookie, LIMITS } from "./rules.js";
import { TEST_CASES, TEST_MODELS, REPEATS, modelLabel } from "./modeltest.js";
import { runTestItem, validateTestRequest } from "./modeltest_run.js";

export { LiveState } from "./live_state.js";

const COOKIE = "cc_live";

function json(data, status = 200, extra = {}) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "content-type": "application/json; charset=utf-8", "cache-control": "no-store", "x-content-type-options": "nosniff", ...extra },
  });
}

function randomHex(bytes = 16) {
  return [...crypto.getRandomValues(new Uint8Array(bytes))].map((b) => b.toString(16).padStart(2, "0")).join("");
}

function state(env) {
  return env.LIVE.get(env.LIVE.idFromName("global"));
}

function isPreview(request, env) {
  return sameSecret(request.headers.get("x-live-preview") || "", env.PREVIEW_KEY || "");
}

function openNow(env, now = Date.now()) {
  return isOpen(now, env.LIVE_OPEN_FROM, env.LIVE_OPEN_UNTIL);
}

// What a phone sees for each step: no raw prompts, just the shape of the run.
export function publicSteps(steps) {
  const t0 = Math.min(...steps.map((s) => s.start));
  return steps.map((s) =>
    s.kind === "model"
      ? { kind: "model", name: s.name, at: s.start - t0, ms: s.end - s.start, inTok: s.usage?.inputTokens || 0, outTok: s.usage?.outputTokens || 0, cacheTok: s.usage?.cacheReadInputTokens || 0, cost: s.cost, stop: s.stopReason, retries: s.retries }
      : { kind: "tool", name: s.name, at: s.start - t0, ms: Math.max(1, s.end - s.start), args: s.args, preview: JSON.stringify(s.result).slice(0, 160), error: s.error },
  );
}

async function handleRun(request, env, ctx) {
  const origin = request.headers.get("origin");
  if (origin && origin !== new URL(request.url).origin) return json({ ok: false, reason: "origin" }, 403);
  const len = Number(request.headers.get("content-length") || 0);
  if (len > 2048) return json({ ok: false, reason: "too_big" }, 413);

  const preview = isPreview(request, env);
  if (!preview && !openNow(env)) return json({ ok: false, reason: "closed" }, 200);

  let body;
  try {
    const text = await request.text();
    if (text.length > 2048) return json({ ok: false, reason: "too_big" }, 413);
    body = JSON.parse(text);
  } catch {
    return json({ ok: false, reason: "bad_request" }, 400);
  }
  const qid = body?.questionId;
  if (typeof qid !== "string" || !Object.hasOwn(QUESTIONS, qid)) return json({ ok: false, reason: "bad_question" }, 400);
  const name = cleanName(body?.name);

  let device = readCookie(request.headers.get("cookie"), COOKIE);
  const newDevice = !isDeviceId(device);
  if (newDevice) device = randomHex(16);
  const setCookie = newDevice ? { "set-cookie": `${COOKIE}=${device}; Path=/api/live; Max-Age=604800; HttpOnly; Secure; SameSite=Strict` } : {};

  const runId = randomHex(16);
  const cap = preview ? LIMITS.previewCap : Number(env.LIVE_CAP || LIMITS.defaultCap);
  const live = state(env);
  const r = await live.reserve({ runId, device, name, qid, preview, cap });
  if (!r.ok) return json({ ok: false, reason: r.reason }, 200, setCookie);

  const converse = makeBedrock({
    accessKeyId: env.AWS_ACCESS_KEY_ID,
    secretAccessKey: env.AWS_SECRET_ACCESS_KEY,
    region: env.AWS_REGION || "us-east-2",
  });
  const traceId = await traceIdFor(runId);
  const startMs = Date.now();
  let result;
  let error = null;
  try {
    result = await runAgent({ questionId: qid, converse });
  } catch (e) {
    error = String(e.message || e).slice(0, 300);
  }
  const endMs = Date.now();
  const steps = result?.steps || [];
  const stats = steps.length ? summarize(steps) : {};
  await live.finish({ runId, status: error ? "failed" : "done", stats });

  if (env.LANGFUSE_PUBLIC_KEY && env.LANGFUSE_SECRET_KEY) {
    const payload = buildOtlp({
      runId, traceId, name, question: QUESTIONS[qid].label, questionId: qid,
      answer: result?.answer || "", steps, startMs, endMs, error,
      environment: preview ? TEST_ENVIRONMENT : env.LANGFUSE_ENVIRONMENT || ENVIRONMENT,
    });
    ctx.waitUntil(
      sendToLangfuse({ baseUrl: env.LANGFUSE_BASE_URL, publicKey: env.LANGFUSE_PUBLIC_KEY, secretKey: env.LANGFUSE_SECRET_KEY, payload })
        .catch((e) => console.error("langfuse send failed", runId, e.message)),
    );
  }

  if (error) {
    console.error("run failed", runId, error);
    return json({ ok: false, reason: "error", runId: runId.slice(0, 8) }, 200, setCookie);
  }
  return json(
    {
      ok: true,
      runId: runId.slice(0, 8),
      traceId,
      name,
      model: MODEL_ID,
      question: result.question,
      answer: result.answer,
      steps: publicSteps(steps),
      totals: stats,
      left: r.left,
    },
    200,
    setCookie,
  );
}

// The live model test (stage only, preview key required). One request runs one item, so each
// request stays small; the page fires them all at once. Never counted on the wall or the cap.
function testPlan(env) {
  const base = (env.LANGFUSE_BASE_URL || "").replace(/\/$/, "");
  return {
    ok: true,
    cases: Object.entries(TEST_CASES).map(([id, c]) => ({ id, label: c.label, short: c.short, trick: c.trick, expect: c.expect })),
    models: TEST_MODELS.map((id) => ({ id, label: modelLabel(id) })),
    repeats: REPEATS,
    langfuse: base && env.LANGFUSE_PROJECT_ID && env.LANGFUSE_TEST_DATASET_ID ? `${base}/project/${env.LANGFUSE_PROJECT_ID}/datasets/${env.LANGFUSE_TEST_DATASET_ID}` : null,
    // Langfuse's side-by-side view: results?baseline=<experiment id>&c=<id>&c=<id> (langfuse/langfuse
    // web/src/features/experiments/utils/experimentUrlTranslation.ts). The page adds the ids after a run.
    langfuseCompare: base && env.LANGFUSE_PROJECT_ID && env.LANGFUSE_TEST_DATASET_ID ? `${base}/project/${env.LANGFUSE_PROJECT_ID}/experiments/results` : null,
  };
}

async function handleTest(request, env, ctx) {
  const origin = request.headers.get("origin");
  if (origin && origin !== new URL(request.url).origin) return json({ ok: false, reason: "origin" }, 403);
  if (!isPreview(request, env)) return json({ ok: false, reason: "forbidden" }, 403);
  if (Number(request.headers.get("content-length") || 0) > 1024) return json({ ok: false, reason: "too_big" }, 413);
  let body;
  try {
    const text = await request.text();
    if (text.length > 1024) return json({ ok: false, reason: "too_big" }, 413);
    body = JSON.parse(text);
  } catch {
    return json({ ok: false, reason: "bad_request" }, 400);
  }
  const bad = validateTestRequest(body);
  if (bad) return json({ ok: false, reason: bad }, 400);
  const { item } = await runTestItem({ caseId: body.caseId, modelId: body.modelId, rep: body.rep, batch: body.batch }, env, { waitUntil: (p) => ctx.waitUntil(p) });
  return json({ ok: true, ...item });
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    if (!url.pathname.startsWith("/api/")) return env.ASSETS.fetch(request);

    try {
      if (url.pathname === "/api/live/status" && request.method === "GET") {
        const preview = isPreview(request, env);
        return json({
          open: preview || openNow(env),
          preview,
          opens: env.LIVE_OPEN_FROM,
          questions: Object.entries(QUESTIONS).map(([id, q]) => ({ id, label: q.label, short: q.short })),
          perDevice: LIMITS.perDevice,
        });
      }
      if (url.pathname === "/api/live/run") {
        if (request.method !== "POST") return json({ ok: false, reason: "method" }, 405, { allow: "POST" });
        return await handleRun(request, env, ctx);
      }
      if (url.pathname === "/api/live/test/plan" && request.method === "GET") {
        if (!isPreview(request, env)) return json({ ok: false, reason: "forbidden" }, 403);
        return json(testPlan(env));
      }
      if (url.pathname === "/api/live/test") {
        if (request.method !== "POST") return json({ ok: false, reason: "method" }, 405, { allow: "POST" });
        return await handleTest(request, env, ctx);
      }
      if (url.pathname === "/api/live/wall" && request.method === "GET") {
        const preview = isPreview(request, env);
        const minutes = Number(env.LIVE_WALL_MINUTES || 120);
        return json(await state(env).wall({ preview, windowMs: (minutes > 0 ? minutes : 120) * 60000 }));
      }
      return json({ ok: false, reason: "not_found" }, 404);
    } catch (e) {
      console.error("live api error", e && e.stack);
      return json({ ok: false, reason: "error" }, 500);
    }
  },
};
