// Sends one run to Langfuse as an OpenTelemetry trace (OTLP/HTTP JSON).
// Docs: https://langfuse.com/integrations/native/opentelemetry
// The v3 ingestion API is switched off on Langfuse Cloud, so OTLP is the only write path.
import { sha256Hex } from "./sigv4.js";

// Event runs land in "tinkerers-live"; preview and local test runs in "tinkerers-test",
// so test runs never show when the environment filter is set on stage.
export const ENVIRONMENT = "tinkerers-live";
export const TEST_ENVIRONMENT = "tinkerers-test";
export const SESSION_ID = "ai-tinkerers-isb-2026-12-11";

// The trace id is made from our own run id, so any run can be found again from our logs.
export async function traceIdFor(runId) {
  return (await sha256Hex("trace:" + runId)).slice(0, 32);
}

export function spanIdFor(traceId, i) {
  // 16 hex chars, never all zero, unique per index inside one trace.
  return (traceId.slice(0, 8) + (i + 1).toString(16).padStart(8, "0")).slice(0, 16);
}

const ns = (ms) => String(BigInt(Math.round(ms)) * 1000000n);

function attr(key, value) {
  if (value === undefined || value === null) return null;
  if (typeof value === "number") return Number.isInteger(value) ? { key, value: { intValue: String(value) } } : { key, value: { doubleValue: value } };
  if (typeof value === "boolean") return { key, value: { boolValue: value } };
  if (typeof value === "string") return { key, value: { stringValue: value } };
  return { key, value: { stringValue: JSON.stringify(value) } };
}

export function buildOtlp({ runId, traceId, name, question, questionId, answer, steps, startMs, endMs, error, environment = ENVIRONMENT }) {
  const common = [
    attr("langfuse.environment", environment),
    attr("langfuse.trace.name", "live-question"),
    attr("langfuse.user.id", name),
    attr("langfuse.session.id", SESSION_ID),
    attr("langfuse.trace.tags", ["ai-tinkerers", questionId]),
    attr("langfuse.trace.metadata.run_id", runId),
    attr("langfuse.trace.metadata.question_id", questionId),
  ];
  const rootId = spanIdFor(traceId, 0);
  const spans = [
    {
      traceId,
      spanId: rootId,
      name: "live-question",
      kind: 1,
      startTimeUnixNano: ns(startMs),
      endTimeUnixNano: ns(endMs),
      attributes: [
        ...common,
        attr("langfuse.observation.type", "agent"),
        attr("langfuse.trace.input", question),
        attr("langfuse.trace.output", answer),
        attr("langfuse.observation.input", question),
        attr("langfuse.observation.output", answer),
        error ? attr("langfuse.observation.level", "ERROR") : null,
        error ? attr("langfuse.observation.status_message", error) : null,
      ].filter(Boolean),
      status: error ? { code: 2, message: error } : { code: 1 },
    },
  ];
  steps.forEach((s, i) => {
    const a = [...common];
    if (s.kind === "model") {
      const u = s.usage || {};
      const usage = { input: u.inputTokens || 0, output: u.outputTokens || 0, total: u.totalTokens || (u.inputTokens || 0) + (u.outputTokens || 0) };
      if (u.cacheReadInputTokens) usage.cache_read_input_tokens = u.cacheReadInputTokens;
      if (u.cacheWriteInputTokens) usage.cache_creation_input_tokens = u.cacheWriteInputTokens;
      a.push(
        attr("langfuse.observation.type", "generation"),
        attr("langfuse.observation.model.name", s.model),
        attr("gen_ai.system", "aws.bedrock"),
        attr("langfuse.observation.usage_details", usage),
        attr("langfuse.observation.cost_details", { total: s.cost }),
        attr("langfuse.observation.input", s.input),
        attr("langfuse.observation.output", s.output),
        attr("langfuse.observation.metadata.stop_reason", s.stopReason),
        attr("langfuse.observation.metadata.bedrock_latency_ms", s.latencyMs),
        attr("langfuse.observation.metadata.retries", s.retries),
      );
    } else {
      a.push(
        attr("langfuse.observation.type", "tool"),
        attr("langfuse.observation.input", s.args),
        attr("langfuse.observation.output", s.result),
        s.error ? attr("langfuse.observation.level", "WARNING") : null,
        s.error ? attr("langfuse.observation.status_message", s.result?.error) : null,
      );
    }
    spans.push({
      traceId,
      spanId: spanIdFor(traceId, i + 1),
      parentSpanId: rootId,
      name: s.kind === "model" ? "bedrock.converse" : `tool:${s.name}`,
      kind: s.kind === "model" ? 3 : 1,
      startTimeUnixNano: ns(s.start),
      // A span of 0 ms is fine for OTel, but give tools at least 1 ms so the timeline draws them.
      endTimeUnixNano: ns(Math.max(s.end, s.start + 1)),
      attributes: a.filter(Boolean),
    });
  });
  return {
    resourceSpans: [
      {
        resource: { attributes: [attr("service.name", "cachecanary-live"), attr("deployment.environment.name", environment)] },
        scopeSpans: [{ scope: { name: "cachecanary-live", version: "1" }, spans }],
      },
    ],
  };
}

export async function sendToLangfuse({ baseUrl, publicKey, secretKey, payload, fetchImpl = fetch }) {
  const res = await fetchImpl(`${baseUrl.replace(/\/$/, "")}/api/public/otel/v1/traces`, {
    method: "POST",
    headers: {
      "content-type": "application/json",
      authorization: "Basic " + btoa(`${publicKey}:${secretKey}`),
      // Real-time ingestion; without it new traces can take up to 10 minutes to show.
      "x-langfuse-ingestion-version": "4",
    },
    body: JSON.stringify(payload),
    signal: AbortSignal.timeout(10000),
  });
  if (!res.ok) throw new Error(`Langfuse ${res.status}: ${(await res.text()).slice(0, 200)}`);
  return res.status;
}
