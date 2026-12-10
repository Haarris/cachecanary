// Sends one run to Langfuse as an OpenTelemetry trace (OTLP/HTTP JSON).
// Docs: https://langfuse.com/integrations/native/opentelemetry
// The v3 ingestion API is switched off on Langfuse Cloud, so OTLP is the only write path.
import { sha256Hex } from "./sigv4.js";
import { costPartsUsd } from "./bedrock.js";

// Event runs land in "tinkerers-live"; preview and local test runs in "tinkerers-test",
// so test runs never show when the environment filter is set on stage.
export const ENVIRONMENT = "tinkerers-live";
export const TEST_ENVIRONMENT = "tinkerers-test";
export const SESSION_ID = "ai-tinkerers-isb-2026-12-11";
// Experiment runs use the same environment the Langfuse SDKs use for experiments, so they
// never mix with the room's runs in "tinkerers-live".
export const EXPERIMENT_ENVIRONMENT = "sdk-experiment";

// Same id the Langfuse SDKs and platform derive for a run on a dataset (langfuse-js core/utils.ts,
// createStableExperimentId): first 16 hex of SHA-256 over the JSON array below. Keep the layout.
export async function experimentIdFor({ projectId, datasetId, runName }) {
  return (await sha256Hex(JSON.stringify(["langfuse-experiment-v1", projectId, datasetId, runName]))).slice(0, 16);
}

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

// experiment (optional): { id, name, metadata, datasetId, itemId, itemMetadata, expectedOutput }.
// Written the way the Langfuse SDK experiment runner writes it (langfuse-js ExperimentManager.runItem):
// the experiment attributes go on every span, expected output only on the root.
export function buildOtlp({ runId, traceId, name, question, questionId, answer, steps, startMs, endMs, error, environment = ENVIRONMENT, traceName = "live-question", tags = [], experiment }) {
  const rootId = spanIdFor(traceId, 0);
  const json = (v) => (v === undefined || v === null ? undefined : typeof v === "string" ? v : JSON.stringify(v));
  const common = [
    attr("langfuse.environment", environment),
    attr("langfuse.trace.name", traceName),
    attr("langfuse.user.id", name),
    attr("langfuse.session.id", SESSION_ID),
    attr("langfuse.trace.tags", ["ai-tinkerers", questionId, ...tags]),
    attr("langfuse.trace.metadata.run_id", runId),
    attr("langfuse.trace.metadata.question_id", questionId),
    ...(experiment
      ? [
          attr("langfuse.experiment.id", experiment.id),
          attr("langfuse.experiment.name", experiment.name),
          attr("langfuse.experiment.metadata", json(experiment.metadata)),
          attr("langfuse.experiment.dataset.id", experiment.datasetId),
          attr("langfuse.experiment.item.id", experiment.itemId),
          attr("langfuse.experiment.item.metadata", json(experiment.itemMetadata)),
          attr("langfuse.experiment.item.root_observation_id", rootId),
        ]
      : []),
  ].filter(Boolean);
  const spans = [
    {
      traceId,
      spanId: rootId,
      name: traceName,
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
        experiment ? attr("langfuse.experiment.item.expected_output", json(experiment.expectedOutput)) : null,
        experiment ? attr("langfuse.observation.metadata.experiment_run_name", experiment.name) : null,
        experiment ? attr("langfuse.observation.metadata.dataset_item_id", experiment.itemId) : null,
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
        attr("langfuse.observation.cost_details", { ...costPartsUsd(u, s.model), total: s.cost }),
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

// A score on the run's root observation, e.g. the code check: 1 passed, 0 failed.
export async function sendScore({ baseUrl, publicKey, secretKey, score, fetchImpl = fetch }) {
  const res = await fetchImpl(`${baseUrl.replace(/\/$/, "")}/api/public/scores`, {
    method: "POST",
    headers: { "content-type": "application/json", authorization: "Basic " + btoa(`${publicKey}:${secretKey}`) },
    body: JSON.stringify({ dataType: "NUMERIC", ...score }),
    signal: AbortSignal.timeout(10000),
  });
  if (!res.ok) throw new Error(`Langfuse score ${res.status}: ${(await res.text()).slice(0, 200)}`);
  return res.status;
}
