// Runs one planned item of the live model test (one case, one model, one repeat) and records it
// in Langfuse as an item of a dataset experiment, with the code check as a score.
import { makeBedrock } from "./bedrock.js";
import { runAgent, summarize } from "./agent.js";
import { TEST_CASES, TEST_MODELS, REPEATS, itemIdFor, modelLabel } from "./modeltest.js";
import { buildOtlp, sendToLangfuse, sendScore, traceIdFor, spanIdFor, experimentIdFor, EXPERIMENT_ENVIRONMENT } from "./langfuse.js";

const BATCH_RE = /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$/;

export function validateTestRequest(body) {
  const { caseId, modelId, rep, batch } = body || {};
  if (typeof caseId !== "string" || !Object.hasOwn(TEST_CASES, caseId)) return "bad_case";
  if (!TEST_MODELS.includes(modelId)) return "bad_model";
  if (!Number.isInteger(rep) || rep < 1 || rep > REPEATS) return "bad_rep";
  if (typeof batch !== "string" || !BATCH_RE.test(batch)) return "bad_batch";
  return null;
}

export const runNameFor = (batch, modelId, rep) => `Live test ${batch} · ${modelLabel(modelId)} · run ${rep}`;

function randomHex(bytes = 16) {
  return [...crypto.getRandomValues(new Uint8Array(bytes))].map((b) => b.toString(16).padStart(2, "0")).join("");
}

// env: AWS and Langfuse settings. waitUntil: lets the Worker finish sending after it replies.
export async function runTestItem({ caseId, modelId, rep, batch }, env, { waitUntil = (p) => p, fetchImpl } = {}) {
  const c = TEST_CASES[caseId];
  const converse = makeBedrock({
    accessKeyId: env.AWS_ACCESS_KEY_ID,
    secretAccessKey: env.AWS_SECRET_ACCESS_KEY,
    region: env.AWS_REGION || "us-east-2",
    modelId,
    ...(fetchImpl ? { fetchImpl } : {}),
  });
  const runId = randomHex(16);
  const traceId = await traceIdFor(runId);
  const startMs = Date.now();
  let result;
  let error = null;
  try {
    result = await runAgent({ question: c, modelId, converse, ...(fetchImpl ? { fetchImpl } : {}) });
  } catch (e) {
    error = String(e.message || e).slice(0, 300);
  }
  const endMs = Date.now();
  const steps = result?.steps || [];
  const stats = steps.length ? summarize(steps) : { modelCalls: 0, toolCalls: 0, cost: 0, ms: endMs - startMs, retries: 0 };
  const verdict = error ? { pass: false, why: "the run failed: " + error.slice(0, 120) } : c.check(result.answer, steps);
  const runName = runNameFor(batch, modelId, rep);

  let sent = Promise.resolve("skipped");
  let experimentId = null;
  if (env.LANGFUSE_PUBLIC_KEY && env.LANGFUSE_SECRET_KEY && env.LANGFUSE_PROJECT_ID && env.LANGFUSE_TEST_DATASET_ID) {
    const lf = { baseUrl: env.LANGFUSE_BASE_URL, publicKey: env.LANGFUSE_PUBLIC_KEY, secretKey: env.LANGFUSE_SECRET_KEY, ...(fetchImpl ? { fetchImpl } : {}) };
    experimentId = await experimentIdFor({ projectId: env.LANGFUSE_PROJECT_ID, datasetId: env.LANGFUSE_TEST_DATASET_ID, runName });
    const payload = buildOtlp({
      runId, traceId, name: "model-test", question: c.label, questionId: caseId,
      answer: result?.answer || "", steps, startMs, endMs, error,
      environment: EXPERIMENT_ENVIRONMENT,
      traceName: "model-test",
      tags: ["model-test", modelLabel(modelId)],
      experiment: {
        id: experimentId,
        name: runName,
        metadata: { model: modelId, repeat: rep, batch },
        datasetId: env.LANGFUSE_TEST_DATASET_ID,
        itemId: itemIdFor(caseId),
        itemMetadata: { case: caseId, trick: c.trick },
        expectedOutput: { passes_if: c.expect },
      },
    });
    sent = sendToLangfuse({ ...lf, payload })
      .then(() =>
        sendScore({
          ...lf,
          score: { traceId, observationId: spanIdFor(traceId, 0), name: "code_check", value: verdict.pass ? 1 : 0, comment: verdict.why, environment: EXPERIMENT_ENVIRONMENT },
        }),
      )
      .catch((e) => {
        console.error("langfuse model-test send failed", runId, e.message);
        return "failed";
      });
    waitUntil(sent);
  }

  return {
    item: { caseId, modelId, rep, batch, runName, experimentId, traceId, pass: verdict.pass, why: verdict.why, answer: result?.answer || "", error: !!error, cost: stats.cost, ms: stats.ms, modelCalls: stats.modelCalls, toolCalls: stats.toolCalls, retries: stats.retries },
    sent,
  };
}
