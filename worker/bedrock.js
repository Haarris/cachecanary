// Bedrock Converse client with retry on throttling and overload.
// API: https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html
import { signRequest } from "./sigv4.js";

export const MODEL_ID = "us.anthropic.claude-haiku-5-5";
export const OLD_MODEL_ID = "us.anthropic.claude-haiku-4-5-20251001-v1:0";

// USD per 1M tokens, Anthropic list prices (platform.claude.com/docs/en/about-claude/pricing,
// checked 9 Dec 2026). Cache read and write use the standard 0.1x and 1.25x multipliers.
export const MODELS = {
  [MODEL_ID]: { label: "Haiku 5.5", price: { input: 0.1, output: 0.5, cacheRead: 0.01, cacheWrite: 0.125 } },
  [OLD_MODEL_ID]: { label: "Haiku 4.5", price: { input: 1, output: 5, cacheRead: 0.1, cacheWrite: 1.25 } },
};
export const PRICE = MODELS[MODEL_ID].price;

// Cost split the way Langfuse shows it (keys match usage_details), so its breakdown fills in.
export function costPartsUsd(usage = {}, modelId = MODEL_ID) {
  const p = (MODELS[modelId] || MODELS[MODEL_ID]).price;
  const m = 1e6;
  const parts = { input: ((usage.inputTokens || 0) * p.input) / m, output: ((usage.outputTokens || 0) * p.output) / m };
  if (usage.cacheReadInputTokens) parts.cache_read_input_tokens = (usage.cacheReadInputTokens * p.cacheRead) / m;
  if (usage.cacheWriteInputTokens) parts.cache_creation_input_tokens = (usage.cacheWriteInputTokens * p.cacheWrite) / m;
  parts.total = costUsd(usage, modelId);
  return parts;
}

export function costUsd(usage = {}, modelId = MODEL_ID) {
  const p = (MODELS[modelId] || MODELS[MODEL_ID]).price;
  const m = 1e6;
  return (
    ((usage.inputTokens || 0) * p.input +
      (usage.outputTokens || 0) * p.output +
      (usage.cacheReadInputTokens || 0) * p.cacheRead +
      (usage.cacheWriteInputTokens || 0) * p.cacheWrite) /
    m
  );
}

const RETRY_STATUS = new Set([429, 500, 502, 503, 504, 529]);

export function isRetryable(status, errType = "") {
  return RETRY_STATUS.has(status) || /Throttling|ServiceUnavailable|ModelNotReady|InternalServer/i.test(errType);
}

// Exponential backoff with full jitter, capped so a phone never waits too long.
export function backoffMs(attempt, rand = Math.random) {
  const cap = Math.min(4000, 400 * 2 ** attempt);
  return Math.floor(rand() * cap) + 200;
}

export function makeBedrock({
  accessKeyId,
  secretAccessKey,
  sessionToken,
  region = "us-east-2",
  modelId = MODEL_ID,
  fetchImpl = fetch,
  sleep = (ms) => new Promise((r) => setTimeout(r, ms)),
  maxAttempts = 4,
  timeoutMs = 20000,
  rand = Math.random,
}) {
  const url = `https://bedrock-runtime.${region}.amazonaws.com/model/${encodeURIComponent(modelId)}/converse`;
  return async function converse(payload) {
    const body = JSON.stringify(payload);
    let last;
    for (let attempt = 0; attempt < maxAttempts; attempt++) {
      const { headers } = await signRequest({
        method: "POST",
        url,
        body,
        headers: { "content-type": "application/json" },
        region,
        service: "bedrock",
        accessKeyId,
        secretAccessKey,
        sessionToken,
      });
      let res;
      try {
        res = await fetchImpl(url, { method: "POST", headers, body, signal: AbortSignal.timeout(timeoutMs) });
      } catch (e) {
        last = new Error(`Bedrock network error: ${e.message}`);
        if (attempt < maxAttempts - 1) {
          await sleep(backoffMs(attempt, rand));
          continue;
        }
        throw last;
      }
      if (res.ok) {
        const data = await res.json();
        return { ...data, retries: attempt };
      }
      const text = await res.text();
      const errType = res.headers.get("x-amzn-errortype") || text.slice(0, 200);
      last = new Error(`Bedrock ${res.status}: ${errType}`);
      last.status = res.status;
      if (!isRetryable(res.status, errType) || attempt === maxAttempts - 1) throw last;
      const ra = Number(res.headers.get("retry-after"));
      await sleep(ra > 0 && ra <= 5 ? ra * 1000 : backoffMs(attempt, rand));
    }
    throw last;
  };
}
