// One-off setup for the live model test: creates (or updates) the Langfuse dataset and its items.
// Safe to run again: dataset items have fixed ids, so a re-run updates them instead of adding copies.
// Usage: LANGFUSE_PUBLIC_KEY=... LANGFUSE_SECRET_KEY=... node worker/setup_langfuse_dataset.mjs
import { TEST_CASES, DATASET, itemIdFor as itemId } from "./modeltest.js";

const base = (process.env.LANGFUSE_BASE_URL || "https://us.cloud.langfuse.com").replace(/\/$/, "");
const auth = "Basic " + Buffer.from(`${process.env.LANGFUSE_PUBLIC_KEY}:${process.env.LANGFUSE_SECRET_KEY}`).toString("base64");

async function call(method, path, body) {
  const res = await fetch(base + path, { method, headers: { authorization: auth, "content-type": "application/json" }, body: body ? JSON.stringify(body) : undefined });
  const text = await res.text();
  if (!res.ok) throw new Error(`${method} ${path} -> ${res.status}: ${text.slice(0, 300)}`);
  return text ? JSON.parse(text) : null;
}

let ds;
try {
  ds = await call("GET", `/api/public/v2/datasets/${encodeURIComponent(DATASET)}`);
} catch (e) {
  if (!/-> 404/.test(e.message)) throw e;
  ds = await call("POST", "/api/public/v2/datasets", {
    name: DATASET,
    description: "AI Tinkerers Islamabad, 11 Dec 2026: the room's three questions plus three trick cases, run live on the old and new Haiku and scored by code checks.",
  });
}
for (const [caseId, c] of Object.entries(TEST_CASES)) {
  await call("POST", "/api/public/dataset-items", {
    datasetName: DATASET,
    id: itemId(caseId),
    input: { question: c.label },
    expectedOutput: { passes_if: c.expect },
    metadata: { case: caseId, trick: c.trick },
  });
}
console.log(JSON.stringify({ datasetId: ds.id, name: ds.name, items: Object.keys(TEST_CASES).map(itemId) }));

