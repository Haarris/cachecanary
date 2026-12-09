// The tiny agent behind cachecanary.com/live: fixed questions, canned tools, a real model.
// Tools answer from data in this file, so no outside website can fail on stage.
import { costUsd, MODEL_ID } from "./bedrock.js";

export const SYSTEM_PROMPT =
  "You are a helpful assistant in a live demo. Always use the tools to get facts and never guess. " +
  "When one tool's result points to another source, follow it. " +
  "Do any maths silently. Answer in at most three short sentences, in plain words, with the key numbers.";

const NEWS = [
  { title: "Northwind Logistics opens a cold-storage hub in Lahore", url: "https://news.example/northwind-lahore-hub", date: "2026-11-28" },
  { title: "Northwind Logistics names a new head of operations", url: "https://news.example/northwind-new-coo", date: "2026-11-12" },
];

const PAGES = {
  "https://news.example/northwind-lahore-hub":
    "Northwind Logistics opened a 40,000 square foot cold-storage hub in Lahore on 28 Nov. It says the hub cuts delivery times for frozen food to Punjab cities from 3 days to 1, and it is hiring 120 people.",
  "https://news.example/northwind-new-coo":
    "Northwind Logistics named Sana Malik head of operations on 12 Nov. She joins from a large courier firm, where she ran the move to route-planning software.",
};

export const TOOLS = {
  search_news: {
    description: "Search recent news. Returns titles, dates and URLs. Read a page to get the details.",
    schema: { type: "object", properties: { query: { type: "string" } }, required: ["query"] },
    run: ({ query }) => ({ query, results: /northwind/i.test(query || "") ? NEWS : [] }),
  },
  read_page: {
    description: "Read the text of a news page by its URL.",
    schema: { type: "object", properties: { url: { type: "string" } }, required: ["url"] },
    run: ({ url }) => (PAGES[url] ? { url, text: PAGES[url] } : { url, error: "page not found" }),
  },
  get_company_facts: {
    description: "Basic facts about a company: what it does, size, customers.",
    schema: { type: "object", properties: { company: { type: "string" } }, required: ["company"] },
    run: ({ company }) =>
      /northwind/i.test(company || "")
        ? { company: "Northwind Logistics", does: "Trucking and warehousing for food and retail brands", employees: 850, cities: ["Karachi", "Lahore", "Islamabad"], biggest_customers: "grocery chains" }
        : { company, error: "no record" },
  },
  get_event: {
    description: "Look up an event by name: city, date, start time, indoor or outdoor.",
    schema: { type: "object", properties: { name: { type: "string" } }, required: ["name"] },
    run: ({ name }) => ({ name: "AI Tinkerers Islamabad, December meetup", city: "Islamabad", date: "2026-12-11", starts: "17:00", ends: "19:30", setting: "indoor venue, short walk from parking" }),
  },
  get_weather: {
    description: "Hourly weather for a city on a date.",
    schema: { type: "object", properties: { city: { type: "string" }, date: { type: "string" } }, required: ["city", "date"] },
    run: ({ city, date }) => ({
      city,
      date,
      hours: [
        { time: "17:00", temp_c: 14, rain_chance: 10, sky: "clear" },
        { time: "19:00", temp_c: 11, rain_chance: 15, sky: "clear" },
        { time: "21:00", temp_c: 9, rain_chance: 20, sky: "some cloud" },
      ],
    }),
  },
  flight_prices: {
    description: "Cheapest return (round-trip) ticket per person between two cities, plus airport taxis per person for the whole trip.",
    schema: { type: "object", properties: { from: { type: "string" }, to: { type: "string" } }, required: ["from", "to"] },
    run: ({ from, to }) => ({ from, to, cheapest_return_ticket_pkr_per_person: 38500, flight_time_each_way: "1h", airport_taxis_pkr_per_person_for_the_whole_trip: 3000 }),
  },
  route_distance: {
    description: "One-way driving distance, time and motorway toll between two cities.",
    schema: { type: "object", properties: { from: { type: "string" }, to: { type: "string" } }, required: ["from", "to"] },
    run: ({ from, to }) => ({ from, to, one_way_km: 375, one_way_hours: 4.5, motorway_toll_pkr_one_way: 2400 }),
  },
  fuel_price: {
    description: "Petrol price per litre and a typical car's fuel use.",
    schema: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
    run: ({ city }) => ({ city, petrol_pkr_per_litre: 265, typical_car_km_per_litre: 13 }),
  },
};

export const QUESTIONS = {
  brief: {
    label: "Brief me on Northwind Logistics before my sales call tomorrow.",
    short: "Company brief",
    tools: ["search_news", "read_page", "get_company_facts"],
  },
  umbrella: {
    label: "Do I need an umbrella for the AI Tinkerers meetup tonight?",
    short: "Umbrella check",
    tools: ["get_event", "get_weather"],
  },
  travel: {
    label: "Islamabad to Lahore and back for 2 people: is flying or driving cheaper?",
    short: "Fly or drive",
    tools: ["flight_prices", "route_distance", "fuel_price"],
  },
};

export function toolConfig(names) {
  return {
    tools: names.map((n) => ({ toolSpec: { name: n, description: TOOLS[n].description, inputSchema: { json: TOOLS[n].schema } } })),
    toolChoice: { auto: {} },
  };
}

export function runTool(allowed, name, input) {
  if (!allowed.includes(name) || !TOOLS[name]) return { error: `unknown tool ${name}` };
  try {
    return TOOLS[name].run(input || {});
  } catch (e) {
    return { error: String(e.message || e) };
  }
}

const clone = (x) => JSON.parse(JSON.stringify(x));

// Runs the loop and records every model call and tool call as a step.
export async function runAgent({ questionId, converse, now = () => Date.now(), maxTurns = 6, maxTokens = 1200 }) {
  const q = QUESTIONS[questionId];
  if (!q) throw new Error("unknown question");
  const cfg = toolConfig(q.tools);
  const messages = [{ role: "user", content: [{ text: q.label }] }];
  const steps = [];
  let answer = "";
  let modelCalls = 0;

  for (let turn = 0; turn < maxTurns; turn++) {
    const input = clone(messages);
    const start = now();
    const res = await converse({
      system: [{ text: SYSTEM_PROMPT }],
      messages,
      toolConfig: cfg,
      inferenceConfig: { maxTokens },
    });
    const end = now();
    modelCalls++;
    const msg = res.output?.message || { role: "assistant", content: [] };
    messages.push(msg);
    const usage = res.usage || {};
    steps.push({
      kind: "model",
      name: `Model call ${modelCalls}`,
      model: MODEL_ID,
      start,
      end,
      latencyMs: res.metrics?.latencyMs ?? end - start,
      usage,
      cost: costUsd(usage),
      stopReason: res.stopReason,
      retries: res.retries || 0,
      input,
      output: msg.content,
    });

    const uses = (msg.content || []).filter((c) => c.toolUse).map((c) => c.toolUse);
    if (res.stopReason !== "tool_use" || uses.length === 0) {
      answer = (msg.content || []).filter((c) => typeof c.text === "string").map((c) => c.text).join("\n").trim();
      if (res.stopReason === "max_tokens" && answer) answer += " … (cut off at the output limit)";
      break;
    }
    const results = [];
    for (const u of uses) {
      const s = now();
      const out = runTool(q.tools, u.name, u.input);
      const e = now();
      steps.push({ kind: "tool", name: u.name, start: s, end: e, args: u.input, result: out, error: !!out.error });
      results.push({ toolResult: { toolUseId: u.toolUseId, content: [{ json: out }], status: out.error ? "error" : "success" } });
    }
    messages.push({ role: "user", content: results });
  }
  if (!answer) answer = "The agent ran out of steps before it answered.";
  return { question: q.label, answer, steps };
}

export function summarize(steps) {
  const models = steps.filter((s) => s.kind === "model");
  const tools = steps.filter((s) => s.kind === "tool");
  const sum = (f) => models.reduce((a, s) => a + (s.usage?.[f] || 0), 0);
  const start = Math.min(...steps.map((s) => s.start));
  const end = Math.max(...steps.map((s) => s.end));
  return {
    modelCalls: models.length,
    toolCalls: tools.length,
    inputTokens: sum("inputTokens"),
    outputTokens: sum("outputTokens"),
    cacheReadTokens: sum("cacheReadInputTokens"),
    cost: models.reduce((a, s) => a + s.cost, 0),
    ms: steps.length ? end - start : 0,
    modelMs: models.reduce((a, s) => a + (s.end - s.start), 0),
    toolErrors: tools.filter((t) => t.error).length,
    retries: models.reduce((a, s) => a + s.retries, 0),
  };
}
