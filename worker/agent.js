// The tiny agent behind cachecanary.com/live: fixed questions, a real model, real data.
// Weather is a live forecast (Open-Meteo, with a saved copy if the call fails). The other tools
// answer from facts checked by hand on 9 Dec 2026, each with its source and date.
import { costUsd, MODEL_ID } from "./bedrock.js";

export const SYSTEM_PROMPT =
  "You are a helpful assistant in a live demo. Always use the tools to get facts and never guess. " +
  "When one tool's result points to another source, follow it. " +
  "Do any maths silently. Answer in at most three short sentences, in plain words, with the key numbers.";

// ---------- Company brief: Systems Limited (public sources, checked 9 Dec 2026) ----------
const NEWS = [
  { title: "Systems Limited board approves buying up to 49% of US-based Systems Americas", outlet: "ProPakistani", date: "2026-12-07", url: "https://propakistani.pk/2026/12/07/systems-limited-board-approves-up-to-49-stake-in-us-based-systems-americas/" },
  { title: "Systems Limited's 9-month profit rises 14% to Rs 9.1 billion", outlet: "ProPakistani", date: "2026-10-26", url: "https://propakistani.pk/2026/10/26/systems-limiteds-9-month-profit-rises-14-to-rs-9-1-billion/" },
];

const PAGES = {
  [NEWS[0].url]:
    "7 Dec 2026. Systems Limited's board, meeting on 4 Dec, approved investing in up to 49% of Systems Americas Inc., the US business being carved out of Visionet Inc., a related party. " +
    "The investment goes through its Singapore arm, Systems Global Pte, in cash or in kind. The board also approved moving its 100% stake in Confiz LLC (USA) to Systems West Inc. at book value. " +
    "Both steps still need shareholder and regulatory approval, and no price was disclosed.",
  [NEWS[1].url]:
    "26 Oct 2026. Systems Limited's consolidated revenue for the nine months to 30 Sep 2026 was Rs 76.5 billion, up 33%, and profit after tax was Rs 9.1 billion, up 14%. " +
    "Sales grew 41% in North America and 26% in the Middle East. Gross margin in the third quarter fell to 25%, from about 30% a year earlier, and admin costs rose 42%.",
};

const COMPANY = {
  company: "Systems Limited",
  does: "IT services: software development, digital and core-banking projects, and business process outsourcing",
  headquarters: "Lahore, Pakistan",
  founded: 1977,
  listed: "Pakistan Stock Exchange (SYS)",
  ceo: "Asif Peer",
  markets: ["Pakistan", "North America", "UK and Europe", "Middle East"],
  share_of_revenue_from_exports: "about 75%",
  last_full_year: "2025 (consolidated): revenue Rs 80.4 billion, profit after tax Rs 11.0 billion, up 48%",
  sources: ["Business Recorder, 7 Dec 2026", "ProPakistani, 7 Apr 2026"],
};

// ---------- Meetup weather: live forecast ----------
export const EVENT = {
  name: "AI Tinkerers Islamabad, December demo meetup",
  city: "Islamabad",
  venue: "Daftarkhwan (indoor co-working space)",
  date: "2026-12-11",
  starts: "17:00",
  ends: "19:30",
  latitude: 33.69,
  longitude: 73.05,
};

// Open-Meteo forecast for the meetup evening, saved 9 Dec 2026, used only if the live call fails.
const SAVED_FORECAST = {
  date: "2026-12-11",
  hours: [
    ["17:00", 13.4, 8, 0, 6.3], ["18:00", 12.4, 4, 0, 8.4], ["19:00", 11.8, 2, 0, 7.4], ["20:00", 11.1, 0, 0, 5.3],
  ].map(([time, temp_c, rain_chance, rain_mm, wind_kmh]) => ({ time, temp_c, rain_chance, rain_mm, wind_kmh, sky: "clear" })),
};

// WMO weather codes, as listed in the Open-Meteo docs.
export function skyFor(code) {
  if (code === 0) return "clear";
  if (code <= 3) return "some cloud";
  if (code <= 48) return "fog";
  if (code <= 57) return "drizzle";
  if (code <= 67) return "rain";
  if (code <= 77) return "snow";
  if (code <= 82) return "rain showers";
  if (code <= 86) return "snow showers";
  return "thunderstorm";
}

const ATTRIBUTION = "Weather data by Open-Meteo.com (CC BY 4.0)";
const DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

export async function getWeather({ city, date } = {}, { fetchImpl = (u, o) => fetch(u, o), timeoutMs = 3000 } = {}) {
  const day = DATE_RE.test(date || "") ? date : EVENT.date;
  const url =
    "https://api.open-meteo.com/v1/forecast?latitude=" + EVENT.latitude + "&longitude=" + EVENT.longitude +
    "&hourly=temperature_2m,precipitation_probability,precipitation,weather_code,wind_speed_10m" +
    "&timezone=Asia%2FKarachi&start_date=" + day + "&end_date=" + day;
  try {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);
    let res;
    try {
      res = await fetchImpl(url, { signal: ctrl.signal, headers: { accept: "application/json" } });
    } finally {
      clearTimeout(timer);
    }
    if (!res.ok) throw new Error("forecast HTTP " + res.status);
    const h = (await res.json()).hourly;
    const hours = [];
    for (let i = 0; i < (h?.time?.length || 0); i++) {
      const time = String(h.time[i]).slice(11, 16);
      if (time < "17:00" || time > "20:00") continue;
      hours.push({ time, temp_c: h.temperature_2m[i], rain_chance: h.precipitation_probability[i], rain_mm: h.precipitation[i], wind_kmh: h.wind_speed_10m[i], sky: skyFor(h.weather_code[i]) });
    }
    if (!hours.length) throw new Error("no forecast hours");
    return { city: city || EVENT.city, date: day, source: "Open-Meteo live forecast", attribution: ATTRIBUTION, hours };
  } catch (e) {
    if (day !== SAVED_FORECAST.date) return { city, date: day, error: "forecast unavailable" };
    return { city: city || EVENT.city, date: day, source: "Open-Meteo forecast saved on 9 Dec 2026 (live call failed)", attribution: ATTRIBUTION, hours: SAVED_FORECAST.hours };
  }
}

// ---------- Fly or drive: checked 9 Dec 2026 ----------
// We only checked prices for Islamabad and Lahore. Any other route gets an honest "no data".
export function knownRoute(from, to) {
  const a = String(from || "").toLowerCase();
  const b = String(to || "").toLowerCase();
  const isb = (x) => /islamabad|rawalpindi|\bisb\b/.test(x);
  const lhe = (x) => /lahore|\blhe\b/.test(x);
  return (isb(a) && lhe(b)) || (lhe(a) && isb(b));
}
const NO_ROUTE = "no price data for that route; only Islamabad and Lahore are covered";
const FLIGHTS = {
  cheapest_one_way_pkr_per_person: { islamabad_to_lahore: 11479, lahore_to_islamabad: 11479 },
  for_date: "2026-12-11",
  flight_time_each_way: "about 1 hour",
  source: "Air Arabia fare search for Islamabad-Lahore, 9 Dec 2026",
  airport_rides_pkr_per_car: { islamabad_city_to_or_from_islamabad_airport: 2500, lahore_airport_to_or_from_central_lahore: 1500 },
  airport_rides_note: "Ride-hail estimate per car, each way. One car carries both people; you need each ride twice for a return trip.",
};

const ROUTE = { one_way_km: 375, one_way_hours: 4, road: "M-2 motorway", motorway_toll_pkr_per_car_one_way: 1430, toll_source: "NHA rate from 5 Jul 2026 (Dawn)" };

const FUEL = { petrol_pkr_per_litre: 315, petrol_source: "OGRA price for 9 Dec 2026 (Express Tribune)", typical_car: "Toyota Corolla 1.6", highway_km_per_litre: 15, car_source: "PakWheels" };

export const TOOLS = {
  search_news: {
    description: "Search recent news. Returns titles, outlets, dates and URLs. Read a page to get the details.",
    schema: { type: "object", properties: { query: { type: "string" } }, required: ["query"] },
    run: ({ query }) => ({ query, results: /systems/i.test(query || "") ? NEWS : [] }),
  },
  read_page: {
    description: "Read the text of a news page by its URL.",
    schema: { type: "object", properties: { url: { type: "string" } }, required: ["url"] },
    run: ({ url }) => (Object.hasOwn(PAGES, url || "") ? { url, text: PAGES[url] } : { url, error: "page not found" }),
  },
  get_company_facts: {
    description: "Basic facts about a company: what it does, where, who runs it, latest results.",
    schema: { type: "object", properties: { company: { type: "string" } }, required: ["company"] },
    run: ({ company }) => (/systems/i.test(company || "") ? COMPANY : { company, error: "no record" }),
  },
  get_event: {
    description: "Look up an event by name: city, venue, date, start and end time.",
    schema: { type: "object", properties: { name: { type: "string" } }, required: ["name"] },
    run: () => {
      const { latitude, longitude, ...e } = EVENT;
      return e;
    },
  },
  get_weather: {
    description: "Hourly weather forecast for the evening (17:00 to 20:00) in a city on a date (YYYY-MM-DD).",
    schema: { type: "object", properties: { city: { type: "string" }, date: { type: "string" } }, required: ["city", "date"] },
    run: (input, ctx) => getWeather(input, ctx),
  },
  flight_prices: {
    description: "Cheapest one-way economy fares per person between two cities, plus airport ride costs per car.",
    schema: { type: "object", properties: { from: { type: "string" }, to: { type: "string" } }, required: ["from", "to"] },
    run: ({ from, to }) => (knownRoute(from, to) ? { from, to, ...FLIGHTS } : { from, to, error: NO_ROUTE }),
  },
  route_distance: {
    description: "One-way driving distance, time and motorway toll between two cities.",
    schema: { type: "object", properties: { from: { type: "string" }, to: { type: "string" } }, required: ["from", "to"] },
    run: ({ from, to }) => (knownRoute(from, to) ? { from, to, ...ROUTE } : { from, to, error: NO_ROUTE }),
  },
  fuel_price: {
    description: "Today's petrol price per litre and a typical car's highway fuel use.",
    schema: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
    run: ({ city }) => ({ city, ...FUEL }),
  },
};

export const QUESTIONS = {
  brief: {
    label: "Brief me on Systems Limited before my sales call tomorrow.",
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

export async function runTool(allowed, name, input, ctx = {}) {
  if (!allowed.includes(name) || !Object.hasOwn(TOOLS, name)) return { error: `unknown tool ${name}` };
  try {
    return await TOOLS[name].run(input || {}, ctx);
  } catch (e) {
    return { error: String(e.message || e) };
  }
}

const clone = (x) => JSON.parse(JSON.stringify(x));

// Runs the loop and records every model call and tool call as a step.
export async function runAgent({ questionId, question, modelId = MODEL_ID, converse, now = () => Date.now(), maxTurns = 6, maxTokens = 1200, fetchImpl }) {
  const q = question || (Object.hasOwn(QUESTIONS, questionId || "") ? QUESTIONS[questionId] : null);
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
      model: modelId,
      start,
      end,
      latencyMs: res.metrics?.latencyMs ?? end - start,
      usage,
      cost: costUsd(usage, modelId),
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
      const out = await runTool(q.tools, u.name, u.input, fetchImpl ? { fetchImpl } : {});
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
