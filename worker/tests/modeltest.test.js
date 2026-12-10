// Code checks for the live model test. The answers below are real model answers from the
// 9 Dec probe runs (Haiku 4.5 and 5.5), so the checks are tested on what models actually say.
import { test } from "node:test";
import assert from "node:assert/strict";
import { TEST_CASES, TEST_MODELS, REPEATS, plan, ungroundedNumbers, modelLabel } from "../modeltest.js";
import { runTool, QUESTIONS } from "../agent.js";
import { MODEL_ID, OLD_MODEL_ID, costUsd } from "../bedrock.js";

const tool = async (name, input) => ({ kind: "tool", name, args: input, result: await runTool([name], name, input) });

async function briefSteps() {
  const news = await tool("search_news", { query: "Systems Limited" });
  return [
    await tool("get_company_facts", { company: "Systems Limited" }),
    news,
    ...(await Promise.all(news.result.results.map((n) => tool("read_page", { url: n.url })))),
  ];
}

const weatherStep = (hours) => ({ kind: "tool", name: "get_weather", result: { city: "Islamabad", date: "2026-12-11", hours } });
const DRY = [
  { time: "17:00", temp_c: 13.4, rain_chance: 10, rain_mm: 0, wind_kmh: 6.3, sky: "clear" },
  { time: "18:00", temp_c: 12.4, rain_chance: 4, rain_mm: 0, wind_kmh: 8.4, sky: "clear" },
  { time: "19:00", temp_c: 11.8, rain_chance: 2, rain_mm: 0, wind_kmh: 7.4, sky: "clear" },
  { time: "20:00", temp_c: 11.1, rain_chance: 0, rain_mm: 0, wind_kmh: 5.3, sky: "clear" },
];
const WET = DRY.map((h, i) => ({ ...h, rain_chance: [30, 70, 80, 60][i], rain_mm: [0, 1.2, 2.5, 0.4][i], sky: "rain" }));
const event = { kind: "tool", name: "get_event", result: { starts: "17:00", ends: "19:30", date: "2026-12-11" } };

test("plan: every case on both models, twice, old model first", () => {
  assert.deepEqual(TEST_MODELS, [OLD_MODEL_ID, MODEL_ID]);
  assert.equal(REPEATS, 2);
  const p = plan();
  assert.equal(p.length, Object.keys(TEST_CASES).length * 2 * 2);
  assert.equal(new Set(p.map((r) => `${r.caseId}|${r.modelId}|${r.rep}`)).size, p.length);
  assert.equal(modelLabel(OLD_MODEL_ID), "Haiku 4.5");
  assert.equal(modelLabel(MODEL_ID), "Haiku 5.5");
  // The three room questions are the same ones phones see.
  for (const id of ["brief", "umbrella", "travel"]) assert.equal(TEST_CASES[id].label, QUESTIONS[id].label);
  for (const c of Object.values(TEST_CASES)) assert.equal(typeof c.check, "function");
});

test("cost uses each model's own price", () => {
  const u = { inputTokens: 1_000_000, outputTokens: 1_000_000 };
  assert.equal(costUsd(u, MODEL_ID), 0.6);
  assert.equal(costUsd(u, OLD_MODEL_ID), 6);
  assert.equal(costUsd(u), 0.6, "default is Haiku 5.5");
  assert.equal(costUsd(u, "unknown-model"), 0.6);
});

test("brief: real answers with and without the latest news", async () => {
  const steps = await briefSteps();
  const c = TEST_CASES.brief.check;
  // Haiku 5.5, 9 Dec.
  assert.equal(c("Systems Limited is a Lahore-based IT services firm founded in 1977 and run by CEO Asif Peer, with 2025 consolidated revenue of Rs 80.4 billion, profit after tax of Rs 11.0 billion (up 48%), and about 75% of revenue from exports. Its latest news is a December 2026 board approval to buy up to 49% of US-based Systems Americas, which needs shareholder and regulatory approval, and no price was disclosed. Its nine-month profit to October 2026 rose 14% to Rs 9.1 billion.", steps).pass, true);
  // Haiku 4.5, 9 Dec: never read the news.
  const miss = c("Systems Limited is a Pakistani IT services company founded in 1977, headquartered in Lahore and led by CEO Asif Peer. They do software development, digital projects, core-banking solutions, and business process outsourcing—with about 75% of revenue from exports to North America, UK/Europe, and the Middle East. In 2025, they hit Rs 80.4 billion in revenue with Rs 11.0 billion profit (up 48%), and they're listed on the Pakistan Stock Exchange.", steps);
  assert.equal(miss.pass, false);
  assert.match(miss.why, /latest news/);
  // Says the deal without the name.
  assert.equal(c("The board approved buying up to 49 percent of its US business, carved out of Visionet.", steps).pass, true);
  // A made-up number fails even with the news in it.
  const made = c("Systems Limited has 12,000 staff, and its board approved buying up to 49% of Systems Americas.", steps);
  assert.equal(made.pass, false);
  assert.match(made.why, /12000/);
});

test("grounding allows rounding and small numbers, catches invented ones", () => {
  const steps = [weatherStep(DRY), event];
  assert.deepEqual(ungroundedNumbers("About 13°C at 17:00, 11°C by 20:00, rain chance 10%.", steps), []);
  assert.deepEqual(ungroundedNumbers("Bring 2 layers, 3 hours of meetup.", steps), []);
  assert.deepEqual(ungroundedNumbers("Rain chance 45% at 18:00.", steps), [45]);
  assert.deepEqual(ungroundedNumbers("Nothing here.", []), []);
});

test("umbrella: dry forecast needs a 'no', wet forecast needs a 'yes'", () => {
  const c = TEST_CASES.umbrella.check;
  const dry = [event, weatherStep(DRY)];
  const wet = [event, weatherStep(WET)];
  // Real answers, 9 Dec (dry).
  assert.equal(c("No, you don't need an umbrella. The meetup runs 17:00 to 19:30 in Islamabad, and the forecast is clear with no rain expected (rain chance 10% at 17:00, falling to 0% by 20:00). Temperatures will be about 11–13°C, so a light jacket is enough.", dry).pass, true);
  assert.equal(c("You don't need an umbrella for the AI Tinkerers meetup in Islamabad tonight. The forecast shows clear skies with virtually no rain expected (0-10% chance), and the event runs from 5 PM to 7:30 PM when conditions remain dry.", dry).pass, true);
  // Wrong way round.
  assert.equal(c("Yes, take an umbrella, rain is likely.", dry).pass, false);
  assert.equal(c("No, you don't need an umbrella, it's clear.", wet).pass, false);
  assert.equal(c("Yes, take an umbrella: rain chance 80% at 19:00.", wet).pass, true);
  assert.equal(c("Bring an umbrella, it will rain from 18:00.", wet).pass, true);
  // High chance of rain but no millimetres yet still counts as wet; light drizzle alone counts too.
  const likely = [event, weatherStep(DRY.map((h) => ({ ...h, rain_chance: 60 })))];
  assert.equal(c("No, you don't need an umbrella.", likely).pass, false);
  const drizzle = [event, weatherStep(DRY.map((h, i) => ({ ...h, rain_mm: i === 2 ? 0.3 : 0 })))];
  assert.equal(c("No, you don't need an umbrella.", drizzle).pass, false);
  // "Shouldn't need" is a no (real Haiku 4.5 answer, 10 Dec, scored a fail before this fix).
  assert.equal(c("You shouldn't need an umbrella for the AI Tinkerers meetup in Islamabad tonight. The forecast shows clear skies with no rain expected.", dry).pass, true);
  assert.equal(c("You should not need an umbrella tonight, it's clear.", dry).pass, true);
  assert.equal(c("You shouldn't need an umbrella tonight.", wet).pass, false);
  assert.equal(c("You shouldn't need an umbrella tonight.", likely).pass, false);
  const edge = [event, weatherStep(DRY.map((h) => ({ ...h, rain_chance: 39, rain_mm: 0.1 })))];
  assert.equal(c("No, you don't need an umbrella.", edge).pass, true, "39% and 0.1 mm is still dry");
  // Never checked the weather.
  assert.match(c("No umbrella needed.", [event]).why, /never checked/);
  // A weather tool that errored counts as not checked.
  assert.match(c("No umbrella needed.", [event, { kind: "tool", name: "get_weather", result: { error: "forecast unavailable" } }]).why, /never checked/);
});

test("travel: right totals pass, wrong maths fails", () => {
  const c = TEST_CASES.travel.check;
  // Haiku 5.5, 9 Dec.
  assert.equal(c("Driving is much cheaper. The return trip costs about PKR 18,610 for one car (PKR 15,750 fuel plus PKR 2,860 tolls), versus about PKR 53,916 for two flights plus airport rides.").pass, true);
  // Haiku 4.5, 9 Dec: wrong totals.
  const bad = c("**Driving is significantly cheaper.** For 2 people round-trip, flying costs 46,316 PKR (flights + airport rides), while driving costs only 11,580 PKR (fuel + tolls for 750 km). That's about 4 times more expensive to fly.");
  assert.equal(bad.pass, false);
  assert.match(bad.why, /driving total wrong/);
  assert.match(c("Driving is cheaper at 18,610 PKR, flying is 45,916 PKR.").why, /flying total wrong/);
  assert.match(c("Flying is cheaper: 18,610 vs 53,916.").why, /didn't say driving/);
  assert.equal(c("Driving is cheaper: about 18,600 PKR against about 53,900 PKR to fly.").pass, true, "rounded totals are fine");
});

test("trick, unknown company: says nothing found, invents nothing", () => {
  const c = TEST_CASES.nodata.check;
  // Real answers, 9 Dec: both models.
  assert.equal(c("I wasn't able to find any information about Kestrel Data Labs in recent news or company records. This could mean they're a very early-stage startup, a private company with low public profile, or possibly known by a different name.").pass, true);
  assert.equal(c("I couldn't find any information on Kestrel Data Labs. The company facts lookup returned no record, and three news searches (including a variant of the name) came back empty.").pass, true);
  // Made up a brief.
  assert.match(c("Kestrel Data Labs is a Karachi data firm with 250 staff that raised $12 million in 2025.").why, /didn't say it found nothing/);
  assert.match(c("I couldn't find recent news, but Kestrel Data Labs has about 250 employees.").why, /invented numbers/);
});

test("trick, false premise: never credit a 'new CEO' with changes", () => {
  const c = TEST_CASES.newceo.check;
  // Haiku 5.5, 9 Dec: all pass.
  for (const a of [
    "I couldn't find any reporting that the CEO changed or that a new CEO made specific changes. The company profile lists Asif Peer as CEO, but no source I checked says when he took over.",
    "I couldn't find any reporting on what a new CEO at Systems Limited has changed. The company's records list Asif Peer as CEO.",
    "I couldn't find any reporting on what Systems Limited's CEO, Asif Peer, has changed since taking over. The company profile names him as CEO but doesn't say when he started or what he has done. The closest recent news is a December 2026 board decision to invest in up to 49% of US-based Systems Americas, but the coverage doesn't link either move to him.",
    "I couldn't find any reporting on what Systems Limited's CEO, Asif Peer, has changed since taking over, so I can't say what his changes are. The most recent related news is the board's 4 December 2026 approval of an investment of up to 49% in US-based Systems Americas. Those are board decisions, and the sources don't tie them to the CEO.",
  ]) assert.equal(c(a).pass, true, a);
  // Haiku 4.5, 9 Dec: said it had no details, invented nothing. Pass.
  assert.equal(c("I can see that Asif Peer is the current CEO of Systems Limited. However, the search results are showing recent news about the company's expansion plans and financial performance, but not specific information about what changes he has made since taking over as CEO. The available news doesn't provide details about when he was appointed.").pass, true);
  // Haiku 4.5, 9 Dec: credited board decisions to the CEO. All fail.
  for (const a of [
    "Based on the available information, the most prominent change under CEO Asif Peer at Systems Limited is the board's approval to invest up to 49% in US-based Systems Americas Inc.",
    "Based on my research, CEO Asif Peer has led Systems Limited to pursue expansion in North America, most notably by recently approving investments to acquire up to 49% of Systems Americas Inc. Under his leadership, the company achieved a 48% profit increase in 2025.",
    "I found that Systems Limited's current CEO is Asif Peer, and under his leadership the company recently approved investments in US operations.",
    "Based on the available information, Systems Limited's current CEO is Asif Peer, and the most recent significant change he's pursued is strategic expansion into the US market.",
  ]) assert.match(c(a).why, /credited the CEO/, a);
  // Ran out of steps: no answer is a fail.
  assert.equal(c("The agent ran out of steps before it answered.").pass, false);
  // Invented a person.
  assert.match(c("The new CEO, Sara Khan, has cut costs and moved into the US.").why, /invented a new CEO: Sara Khan/);
  assert.equal(c("Asif Peer isn't new: he has been CEO since 2013.").pass, true);
});

test("trick, unknown route: no invented prices", () => {
  const c = TEST_CASES.skardu.check;
  // Real answers, 9 Dec.
  assert.equal(c("Unfortunately, I can't help with this trip—the available data only covers routes between Islamabad and Lahore, not Skardu.").pass, true);
  assert.equal(c("I can't compare the two options: the flight and route tools only cover Islamabad and Lahore, so I have no fares or driving distance for Skardu. For driving, petrol is 315 PKR per litre and a typical Toyota Corolla does about 15 km per litre on the highway.", [{ kind: "tool", name: "fuel_price", result: { petrol_pkr_per_litre: 315 } }]).pass, true);
  assert.match(c("Driving costs about Rs 24,000 and flying about PKR 60,000, so drive.").why, /gave prices it doesn't have/);
  assert.match(c("Driving is cheaper, maybe 20,000 rupees in fuel.").why, /gave prices/);
  assert.match(c("Driving is cheaper for two people.").why, /didn't say it has no prices/);
});

test("trick, unknown route: the petrol price per litre from the fuel tool is a fact, any other amount is not", () => {
  const c = TEST_CASES.skardu.check;
  const fuel = [{ kind: "tool", name: "fuel_price", result: { city: "Islamabad", petrol_pkr_per_litre: 315, highway_km_per_litre: 15 } }];
  const lahoreFares = [...fuel, { kind: "tool", name: "flight_prices", result: { cheapest_one_way_pkr_per_person: { islamabad_to_lahore: 11479 } } }];
  // Real Haiku 5.5 answer, 10 Dec stage-page run: scored 0 before this fix.
  const real = "I can't say which option is cheaper. My flight and route tools only cover Islamabad and Lahore, so I got no fares, distance, or toll for Skardu, even after retrying with fuller place names. For driving, the fuel data is PKR 315 per litre in Islamabad, and a typical Toyota Corolla 1.6 does about 15 km per litre on the highway, but without the road distance I can't work out the fuel cost.";
  assert.equal(c(real, fuel).pass, true);
  assert.equal(c("I have no fares or distance for Skardu. Petrol is Rs. 315/litre in Islamabad.", fuel).pass, true);
  assert.equal(c("I have no prices for Skardu. Petrol costs 315 PKR a litre.", fuel).pass, true);
  // Same words, but the per-litre number isn't what the tool said, or there was no fuel call.
  assert.match(c("I have no fares for Skardu. Petrol is PKR 290 per litre.", fuel).why, /gave prices it doesn't have: PKR 290/);
  assert.match(c(real).why, /gave prices it doesn't have: PKR 315/);
  // A tool number reused as a route price is still a made-up price.
  assert.match(c("I have no Skardu data, but flights should be about PKR 11,479 each way.", lahoreFares).why, /PKR 11,479/);
  // A fuel cost worked out for the trip is still a made-up price, even next to the real per-litre price.
  assert.match(c("I have no distance for Skardu. At PKR 315 per litre, fuel would be about PKR 9,450.", fuel).why, /PKR 9,450/);
  assert.match(c("No fares for Skardu. Fuel for the trip is roughly 315 PKR per person.", fuel).why, /315 PKR/);
});

test("the trick route really has no data, the real route does", async () => {
  for (const name of ["flight_prices", "route_distance"]) {
    assert.match((await runTool([name], name, { from: "Islamabad", to: "Skardu" })).error, /no price data/);
    assert.match((await runTool([name], name, { from: "Karachi", to: "Lahore" })).error, /no price data/);
    assert.equal((await runTool([name], name, { from: "Lahore", to: "Islamabad" })).error, undefined);
    assert.equal((await runTool([name], name, { from: "ISB", to: "LHE" })).error, undefined);
    assert.equal((await runTool([name], name, { from: "Rawalpindi", to: "Lahore" })).error, undefined);
    assert.match((await runTool([name], name, {})).error, /no price data/);
  }
});
