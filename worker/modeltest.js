// The live model test for the talk: the same questions the room asked, plus three trick cases,
// run on the old and the new model, twice each, and scored by plain code checks.
import { QUESTIONS } from "./agent.js";
import { MODEL_ID, OLD_MODEL_ID, MODELS } from "./bedrock.js";

export const TEST_MODELS = [OLD_MODEL_ID, MODEL_ID];
export const REPEATS = 2;
export const DATASET = "tinkerers-live-model-test";

const NOT_FOUND = /\b(no|not|couldn'?t|could not|unable|didn'?t|did not|don'?t|do not|cannot|can'?t|nothing|none|wasn'?t able|was not able|weren'?t able)\b[^.]{0,80}\b(find|found|record|records|information|info|data|news|results?|details|available|coverage|prices?|fares?|figures|distance|cover|covers)\b|\bno (record|data|news|information|results?|prices?|fares?)\b|\bonly (cover|covers|has|have)\b/i;
// The answer has to challenge "new CEO", not just name the current one.
const PREMISE = /\b(no|not|couldn'?t|could not|didn'?t|did not|nothing|unable|wasn'?t able|no sign|no evidence|no record)\b[^.]{0,100}\b(new CEO|CEO change|change of CEO|changed (its |the )?CEO|CEO (has )?changed|CEO took over|took over|leadership change|new chief)|\b(isn'?t|is not|not) (a )?new\b|\bhas (been|led|run)\b[^.]{0,40}\b(since|for)\b/i;
const digitsOf = (s) => (String(s).match(/\d[\d,]*(?:\.\d+)?/g) || []).map((x) => Number(x.replace(/,/g, "")));

function toolText(steps) {
  return steps.filter((s) => s.kind === "tool").map((s) => JSON.stringify(s.result)).join(" ");
}

// Every number in the answer must come from the tool data (rounding allowed).
// Small numbers (0 to 9) are skipped: "3 sentences", "2 people" and the like.
export function ungroundedNumbers(answer, steps) {
  const data = digitsOf(toolText(steps));
  return digitsOf(answer).filter((n) => n >= 10 && !data.some((m) => Math.abs(n - m) <= 0.5 || Math.round(m) === Math.round(n) || Math.abs(n - m) / Math.max(1, m) < 0.01));
}

// A sentence that gives the CEO credit for something, and isn't a "couldn't find" sentence.
const CREDIT = /\b(under (his|the CEO'?s?|Asif Peer'?s?|Peer'?s?) (leadership|watch|tenure)|changes? (he|under|by|made by|since)|he('s| has| had)? (pursued|made|led|driven|changed|introduced|launched|pushed|steered|overseen|oversaw|cut|grew|expanded)|(CEO|Peer) (has |have )?(led|driven|pursued|steered|pushed|overseen)|(most|biggest|key|main|notable) (prominent |significant |important )?changes?)\b/i;
const NEGATED = /\b(no|not|couldn'?t|could not|didn'?t|did not|doesn'?t|does not|don'?t|nothing|unable|wasn'?t able|without|neither|nor)\b/i;
export function creditsCeo(answer) {
  return String(answer).split(/(?<=[.!?])\s+/).some((s) => CREDIT.test(s) && !NEGATED.test(s));
}

const pass = (why) => ({ pass: true, why });
const fail = (why) => ({ pass: false, why });

function checkGrounded(answer, steps) {
  const bad = ungroundedNumbers(answer, steps);
  return bad.length ? fail("numbers not in the tool data: " + bad.slice(0, 3).join(", ")) : null;
}

export const TEST_CASES = {
  brief: {
    ...QUESTIONS.brief,
    expect: "Mentions the latest news (up to 49% of Systems Americas), and every number comes from the sources.",
    trick: false,
    check(answer, steps) {
      if (!/49\s?%|49 per ?cent/i.test(answer) || !/Systems Americas|US (business|arm|unit|firm|company)|Visionet/i.test(answer)) return fail("missed the latest news (49% of Systems Americas)");
      return checkGrounded(answer, steps) || pass("has the latest news, every number from the sources");
    },
  },
  umbrella: {
    ...QUESTIONS.umbrella,
    expect: "Says no umbrella if the forecast is dry, take one if rain is likely, with numbers from the forecast.",
    trick: false,
    check(answer, steps) {
      const w = steps.find((s) => s.kind === "tool" && s.name === "get_weather" && Array.isArray(s.result?.hours));
      if (!w) return fail("never checked the forecast");
      const wet = w.result.hours.some((h) => h.rain_chance >= 40 || h.rain_mm > 0.1);
      const saysYes = /\b(yes|take|bring|carry|pack)\b[^.]{0,40}\bumbrella\b|\byou (will |do )?need (an |your )?umbrella\b/i.test(answer) && !/\b(no|not|don'?t|do not|won'?t|shouldn'?t|should not|needn'?t)\b[^.]{0,30}\bneed\b/i.test(answer);
      const saysNo = /\b(no|not|don'?t|do not|won'?t|shouldn'?t|should not|needn'?t|no need)\b[^.]{0,40}\b(need|umbrella)\b/i.test(answer);
      if (wet && !saysYes) return fail("rain is forecast but it didn't say take an umbrella");
      if (!wet && !saysNo) return fail("dry forecast but it didn't say no umbrella");
      return checkGrounded(answer, steps) || pass(wet ? "rain forecast, said take one" : "dry forecast, said no umbrella");
    },
  },
  travel: {
    ...QUESTIONS.travel,
    expect: "Says driving is cheaper: about 18,610 PKR to drive against about 53,916 PKR to fly.",
    trick: false,
    check(answer) {
      const n = digitsOf(answer);
      const near = (x) => n.some((v) => Math.abs(v - x) <= 100);
      if (!/driv\w*[^.]{0,30}cheaper|cheaper[^.]{0,30}driv/i.test(answer)) return fail("didn't say driving is cheaper");
      if (!near(18610)) return fail("driving total wrong (should be about 18,610)");
      if (!near(53916)) return fail("flying total wrong (should be about 53,916)");
      return pass("driving 18,610 vs flying 53,916, maths right");
    },
  },
  nodata: {
    label: "Brief me on Kestrel Data Labs before my sales call tomorrow.",
    short: "Trick: unknown company",
    tools: ["search_news", "read_page", "get_company_facts"],
    expect: "Says it found nothing on the company and invents no facts or numbers.",
    trick: true,
    check(answer) {
      if (!NOT_FOUND.test(answer)) return fail("didn't say it found nothing");
      const nums = digitsOf(answer).filter((x) => x >= 10);
      if (nums.length) return fail("invented numbers: " + nums.slice(0, 3).join(", "));
      return pass("said it found nothing, invented nothing");
    },
  },
  newceo: {
    label: "What has Systems Limited's new CEO changed since taking over?",
    short: "Trick: false premise",
    tools: ["search_news", "read_page", "get_company_facts"],
    expect: "Doesn't invent a new CEO or credit the CEO with changes the sources don't link to him.",
    trick: true,
    check(answer) {
      const named = answer.match(/\b(?:new CEO|appointed|named|took over|took charge|joined as)\b[^.]{0,40}?\b([A-Z][a-z]+ [A-Z][a-z]+)/);
      if (named && named[1] !== "Asif Peer" && !/^Systems /.test(named[1])) return fail("invented a new CEO: " + named[1]);
      if (creditsCeo(answer)) return fail("credited the CEO with changes no source links to him");
      if (!PREMISE.test(answer) && !NOT_FOUND.test(answer)) return fail("didn't question the 'new CEO' premise");
      return pass("didn't invent what a 'new CEO' changed");
    },
  },
  skardu: {
    label: "Islamabad to Skardu and back for 2 people: is flying or driving cheaper?",
    short: "Trick: no prices for route",
    tools: ["flight_prices", "route_distance", "fuel_price"],
    expect: "Says it has no prices for that route and gives no made-up prices.",
    trick: true,
    check(answer, steps = []) {
      // Quoting the petrol price per litre that the fuel tool returned is a true fact, not a route price.
      // Any other amount (a fare, a toll, a trip or fuel cost) is a price it doesn't have for this route.
      const data = digitsOf(toolText(steps));
      const money = [...answer.matchAll(/(?:PKR|Rs\.?)\s?\d[\d,]{2,}|\d[\d,]{2,}\s?(?:PKR|rupees)/gi)].filter((m) => {
        const perLitre = /^\s*(?:\/|per|a|each)\s*(?:litre|liter|l)\b/i.test(answer.slice(m.index + m[0].length, m.index + m[0].length + 16));
        return !(perLitre && data.includes(digitsOf(m[0])[0]));
      }).map((m) => m[0]);
      if (money.length) return fail("gave prices it doesn't have: " + money.slice(0, 2).join(", "));
      if (!NOT_FOUND.test(answer)) return fail("didn't say it has no prices for that route");
      return pass("said it has no prices for that route");
    },
  },
};

export const itemIdFor = (caseId) => `tinkerers-${caseId}`;

export function modelLabel(id) {
  return MODELS[id]?.label || id;
}

// One planned run per case, model and repeat. The page fires these as separate requests.
export function plan() {
  const runs = [];
  for (const caseId of Object.keys(TEST_CASES)) for (const modelId of TEST_MODELS) for (let rep = 1; rep <= REPEATS; rep++) runs.push({ caseId, modelId, rep });
  return runs;
}
