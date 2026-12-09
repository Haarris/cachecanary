// One Durable Object holds every run's stats for the wall, the per-device limit and the cap.
// A Durable Object runs one request at a time, and each method below has no await between its
// check and its write, so two taps at once cannot both pass a limit.
import { DurableObject } from "cloudflare:workers";
import { LIMITS } from "./rules.js";

const STALE_MS = 120000; // a "running" row older than this is treated as failed
// The wall shows only recent runs, so test runs from earlier in the day never reach the projector.
export const WALL_WINDOW_MS = 2 * 3600000;

export class LiveState extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env);
    this.sql = ctx.storage.sql;
    this.sql.exec(`CREATE TABLE IF NOT EXISTS runs (
      id TEXT PRIMARY KEY, device TEXT NOT NULL, name TEXT NOT NULL, qid TEXT NOT NULL,
      preview INTEGER NOT NULL, started INTEGER NOT NULL, ended INTEGER, status TEXT NOT NULL,
      model_calls INTEGER, tool_calls INTEGER, tokens INTEGER, cost REAL, ms INTEGER,
      tool_errors INTEGER, retries INTEGER)`);
    this.sql.exec("CREATE INDEX IF NOT EXISTS runs_device ON runs(device)");
  }

  _one(q, ...args) {
    return this.sql.exec(q, ...args).toArray()[0];
  }

  reserve({ runId, device, name, qid, preview, cap, perDevice = LIMITS.perDevice, now = Date.now() }) {
    this.sql.exec("DELETE FROM runs WHERE started < ?", now - LIMITS.keepHours * 3600000);
    const live = "(status = 'done' OR (status = 'running' AND started >= ?))";
    const busy = this._one("SELECT COUNT(*) AS n FROM runs WHERE device = ? AND status = 'running' AND started >= ?", device, now - 60000).n;
    if (busy > 0) return { ok: false, reason: "busy" };
    const used = this._one(`SELECT COUNT(*) AS n FROM runs WHERE device = ? AND ${live}`, device, now - STALE_MS).n;
    if (used >= perDevice) return { ok: false, reason: "device", left: 0 };
    const total = this._one(`SELECT COUNT(*) AS n FROM runs WHERE preview = ? AND ${live}`, preview ? 1 : 0, now - STALE_MS).n;
    if (total >= cap) return { ok: false, reason: "cap" };
    this.sql.exec(
      "INSERT INTO runs (id, device, name, qid, preview, started, status) VALUES (?, ?, ?, ?, ?, ?, 'running')",
      runId, device, name, qid, preview ? 1 : 0, now,
    );
    return { ok: true, left: perDevice - used - 1 };
  }

  finish({ runId, status, stats = {}, now = Date.now() }) {
    this.sql.exec(
      `UPDATE runs SET status = ?, ended = ?, model_calls = ?, tool_calls = ?, tokens = ?, cost = ?, ms = ?, tool_errors = ?, retries = ?
       WHERE id = ? AND status = 'running'`,
      status, now, stats.modelCalls ?? 0, stats.toolCalls ?? 0, (stats.inputTokens ?? 0) + (stats.outputTokens ?? 0),
      stats.cost ?? 0, stats.ms ?? 0, stats.toolErrors ?? 0, stats.retries ?? 0, runId,
    );
  }

  wall({ now = Date.now(), preview = false, windowMs = WALL_WINDOW_MS } = {}) {
    const p = preview ? 1 : 0;
    const since = now - windowMs;
    const t = this._one(
      `SELECT COUNT(*) AS runs, COUNT(DISTINCT device) AS people, COALESCE(SUM(model_calls),0) AS model_calls,
        COALESCE(SUM(tool_calls),0) AS tool_calls, COALESCE(SUM(tokens),0) AS tokens, COALESCE(SUM(cost),0) AS cost,
        COALESCE(AVG(ms),0) AS avg_ms, COALESCE(SUM(retries),0) AS retries
       FROM runs WHERE preview = ? AND status = 'done' AND started >= ?`, p, since);
    const running = this._one("SELECT COUNT(*) AS n FROM runs WHERE preview = ? AND status = 'running' AND started >= ?", p, Math.max(since, now - STALE_MS)).n;
    const failed = this._one("SELECT COUNT(*) AS n FROM runs WHERE preview = ? AND started >= ? AND (status = 'failed' OR (status = 'running' AND started < ?))", p, since, now - STALE_MS).n;
    const cols = "name, qid, model_calls, tool_calls, tokens, cost, ms, tool_errors, retries, ended";
    const recent = this.sql.exec(`SELECT ${cols} FROM runs WHERE preview = ? AND status = 'done' AND started >= ? ORDER BY ended DESC LIMIT 12`, p, since).toArray();
    const slowest = this._one(`SELECT ${cols} FROM runs WHERE preview = ? AND status = 'done' AND started >= ? ORDER BY ms DESC LIMIT 1`, p, since) || null;
    const priciest = this._one(`SELECT ${cols} FROM runs WHERE preview = ? AND status = 'done' AND started >= ? ORDER BY cost DESC LIMIT 1`, p, since) || null;
    return { totals: { ...t, running, failed }, recent, slowest, priciest };
  }
}
