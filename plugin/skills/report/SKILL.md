---
name: report
description: Show where Claude Code tokens and money went from your local transcripts (default last 30 days). Optional period like 7d or 2w, --project NAME, --by tool|bash|mcp|skill|agent|item, --details.
argument-hint: "[7d|2w|2026-11-01] [--project NAME] [--by TABLE] [--details]"
disable-model-invocation: true
allowed-tools: Bash(cachecanary-report *)
---

## Report

!`cachecanary-report $ARGUMENTS`

## How to answer

- Read the report above. Every number you give must come from it; never estimate or invent one.
- If the report is a `cachecanary-report:` message (not installed, a rejected option, an error), pass that message on in one or two lines and stop.
- Dollars are an Anthropic API list price equivalent, not the user's bill. On a Pro or Max plan they show how heavy each part is, which is what drives usage limits.
- How the cost works: whatever enters the context (a tool output, CLAUDE.md, a loaded skill) is written to the cache once and then re-read on every later request until it leaves the context. Big outputs early in a long chat cost the most.
- Start from the "Where to look first" lines: they are already ranked by dollars.
- Answer in under 150 words: the 3 biggest costs with their dollars and share, and one concrete fix for each that fits this report:
  - Large Bash or Read outputs: cut them down (head, tail, grep -c, quieter flags, reading line ranges), or shorten them with a PreToolUse hook.
  - Cache rebuilds after idle pauses: a pause longer than the cache lifetime rewrites the whole context. Before a long break in a big chat, run /compact or start a fresh chat.
  - Compactions: frequent ones mean the chats run very long; split work into shorter chats.
  - Starting context (system prompt, tools, CLAUDE.md, memory): /context shows what it is made of; trim CLAUDE.md and disable MCP servers or plugins that are not used.
  - Skills: a loaded skill stays in the context; very large ones cost on every later request.
  - Subagents: each run pays its own starting context; fewer, larger tasks cost less.
  - Model changed: switching models mid chat rewrites the cache.
- Do not show `--details` labels unless the user asked for them.
- For another period or project, the user can run `/cachecanary:report 7d` or `/cachecanary:report --project NAME`.
