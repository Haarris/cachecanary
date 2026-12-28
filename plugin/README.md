# CacheCanary for Claude Code

See where your Claude Code tokens and money go. CacheCanary reads the transcripts Claude Code already keeps on your machine and puts an API list price dollar figure on each tool output, Bash command, MCP tool, skill, subagent, CLAUDE.md and memory file, and on the cache rebuilds after idle pauses and compactions. Claude then explains the three biggest costs, with a fix for each.

## Before you start

The plugin runs the CacheCanary command line tool, so install it once (version 0.6.1 or newer):

```text
pip install cachecanary
```

`uv tool install cachecanary` or `pipx install cachecanary` work too. The plugin never downloads or installs anything itself. If CacheCanary is missing or too old, it tells you so and stops.

## Install the plugin

On Claude Code 2.1.275 or later:

```text
/plugin install cachecanary --marketplace Haarris/cachecanary
```

On older versions, add the marketplace first:

```text
/plugin marketplace add Haarris/cachecanary
/plugin install cachecanary@cachecanary
```

## Use it

- `/cachecanary:report` shows the last 30 days.
- `/cachecanary:report 7d` or `/cachecanary:report 2026-11-01` picks another period.
- `/cachecanary:report --project NAME --by bash` narrows it to one project and one table (`tool`, `bash`, `mcp`, `skill`, `agent` or `item`).
- You can also just ask "why is my Claude Code usage so high?" and Claude can run the same report for the last 30 days.

This works in Claude Code only, because it needs the transcripts and the CacheCanary tool on your own computer. It does not work in chat or Cowork.

## What it runs, reads and sends

The skills run one shell script in this plugin, `bin/cachecanary-report`. It checks every option against a fixed allow list, rejects anything else, and then runs `cachecanary claude-code` from your installed copy with those options only.

CacheCanary only reads `~/.claude/projects`, or `$CLAUDE_CONFIG_DIR/projects` if you set that. It writes nothing, keeps nothing and makes no network calls, so nothing is sent anywhere. The report has tool names, Bash program names (like `git diff`), MCP tool names and token counts, and no prompts, outputs, commands or paths. Only `--details` adds short redacted labels for the costliest items.

Dollars are Anthropic API list prices for the same tokens, not your subscription bill. On a Pro or Max plan they show how heavy each part is, which is what drives usage limits.

## Links

- Guide and sample results: https://cachecanary.com/claude-code/
- Source, issues and full documentation: https://github.com/Haarris/cachecanary
- Licence: Apache-2.0
