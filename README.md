# CacheCanary

Know the moment your Claude prompt cache breaks on Amazon Bedrock, not when the bill arrives.

[![CI](https://github.com/Haarris/cachecanary/actions/workflows/ci.yml/badge.svg)](https://github.com/Haarris/cachecanary/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/Haarris/cachecanary/blob/main/LICENSE)

![CacheCanary catching three cache breaks: a date inside the cached prompt, a changed system prompt, and a prompt too short to cache on Haiku 4.5](https://raw.githubusercontent.com/Haarris/cachecanary/main/docs/demo.png)

Cache reads on Bedrock cost about a tenth of normal input tokens, so a long system prompt or tool list gets a lot cheaper once it's cached. The catch is that caching fails quietly. Bump a library, switch to a new model ID, put today's date in the system prompt, or let your tools come out in a different order, and the cache stops hitting. Requests still return 200 and the answers are still right. You find out from the bill.

LiteLLM hit this in [July 2026](https://docs.litellm.ai/blog/bedrock-invoke-prompt-caching-incident). After an upgrade, Claude Code traffic on Bedrock went from about 90% cache hits to 25-45%, and daily spend went up 2-3x for six days before anyone noticed. Anthropic has a cache diagnostics feature, but it only works on their own API, not on Bedrock.

I built CacheCanary after running into these failures while running Claude agents in production at [Ruby](https://heyruby.io).

I wrote up the five ways I've seen caching break on Bedrock, with the bug reports behind each one and the lookback limit I measured: [Five ways Claude prompt caching quietly breaks on Amazon Bedrock](https://harisfarooq.substack.com/p/five-ways-claude-prompt-caching-quietly).

Website: [cachecanary.com](https://cachecanary.com). It has guides that show exactly what a framework sends to Bedrock, where the cache is lost, and a tested setup that keeps it: [LiteLLM](https://cachecanary.com/litellm/), [Strands Agents](https://cachecanary.com/strands/) and [LangChain](https://cachecanary.com/langchain/). If you use Langfuse, the [Langfuse guide](https://cachecanary.com/langfuse/) shows how to read your real hit rate from your traces. If you use Claude Code, the [Claude Code guide](https://cachecanary.com/claude-code/) shows where its tokens go.

What that costs: the cached part of each request becomes about 10x more expensive, because cache reads are billed at a tenth of the input price. For one agent with a 10,000-token prompt and 100,000 requests a month, that's roughly $2,700 a month extra at Anthropic's list price for Claude Sonnet 4.6 ($3 per million input tokens; Bedrock prices vary by region).

CacheCanary is a small CLI and GitHub Action for this. It checks your requests in CI, tells you why a request missed the cache, and reads your Bedrock logs or your Langfuse traces to show hit rates in production. It also reads Claude Code's local transcripts and shows which tool outputs, Bash commands and MCP tools the money went to.

Want a quick number first? Paste three totals from CloudWatch into the [cache checker](https://cachecanary.com/check/). It runs in your browser, nothing to install.

## Install

```bash
pip install cachecanary          # lint, diff, logs, langfuse, claude-code (no AWS needed)
pip install "cachecanary[aws]"   # adds probe, which calls Bedrock
```

## Try it

Save a request your app sends to Bedrock as JSON (Converse or InvokeModel format). With boto3's Converse API, dump the same kwargs you pass to `client.converse(**kwargs)`:

```python
json.dump(kwargs, open("request.json", "w"))
```

For InvokeModel, save the JSON body and pass `--model`. Then run:

```text
$ cachecanary lint examples/request_bad.json
[warn] dynamic-in-prefix: Found ISO date text inside the cached prefix. If it changes per request, every call misses. (system[0])

$ cachecanary diff examples/request_bad.json examples/request_next.json
system-changed: The system prompt changed inside the cached prefix (look for dates, IDs or per-user text). (system[0])

$ cachecanary lint examples/request_good.json --model us.anthropic.claude-haiku-4-5-20251001-v1:0
[error] prefix-too-short: Prefix up to this checkpoint is ~1892 tokens; claude-haiku-4-5 needs at least 4096. The request succeeds but nothing is cached. (system[0])
```

The last one is easy to miss. The same prompt caches fine on Sonnet 4.6 (minimum 1,024 tokens) and never caches on Haiku 4.5 (minimum 4,096).

## Commands

| Command | What it does | Fails (exit 1) when |
|---|---|---|
| `lint request.json [--model ID]` | Checks one request for things that stop caching | it finds an error |
| `diff previous.json next.json` | Explains why the second request missed the first one's cache | the cached part changed |
| `probe request.json --model ID [--region R] [--stream]` | Sends the request twice and checks the second one read from cache | nothing was read from cache |
| `logs files-or-folders... [--by model\|principal] [--min-hit 0.5] [--price 3] [--ttl-check]` | Hit rate and input cost per model or IAM principal from Bedrock invocation logs, plus how much the misses cost. `--ttl-check` adds why calls had to write the cache again, and what those writes cost at the read and 1-hour write prices | a group is under the threshold |
| `langfuse [--since 7d] [--environment E] [--by model\|name\|environment] [--min-hit 0.5] [--price 3]` | The same, from the generations your Langfuse project already records (no invocation logging needed) | a group is under the threshold |
| `claude-code [--since 30d] [--project P] [--by tool\|bash\|mcp\|skill\|agent\|item] [--details] [--min-hit 0.9] [--price 3]` | What Claude Code spent per tool output, Bash command, MCP tool, skill and subagent, from its local transcripts | the overall hit rate is under `--min-hit` |

Exit code 2 means it couldn't run at all (bad file, no model access, no AWS credentials, no Claude Code transcripts). `--json` and `--github` go before the command.

## What it looks for

- Dates, times, UUIDs or user-specific text before the cache checkpoint.
- A cached prefix shorter than the model's minimum (512 to 4,096 tokens depending on the model).
- Tools listed in a different order, or a tool definition that changed. Tools come first, so this throws away the whole cache.
- More than 21 lookback positions between the old checkpoint and the new one, common in long chains of single tool calls or with many separate text blocks. Each text block is one position, a group of tool calls or tool results side by side is one, and thinking blocks don't count. Measured live on October 30 2026: 21 positions still hit and 22 always missed (`scripts/live_lookback_positions.py`). On October 7 2026 Bedrock still counted every tool call and result, so many parallel tool calls lost the cache; by October 28 they no longer did.
- Model IDs or application inference profile ARNs that your library may not recognize, so it quietly stops sending cache markers. Legacy models (Sonnet 4, Opus 4 and 4.1, 3.5 Haiku) are checked against Anthropic's documented minimums, since AWS's caching table doesn't list them.
- A switch between the Converse and InvokeModel APIs, which builds a different prompt.
- More than 4 checkpoints, an unknown cache lifetime (TTL), or a 1-hour checkpoint after a 5-minute one.
- A plain-string `system` field in InvokeModel, which can't carry `cache_control`.
- A cache point with nothing before it in its own list (a message, `system` or `tools`), for example at the start of a message. Bedrock rejects the request: "There is nothing available to cache."
- A Converse `cachePoint` inside a `toolResult`'s content. boto3 refuses to send it; over plain HTTP, as gateways send it, Bedrock accepts the request and caches nothing. It belongs after the `toolResult`.
- A conversation cache point stuck several messages back in an agent loop, so every new tool call and result is paid at full price (`lint`), or one that didn't move while new blocks were added (`diff`).
- Between two requests (`diff`): thinking settings changed or a different effort level, which on Bedrock throws away the whole cache including the system prompt; or tool choice switched between auto/none and any/tool, which rewrites the conversation part. Temperature and max tokens don't matter.

## GitHub Action

Problems show up as annotations on the pull request, plus a short table in the job summary.

```yaml
- uses: actions/checkout@v7

# Checks a saved request. No AWS needed.
- uses: Haarris/cachecanary@v0
  with:
    command: lint
    args: tests/fixtures/agent_request.json --model us.anthropic.claude-sonnet-4-6

# Calls Bedrock. Set up AWS credentials first (for example with aws-actions/configure-aws-credentials and OIDC).
- uses: Haarris/cachecanary@v0
  with:
    command: probe
    args: tests/fixtures/agent_request.json --model us.anthropic.claude-sonnet-4-6 --region us-west-2

# Reads last week's hit rate from Langfuse and fails under 80%. Good as a scheduled workflow.
- uses: Haarris/cachecanary@v0
  env:
    LANGFUSE_PUBLIC_KEY: ${{ secrets.LANGFUSE_PUBLIC_KEY }}
    LANGFUSE_SECRET_KEY: ${{ secrets.LANGFUSE_SECRET_KEY }}
    LANGFUSE_HOST: https://us.cloud.langfuse.com
  with:
    command: langfuse
    args: --since 7d --environment production --min-hit 0.8
```

`args` takes the same arguments as the CLI, separated by spaces. Paths with spaces aren't supported.

## Production hit rates and cost

Turn on [Bedrock model invocation logging](https://docs.aws.amazon.com/bedrock/latest/userguide/model-invocation-logging.html) (it's off by default; you pay normal S3 or CloudWatch storage for the logs). Copy the log files to your machine and point `logs` at the folder. It reads every log file inside it, including the dated subfolders S3 creates:

```bash
aws s3 sync s3://YOUR-BUCKET/AWSLogs/YOUR-ACCOUNT-ID/BedrockModelInvocationLogs/ bedrock-logs/
cachecanary logs bedrock-logs/ --min-hit 0.8
```

(If you set a key prefix for the logs, put it before `AWSLogs/`.) Here is the output on the redacted real logs in this repo:

```text
$ cachecanary logs tests/fixtures/bedrock_invocation_logs_2026-10.json --min-hit 0.8
us.anthropic.claude-sonnet-4-6: hit 50% over 8 calls (read 11496, write 11496, uncached 80, unparsed 0)  <-- below threshold
  input cost $0.05 at list price; about $0.03 of it lost to cache misses (target: 80% hit rate)
List prices: Amazon Bedrock on-demand, Oct 2026 (global. IDs at list, others +10%). Use --price for your own rate.
```

How the dollars work:

- **Input cost** is what these calls paid for input: uncached tokens at the input price, cache reads at the read price (0.1x for most models, 0.05x on Opus 5.5, 0.025x on Fable 5.1 and Mythos 5.1), and cache writes at 1.25x (5-minute) or 2x (1-hour).
- **Lost to cache misses** compares that with the same calls at your target hit rate (`--min-hit`, or 90% if you don't set it). The tokens that would have been cache reads were paid for at full price instead. If you're at or above the target, it's zero.
- **Prices** come from the Amazon Bedrock price list (on-demand, checked October 2026; the same in every Region we checked). `global.` model IDs are billed at list price, and regional or `us.`/`eu.`-style IDs cost 10% more. Claude 3.x models and application inference profile ARNs show no dollars. If you have a discount or a private price, pass `--price` with your input price per million tokens.
- Output tokens aren't included. Caching doesn't change them.

It reads S3 deliveries, CloudWatch exports and `aws logs filter-log-events` output, gzipped or not, including streamed responses. Bedrock logs InvokeModel calls under an inference profile ARN and Converse calls under the short model ID, so CacheCanary merges the two.

### Why calls had to write the cache again (`--ttl-check`)

A low hit rate has different causes, and they have different fixes. If the cache expires between calls, the 1-hour cache helps. If something else is the cause, the 1-hour cache only makes every cache write cost more (2x the input price instead of 1.25x, on the Bedrock price list). `--ttl-check` looks at every call that read nothing from the cache but wrote to it, finds the previous call that started the same way (same model, same system prompt and tools), and tells you how long before it came:

```text
$ cachecanary logs tests/fixtures/bedrock_invocation_logs_ttl_2026-11.json --ttl-check
us.anthropic.claude-sonnet-4-5-20250929-v1:0: hit 62% over 8 calls (read 105702, write 63422, uncached 104, unparsed 0)
  input cost $0.35 at list price; about $0.22 of it lost to cache misses (target: 90% hit rate)
List prices: Amazon Bedrock on-demand, Oct 2026 (global. IDs at list, others +10%). Use --price for your own rate.

Cache re-writes (calls that read nothing from the cache but wrote to it):
us.anthropic.claude-sonnet-4-5-20250929-v1:0: 3 re-write(s) in 8 calls, 63422 tokens written by them
       2  no earlier call that started the same way read or wrote the cache in these logs (42281 tokens)
       1  5 to 60 minutes after the previous call that started the same way (21141 tokens)
  The 5-to-60-minute re-writes cost $0.09 as cache writes; the same tokens would cost under $0.01 as cache reads
  All cache writes here cost $0.31; the same tokens at the 1-hour write price would cost $0.42
```

That example comes from a live test on November 4 2026 (Claude Sonnet 4.5, us-west-2): two agents with the same size of system prompt (21,000 tokens), one on the 5-minute cache and one on the 1-hour cache, each called at 0, 2, 7 and 20 minutes. The token counts are what Bedrock returned ([the raw run](https://github.com/Haarris/cachecanary/blob/main/tests/fixtures/live_ttl_check_2026-11-04.jsonl), made by `scripts/live_ttl_check.py`); `scripts/build_ttl_fixture.py` turns it into log records with the prompts redacted and timestamps that follow the test schedule. The 5-minute agent was still read at minute 7 (every cache hit restarts the 5 minutes), then had to write everything again at minute 20. The 1-hour agent was read at minute 20.

How to read it:

- **5 to 60 minutes**: the cache had probably expired between calls. This is what the 1-hour cache is for. The two dollar lines are prices of what the logs show, not a forecast: what those re-writes cost and what the same tokens would cost as reads, and what all your cache writes cost and what they would cost at the 1-hour write price. If the first line's difference (writes minus reads) is much bigger than the second line's (the 1-hour price minus today's), and the re-written tokens are the shared start of the prompt (check two requests with `diff`), the 1-hour cache is worth a try.
- **Within 5 minutes**: the cache should not have expired yet. AWS says a cache entry is stored on the server that processed the request, and requests "served by a different server, such as one in another Region, or that are sent before an identical request has started its response, write a new entry". Other causes are a change later in the request with no cache point right after the system prompt and tools, or Bedrock's lookback limit. The 1-hour cache won't fix any of these. A different region is shown when the logs record it; run `diff` on two saved requests to rule out a prompt change.
- **Less than 1 second apart**: usually parallel requests sent before the first one was cached.
- **Latest write all on the 1-hour cache**: the cache write before this call went entirely to the 1-hour cache and this one still missed within the hour, so the lifetime wasn't the problem.

Calls that read from the cache and also wrote aren't classified. In the logs, new text at the end of the prompt (the next turn of an agent loop) looks the same as one conversation's own history expiring while other conversations keep a shared system prompt cached.

Matching by system prompt and tools needs the request body in the log record. Bedrock includes it when text data delivery is on and the body is 100 KB or less; bigger bodies (and binary data) go to separate S3 objects, for CloudWatch delivery only when an S3 location for large data is set. Calls without one, or without a system prompt or tools, are matched to the previous call from the same IAM caller and model instead, and the output says so. A call that never read or wrote the cache doesn't count as the previous call. With `--ttl-check`, `--json` output becomes `{"groups", "notes", "ttl_check", "ttl_check_skipped"}`; the GitHub summary doesn't include it yet.

## Hit rates from Langfuse

If you trace your agents with [Langfuse](https://langfuse.com), you don't need invocation logging (more detail in the [Langfuse guide](https://cachecanary.com/langfuse/)). Langfuse already stores the cache counts for every model call, and `langfuse` reads them through the Langfuse API:

```bash
export LANGFUSE_PUBLIC_KEY=pk-lf-...  LANGFUSE_SECRET_KEY=sk-lf-...
export LANGFUSE_HOST=https://us.cloud.langfuse.com   # or https://cloud.langfuse.com (EU), or your own server
cachecanary langfuse --since 7d --environment production --min-hit 0.8
```

It uses only token counts, model names and timestamps, and stores nothing. On Langfuse v4 (Cloud and self-hosted) it asks the v2 observations API for just those fields, so prompts and outputs aren't downloaded. Older self-hosted servers only have the v1 API, which sends whole records; CacheCanary ignores everything except the token counts.

Depending on the integration, the counts stored in Langfuse don't always add up. Strands before 1.54 sent Bedrock's input count after the cache was already taken out, and Langfuse takes the cache out again, so the input often shows as 0 and the cache looks perfect. LiteLLM's `langfuse` callback leaves cache writes inside the input count as well as reporting them on their own. When a call has a total that was really sent, CacheCanary checks the parts against it, rebuilds the uncached input from the total (Bedrock's total includes the cached tokens), and tells you how many calls it fixed.

This is the output on real Langfuse records in this repo. They came from Strands 1.61 and 1.53, LiteLLM (both Langfuse integrations) and LangChain, each making one cache write and one cache read:

```text
$ cachecanary langfuse --file tests/fixtures/langfuse_observations_2026-10.json --min-hit 0.8
us.anthropic.claude-sonnet-4-6: hit 50% over 10 calls (read 29240, write 29240, uncached 100, no usage 0)  <-- below threshold
  input cost $0.13 at list price; about $0.07 of it lost to cache misses (target: 80% hit rate)
List prices: Amazon Bedrock on-demand, Oct 2026 (global. IDs at list, others +10%). Use --price for your own rate.
Read 10 generations.
2 generation(s): Langfuse's input count did not add up with the total that was sent, so the uncached input was rebuilt from the total (seen with Strands before 1.54 and LiteLLM's langfuse callback).
```

Only model calls (generations) are counted. Agent and chain spans can carry the summed usage of the calls under them, so counting them would count tokens twice. `--file` reads a saved observations API response instead of calling Langfuse.

## Where your Claude Code tokens go

In Claude Code, you pay for a tool output more than once. It's written to the cache with the next request, then read from the cache by every request after that until the chat is compacted. A 10,000-token Bash result followed by 5 more requests pays for one cache write and 5 cache reads. `claude-code` reads the transcripts Claude Code keeps on your machine, prices every output that way, and adds them up per tool, Bash command, MCP server and tool, skill and subagent.

```bash
cachecanary claude-code                       # the last 30 days
cachecanary claude-code --since 7d --by bash  # only the Bash commands table
cachecanary claude-code --json                # everything, for your own scripts
```

It reads `~/.claude/projects`, or `$CLAUDE_CONFIG_DIR/projects` if you set that (`--path` reads another folder). `--project` and `--session` narrow it down, `--top` sets the rows per table, and `--min-hit 0.9` fails when the overall cache hit rate is under 90%.

This is the top of the report for the last 30 days on my own machine (November 18 2026). Most of my sessions are scripted agents, so the mix isn't typical:

```text
Claude Code since 2026-10-19 (30 days): 2,022 sessions, 1,491 subagent runs, 135,477 requests
Total $16,367.58 at Anthropic API list prices. This is an API list price equivalent, not your subscription bill.

Biggest cost: Bash, $8,532.06 (52.1% of $16,367.58); mostly 'python' 11.6%, 'sed' 10.7%, 'grep' 8.6%.
Where to look first:
  1. 1,238 requests came after a pause longer than the cache lifetime and wrote the cache again: $2,938.71 more than reading it. The rewrite is the size of the whole context, so long pauses in big chats cost the most.
  2. Bash 'python' cost $1,900.73 (11.6%). Its output stays in the context and is re-read on every later request: cut it down (head, tail, grep, quieter flags) or shorten it with a PreToolUse hook.

Spend: cache reads $9,805.84, 1h cache writes $2,332.12, 5m cache writes $2,655.71, uncached input $1.33, output $1,559.71, web search fees $12.86 (1,286 searches)
Cache hit rate: 98.2% overall, main chats 99.1%, subagents 95.7%
Cache writes: 1h 343,904,773 tokens ($2,332.12), 5m 533,494,951 tokens ($2,655.71)
First calls: 3,507 chat or subagent runs wrote 80,394,463 tokens to the cache on their first request ($287.83)
Cache rebuilds: 1,402 requests wrote again what they could have read, $3,143.45 more than reading it: idle over 5m 956 ($1,704.85), idle over 1h 279 ($1,232.45), unknown 31 ($99.06), compaction 120 ($50.06), Claude Code version changed 8 ($32.78), thinking removed 5 ($22.84), waited on a subagent past the cache lifetime 3 ($1.41)
Compactions: 122 (auto 111, manual 11); prompt 953,284 tokens before, 89,022 after on average
```

Below that come the tables: where the money went, then by tool, Bash command, MCP server, skill and subagent, and the costliest single outputs with how many later requests sent each one again.

How the dollars work:

- **List price equivalent.** On a subscription you don't pay per token. The figure is what the same tokens cost at Anthropic's API prices (pricing page, checked November 18 2026), with the 1-hour cache write price, Opus 5.5's and Sonnet 5.5's cheaper cache reads, the Haiku 5.5 price for prompts over 100,000 tokens, fast mode and US-only inference. Bedrock model IDs get Bedrock prices. If you pay a different rate, pass `--price` with your input price per million tokens.
- **By position.** A prompt is a cached prefix. Each request's cache reads pay for its oldest tokens, and its 1-hour writes, 5-minute writes and uncached input pay for the newest. So a new output pays its write once and a read on every later request.
- **Sizes.** The transcript has exact token counts per request, not per output. What a request adds goes first to the previous answer (its exact output tokens, thinking included). The rest is split across the other things added since, by characters. The attributed dollars add up to the total.
- **Rebuilds.** A request that writes again at least half of what it could have read is a rebuild, shown with the likely cause: a pause past the cache lifetime, a compaction, a model change or a new Claude Code version. The first request of a chat or subagent isn't a rebuild; it's shown on its own.
- Web searches are billed per search ($10 per 1,000). Their count comes from the running total Claude Code keeps in the transcript.

The report and `--json` show tool names, Bash command names (the program and its subcommand, like `git diff`), MCP server and tool names, skill names and numbers. They don't show prompts, outputs, commands or paths. `--details` adds a short label to the costliest outputs (the start of the command or the file path), with secrets and your home folder taken out. `--debug-shapes` prints only counts of line types and key names, so you can send me a bug report without any content.

Claude Code's own `/usage` shows, on subscription plans, what share of recent usage went to each skill, subagent, plugin and MCP server, and a cache line for the current chat. `claude-code` adds dollars per tool output, Bash command and MCP tool, over all the history on your machine with subagents included, for API key users as well, with JSON output. The [Context Cost Explorer](https://xkqr.org/ctxcost) uses a similar idea in the browser: an output keeps costing for as long as it stays in the context.

## Use it inside Claude Code

CacheCanary is also a Claude Code plugin. Add it from inside Claude Code:

```text
/plugin marketplace add Haarris/cachecanary
/plugin install cachecanary@cachecanary
```

Then run `/cachecanary:report` (the last 30 days), `/cachecanary:report 7d`, or `/cachecanary:report --project NAME --by bash`. Claude reads the report and explains the biggest costs with a fix for each. You can also just ask "why is my Claude Code usage so high?" and Claude offers to run the same report for the last 30 days.

The plugin runs `cachecanary claude-code` from your installed copy, so install CacheCanary first (0.6.1 or newer: `pip install cachecanary`, `uv tool install cachecanary` or `pipx install cachecanary`). The plugin never downloads or installs anything itself; if CacheCanary is missing or too old, it says so and stops. It only passes the options above, so nothing else can run through it, and nothing leaves your machine.

## How it's tested

The checks follow AWS's documented prompt-caching rules. The core behaviour was verified against live Amazon Bedrock: Converse and InvokeModel, streaming, both cache lifetimes (5 minutes and 1 hour), model minimums, prompt changes and the exact lookback limit (21 positions hit, 22 miss, re-measured October 30 2026 on Sonnet 4.6 and 5.5 after Bedrock changed how it counts tool calls). Every check added in 0.3 was measured live first, and `scripts/live_v03_checks.py` re-runs those cases against Bedrock and compares CacheCanary's verdict with what Bedrock did (15 of 15 agreed in October 2026). Every check also has unit tests. The log reader is tested against real Bedrock invocation logs (redacted copies are in [tests/fixtures](https://github.com/Haarris/cachecanary/tree/main/tests/fixtures)), and `--ttl-check` against real logs with request bodies from Converse, ConverseStream and InvokeModel calls, including one stored in S3 (eu-west-1, November 2026). The Langfuse reader is tested against records that Strands, LiteLLM and LangChain wrote into a real Langfuse 4.64 server, and against a production Langfuse Cloud project, where its numbers matched a separate recount for every model.

`claude-code` is tested on synthetic transcripts that copy the shape of real ones, with dollar amounts worked out by hand, like the 10,000-token Bash result above (851 tests in the whole suite, on Python 3.10 and 3.12). On my own transcripts (30 days, 3,689 files, 134,175 requests), its token totals matched a separate recount exactly. For 2,004 of 2,007 sessions without subagents, its dollars were within 1% of the cost Claude Code records for itself; the other three were lower because Claude Code made calls it doesn't write to the transcript. I also ran small Claude Code sessions with outputs of known size and worked out their cost by hand from the token counts: the session total matched to the cent, and when the same Bash output was twice as long, its figure grew by 98% of the real change in tokens. Breaking the request dedupe, the compaction handling, the position pricing or the output sizing on purpose makes the tests fail.

To run the live checks yourself, use an AWS Region without production traffic: `python scripts/live_test.py --region <region>`.

## Privacy

Everything runs on your machine or CI runner. Nothing is sent anywhere. `probe` only calls your own Bedrock endpoint with your own credentials, `langfuse` only reads from your own Langfuse project with your own keys and stores nothing, and `claude-code` only reads Claude Code's transcripts on your machine.

## Limits

- Token counts in `lint` are estimates. On English text Bedrock counted about 11% more than CacheCanary did, so near a model's minimum it warns you and suggests running `probe`.
- Bedrock keeps cache counts inside the logged response body, and only bodies up to 100 KB are stored inline. Bigger ones show up as `unparsed` and aren't in the dollar figures.
- `langfuse` can only check a call's counts when the integration sent a total. Calls with no cache fields at all are counted as uncached and listed in the output, because Langfuse can't tell "caching was off" from "the integration doesn't report cache tokens".
- Dollar figures use list prices, which change. Batch, provisioned throughput and priority tiers aren't covered; use `--price` for those.
- `--ttl-check` matches calls by system prompt and tools only when the request body is in the log record. The same prompt sent through Converse and InvokeModel, or as a plain string versus a list of blocks, is written differently in the logs, so it counts as two different starts. The served region (`inferenceRegion`) isn't in AWS's documented log format, though real records include it; without it, re-writes within 5 minutes show "region not in the logs".
- The request checks and the log readers are for Bedrock. `claude-code` reads Claude Code's local transcripts and prices them at Anthropic API prices.
- `claude-code`: Claude Code's transcript format isn't documented and changes between versions. It was checked on versions 2.1.266 to 2.1.325; newer ones get a note in the output, and `--debug-shapes` gives counts you can send me.
- `claude-code`: when one step adds several things, they share its tokens by characters, and tokens per character vary (0.39 to 0.81 on my transcripts). So one output's figure can be off by a few percent (in my tests a Bash result that arrived with Claude Code's own notes came out a little low); the totals are exact.
- `claude-code`: calls Claude Code doesn't write to the transcript aren't counted, like side calls to other models and the web search tool's own requests (the search fee is counted).
- `claude-code`: a forked subagent starts with its parent's context. That part shows as the subagent's starting context, not as the parent outputs it came from.
- `claude-code`: Bedrock and Vertex transcripts haven't been tested yet.
- `claude-code`: Claude Code deletes transcripts older than 30 days unless you change `cleanupPeriodDays`, so that's as far back as it can see.

## What's next

A hosted dashboard: cache hit rate and wasted spend per app, an alert when the rate drops, and the reason for each miss. It would run inside your own AWS account, so prompts never leave it.

Using CacheCanary? I'd love to hear how it's going, good or bad, and whether you'd want the dashboard. Email me at [hello@cachecanary.com](mailto:hello@cachecanary.com). I read every message. Questions and ideas are also welcome in [GitHub Discussions](https://github.com/Haarris/cachecanary/discussions).

Vertex AI support is also planned.

## License

Apache 2.0. See [LICENSE](https://github.com/Haarris/cachecanary/blob/main/LICENSE). Copyright 2026 Haris Farooq.

Made by [Haris Farooq](https://www.linkedin.com/in/haris-farooq), an engineer who runs Claude agents on Bedrock in production.
