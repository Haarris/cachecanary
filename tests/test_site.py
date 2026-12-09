"""The marketing site: assets exist, no inline code (strict CSP), security headers, 404 page."""

import re
from pathlib import Path

SITE = Path(__file__).resolve().parents[1] / "site"
INDEX = (SITE / "index.html").read_text()
LITELLM = (SITE / "litellm" / "index.html").read_text()
STRANDS = (SITE / "strands" / "index.html").read_text()
LANGCHAIN = (SITE / "langchain" / "index.html").read_text()
LANGFUSE = (SITE / "langfuse" / "index.html").read_text()
CLAUDE_CODE = (SITE / "claude-code" / "index.html").read_text()
GUIDES = (LITELLM, STRANDS, LANGCHAIN, LANGFUSE, CLAUDE_CODE)
PAGES = ("index.html", "404.html", "litellm/index.html", "strands/index.html", "langchain/index.html", "langfuse/index.html",
         "claude-code/index.html", "check/index.html")


def test_required_files_exist():
    for name in ("index.html", "404.html", "litellm/index.html", "strands/index.html", "langchain/index.html", "langfuse/index.html",
                 "claude-code/index.html", "style.css", "main.js", "favicon.svg", "_headers", "robots.txt"):
        assert (SITE / name).is_file(), name


def test_every_local_reference_exists():
    for page in PAGES:
        html = (SITE / page).read_text()
        for ref in re.findall(r'(?:href|src)="(/[^"#]*)"', html):
            if ref != "/":
                target = SITE / ref.lstrip("/")
                assert (target / "index.html" if ref.endswith("/") else target).is_file(), f"{page} references missing {ref}"


def test_no_inline_code_so_csp_can_stay_strict():
    for page in PAGES:
        html = (SITE / page).read_text()
        assert "<style" not in html and 'style="' not in html, page
        # Structured data (application/ld+json) is not executed, so CSP doesn't apply to it.
        assert not re.search(r"<script(?![^>]*\b(?:src=|type=\"application/ld\+json\"))[^>]*>", html), page
        assert not re.search(r"\son[a-z]+=", html), f"inline event handler in {page}"


def test_security_headers():
    headers = (SITE / "_headers").read_text()
    csp = re.search(r"Content-Security-Policy: (.+)", headers).group(1)
    assert "default-src 'none'" in csp and "style-src 'self'" in csp
    # Scripts: our own plus Cloudflare Web Analytics only (cookieless visitor counts, allowed by Haris Oct 6 2026).
    assert "script-src 'self' https://static.cloudflareinsights.com;" in csp
    assert "connect-src 'self' https://cloudflareinsights.com;" in csp
    assert "unsafe-inline" not in csp and "unsafe-eval" not in csp and "frame-ancestors 'none'" in csp
    for h in ("X-Content-Type-Options: nosniff", "Referrer-Policy:", "Strict-Transport-Security:"):
        assert h in headers


def test_page_basics():
    assert '<html lang="en">' in INDEX and 'name="viewport"' in INDEX and "<title>" in INDEX
    assert 'name="description"' in INDEX and 'rel="canonical" href="https://cachecanary.com/"' in INDEX
    assert "mailto:hello@cachecanary.com" in INDEX and "https://github.com/Haarris/cachecanary" in INDEX
    assert 'id="copy"' in INDEX and 'id="install-cmd"' in INDEX
    assert "—" not in INDEX  # writing style: no em dashes


def test_wrangler_config_serves_site_with_404_page():
    import json
    import re as _re
    raw = (SITE.parent / "wrangler.jsonc").read_text()
    cfg = json.loads(_re.sub(r"^\s*//.*$", "", raw, flags=_re.M))  # strip // comment lines
    assert cfg["name"] == "cachecanary"
    # Static assets serve every page; only /api/* runs the Worker script (the live demo).
    assert cfg["assets"] == {"directory": "./site", "binding": "ASSETS", "not_found_handling": "404-page",
                             "run_worker_first": ["/api/*"]}
    assert cfg["main"] == "worker/index.js"
    assert cfg["durable_objects"]["bindings"] == [{"name": "LIVE", "class_name": "LiveState"}]
    assert cfg["migrations"] == [{"tag": "v1", "new_sqlite_classes": ["LiveState"]}]
    # Secrets are set with `wrangler secret put`, never written in this file.
    for k, v in cfg.get("vars", {}).items():
        assert not _re.search(r"KEY|SECRET|TOKEN|PASSWORD", k), k
        assert not _re.search(r"AKIA|sk-lf-|pk-lf-", str(v)), k
    # Only the custom domains serve the site (no duplicate workers.dev copy, no public previews).
    assert cfg["routes"] == [{"pattern": "cachecanary.com", "custom_domain": True},
                             {"pattern": "www.cachecanary.com", "custom_domain": True}]
    assert cfg["workers_dev"] is False and cfg["preview_urls"] is False


def test_site_logs_example_matches_real_output(capsys, monkeypatch):
    """The logs output shown on the page is exactly what the CLI prints for the redacted real logs."""
    import html
    from cachecanary import cli
    monkeypatch.chdir(SITE.parent)
    cli.main(["logs", "tests/fixtures/bedrock_invocation_logs_2026-10.json", "--min-hit", "0.8"])
    page = html.unescape(re.sub(r"<[^>]+>", "", INDEX))
    for line in capsys.readouterr().out.strip().split("\n"):
        assert line in page, line


def test_structured_data_matches_the_package():
    import json
    from cachecanary import __version__
    m = re.search(r'<script type="application/ld\+json">(.*?)</script>', INDEX, re.S)
    data = json.loads(m.group(1))
    assert data["@type"] == "SoftwareApplication" and data["name"] == "CacheCanary"
    assert data["softwareVersion"] == __version__  # bump it with every release
    assert data["offers"]["price"] == "0" and data["url"] == "https://cachecanary.com/"


def test_sitemap_and_robots():
    import xml.etree.ElementTree as ET
    root = ET.parse(SITE / "sitemap.xml").getroot()
    locs = [e.text for e in root.iter("{http://www.sitemaps.org/schemas/sitemap/0.9}loc")]
    assert locs == ["https://cachecanary.com/", "https://cachecanary.com/litellm/", "https://cachecanary.com/strands/",
                    "https://cachecanary.com/langchain/", "https://cachecanary.com/langfuse/",
                    "https://cachecanary.com/claude-code/", "https://cachecanary.com/check/"]
    assert "Sitemap: https://cachecanary.com/sitemap.xml" in (SITE / "robots.txt").read_text()


def test_site_and_readme_link_the_write_up():
    url = "https://harisfarooq.substack.com/p/five-ways-claude-prompt-caching-quietly"
    assert url in INDEX
    assert url in (SITE.parent / "README.md").read_text()


def test_llms_txt_follows_the_format_and_links_resolve_locally():
    text = (SITE / "llms.txt").read_text()
    lines = text.splitlines()
    assert lines[0] == "# CacheCanary" and any(l.startswith("> ") for l in lines[:4])
    assert "## Docs" in text and "—" not in text
    links = re.findall(r"\]\((https://[^)]+)\)", text)
    assert "https://cachecanary.com/" in links and "https://github.com/Haarris/cachecanary#readme" in links
    # Facts that must stay in step with the code.
    from cachecanary.models import MAX_LOOKBACK_POSITIONS
    assert f"{MAX_LOOKBACK_POSITIONS} still hits, {MAX_LOOKBACK_POSITIONS + 1} always misses" in text


def test_litellm_page_basics_and_links():
    assert '<html lang="en">' in LITELLM and 'name="viewport"' in LITELLM and "<title>" in LITELLM
    assert 'name="description"' in LITELLM
    assert 'rel="canonical" href="https://cachecanary.com/litellm/"' in LITELLM
    assert "—" not in LITELLM  # writing style: no em dashes
    guides = re.search(r'<h2 id="guides">.*?</ul>', INDEX, re.S).group(0)
    assert all(f'href="/{g}/"' in guides for g in ("litellm", "strands", "langchain", "langfuse", "claude-code"))  # the home page's guides section
    for page in (INDEX,) + GUIDES:  # every top menu has a Guides dropdown with each guide
        nav = re.search(r"<nav>(.*?)</nav>", page, re.S).group(1)
        menu = re.search(r'<details class="guides">.*?</details>', nav, re.S).group(0)
        for link in ('href="/litellm/"', 'href="/strands/"', 'href="/langchain/"', 'href="/langfuse/"', 'href="/claude-code/"',
                     'href="/#guides"'):
            assert link in menu
        assert '<script src="/main.js" defer></script>' in page  # closes the menu on outside click and Escape
        assert "soon" not in menu  # every guide listed is live
    top = INDEX.split('<h2>What a broken cache costs</h2>')[0]  # near the top of the home page
    assert ('Framework guides: <a href="/litellm/">LiteLLM</a> · <a href="/strands/">Strands Agents</a> · '
            '<a href="/langchain/">LangChain</a>') in top
    assert "soon" not in INDEX
    assert "https://cachecanary.com/litellm/" in (SITE / "llms.txt").read_text()


def test_litellm_page_outputs_match_real_output(capsys, monkeypatch):
    """Every diff shown on the LiteLLM page is what the CLI prints for the requests LiteLLM 1.104.0 built."""
    import html
    from cachecanary import cli
    monkeypatch.chdir(SITE.parent / "tests" / "fixtures" / "litellm")
    page = html.unescape(re.sub(r"<[^>]+>", "", LITELLM))
    cmds = re.findall(r"\$ (cachecanary diff [^\n]+)", page)
    assert len(cmds) == 2
    for cmd in cmds:
        args = cmd.split()[1:]
        cli.main(args)
        out = capsys.readouterr().out.strip()
        assert out, cmd
        for line in out.split("\n"):
            assert line in page, f"{cmd}: {line}"


def test_litellm_page_setup_is_what_the_live_script_ran():
    """The setup on the page is the two points the live checks used (system prompt + last message)."""
    import ast
    import html
    code = html.unescape(re.search(r"cache_control_injection_points=(\[.*?\]),\n\)", LITELLM, re.S).group(1))
    script = (SITE.parent / "scripts" / "live_litellm_checks.py").read_text()
    in_script = re.search(r"^SYSTEM_AND_LAST = (\[.*\])$", script, re.M).group(1)
    assert ast.literal_eval(code) == ast.literal_eval(in_script) == [
        {"location": "message", "role": "system"}, {"location": "message", "index": -1}]
    # The old 4-point helper for wide tool rounds is gone from both (Bedrock no longer needs it, Oct 2026).
    assert "def cache_points" not in LITELLM and "def cache_points" not in script


def test_social_preview_images():
    """LinkedIn, X and Slack show a blank box without og:image; each page has its own 2400x1260 card (sharp on high-resolution screens)."""
    import struct
    for html, name in ((INDEX, "og.png"), (LITELLM, "og-litellm.png"), (STRANDS, "og-strands.png"), (LANGCHAIN, "og-langchain.png"),
                       (LANGFUSE, "og-langfuse.png"), (CLAUDE_CODE, "og-claude-code.png"),
                       ((SITE / "check" / "index.html").read_text(), "og-check.png")):
        # ?v=N busts LinkedIn's image cache; bump it whenever a card changes.
        assert re.search(rf'<meta property="og:image" content="https://cachecanary.com/{re.escape(name)}\?v=\d+">', html)
        assert 'content="summary_large_image"' in html
        assert re.search(r'og:title" content="[^"]{20,}"', html)  # says what it is, not just the name
        assert 'property="og:image:alt"' in html
        data = (SITE / name).read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) < 5_000_000
        assert struct.unpack(">II", data[16:24]) == (2400, 1260)
        assert 'og:image:width" content="2400"' in html and 'og:image:height" content="1260"' in html


def test_strands_page_basics_and_links():
    assert '<html lang="en">' in STRANDS and 'name="viewport"' in STRANDS and "<title>" in STRANDS
    assert 'name="description"' in STRANDS
    assert 'rel="canonical" href="https://cachecanary.com/strands/"' in STRANDS
    assert "—" not in STRANDS  # writing style: no em dashes
    assert "https://cachecanary.com/strands/" in (SITE / "llms.txt").read_text()
    assert 'href="/strands/"' in LITELLM and 'href="/litellm/"' in STRANDS  # the guides point to each other


def test_strands_page_outputs_match_real_output(capsys, monkeypatch):
    """Every command shown on the Strands page prints exactly this for the requests Strands 1.58.1 built."""
    import html
    from cachecanary import cli
    monkeypatch.chdir(SITE.parent / "tests" / "fixtures" / "strands")
    page = html.unescape(re.sub(r"<[^>]+>", "", STRANDS))
    cmds = re.findall(r"\$ (cachecanary (?:diff|lint) [^\n]+)", page)
    assert len(cmds) == 2
    for cmd in cmds:
        cli.main(cmd.split()[1:])
        out = capsys.readouterr().out.strip()
        assert out, cmd
        for line in out.split("\n"):
            assert line in page, f"{cmd}: {line}"


def _strands_code(start, end):
    import html
    return html.unescape(re.search(rf'({re.escape(start)}.*?){re.escape(end)}', STRANDS, re.S).group(1)).rstrip()


def _with_fake_strands(code):
    """Run page code that imports strands, with tiny stand-ins (strands isn't a dependency of this repo)."""
    import sys
    import types
    hooks = types.ModuleType("strands.hooks")
    hooks.BeforeModelCallEvent, hooks.HookRegistry = object, object
    hooks.HookProvider = type("HookProvider", (), {})
    managers = types.ModuleType("strands.agent.conversation_manager")

    class SlidingWindowConversationManager:  # the parts TrimInChunks relies on
        def __init__(self, window_size=40, **kwargs):
            self.window_size = window_size

        def reduce_context(self, agent, **kwargs):
            del agent.messages[: len(agent.messages) - self.window_size]

        def restore_from_session(self, state):  # Strands checks the class name like this
            if state.get("__name__") != self.__class__.__name__:
                raise ValueError("Invalid conversation manager state.")

    managers.SlidingWindowConversationManager = SlidingWindowConversationManager
    saved = {k: sys.modules.get(k) for k in ("strands.hooks", "strands.agent.conversation_manager")}
    sys.modules.update({"strands.hooks": hooks, "strands.agent.conversation_manager": managers})
    try:
        ns = {}
        exec(code, ns)
        return ns
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_strands_page_trim_in_chunks():
    import types
    code = _strands_code("class TrimInChunks", "\n\n\nagent = Agent(")
    TrimInChunks = _with_fake_strands("from strands.agent.conversation_manager import SlidingWindowConversationManager\n" + code)["TrimInChunks"]
    manager, agent = TrimInChunks(), types.SimpleNamespace(messages=list(range(40)))
    manager.apply_management(agent)
    assert len(agent.messages) == 40  # not full yet: nothing changes
    agent.messages.append(40)
    manager.apply_management(agent)
    assert agent.messages == list(range(21, 41)) and manager.window_size == 40  # trimmed to 20 in one go
    for n in range(41, 61):
        agent.messages.append(n)
        manager.apply_management(agent)
    assert len(agent.messages) == 40 and agent.messages[0] == 21  # no trim until it is over 40 again
    # Sessions saved with the default manager load; other managers' sessions are still refused.
    TrimInChunks().restore_from_session({"__name__": "SlidingWindowConversationManager", "removed_message_count": 0})
    TrimInChunks().restore_from_session({"__name__": "TrimInChunks", "removed_message_count": 0})
    import pytest
    with pytest.raises(ValueError):
        TrimInChunks().restore_from_session({"__name__": "SummarizingConversationManager"})


def test_strands_live_script_uses_the_page_code():
    script = (SITE.parent / "scripts" / "live_strands_checks.py").read_text()
    trim = _strands_code("class TrimInChunks", "\n\n\nagent = Agent(")
    assert trim in script
    # The hook for wide tool fan-outs is gone: Bedrock no longer needs it (Oct 2026).
    assert "BedrockCachePoints" not in STRANDS and "BedrockCachePoints" not in script


def test_icons_for_browsers_and_search_results():
    """Google shows a site's icon in results only if it can fetch one; it asks for a size that is a multiple of 48."""
    import struct
    for page in PAGES:
        html = (SITE / page).read_text()
        for tag in ('<link rel="icon" href="/favicon.ico" sizes="48x48">', '<link rel="icon" href="/favicon.svg" type="image/svg+xml">',
                    '<link rel="icon" href="/icon-192.png" type="image/png" sizes="192x192">', '<link rel="apple-touch-icon" href="/apple-touch-icon.png">'):
            assert tag in html, (page, tag)
    ico = (SITE / "favicon.ico").read_bytes()
    assert ico[:4] == b"\x00\x00\x01\x00"  # ICO header
    sizes = {(ico[6 + 16 * i] or 256, ico[7 + 16 * i] or 256) for i in range(struct.unpack("<H", ico[4:6])[0])}
    assert (48, 48) in sizes and (32, 32) in sizes and (16, 16) in sizes
    for name, size in (("icon-192.png", (192, 192)), ("apple-touch-icon.png", (180, 180))):
        data = (SITE / name).read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", data[16:24]) == size


def _json_ld(html):
    import json
    return [json.loads(m) for m in re.findall(r'<script type="application/ld\+json">(.*?)</script>', html, re.S)]


def test_search_result_structured_data():
    """Site name for Google results, and each guide marked up as an article with a breadcrumb."""
    website = [d for d in _json_ld(INDEX) if d["@type"] == "WebSite"]
    assert website and website[0]["name"] == "CacheCanary" and website[0]["url"] == "https://cachecanary.com/"
    for html, path in ((LITELLM, "litellm"), (STRANDS, "strands"), (LANGCHAIN, "langchain"), (LANGFUSE, "langfuse"),
                       (CLAUDE_CODE, "claude-code")):
        data = {d["@type"]: d for d in _json_ld(html)}
        article, crumbs = data["TechArticle"], data["BreadcrumbList"]
        url = f"https://cachecanary.com/{path}/"
        assert article["headline"] == re.search(r"<h1>(.*?)</h1>", html).group(1)
        assert article["description"] == re.search(r'<meta name="description" content="([^"]*)">', html).group(1)
        assert article["image"] == re.search(r'<meta property="og:image" content="([^"]*)">', html).group(1)
        assert article["url"] == article["mainEntityOfPage"] == url
        assert article["author"]["name"] == "Haris Farooq" and article["datePublished"] <= article["dateModified"]
        assert [i["item"] for i in crumbs["itemListElement"]] == ["https://cachecanary.com/", url]


def test_author_links_everywhere():
    """Readers (and recruiters) can reach the author from every page, the README and the structured data."""
    li = "https://www.linkedin.com/in/haris-farooq"
    for html in (INDEX,) + GUIDES:
        footer = re.search(r"<footer>(.*?)</footer>", html, re.S).group(1)
        assert f'Made by <a href="{li}">Haris Farooq</a>' in footer and f'<a href="{li}">LinkedIn</a>' in footer
        assert "mailto:hello@cachecanary.com" in footer and "https://github.com/Haarris/cachecanary" in footer
        authors = [d["author"] for d in _json_ld(html) if "author" in d]
        assert authors and all(a["url"] == li and li in a["sameAs"] for a in authors)
    readme = (SITE.parent / "README.md").read_text()
    assert f"[Haris Farooq]({li})" in readme
    for link in ("https://cachecanary.com", "https://cachecanary.com/litellm/", "https://cachecanary.com/strands/",
                 "https://cachecanary.com/langchain/", "https://cachecanary.com/langfuse/",
                 "https://cachecanary.com/claude-code/"):
        assert f"]({link})" in readme


def test_langchain_page_basics_and_links():
    assert '<html lang="en">' in LANGCHAIN and 'name="viewport"' in LANGCHAIN and "<title>" in LANGCHAIN
    assert 'rel="canonical" href="https://cachecanary.com/langchain/"' in LANGCHAIN
    assert "—" not in LANGCHAIN  # writing style: no em dashes
    assert "https://cachecanary.com/langchain/" in (SITE / "llms.txt").read_text()
    for other in (LITELLM, STRANDS):  # the guides point to each other
        assert 'href="/langchain/"' in other.split("<main>")[1]
    assert 'href="/litellm/"' in LANGCHAIN.split("<main>")[1] and 'href="/strands/"' in LANGCHAIN.split("<main>")[1]


def test_langchain_page_outputs_match_real_output(capsys, monkeypatch):
    """Every command shown on the LangChain page prints exactly this for the requests LangChain built."""
    import html
    from cachecanary import cli
    monkeypatch.chdir(SITE.parent / "tests" / "fixtures" / "langchain")
    page = html.unescape(re.sub(r"<[^>]+>", "", LANGCHAIN))
    cmds = re.findall(r"\$ (cachecanary (?:diff|lint) [^\n]+)", page)
    assert len(cmds) == 2
    for cmd in cmds:
        cli.main(cmd.split()[1:])
        out = capsys.readouterr().out.strip()
        assert out, cmd
        for line in out.split("\n"):
            assert line in page, f"{cmd}: {line}"


def _langchain_chunks_code():
    import html
    return html.unescape(re.search(r"(@dataclass\(slots=True\)\nclass ClearToolUsesInChunks.*?)\n\n\nediting = ",
                                   LANGCHAIN, re.S).group(1)).rstrip()


def test_langchain_chunks_clears_whole_batches():
    """ClearToolUsesInChunks only changes the history when a whole batch can be cleared (stand-ins for langchain)."""
    import sys
    import types
    from dataclasses import dataclass

    class ToolMessage:
        pass

    @dataclass(slots=True)
    class ClearToolUsesEdit:  # the part of LangChain's class the subclass relies on: keep the newest `keep`
        trigger: int = 100_000
        keep: int = 3

        def apply(self, messages, *, count_tokens):
            results = [i for i, m in enumerate(messages) if isinstance(m, ToolMessage)]
            for i in (results[: -self.keep] if self.keep else results):
                messages[i] = "[cleared]"

    middleware = types.ModuleType("langchain.agents.middleware")
    middleware.ClearToolUsesEdit = ClearToolUsesEdit
    core = types.ModuleType("langchain_core.messages")
    core.ToolMessage = ToolMessage
    saved = {k: sys.modules.get(k) for k in ("langchain.agents.middleware", "langchain_core.messages")}
    sys.modules.update({"langchain.agents.middleware": middleware, "langchain_core.messages": core})
    try:
        ns = {}
        exec("from dataclasses import dataclass\nfrom langchain.agents.middleware import ClearToolUsesEdit\n"
             "from langchain_core.messages import ToolMessage\n" + _langchain_chunks_code(), ns)
    finally:
        for k, v in saved.items():
            sys.modules.pop(k, None) if v is None else sys.modules.__setitem__(k, v)
    edit = ns["ClearToolUsesInChunks"](keep=3, chunk=10)
    history, seen = [], []
    for n in range(1, 31):
        history.append(ToolMessage())
        view = list(history)
        edit.apply(view, count_tokens=len)
        seen.append(view.count("[cleared]"))
        assert view[-1] != "[cleared]" and edit.keep == 3  # the newest result is never cleared; settings restored
    assert seen == [0] * 12 + [10] * 10 + [20] * 8  # changes only when 10 more can go (n = 13 and 23)


def test_langchain_live_script_uses_the_page_code():
    assert _langchain_chunks_code() in (SITE.parent / "scripts" / "live_langchain_checks.py").read_text()


def test_contact_line_for_users_everywhere():
    """Every page and the README invite current users to write, and nothing claims the dashboard already exists."""
    line = "Using CacheCanary? I'd love to hear how it's going, good or bad, and whether you'd want the dashboard."
    for html in (INDEX,) + GUIDES:
        main = html.split("<main>")[1].split("</main>")[0]
        assert line in main.replace("&#39;", "'") and 'href="mailto:hello@cachecanary.com"' in main
    readme = (SITE.parent / "README.md").read_text()
    assert line in readme
    assert "It runs inside your own AWS account" not in INDEX  # the dashboard isn't built yet


def test_langfuse_page_basics_and_links():
    assert '<html lang="en">' in LANGFUSE and 'name="viewport"' in LANGFUSE and "<title>" in LANGFUSE
    assert 'rel="canonical" href="https://cachecanary.com/langfuse/"' in LANGFUSE
    assert "—" not in LANGFUSE  # writing style: no em dashes
    assert "https://cachecanary.com/langfuse/" in (SITE / "llms.txt").read_text()
    body = LANGFUSE.split("<main>")[1]
    assert all(f'href="/{g}/"' in body for g in ("litellm", "strands", "langchain"))
    top = INDEX.split('<h2>What a broken cache costs</h2>')[0]
    assert '<a href="/langfuse/">' in top  # reachable from the top of the home page
    # The capture scripts the page links to are in the repo.
    assert "https://github.com/Haarris/cachecanary/tree/main/scripts/langfuse_capture" in LANGFUSE
    for name in ("README.md", "fake_bedrock.py", "send_strands.py", "send_litellm.py", "send_lc.py"):
        assert (SITE.parent / "scripts" / "langfuse_capture" / name).is_file(), name


def test_langfuse_page_output_matches_real_output(capsys, monkeypatch):
    """The command on the Langfuse page prints exactly this for the real records in the repo."""
    import html
    from cachecanary import cli
    monkeypatch.chdir(SITE.parent)
    page = html.unescape(re.sub(r"<[^>]+>", "", LANGFUSE))
    cmds = re.findall(r"\$ (cachecanary langfuse --file [^\n]+)", page)
    assert len(cmds) == 1
    assert cli.main(cmds[0].split()[1:]) == 1  # under the 80% target
    for line in capsys.readouterr().out.strip().split("\n"):
        assert line in page, line


def test_langfuse_page_table_matches_the_real_records():
    """Each 'just add it up' hit rate in the table is what the stored record gives, and CacheCanary gives 50%."""
    import json
    from cachecanary import langfuse
    data = json.loads((SITE.parent / "tests" / "fixtures" / "langfuse_observations_2026-10.json").read_text())["data"]
    pairs = {"chat|new": "Strands 1.61", "chat|old": "Strands 1.53 (and older)",
             "litellm-legacy|default": "LiteLLM <code>langfuse</code> callback",
             "litellm-otel|production": "LiteLLM <code>langfuse_otel</code>",
             "ChatBedrockConverse|langchain": "LangChain (<code>ChatBedrockConverse</code>)"}
    standard = {"read": ("input_cached_tokens", "input_cache_read", "cache_read_input_tokens"),
                "write": ("input_cache_creation", "cache_creation_input_tokens")}
    for key, label in pairs.items():
        rows = [o for o in data if f"{o['name']}|{o['environment']}" == key]
        assert len(rows) == 2, key
        u = [o["usageDetails"] for o in rows]
        read = sum(d.get(k, 0) for d in u for k in standard["read"])
        write = sum(d.get(k, 0) for d in u for k in standard["write"])
        naive = read / (sum(d["input"] for d in u) + read + write)
        row = re.search(rf"<tr><td>{re.escape(label)}</td><td>[^<]*</td><td>(\d+)%", LANGFUSE)
        assert row and int(row.group(1)) == round(naive * 100), (label, naive)
        groups, _ = langfuse.aggregate(rows)
        assert round(next(iter(groups.values())).usage.hit_ratio * 100) == 50, label


def test_checker_is_in_every_top_menu_and_every_guide():
    """The cache checker is one click away from every page, and each guide mentions it."""
    check = (SITE / "check" / "index.html").read_text()
    for html in (INDEX,) + GUIDES + (check,):
        nav = re.search(r"<nav>(.*?)</nav>", html, re.S).group(1)
        outside_menu = re.sub(r'<details class="guides">.*?</details>', "", nav, flags=re.S)
        assert re.search(r'<a href="/check/"( aria-current="page")?>Checker</a>', outside_menu)
    assert '<a href="/check/" aria-current="page">Checker</a>' in check  # marked as the current page
    for html in GUIDES:
        main = html.split("<main>")[1].split("</main>")[0]
        assert 'into the <a href="/check/">cache checker</a>' in main


def test_claude_code_page_basics_and_links():
    assert '<html lang="en">' in CLAUDE_CODE and 'name="viewport"' in CLAUDE_CODE and "<title>" in CLAUDE_CODE
    assert 'rel="canonical" href="https://cachecanary.com/claude-code/"' in CLAUDE_CODE
    assert "\u2014" not in CLAUDE_CODE and "\u2013" not in CLAUDE_CODE  # writing style: no em or en dashes
    assert "https://cachecanary.com/claude-code/" in (SITE / "llms.txt").read_text()
    top = INDEX.split('<h2>What a broken cache costs</h2>')[0]
    assert '<a href="/claude-code/">' in top  # reachable from the top of the home page
    body = CLAUDE_CODE.split("<main>")[1]
    assert all(f'href="/{g}/"' in body for g in ("litellm", "strands", "langchain"))
    assert "not your subscription bill" in body  # the dollars are a list price equivalent


def test_claude_code_page_output_has_the_real_line_shapes(tmp_path, capsys):
    """The output on the page is from a real run on the author's machine. Each line it shows must still start the
    way the CLI prints it, so the page can't drift from the tool's wording."""
    import html
    from cachecanary import cli
    from test_claude_code import bash_session
    root = tmp_path / "projects"
    t = bash_session(after=3)
    t.compact(pre=15200, post=2000)
    t.summary("s" * 4000)
    t.request(read=4999, w5=1800, out=10)
    t.write(root / "p" / "s1.jsonl")
    assert cli.main(["claude-code", "--path", str(root)]) == 0
    out = capsys.readouterr().out
    shown = html.unescape(re.search(r'<div class="term"><pre>(.*?)</pre></div>', CLAUDE_CODE, re.S).group(1))
    shown = re.sub(r"<[^>]+>", "", shown).splitlines()
    assert shown[0] == "$ cachecanary claude-code"
    for line in shown[1:]:
        if not line.strip():
            continue
        if line.startswith("Total "):
            assert line.endswith("This is an API list price equivalent, not your subscription bill.")
        prefix = re.split(r"[\d$]", line, maxsplit=1)[0]
        assert any(o.startswith(prefix) for o in out.splitlines()), line


def test_tinkerers_checklist_page():
    """The take-home page from the AI Tinkerers talk: QR target on the closing slide."""
    page = (SITE / "tinkerers" / "index.html").read_text()
    assert '<html lang="en">' in page and 'name="viewport"' in page and "<title>" in page
    assert 'rel="canonical" href="https://cachecanary.com/tinkerers/"' in page
    assert "—" not in page  # writing style: no em dashes
    for rule in ("Record the evidence, not just the answer", "Check your agent, then check your checker",
                 "Test new models on your jobs, not their benchmarks"):
        assert rule in page, rule
    assert page.count("<li><strong>") == 9  # three habits for each rule
    assert 'href="/live/"' in page
    assert "<script" not in page.replace('<script src="/main.js" defer></script>', "")  # no inline code (CSP)
