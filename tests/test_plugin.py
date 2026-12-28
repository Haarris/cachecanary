"""The Claude Code plugin: wrapper script, manifests and skills."""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

import cachecanary

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "plugin"
WRAPPER = PLUGIN / "bin" / "cachecanary-report"
BASH = shutil.which("bash")

pytestmark = pytest.mark.skipif(BASH is None, reason="needs bash")

# A fake runner: prints its version, or its arguments one per line, and a line on stderr.
FAKE = """#!{bash}
if [ "$1" = "--version" ]; then echo "cachecanary {version}"; exit 0; fi
echo "RUNNER {name}"
for a in "$@"; do echo "ARG $a"; done
echo "stderr line" >&2
exit ${{FAKE_EXIT:-0}}
"""


def _toolbox(tmp_path, runners):
    """A PATH with only the commands the wrapper uses plus the given fake runners."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for tool in ("awk", "tr", "cut", "cat"):
        os.symlink(shutil.which(tool), bindir / tool)
    for name, version in runners.items():
        path = bindir / name
        path.write_text(FAKE.format(bash=BASH, name=name, version=version))
        path.chmod(0o755)
    return str(bindir)


def run(tmp_path, args, runners=None, fake_exit=0):
    path = _toolbox(tmp_path, {"cachecanary": "0.6.1"} if runners is None else runners)
    env = {"PATH": path, "HOME": str(tmp_path), "FAKE_EXIT": str(fake_exit)}
    proc = subprocess.run([BASH, str(WRAPPER), *args], capture_output=True, text=True, env=env, timeout=30)
    return proc


def passed(out):
    """(runner, args) the fake runner received, or None when nothing ran."""
    lines = out.splitlines()
    runner = next((ln.split(" ", 1)[1] for ln in lines if ln.startswith("RUNNER ")), None)
    if runner is None:
        return None
    return runner, [ln[4:] for ln in lines if ln.startswith("ARG ")]


ALLOWED = [
    ([], []),
    (["7d"], ["--since", "7d"]),
    (["24h"], ["--since", "24h"]),
    (["2w"], ["--since", "2w"]),
    (["2026-11-01"], ["--since", "2026-11-01"]),
    (["--since", "7d"], ["--since", "7d"]),
    (["--since=2w"], ["--since", "2w"]),
    (["--project", "ruby"], ["--project", "ruby"]),
    (["--project=my_app.v2-x"], ["--project", "my_app.v2-x"]),
    (["--session", "3f2a-91bc"], ["--session", "3f2a-91bc"]),
    (["--by", "bash"], ["--by", "bash"]),
    (["--top", "5"], ["--top", "5"]),
    (["--top=999"], ["--top", "999"]),
    (["--price", "3"], ["--price", "3"]),
    (["--price", "0.8"], ["--price", "0.8"]),
    (["--details"], ["--details"]),
    (["7d", "--project", "ruby", "--by", "mcp", "--details"],
     ["--since", "7d", "--project", "ruby", "--by", "mcp", "--details"]),
]


@pytest.mark.parametrize("args,expected", ALLOWED)
def test_allowed_args_pass_through(tmp_path, args, expected):
    proc = run(tmp_path, args)
    assert proc.returncode == 0
    assert passed(proc.stdout) == ("cachecanary", ["claude-code", *expected])


@pytest.mark.parametrize("value", ["tool", "bash", "mcp", "skill", "agent", "item"])
def test_every_by_table(tmp_path, value):
    assert passed(run(tmp_path, ["--by", value]).stdout)[1][-1] == value


REJECTED = [
    ["; rm -rf ~"],
    ["7d;", "touch", "x"],
    ["$(touch x)"],
    ["`touch x`"],
    ["|", "cat"],
    ["--project", "a;b"],
    ["--project", "$(id)"],
    ["--project", "a b"],
    ["--project", "../x"],
    ["--project", ""],
    ["--project", "x" * 101],
    ["--session", "abc_def"],
    ["--project", "-x"],
    ["--session", "-abc"],
    ["--session", "a" * 65],
    ["--by", "bash;id"],
    ["--by", "everything"],
    ["--top", "0"],
    ["--top", "1000"],
    ["--top", "-1"],
    ["--price", "3e2"],
    ["--price", "-1"],
    ["--since", "7"],
    ["--since", "7m"],
    ["--since", "yesterday"],
    ["--since", "2026-11-01;id"],
    ["7d", "2w"],
    ["7d", "--since", "2w"],
    ["--details=yes"],
    ["--json"],
    ["--path", "/tmp"],
    ["--min-hit", "0.9"],
    ["--debug-shapes"],
    ["-v"],
    ["claude-code"],
    ["--project=7d=x;y"],
]


@pytest.mark.parametrize("args", REJECTED)
def test_rejected_args_run_nothing(tmp_path, args):
    proc = run(tmp_path, args)
    assert proc.returncode == 0
    assert passed(proc.stdout) is None
    assert proc.stdout.startswith("cachecanary-report: ")
    assert "Usage: /cachecanary:report" in proc.stdout
    assert not (tmp_path / "x").exists()


@pytest.mark.parametrize("flag", ["--since", "--project", "--session", "--by", "--top", "--price"])
def test_missing_value(tmp_path, flag):
    proc = run(tmp_path, [flag])
    assert passed(proc.stdout) is None
    assert "needs a value" in proc.stdout


def test_flag_value_is_not_reparsed_as_flag(tmp_path):
    # `--project --details` must treat --details as the project name, which fails validation.
    proc = run(tmp_path, ["--project", "--details"])
    assert passed(proc.stdout) is None


def test_rejected_arg_is_shown_safely(tmp_path):
    proc = run(tmp_path, ["\x1b[31mred" + "z" * 100])
    first = proc.stdout.splitlines()[0]
    assert "\x1b" not in first
    assert "z" * 61 not in first


def test_help(tmp_path):
    proc = run(tmp_path, ["--help"])
    assert passed(proc.stdout) is None
    assert proc.stdout.startswith("Usage: /cachecanary:report")


@pytest.mark.parametrize("version", ["0.6.1", "0.6.10", "0.7.0", "1.0.0", "1.0"])
def test_new_enough_installed_copy_runs(tmp_path, version):
    proc = run(tmp_path, ["7d"], runners={"cachecanary": version, "uvx": "x", "pipx": "x"})
    assert proc.returncode == 0
    assert passed(proc.stdout) == ("cachecanary", ["claude-code", "--since", "7d"])


@pytest.mark.parametrize("version", ["0.5.10", "0.6.0", "0.5.9", "garbage", "0.6.1rc1", ""])
def test_unusable_installed_copy_runs_nothing_and_says_upgrade(tmp_path, version):
    proc = run(tmp_path, ["7d"], runners={"cachecanary": version, "uvx": "x", "pipx": "x"})
    assert proc.returncode == 0
    assert passed(proc.stdout) is None
    assert "can't be used: this needs 0.6.1 or newer" in proc.stdout
    assert "Upgrade the cachecanary Python package" in proc.stdout
    assert "not installed" not in proc.stdout
    assert len(proc.stdout.splitlines()) == 3
    assert "https://cachecanary.com/claude-code/" in proc.stdout
    assert all(ln.startswith("cachecanary-report: ") for ln in proc.stdout.splitlines())


def test_unusable_version_text_is_sanitised(tmp_path):
    proc = run(tmp_path, [], runners={"cachecanary": "\x1b[31m" + "z" * 80})
    assert passed(proc.stdout) is None
    assert "\x1b" not in proc.stdout
    assert "z" * 61 not in proc.stdout


@pytest.mark.parametrize("runners", [{}, {"uvx": "x"}, {"pipx": "x"}, {"uvx": "x", "pipx": "x"}])
def test_nothing_installed_never_downloads_and_prints_install_hint(tmp_path, runners):
    proc = run(tmp_path, ["7d"], runners=runners)
    assert proc.returncode == 0
    assert passed(proc.stdout) is None
    assert "not installed" in proc.stdout
    assert "cachecanary" in proc.stdout and "pip, uv or pipx" in proc.stdout
    assert "can't be used" not in proc.stdout
    assert len(proc.stdout.splitlines()) == 3
    assert "https://cachecanary.com/claude-code/" in proc.stdout
    assert all(ln.startswith("cachecanary-report: ") for ln in proc.stdout.splitlines())


def test_rejected_option_is_checked_before_install_state(tmp_path):
    proc = run(tmp_path, ["--json"], runners={})
    assert passed(proc.stdout) is None
    assert "is not an option" in proc.stdout
    assert "not installed" not in proc.stdout


# The directory blocks plugins whose commands download or install packages.
LAUNCHERS = re.compile(r"\b(uvx|pipx\s+run|uv\s+run|uv\s+tool\s+run|npx|bunx|pnpm\s+dlx|yarn\s+dlx|"
                       r"pip3?\s+install|uv\s+(tool\s+)?install|pipx\s+install|npm\s+install|brew\s+install|"
                       r"git\s+clone|curl|wget)\b")


def test_plugin_runs_no_launcher_or_install():
    for path in [WRAPPER, *(PLUGIN / "skills").rglob("SKILL.md")]:
        assert LAUNCHERS.search(path.read_text()) is None, path


def test_plugin_folder_is_directory_clean():
    banned = {".DS_Store", "Thumbs.db", "desktop.ini", "__MACOSX", ".npmrc", "uv.toml", "bunfig.toml",
              "package.json", "package-lock.json", "uv.lock", "requirements.txt", "setup.py"}
    files = [f for f in PLUGIN.rglob("*")]
    assert not [f for f in files if f.name in banned]
    assert not [f for f in files if f.is_symlink()]
    assert len([f for f in files if f.is_file()]) <= 512
    for f in files:
        if f.is_file() and f.suffix != ".png":
            assert f.stat().st_size < 256 * 1024, f
            f.read_text(encoding="utf-8")
    assert re.fullmatch(r"[a-z0-9]([a-z0-9-]{0,62}[a-z0-9])?",
                        json.loads((PLUGIN / ".claude-plugin" / "plugin.json").read_text())["name"])


def _prose_words(markdown):
    return len(re.sub(r"```.*?```", " ", markdown, flags=re.S).split())


def test_plugin_readme_for_the_directory():
    readme = (PLUGIN / "README.md").read_text(encoding="utf-8")
    assert _prose_words(readme) >= 40
    for needed in ("/cachecanary:report", "Claude Code", "nothing is sent", "~/.claude/projects",
                   "pip install cachecanary", "0.6.1", "Apache-2.0"):
        assert needed in readme, needed


def test_runner_failure_still_exits_zero_with_output(tmp_path):
    proc = run(tmp_path, [], fake_exit=3)
    assert proc.returncode == 0
    assert "stderr line" in proc.stdout
    assert "stopped with exit code 3" in proc.stdout


def test_stderr_is_merged_on_success(tmp_path):
    proc = run(tmp_path, [])
    assert "stderr line" in proc.stdout
    assert "stopped with exit code" not in proc.stdout
    assert proc.stderr == ""


def test_wrapper_is_executable():
    assert os.access(WRAPPER, os.X_OK)


def test_versions_agree():
    minimum = re.search(r'^MIN="([^"]+)"', WRAPPER.read_text(), re.M).group(1)
    manifest = json.loads((PLUGIN / ".claude-plugin" / "plugin.json").read_text())
    assert manifest["version"] == cachecanary.__version__
    as_tuple = lambda v: tuple(int(x) for x in v.split("."))
    assert as_tuple(minimum) <= as_tuple(cachecanary.__version__)
    assert minimum in (PLUGIN / "README.md").read_text(encoding="utf-8")


def test_manifests():
    manifest = json.loads((PLUGIN / ".claude-plugin" / "plugin.json").read_text())
    assert manifest["name"] == "cachecanary"
    assert manifest["license"] == "Apache-2.0"
    market = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text())
    assert market["name"] == "cachecanary"
    assert market["plugins"] == [market["plugins"][0]]
    assert market["plugins"][0]["name"] == "cachecanary"
    assert (ROOT / market["plugins"][0]["source"]).resolve() == PLUGIN


def _skill(name):
    text = (PLUGIN / "skills" / name / "SKILL.md").read_text()
    head, body = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S).groups()
    meta = dict(line.split(": ", 1) for line in head.splitlines())
    return meta, body


def test_report_skill_is_user_only_and_passes_arguments():
    meta, body = _skill("report")
    assert meta["name"] == "report"
    assert meta["disable-model-invocation"] == "true"
    assert meta["allowed-tools"] == "Bash(cachecanary-report *)"
    assert re.findall(r"!`[^`]*`", body) == ["!`cachecanary-report $ARGUMENTS`"]


def test_model_skill_never_passes_arguments():
    meta, body = _skill("explain-usage")
    assert meta["user-invocable"] == "false"
    assert "disable-model-invocation" not in meta
    assert meta["allowed-tools"] == "Bash(cachecanary-report *)"
    assert re.findall(r"!`[^`]*`", body) == ["!`cachecanary-report`"]
    assert "$ARGUMENTS" not in body and "$0" not in body and "$1" not in body


def test_skills_share_the_same_guidance():
    def guide(name):
        return _skill(name)[1].split("## How to answer", 1)[1]
    assert guide("report") == guide("explain-usage")
