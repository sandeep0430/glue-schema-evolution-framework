"""Regenerate every image in docs/screenshots from a real run of the tool.

Three artefacts, all produced from commands that actually execute here:

1. ``batch_inspection_report.png``  the jinja2 HTML report for the drifted batch,
   rendered headless with playwright chromium at 1440x900.
2. ``benchmark_throughput.png``     the matplotlib chart, delegated to
   ``benchmark/plot_results.py`` so there is exactly one place that reads results.json.
3. ``cli_terminal.png``            the CLI catching the breaking change and routing it to
   quarantine, plus the pytest run, captured to text and rendered as a terminal.

Nothing is mocked and no output is edited by hand. The captured text is also written to
``docs/terminal_capture.txt`` so a reader can check the PNG against the raw bytes.
"""

from __future__ import annotations

import html
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "docs" / "screenshots"
CAPTURE = ROOT / "docs" / "terminal_capture.txt"

BROWSERS_PATH = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "/opt/pw-browsers")
CHROMIUM_ARGS = ["--no-sandbox", "--disable-dev-shm-usage"]

ENV = {
    **os.environ,
    "SCHEMA_GUARD_LOG_LEVEL": "ERROR",
    "SCHEMA_GUARD_LOG_FORMAT": "plain",
    "COLUMNS": "132",
    "TERM": "dumb",
    "PLAYWRIGHT_BROWSERS_PATH": BROWSERS_PATH,
    "PYTHONPATH": str(ROOT / "src"),
}

TERMINAL_CSS = """
:root { --bg: #12161c; --fg: #d8dee9; --accent: #7aa2f7; --dim: #6b7480; }
* { box-sizing: border-box; }
body { margin: 0; background: #eef1f5; font-family: -apple-system, BlinkMacSystemFont,
       "Segoe UI", Roboto, Helvetica, Arial, sans-serif; padding: 24px; }
.frame { background: var(--bg); border-radius: 8px; overflow: hidden;
         box-shadow: 0 10px 30px rgba(15, 23, 42, 0.22); max-width: 1360px; margin: 0 auto; }
.bar { background: #1b212b; padding: 9px 14px; display: flex; align-items: center; gap: 8px;
       border-bottom: 1px solid #262d38; }
.dot { width: 11px; height: 11px; border-radius: 50%; display: inline-block; }
.title { color: var(--dim); font-size: 12px; margin-left: 10px; letter-spacing: 0.02em; }
pre { margin: 0; padding: 18px 20px 22px; color: var(--fg); background: var(--bg);
      font-family: ui-monospace, "SF Mono", SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12.5px; line-height: 1.45; white-space: pre; overflow: visible; }
.cmd { color: var(--accent); font-weight: 600; }
.ok { color: #9ece6a; }
.bad { color: #f7768e; }
.note { color: var(--dim); }
"""


def run(command: str, *, allow_fail: bool = False) -> str:
    """Run a shell command in the repo root and return its combined output."""
    completed = subprocess.run(
        command, shell=True, cwd=ROOT, env=ENV, capture_output=True, text=True
    )
    if completed.returncode != 0 and not allow_fail:
        sys.stderr.write(completed.stdout + completed.stderr)
        raise SystemExit(f"command failed: {command}")
    return (completed.stdout + completed.stderr).rstrip("\n")


def build_demo_state() -> list[tuple[str, str]]:
    """Drive the real CLI and collect (command, output) pairs for the capture."""
    blocks: list[tuple[str, str]] = []

    run("rm -rf warehouse contracts/billing_transactions")
    run("schema-guard seed --rows 2000 --batches 10 --json")
    for dataset in (
        "billing_transactions",
        "crm_accounts",
        "web_events",
        "inventory_snapshots",
        "support_tickets",
    ):
        run(f"schema-guard register --dataset {dataset} --overwrite --json")

    blocks.append(
        (
            "schema-guard ingest --dataset billing_transactions --all",
            run("schema-guard ingest --dataset billing_transactions --all", allow_fail=True),
        )
    )
    blocks.append(
        (
            "schema-guard inspect --dataset billing_transactions --batch 9",
            run(
                "schema-guard inspect --dataset billing_transactions --batch 9",
                allow_fail=True,
            ),
        )
    )
    blocks.append(
        (
            "schema-guard quarantine summary --dataset billing_transactions",
            run("schema-guard quarantine summary --dataset billing_transactions"),
        )
    )
    blocks.append(
        (
            "schema-guard replay --dataset billing_transactions",
            run("schema-guard replay --dataset billing_transactions"),
        )
    )
    blocks.append(
        (
            "pytest --cov=src/schema_guard --cov-report=term",
            # No extra -q here: pyproject already sets it in addopts, and passing it
            # twice suppresses the "N passed" line this capture exists to show.
            _tail(run("python3 -m pytest --cov=src/schema_guard --cov-report=term"), 24),
        )
    )
    return blocks


def _tail(text: str, lines: int) -> str:
    parts = text.splitlines()
    return "\n".join(parts[-lines:])


def render_terminal_png(blocks: list[tuple[str, str]]) -> Path:
    body: list[str] = []
    plain: list[str] = []
    for command, output in blocks:
        body.append(f'<span class="cmd">$ {html.escape(command)}</span>')
        body.append(html.escape(output))
        body.append("")
        plain.append(f"$ {command}")
        plain.append(output)
        plain.append("")
    CAPTURE.parent.mkdir(parents=True, exist_ok=True)
    CAPTURE.write_text("\n".join(plain))

    rendered = "<br>".join(line or "&nbsp;" for line in "\n".join(body).split("\n"))
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>schema-guard terminal</title>
<style>{TERMINAL_CSS}</style></head>
<body>
  <div class="frame">
    <div class="bar">
      <span class="dot" style="background:#f7768e"></span>
      <span class="dot" style="background:#e0af68"></span>
      <span class="dot" style="background:#9ece6a"></span>
      <span class="title">schema-guard: a breaking batch routed to quarantine,
        then the test suite</span>
    </div>
    <pre>{rendered}</pre>
  </div>
</body></html>
"""
    tmp = SHOTS / "_terminal.html"
    tmp.write_text(document, encoding="utf-8")
    out = SHOTS / "cli_terminal.png"
    _shoot(tmp, out, width=1440, height=900, full_page=True)
    tmp.unlink(missing_ok=True)
    return out


def render_report_png() -> Path:
    run(
        "schema-guard report --dataset billing_transactions --batch 9 "
        "--out artifacts/report_batch9.html --json"
    )
    source = ROOT / "artifacts" / "report_batch9.html"
    out = SHOTS / "batch_inspection_report.png"
    _shoot(source, out, width=1440, height=900, full_page=True)
    return out


def _shoot(source: Path, out: Path, width: int, height: int, full_page: bool) -> None:
    from playwright.sync_api import sync_playwright

    out.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(args=CHROMIUM_ARGS)
        page = browser.new_page(viewport={"width": width, "height": height})
        page.goto(source.resolve().as_uri())
        page.wait_for_load_state("networkidle")
        page.screenshot(path=str(out), full_page=full_page)
        browser.close()


def main() -> int:
    SHOTS.mkdir(parents=True, exist_ok=True)
    print("driving the CLI ...", flush=True)
    blocks = build_demo_state()

    print("rendering the batch inspection report ...", flush=True)
    report = render_report_png()

    print("rendering the terminal capture ...", flush=True)
    terminal = render_terminal_png(blocks)

    print("rendering the benchmark chart ...", flush=True)
    run("python3 benchmark/plot_results.py")
    chart = SHOTS / "benchmark_throughput.png"

    for path in (report, chart, terminal):
        size = path.stat().st_size
        status = "ok" if size > 15_000 else "TOO SMALL"
        print(f"  {path.relative_to(ROOT)}  {size:,} bytes  {status}")
        if size <= 15_000:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
