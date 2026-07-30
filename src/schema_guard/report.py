"""Self contained HTML batch inspection report, rendered with jinja2.

One file, no external CSS or JS, so it can be attached to a ticket or opened from an S3
bucket without a server. The report answers the three questions someone asks when a load
is held: what changed, what did the policy do about it, and how many rows are sitting in
quarantine because of it.
"""

from __future__ import annotations

import html
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from jinja2 import Environment, select_autoescape

from .classifier import BLOCK, EVOLVE
from .contracts import Contract
from .pipeline import IngestResult

ACCENT = "#1a56db"

TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Batch inspection: {{ result.batch_id }}</title>
<style>
  :root {
    --accent: {{ accent }};
    --ink: #111827;
    --muted: #5b6470;
    --line: #e4e7eb;
    --block: #b42318;
    --evolve: #0b6b3a;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 32px 40px 48px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial,
                 sans-serif;
    color: var(--ink); background: #ffffff; font-size: 14px; line-height: 1.5;
  }
  header { border-bottom: 3px solid var(--accent); padding-bottom: 16px; margin-bottom: 24px; }
  h1 { font-size: 22px; margin: 0 0 4px; letter-spacing: -0.01em; }
  h2 { font-size: 15px; margin: 28px 0 10px; text-transform: uppercase;
       letter-spacing: 0.06em; color: var(--muted); }
  .sub { color: var(--muted); font-size: 13px; }
  .verdict {
    display: inline-block; padding: 3px 10px; border-radius: 3px; font-weight: 600;
    font-size: 12px; letter-spacing: 0.04em; text-transform: uppercase; margin-left: 8px;
    color: #fff; background: var(--evolve);
  }
  .verdict.blocked { background: var(--block); }
  .tiles { display: flex; gap: 12px; flex-wrap: wrap; margin-top: 18px; }
  .tile { border: 1px solid var(--line); border-radius: 6px; padding: 12px 16px;
          min-width: 148px; }
  .tile .label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em;
                 color: var(--muted); }
  .tile .value { font-size: 22px; font-weight: 650; margin-top: 3px;
                 font-variant-numeric: tabular-nums; }
  .tile.alert .value { color: var(--block); }
  table { border-collapse: collapse; width: 100%; margin-top: 6px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--line);
           vertical-align: top; }
  th { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em;
       color: var(--muted); border-bottom: 2px solid var(--line); white-space: nowrap; }
  td.num { text-align: right; font-variant-numeric: tabular-nums; }
  code, .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
                font-size: 12.5px; }
  .kind { font-weight: 600; }
  .act { display: inline-block; padding: 1px 7px; border-radius: 3px; font-size: 11px;
         font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; color: #fff; }
  .act.block { background: var(--block); }
  .act.evolve { background: var(--evolve); }
  .act.accept { background: var(--muted); }
  .reason { color: var(--muted); font-size: 12.5px; }
  .callout { border-left: 3px solid var(--accent); background: #f6f8fd; padding: 12px 16px;
             margin-top: 8px; border-radius: 0 4px 4px 0; }
  footer { margin-top: 36px; padding-top: 14px; border-top: 1px solid var(--line);
           color: var(--muted); font-size: 12px; }
  .bar { height: 8px; border-radius: 4px; background: var(--line); overflow: hidden;
         min-width: 90px; }
  .bar span { display: block; height: 100%; background: var(--accent); }
</style>
</head>
<body>
<header>
  <h1>Batch inspection: <span class="mono">{{ result.batch_id }}</span>
    <span class="verdict {{ 'blocked' if result.status == 'blocked' else '' }}">
      {{ result.status }}</span></h1>
  <div class="sub">
    dataset <strong>{{ result.dataset }}</strong> &middot;
    contract v{{ result.contract_version_in }}
    {%- if result.contract_version_out != result.contract_version_in %}
      &rarr; v{{ result.contract_version_out }}{% endif %} &middot;
    policy default {{ contract.default_compatibility }} &middot;
    generated {{ generated_at }}
  </div>
</header>

<div class="tiles">
  <div class="tile"><div class="label">Rows in batch</div>
    <div class="value">{{ "{:,}".format(result.rows_in) }}</div></div>
  <div class="tile"><div class="label">Rows landed</div>
    <div class="value">{{ "{:,}".format(result.rows_landed) }}</div></div>
  <div class="tile {{ 'alert' if result.rows_quarantined else '' }}">
    <div class="label">Rows quarantined</div>
    <div class="value">{{ "{:,}".format(result.rows_quarantined) }}</div></div>
  <div class="tile"><div class="label">Contract checks</div>
    <div class="value">{{ "%.1f"|format(result.check_overhead_pct) }}%</div></div>
  <div class="tile"><div class="label">Ingest time</div>
    <div class="value">{{ "%.0f"|format(result.total_ms) }} ms</div></div>
</div>

{% if blocking %}
<div class="callout">
  <strong>This batch did not land.</strong>
  {{ blocking|length }} classified change{{ 's' if blocking|length != 1 }} resolved to
  <em>block</em> under the compatibility policy, so all
  {{ "{:,}".format(result.rows_in) }} rows were written to the quarantine lane with
  scope <code>batch</code>. The contract was left at v{{ result.contract_version_in }}.
  Amend the contract and run <code>schema-guard replay --dataset
  {{ result.dataset }}</code> to re-drive them.
</div>
{% endif %}

<h2>Contract diff</h2>
{% if changes %}
<table>
  <thead><tr>
    <th>Change</th><th>Column</th><th>Contract type</th><th>Observed type</th>
    <th>Policy</th><th>Action</th><th>Why</th>
  </tr></thead>
  <tbody>
  {% for c in changes %}
    <tr>
      <td class="kind">{{ c.kind }}</td>
      <td class="mono">{{ c.column }}</td>
      <td class="mono">{{ c.previous_type or "&mdash;"|safe }}</td>
      <td class="mono">{{ c.observed_type or "&mdash;"|safe }}</td>
      <td>{{ c.policy }}</td>
      <td><span class="act {{ c.action }}">{{ c.action }}</span></td>
      <td class="reason">{{ c.reason }}</td>
    </tr>
  {% endfor %}
  </tbody>
</table>
{% else %}
<p class="sub">No schema differences. The batch matched contract
  v{{ result.contract_version_in }} exactly.</p>
{% endif %}

{% if drift_rows %}
<h2>Semantic drift statistics</h2>
<table>
  <thead><tr>
    <th>Column</th><th>Unit in contract</th><th class="num">PSI</th>
    <th class="num">KS statistic</th><th class="num">KS p value</th>
    <th class="num">Reference median</th><th class="num">Batch median</th>
    <th class="num">Ratio</th>
  </tr></thead>
  <tbody>
  {% for d in drift_rows %}
    <tr>
      <td class="mono">{{ d.column }}</td>
      <td>{{ d.unit or "not declared" }}</td>
      <td class="num">{{ "%.3f"|format(d.psi) }}</td>
      <td class="num">{{ "%.3f"|format(d.ks_statistic) }}</td>
      <td class="num">{{ d.ks_pvalue }}</td>
      <td class="num">{{ "%.2f"|format(d.reference_median) }}</td>
      <td class="num">{{ "%.2f"|format(d.current_median) }}</td>
      <td class="num">{{ "%.1f"|format(d.median_ratio) }}x</td>
    </tr>
  {% endfor %}
  </tbody>
</table>
<p class="sub">Flagged when PSI reaches {{ psi_threshold }} and the two sample
  Kolmogorov Smirnov p value falls below {{ ks_pvalue }}. Both conditions are required:
  KS alone reports significance for trivial differences once the sample is large.</p>
{% endif %}

<h2>Quarantine queue for {{ result.dataset }}</h2>
{% if quarantine %}
<table>
  <thead><tr><th>Rule</th><th>Scope</th><th>Status</th><th class="num">Rows</th>
    <th>Share</th></tr></thead>
  <tbody>
  {% for q in quarantine %}
    <tr>
      <td class="mono">{{ q.rule }}</td>
      <td>{{ q.scope }}</td>
      <td>{{ q.status }}</td>
      <td class="num">{{ "{:,}".format(q.rows) }}</td>
      <td><div class="bar"><span style="width: {{ q.share }}%"></span></div></td>
    </tr>
  {% endfor %}
  </tbody>
</table>
{% else %}
<p class="sub">Quarantine is empty for this dataset.</p>
{% endif %}

<h2>Batch history</h2>
{% if history %}
<table>
  <thead><tr><th>Batch</th><th>Status</th><th class="num">Rows in</th>
    <th class="num">Landed</th><th class="num">Quarantined</th><th>Contract</th>
    <th class="num">Total ms</th><th class="num">Checks ms</th></tr></thead>
  <tbody>
  {% for h in history %}
    <tr>
      <td class="mono">{{ h.batch_id }}</td>
      <td>{% if h.status == 'blocked' %}<span class="act block">blocked</span>
          {% else %}<span class="act evolve">landed</span>{% endif %}</td>
      <td class="num">{{ "{:,}".format(h.rows_in) }}</td>
      <td class="num">{{ "{:,}".format(h.rows_landed) }}</td>
      <td class="num">{{ "{:,}".format(h.rows_quarantined) }}</td>
      <td>v{{ h.contract_version_in }}{% if h.contract_version_out !=
        h.contract_version_in %} &rarr; v{{ h.contract_version_out }}{% endif %}</td>
      <td class="num">{{ "%.0f"|format(h.total_ms) }}</td>
      <td class="num">{{ "%.0f"|format(h.check_ms) }}</td>
    </tr>
  {% endfor %}
  </tbody>
</table>
{% endif %}

<footer>
  Generated by schema_guard. Local runtime is DuckDB and pandas; no cloud account is
  contacted. Contract registry: {{ contract_dir }}.
</footer>
</body>
</html>
"""


def _env() -> Environment:
    env = Environment(autoescape=select_autoescape(["html"]))
    return env


def render_report(
    result: IngestResult,
    contract: Contract,
    quarantine_breakdown: pd.DataFrame,
    history: pd.DataFrame,
    psi_threshold: float,
    ks_pvalue: float,
    contract_dir: str,
) -> str:
    """Render the batch inspection report to an HTML string."""
    changes = [c.to_dict() for c in result.classification.changes]
    blocking = [c for c in changes if c["action"] == BLOCK]

    drift_rows = []
    for change in changes:
        drift = change.get("drift")
        if not drift:
            continue
        detail = drift.get("detail", {})
        drift_rows.append(
            {
                "column": drift["column"],
                "unit": change.get("detail", {}).get("unit", ""),
                "psi": drift["psi"] or 0.0,
                "ks_statistic": drift["ks_statistic"] or 0.0,
                "ks_pvalue": f"{drift['ks_pvalue']:.2e}" if drift["ks_pvalue"] is not None else "",
                "reference_median": detail.get("reference_median", 0.0),
                "current_median": detail.get("current_median", 0.0),
                "median_ratio": detail.get("median_ratio", 0.0),
            }
        )

    quarantine = []
    if not quarantine_breakdown.empty:
        total = float(quarantine_breakdown["rows"].sum()) or 1.0
        for row in quarantine_breakdown.to_dict(orient="records"):
            quarantine.append(
                {
                    "rule": row["rule"],
                    "scope": row["scope"],
                    "status": row["status"],
                    "rows": int(row["rows"]),
                    "share": round(100.0 * int(row["rows"]) / total, 1),
                }
            )

    template = _env().from_string(TEMPLATE)
    return template.render(
        result=result,
        contract=contract,
        changes=changes,
        blocking=blocking,
        drift_rows=drift_rows,
        quarantine=quarantine,
        history=history.to_dict(orient="records") if not history.empty else [],
        accent=ACCENT,
        psi_threshold=psi_threshold,
        ks_pvalue=ks_pvalue,
        contract_dir=html.escape(contract_dir),
        generated_at=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        EVOLVE=EVOLVE,
    )


def write_report(path: Path, content: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path
