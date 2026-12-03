"""Self-contained static HTML morning briefing generator (base64-embedded PNGs)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import base64
import datetime
import json
import os
from jinja2 import Template


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Morning Research Briefing — Edge of Stability &amp; Preconditioner Geometry</title>
<style>
  :root {
    --bg: #f8fafc;
    --card: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --border: #e2e8f0;
    --accent: #2563eb;
    --ok-bg: #dcfce7;
    --ok-fg: #166534;
    --warn-bg: #fef3c7;
    --warn-fg: #92400e;
    --bad-bg: #fee2e2;
    --bad-fg: #991b1b;
    --pend-bg: #f1f5f9;
    --pend-fg: #64748b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.55;
  }
  header {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    color: #f8fafc;
    padding: 28px 32px 20px;
    border-bottom: 3px solid var(--accent);
  }
  header h1 { margin: 0 0 6px; font-size: 1.75rem; letter-spacing: -0.02em; }
  header .subtitle { color: #cbd5e1; font-size: 0.95rem; margin: 0 0 16px; }
  nav {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  nav a {
    color: #e2e8f0;
    text-decoration: none;
    background: rgba(255,255,255,0.09);
    padding: 6px 13px;
    border-radius: 6px;
    font-size: 0.85rem;
    font-weight: 500;
    transition: background 0.15s;
  }
  nav a:hover { background: rgba(255,255,255,0.22); }
  main {
    max-width: 1320px;
    margin: 0 auto;
    padding: 24px 24px 64px;
  }
  section {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 24px 28px;
    margin-bottom: 24px;
    box-shadow: 0 1px 3px rgba(15,23,42,0.05);
  }
  h2 {
    margin: 0 0 14px;
    font-size: 1.35rem;
    border-bottom: 2px solid var(--border);
    padding-bottom: 8px;
    color: #0f172a;
  }
  h3 { margin: 20px 0 10px; font-size: 1.08rem; color: #1e293b; }
  p { margin: 8px 0 12px; color: #1e293b; }
  .meta-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    font-size: 0.85rem;
    color: #94a3b8;
    margin-bottom: 14px;
  }
  .badge {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
  }
  .badge-supported { background: var(--ok-bg); color: var(--ok-fg); }
  .badge-nuanced { background: var(--warn-bg); color: var(--warn-fg); }
  .badge-refuted { background: var(--bad-bg); color: var(--bad-fg); }
  .badge-pending { background: var(--pend-bg); color: var(--pend-fg); }
  table {
    width: 100%;
    border-collapse: collapse;
    margin: 14px 0 18px;
    font-size: 0.88rem;
  }
  th, td {
    text-align: left;
    padding: 9px 11px;
    border-bottom: 1px solid var(--border);
    vertical-align: top;
  }
  th {
    background: #f1f5f9;
    font-weight: 600;
    color: #334155;
    white-space: nowrap;
  }
  tr:hover td { background: #f8fafc; }
  .fig-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(520px, 1fr));
    gap: 18px;
    margin: 16px 0;
  }
  .fig-card {
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
    background: #ffffff;
  }
  .fig-card img {
    width: 100%;
    height: auto;
    display: block;
    border-radius: 4px;
  }
  .fig-caption {
    margin-top: 8px;
    font-size: 0.84rem;
    color: var(--muted);
  }
  .callout {
    background: #eff6ff;
    border-left: 4px solid var(--accent);
    padding: 12px 16px;
    border-radius: 0 6px 6px 0;
    margin: 12px 0 16px;
    font-size: 0.93rem;
  }
  .palette-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin: 10px 0 14px;
    font-size: 0.82rem;
  }
  .swatch {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 8px;
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 5px;
  }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
  code {
    background: #f1f5f9;
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 0.85em;
  }
  .empty-state {
    color: var(--muted);
    font-style: italic;
    padding: 14px;
    background: #f8fafc;
    border: 1px dashed #cbd5e1;
    border-radius: 6px;
  }
</style>
</head>
<body>
<header>
  <h1>Edge of Stability &amp; Preconditioner Geometry Beyond SGD/Adam</h1>
  <div class="subtitle">Autonomous Overnight Research Sprint — Full-Batch Deterministic Experiments on NVIDIA H100</div>
  <div class="meta-bar">
    <span>Generated: {{ generated_at }}</span>
    <span>Completed Branches: {{ completed_branches | length }} / 4</span>
    <span>Total Wall Time: {{ "%.1f"|format(total_wall_minutes) }} min</span>
  </div>
  <nav>
    <a href="#executive-summary">1. Executive Summary</a>
    <a href="#branch-1">2.1 Max-Cut Paradox</a>
    <a href="#branch-2">2.2 River Valley &amp; Deep Linear</a>
    <a href="#branch-3">2.3 Shampoo &beta;2 &amp; Central Flow</a>
    <a href="#branch-4">2.4 Real Landscapes</a>
    <a href="#synthesis">3. Cross-Tier Synthesis</a>
    <a href="#health">4. Health &amp; Anomalies</a>
  </nav>
</header>
<main>
  <section id="executive-summary">
    <h2>1. Executive Summary &amp; Hypothesis Scorecard</h2>
    <div class="palette-strip">
      <span class="swatch"><span class="dot" style="background:#475569"></span>GD</span>
      <span class="swatch"><span class="dot" style="background:#ea580c"></span>SignGD</span>
      <span class="swatch"><span class="dot" style="background:#2563eb"></span>RMSProp</span>
      <span class="swatch"><span class="dot" style="background:#dc2626"></span>Muon (Exact SVD)</span>
      <span class="swatch"><span class="dot" style="background:#0d9488"></span>Shampoo-1S</span>
      <span class="swatch"><span class="dot" style="background:#7c3aed"></span>Shampoo-2S</span>
      <span class="swatch"><span class="dot" style="background:#16a34a"></span>SOAP</span>
      <span class="swatch"><span class="dot" style="background:#db2777"></span>Hyperball</span>
    </div>
    {% if executive_summary %}
    <div class="callout">{{ executive_summary }}</div>
    {% endif %}
    <table>
      <thead>
        <tr>
          <th>Hypothesis</th>
          <th>Branch</th>
          <th>Verdict</th>
          <th>Quantitative Evidence</th>
        </tr>
      </thead>
      <tbody>
        {% for row in scorecard %}
        <tr>
          <td><strong>{{ row.hypothesis }}</strong></td>
          <td><code>{{ row.branch }}</code></td>
          <td><span class="badge badge-{{ row.verdict_class }}">{{ row.verdict }}</span></td>
          <td>{{ row.evidence }}</td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
  </section>

  {% for b in branches %}
  <section id="{{ b.anchor }}">
    <h2>{{ b.title }} <span class="badge badge-{{ b.status_class }}">{{ b.status_label }}</span></h2>
    {% if b.completed %}
      <div class="callout">{{ b.interpretation }}</div>
      {% if b.figures %}
      <div class="fig-grid">
        {% for fig in b.figures %}
        <div class="fig-card">
          <img src="data:image/png;base64,{{ fig.b64 }}" alt="{{ fig.title }}" />
          <div class="fig-caption"><strong>{{ fig.title }}</strong> — {{ fig.caption }}</div>
        </div>
        {% endfor %}
      </div>
      {% endif %}
      {% for tbl in b.tables %}
      <h3>{{ tbl.title }}</h3>
      <table>
        <thead>
          <tr>{% for col in tbl.columns %}<th>{{ col }}</th>{% endfor %}</tr>
        </thead>
        <tbody>
          {% for r in tbl.rows %}
          <tr>{% for cell in r %}<td>{{ cell }}</td>{% endfor %}</tr>
          {% endfor %}
        </tbody>
      </table>
      {% endfor %}
    {% else %}
      <div class="empty-state">Branch <code>{{ b.branch_name }}</code> has not completed yet. This report updates incrementally as each branch finishes.</div>
    {% endif %}
  </section>
  {% endfor %}

  <section id="synthesis">
    <h2>3. Cross-Tier Synthesis</h2>
    {% if synthesis_paragraphs %}
      {% for p in synthesis_paragraphs %}<p>{{ p }}</p>{% endfor %}
    {% else %}
      <div class="empty-state">Cross-tier synthesis will populate as branches complete.</div>
    {% endif %}
    {% if synthesis_table %}
    <h3>{{ synthesis_table.title }}</h3>
    <table>
      <thead>
        <tr>{% for col in synthesis_table.columns %}<th>{{ col }}</th>{% endfor %}</tr>
      </thead>
      <tbody>
        {% for r in synthesis_table.rows %}
        <tr>{% for cell in r %}<td>{{ cell }}</td>{% endfor %}</tr>
        {% endfor %}
      </tbody>
    </table>
    {% endif %}
  </section>

  <section id="health">
    <h2>4. Run Health, Stretch Goals &amp; Anomalies Log</h2>
    <h3>Wall-Clock Budget &amp; Stretch Goal Accounting</h3>
    <table>
      <thead>
        <tr>
          <th>Branch / Phase</th>
          <th>Status</th>
          <th>Wall Time (min)</th>
          <th>Notes / Stretch Goals</th>
        </tr>
      </thead>
      <tbody>
        {% for h in health_rows %}
        <tr>
          <td><code>{{ h.name }}</code></td>
          <td><span class="badge badge-{{ h.status_class }}">{{ h.status }}</span></td>
          <td>{{ "%.2f"|format(h.wall_min) }}</td>
          <td>{{ h.notes }}</td>
        </tr>
        {% endfor %}
      </tbody>
    </table>

    <h3>Anomalies &amp; Diverged / Stiff Runs ({{ anomalies | length }})</h3>
    {% if anomalies %}
    <table>
      <thead>
        <tr>
          <th>Branch</th>
          <th>Context</th>
          <th>Step / Time</th>
          <th>Diagnostic</th>
        </tr>
      </thead>
      <tbody>
        {% for a in anomalies %}
        <tr>
          <td><code>{{ a.branch }}</code></td>
          <td>{{ a.context }}</td>
          <td>{{ a.step }}</td>
          <td>{{ a.detail }}</td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
    {% else %}
    <p>No anomalies or silent failures logged so far.</p>
    {% endif %}

    {% if followups %}
    <h3>Top 3 Recommended Follow-Up Experiments</h3>
    <ol>
      {% for f in followups %}
      <li><strong>{{ f.title }}:</strong> {{ f.detail }}</li>
      {% endfor %}
    </ol>
    {% endif %}
  </section>
</main>
</body>
</html>
"""


def encode_png_base64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def render_report(
    manifest: Dict[str, Any],
    output_path: str = "reports/index.html",
) -> str:
    """Render self-contained HTML briefing from structured manifest dict."""
    # Encode any figure paths into base64
    branches_ctx = []
    for b in manifest.get("branches", []):
        b_copy = dict(b)
        figs = []
        for fig in b.get("figures", []):
            if "b64" in fig:
                figs.append(fig)
            elif "path" in fig and os.path.exists(fig["path"]):
                figs.append(
                    {
                        "title": fig["title"],
                        "caption": fig.get("caption", ""),
                        "b64": encode_png_base64(fig["path"]),
                    }
                )
        b_copy["figures"] = figs
        branches_ctx.append(b_copy)

    template = Template(HTML_TEMPLATE)
    html = template.render(
        generated_at=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S %Z"),
        completed_branches=[b["branch_name"] for b in branches_ctx if b.get("completed")],
        total_wall_minutes=manifest.get("total_wall_minutes", 0.0),
        executive_summary=manifest.get("executive_summary", ""),
        scorecard=manifest.get("scorecard", []),
        branches=branches_ctx,
        synthesis_paragraphs=manifest.get("synthesis_paragraphs", []),
        synthesis_table=manifest.get("synthesis_table"),
        health_rows=manifest.get("health_rows", []),
        anomalies=manifest.get("anomalies", []),
        followups=manifest.get("followups", []),
    )
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    return output_path
