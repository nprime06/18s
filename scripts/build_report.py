#!/usr/bin/env python3
"""Compile self-contained reports/index.html from branch summary JSONs and figures."""

from __future__ import annotations

import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.report import render_report


BRANCH_META = [
    ("branch1", "exp/maxcut-paradox", "2.1 Branch 1: The Max-Cut Paradox (Tier 1 Exact Quadratics)", "branch-1"),
    ("branch2", "exp/river-valley-bias", "2.2 Branch 2: River Valleys & Deep Linear Matrix Factorization", "branch-2"),
    ("branch3", "exp/shampoo-beta2-sweep", "2.3 Branch 3: The β2 → 0 Bridge & One-Sided Shampoo Central Flow", "branch-3"),
    ("branch4", "exp/real-landscapes", "2.4 Branch 4: Real Neural Network Landscapes (CIFAR-10 & Tiny Transformer)", "branch-4"),
]


def _verdict_class(v: str) -> str:
    vl = v.lower()
    if "support" in vl:
        return "supported"
    if "refut" in vl:
        return "refuted"
    if "nuanc" in vl or "partial" in vl:
        return "nuanced"
    return "pending"


def main() -> None:
    reports_dir = os.path.join(REPO_ROOT, "reports")
    os.makedirs(reports_dir, exist_ok=True)

    branches = []
    scorecard = []
    health_rows = []
    anomalies = []
    total_wall_min = 0.0
    loaded_data = {}

    for key, branch_name, title, anchor in BRANCH_META:
        summary_path = os.path.join(reports_dir, f"{key}_summary.json")
        if os.path.exists(summary_path):
            with open(summary_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            loaded_data[key] = data
            wall_min = float(data.get("wall_minutes", 0.0))
            total_wall_min += wall_min
            figs = []
            for fig in data.get("figures", []):
                p = fig["path"]
                if not os.path.isabs(p):
                    p = os.path.join(REPO_ROOT, p)
                figs.append({"title": fig["title"], "caption": fig.get("caption", ""), "path": p})
            branches.append(
                {
                    "branch_name": branch_name,
                    "title": title,
                    "anchor": anchor,
                    "completed": True,
                    "status_class": "supported",
                    "status_label": "Completed",
                    "interpretation": data.get("interpretation", ""),
                    "figures": figs,
                    "tables": data.get("tables", []),
                }
            )
            sc = data.get("scorecard_row")
            if sc:
                scorecard.append(
                    {
                        "hypothesis": sc["hypothesis"],
                        "branch": branch_name,
                        "verdict": sc["verdict"],
                        "verdict_class": _verdict_class(sc["verdict"]),
                        "evidence": sc["evidence"],
                    }
                )
            health_rows.append(
                {
                    "name": branch_name,
                    "status": "Completed",
                    "status_class": "supported",
                    "wall_min": wall_min,
                    "notes": data.get("health_notes", ""),
                }
            )
            for a in data.get("anomalies", []):
                anomalies.append(
                    {
                        "branch": branch_name,
                        "context": a.get("context", ""),
                        "step": a.get("step", ""),
                        "detail": a.get("detail", ""),
                    }
                )
        else:
            branches.append(
                {
                    "branch_name": branch_name,
                    "title": title,
                    "anchor": anchor,
                    "completed": False,
                    "status_class": "pending",
                    "status_label": "Pending",
                    "interpretation": "",
                    "figures": [],
                    "tables": [],
                }
            )
            scorecard.append(
                {
                    "hypothesis": title.split(": ", 1)[-1],
                    "branch": branch_name,
                    "verdict": "Pending",
                    "verdict_class": "pending",
                    "evidence": "Experiment not yet executed.",
                }
            )
            health_rows.append(
                {
                    "name": branch_name,
                    "status": "Pending",
                    "status_class": "pending",
                    "wall_min": 0.0,
                    "notes": "Scheduled.",
                }
            )

    # Optional synthesis override file
    synth_path = os.path.join(reports_dir, "synthesis.json")
    executive_summary = ""
    executive_bullets = []
    synthesis_cards = []
    synthesis_paragraphs = []
    synthesis_table = None
    followups = []
    branch_stories = {}
    if os.path.exists(synth_path):
        with open(synth_path, "r", encoding="utf-8") as f:
            sdata = json.load(f)
        executive_summary = sdata.get("executive_summary", "")
        executive_bullets = sdata.get("executive_bullets", [])
        synthesis_cards = sdata.get("synthesis_cards", [])
        synthesis_paragraphs = sdata.get("synthesis_paragraphs", [])
        synthesis_table = sdata.get("synthesis_table")
        followups = sdata.get("followups", [])
        branch_stories = sdata.get("branch_stories", {})
    elif loaded_data:
        executive_summary = (
            f"Incremental briefing: {len(loaded_data)} of 4 research branches completed "
            f"({total_wall_min:.1f} min compute). Full cross-tier synthesis will finalize once all branches complete."
        )

    for (key, _, _, _), b in zip(BRANCH_META, branches):
        if key in branch_stories:
            b["story"] = branch_stories[key]

    manifest = {
        "total_wall_minutes": total_wall_min,
        "executive_summary": executive_summary,
        "executive_bullets": executive_bullets,
        "scorecard": scorecard,
        "branches": branches,
        "synthesis_cards": synthesis_cards,
        "synthesis_paragraphs": synthesis_paragraphs,
        "synthesis_table": synthesis_table,
        "health_rows": health_rows,
        "anomalies": anomalies,
        "followups": followups,
    }

    out_path = os.path.join(reports_dir, "index.html")
    render_report(manifest, output_path=out_path)
    print(f"Rendered {out_path} ({os.path.getsize(out_path) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
