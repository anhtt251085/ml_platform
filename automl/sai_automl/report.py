# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""model_card.md and report.html of a study (no external assets, no telemetry)."""

from __future__ import annotations

import html
import json


def _fmt(v):
    return "" if v is None else f"{v:.4g}"


def write(study, test: dict | None = None):
    d = study.dir
    st = study.status()
    lb = study.leaderboard()
    man = json.loads((d / "selection_manifest.json").read_text()) if (d / "selection_manifest.json").exists() else None
    env = json.loads((d / "environment.json").read_text())
    dm = json.loads((d / "dataset_manifest.json").read_text())
    sp = json.loads((d / "splits.json").read_text())
    p = study.primary
    lines = [f"# Model card: {study.cfg['study']}", "",
             f"- Task: {study.cfg['task']}; primary metric: {p} ({'lower' if study.lower_better else 'higher'} is better)",
             f"- Data: {dm['rows']} rows" + (f", {dm['entities']} entities" if dm.get("entities") else "") +
             f"; sha256 {dm['source']['sha256'][:16]}…",
             f"- Split: {sp['scheme']} development folds, {sp['test_scheme']} test ({sp['n_test']} test / {sp['n_dev']} "
             f"development examples); split hash {sp['hash'][:16]}…",
             f"- Engine {env['engine']}, Python {env['python']}, git {str(env['git'].get('commit'))[:10]}"
             + (" (dirty)" if env['git'].get('dirty') else ""), ""]
    if man:
        lines += ["## Selected model", f"- Trial {man['trial']}: **{man['candidate']}** `{json.dumps(man['config'])}`",
                  f"- Development {p}: {man['dev_primary']:.4g} ± {man['dev_primary_std']:.3g} over seeds {man['seeds']}",
                  f"- SAI deployment path: {man['deploy'].get('sai') or 'none yet (ongoing)'}", ""]
    if test:
        lines += ["## Sealed test (opened once)", f"- {p}: {test['primary']}", f"- Generalization gap: {test['generalization_gap']}",
                  f"- Worst group {p}: {test['worst_group']}",
                  f"- Group bootstrap: {json.dumps(test['bootstrap_by_group'])}", ""]
    lines += ["## Limitations", "- Results hold for the declared split scenario only; no claim of transfer to other "
              "machines, operating conditions or domains beyond it.",
              "- Quality findings: " + ("; ".join(f"{q['check']}: {q['detail']}" for q in dm["quality"]) or "none"), ""]
    (d / "model_card.md").write_text("\n".join(lines))
    rows = "".join(f"<tr><td>{r['rank']}</td><td>{r['trial']}</td><td>{html.escape(r['candidate'])}</td><td>{r['primary']:.4g} ± {r['primary_std']:.2g}</td>"
                   f"<td>{_fmt(r['worst_group'])}</td><td>{'yes' if r['feasible'] else 'no'}</td>"
                   f"<td>{html.escape(str(r['deploy'].get('sai') or '-'))}</td><td><code>{html.escape(json.dumps(r['config']))}</code></td></tr>" for r in lb)
    skipped = "".join(f"<li>{html.escape(s['candidate'])}: {html.escape(str(s['reason']))}</li>" for s in st["skipped"])
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(study.cfg['study'])}</title>
<style>body{{font:14px system-ui;margin:24px;max-width:1100px}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:4px 8px}}</style></head>
<body><h1>{html.escape(study.cfg['study'])}</h1><pre>{html.escape(chr(10).join(lines))}</pre>
<h2>Leaderboard (development, {html.escape(p)})</h2><table><tr><th>#</th><th>trial</th><th>candidate</th><th>{html.escape(p)}</th><th>worst group</th><th>feasible</th><th>SAI</th><th>config</th></tr>{rows}</table>
<h2>Skipped candidates</h2><ul>{skipped or '<li>none</li>'}</ul><h2>Trials</h2><pre>{html.escape(json.dumps(st['trials']))}</pre></body></html>"""
    (d / "report.html").write_text(doc)
