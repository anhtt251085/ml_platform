# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Assistive advisor (roadmap L3): proposes search settings before a study and explains results after it.

The advisor is *assistive*, never autonomous (spec: no autonomous agent in P0):
- it sees a brief made of meta-features only: task, data kind and size, channel / window counts, class count and
  imbalance, the names of quality checks that fired, the candidates that can run, and the current search settings.
  Never rows, labels, column names, file paths, or anything from the sealed test set;
- its proposal may change only `models`, `search.{max_trials, sampler, scheduler, front_end, warm_start}` and
  `selection.{shortlist, ensemble, distill}`; the split, the metric, the data and the test protocol are out of reach;
- every proposal goes through the normal config validation; an invalid or out-of-scope proposal is rejected with
  its reasons and the study runs with the user's configuration;
- the proposal, what was accepted and what was rejected are recorded in the study (advisor.json).

Advisors: "heuristic" (built in, rule-based, offline), or any object with propose(brief) / explain(summary).
LLMAdvisor wraps any text-completion callable (any provider); anthropic_complete() is an optional Claude one.
Hosts choose whether an LLM may see the brief; nothing is sent anywhere unless a host registers such an advisor."""

from __future__ import annotations

import copy
import json
import re

ALLOWED = {"models": None, "search": {"max_trials", "sampler", "scheduler", "front_end", "warm_start"},
           "selection": {"shortlist", "ensemble", "distill"}}
_REG: dict = {}


def register(name: str, advisor):
    _REG[name] = advisor


def get(name: str):
    if name not in _REG:
        raise KeyError(f"advisor {name!r} is not registered (registered: {', '.join(sorted(_REG))})")
    return _REG[name]


def brief(cfg: dict, manifest: dict, windows_shape=None, runnable: list | None = None,
          class_counts: list | None = None) -> dict:
    sch = manifest.get("schema") or {}
    counts = {i: n for i, n in enumerate(class_counts or []) if n}
    imb = (max(counts.values()) / max(1, min(counts.values()))) if counts else None
    return {"task": cfg["task"], "kind": sch.get("kind"), "rows": manifest.get("rows"),
            "features": len(sch.get("features") or []), "classes": len(sch.get("classes") or []),
            "imbalance_ratio": imb, "groups": manifest.get("entities"),
            "channels": int(windows_shape[1]) if windows_shape is not None else None,
            "window": int(windows_shape[-1]) if windows_shape is not None else (cfg["data"].get("window")),
            "quality_checks": sorted({q["check"] for q in manifest.get("quality") or []}),
            "runnable_models": runnable or [], "primary_metric": cfg["protocol"]["primary_metric"],
            "current": {"models": cfg["models"],
                        "search": {k: cfg["search"].get(k) for k in ALLOWED["search"]},
                        "selection": {k: cfg["selection"].get(k) for k in ALLOWED["selection"]}}}


def apply(cfg: dict, proposal: dict, runnable: list) -> tuple[dict, dict]:
    """Merge the allowed part of a proposal into a copy of cfg and validate it. Returns (cfg, record)."""
    from . import config as C
    acc, rej = {}, []
    new = copy.deepcopy(cfg)
    if not isinstance(proposal, dict):
        return cfg, {"accepted": {}, "rejected": ["the proposal is not a mapping"], "notes": []}
    notes = proposal.get("notes") or []
    proposal = {**proposal, "notes": [str(n)[:500] for n in notes][:20] if isinstance(notes, list) else [str(notes)[:500]]}
    changes = proposal.get("changes") or {}
    if not isinstance(changes, dict):
        return cfg, {"accepted": {}, "rejected": ["changes: expected a mapping"], "notes": proposal["notes"]}
    for k, v in changes.items():
        if k not in ALLOWED:
            rej.append(f"{k}: outside what an advisor may change")
            continue
        if k == "models":
            if v != "auto" and (not isinstance(v, list) or not v or any(m not in runnable for m in v)):
                rej.append("models: must be 'auto' or a non-empty list of runnable candidates")
                continue
            new["models"] = acc["models"] = v
            continue
        if not isinstance(v, dict):
            rej.append(f"{k}: expected a mapping")
            continue
        for kk, vv in v.items():
            if not isinstance(new.get(k), dict):
                new[k] = {}
            if kk not in ALLOWED[k]:
                rej.append(f"{k}.{kk}: outside what an advisor may change")
                continue
            new[k][kk] = vv
            acc[f"{k}.{kk}"] = vv
    try:
        new = C.validate(new)
    except C.ConfigError as e:
        return cfg, {"accepted": {}, "rejected": rej + [f"invalid: {p}" for p in e.problems],
                     "notes": proposal.get("notes") or []}
    return new, {"accepted": acc, "rejected": rej, "notes": proposal.get("notes") or []}


class HeuristicAdvisor:
    """Offline rules of thumb (documented, deterministic)."""
    name = "heuristic"

    def propose(self, b: dict) -> dict:
        ch, notes = {}, []
        cur = b["current"]
        seq = (b.get("kind") or "").startswith("sequence")
        if seq and (b.get("window") or 0) >= 512 and not (cur["search"].get("front_end") or {}).get("decimate"):
            ch.setdefault("search", {})["front_end"] = {"decimate": [1, 2, 4]}
            notes.append(f"windows of {b['window']} samples: also try decimating by 2 and 4 (smaller models, "
                         "lower latency, often no accuracy loss on slow dynamics)")
        if (b.get("rows") or 0) < 600 and b["task"] in ("tabular_classification", "tabular_regression",
                                                         "sequence_classification", "sequence_regression"):
            if not cur["selection"].get("ensemble"):
                ch.setdefault("selection", {})["ensemble"] = True
                notes.append(f"only {b['rows']} rows: a small ensemble usually reduces variance more than tuning")
        if cur["search"].get("sampler") == "random" and (cur["search"].get("max_trials") or 0) >= 30:
            ch.setdefault("search", {})["sampler"] = "tpe"
            notes.append("30+ trials: model-based search (TPE) after the random start-up trials")
        if seq and cur["search"].get("scheduler") in (None, "none") and (cur["search"].get("max_trials") or 0) >= 20:
            ch.setdefault("search", {})["scheduler"] = "asha"
            notes.append("20+ deep trials: stop poor ones early (ASHA)")
        if b.get("imbalance_ratio") and b["imbalance_ratio"] > 5:
            notes.append(f"classes are imbalanced (ratio {b['imbalance_ratio']:.1f}); the primary metric "
                         f"{b['primary_metric']} is kept (an advisor never changes it) - check it weighs classes")
        if "constant_channel" in b.get("quality_checks", []):
            notes.append("a constant channel was found: it adds cost on the MCU and no information")
        return {"changes": ch, "notes": notes, "rationale": "rule-based heuristics (sai_automl.advisor)"}

    def explain(self, s: dict) -> str:
        lb = s.get("leaderboard") or []
        if not lb:
            return "No completed trial yet."
        best = lb[0]
        lines = [f"Best on development data: {best['candidate']} ({s['primary_metric']} {best['primary']:.4g} "
                 f"± {best.get('primary_std') or 0:.2g}, {best.get('metric_basis') or 'float'})."]
        if len(lb) > 1:
            gap = abs(lb[1]["primary"] - best["primary"])
            close = gap <= max(best.get("primary_std") or 0, 1e-12)
            lines.append(f"Runner-up {lb[1]['candidate']} is {gap:.3g} behind"
                         + (" - within one standard deviation, so the ranking between them is not settled." if close
                            else "."))
        infeas = [r for r in lb if not r.get("feasible", True)]
        if infeas:
            lines.append(f"{len(infeas)} leaderboard model(s) break the resource limits ({infeas[0]['violations'][0]}).")
        if best.get("worst_group") is not None and best["worst_group"] != best["primary"]:
            lines.append(f"Worst group scores {best['worst_group']:.4g}: check that machine / recording first.")
        sk = s.get("skipped") or []
        if sk:
            lines.append(f"{len(sk)} candidate(s) were skipped, e.g. {sk[0]['candidate']}: {sk[0]['reason']}.")
        return " ".join(lines)


register("heuristic", HeuristicAdvisor())

PROMPT = """You advise an AutoML engine. Below is a brief about a study (meta-features only, no data).
Propose changes that should help, as JSON with keys "changes", "notes" (list of short strings) and "rationale".
"changes" may only contain: "models" ("auto" or a list chosen from runnable_models), "search" with any of
max_trials, sampler (random|tpe|evolution), scheduler (none|median|asha|freeze_thaw), front_end ({window:[..],
decimate:[..]}), warm_start (int), and "selection" with any of shortlist (int), ensemble (bool), distill (bool).
Anything else will be rejected. Answer with the JSON object only.

BRIEF:
"""


class LLMAdvisor:
    """Any language model as an advisor: complete(prompt: str) -> str. The reply must contain one JSON object."""

    def __init__(self, complete, name: str = "llm"):
        self.complete, self.name = complete, name

    def propose(self, b: dict) -> dict:
        text = self.complete(PROMPT + json.dumps(b, indent=1, default=str))
        m = re.search(r"\{.*\}", text or "", re.S)
        if not m:
            return {"changes": {}, "notes": ["the model returned no JSON proposal"], "rationale": None}
        try:
            out = json.loads(m.group(0))
        except json.JSONDecodeError:
            return {"changes": {}, "notes": ["the model returned invalid JSON"], "rationale": None}
        return {"changes": out.get("changes") or {}, "notes": [str(n) for n in out.get("notes") or []][:10],
                "rationale": out.get("rationale")}

    def explain(self, s: dict) -> str:
        return (self.complete("Explain these AutoML development results to an engineer in at most 6 sentences. "
                              "Do not invent numbers.\n\n" + json.dumps(s, indent=1, default=str)) or "").strip()


def anthropic_complete(model: str = "claude-opus-5-5", effort: str = "medium", max_tokens: int = 16000):
    """A complete() for LLMAdvisor backed by Claude (needs the `anthropic` package and credentials in the
    environment). Refusals fall back server-side to another model; a final refusal returns an empty answer."""
    import anthropic
    client = anthropic.Anthropic()

    def complete(prompt: str) -> str:
        r = client.beta.messages.create(model=model, max_tokens=max_tokens, output_config={"effort": effort},
                                        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                                        messages=[{"role": "user", "content": prompt}])
        if r.stop_reason == "refusal":
            return ""
        return "".join(b.text for b in r.content if b.type == "text")
    return complete
