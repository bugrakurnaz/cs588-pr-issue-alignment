"""The numbers behind every table, figure and slide of RQ1. Reads saved result files only; computes no prediction and no score.

Two states:
* pending  The baselines come from the verified Phase 2 and 3 tables. Every language model value is ``None`` and is shown as pending.
* final    ``results/rq1/llm`` (written by ``src.rq1.score_llm``) exists and holds all six registered configurations.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.rq1.pipelines import SYSTEMS
from src.common.project import CLASSES, ROOT, RQ1_RESULTS, sha256_file
from src.common import llm_runs
from src.rq1 import score_llm

TABLES = RQ1_RESULTS / "baselines"
STATISTICS = RQ1_RESULTS / "baselines"
CONDITIONS = ["minimal", "rubric", "decomposed"]
HEADLINE = ["macro_f1", "weighted_f1", "accuracy", "balanced_accuracy", "misalignment_f1_conservative"]
MODEL_NAMES = {"claude-sonnet-5-6": "Claude Sonnet 5.6", "gpt-6.1-sol": "GPT-6.1 Sol"}
BASELINE_NAMES = {"majority": "Majority class", "tfidf_logreg": "TF-IDF + LR", "tfidf_linsvm": "TF-IDF + linear SVM"}
SYNTHETIC_MARK = "SYNTHETIC TEST DATA"
FILES = ["llm_metrics", "llm_per_class_metrics", "llm_confidence_intervals", "llm_vs_baseline_comparisons", "llm_common_subset_metrics",
         "llm_coverage", "llm_cost_and_latency"]


@dataclass
class System:
    key: str      # name used in the result tables
    model: str    # display name of the model, or of the baseline
    condition: str  # prompt condition; empty for a baseline
    provider: str   # baseline, anthropic, openai

    @property
    def label(self) -> str:
        return f"{self.model}, {self.condition}" if self.condition else self.model


@dataclass
class Results:
    systems: list[System]
    final: bool = False
    synthetic: bool = False
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    matrices: dict[str, pd.DataFrame] = field(default_factory=dict)

    @property
    def llms(self) -> list[System]:
        return [s for s in self.systems if s.condition]

    @property
    def baselines(self) -> list[System]:
        return [s for s in self.systems if not s.condition]

    # Every accessor returns None for a pending value. Nothing is ever filled in.
    def metric(self, s: System, name: str) -> tuple[float, float, float] | None:
        """(estimate, low, high) with the primary, class-stratified interval on all 194 pairs."""
        if s.condition and not self.final:
            return None
        t = self.tables["ci" if s.condition else "baseline_ci"]  # a baseline always keeps its published interval
        d = t[(t.bootstrap == "pair_stratified") & (t.type == "system") & (t.target == s.key) & (t.metric == name)]
        r = _one(d, f"{s.key} {name}")
        return float(r.estimate), float(r.ci_low), float(r.ci_high)

    def coverage(self, s: System) -> float | None:
        m = self.metric(s, "coverage")
        return m and m[0]

    def per_class(self, s: System, c: str) -> dict | None:
        if not self.final:
            if s.condition:
                return None
            t = self.tables["baseline_per_class"]
            r = _one(t[t.is_primary & (t.system == s.key) & (t["class"] == c)], f"{s.key} {c}")
        else:
            t = self.tables["per_class"]
            r = _one(t[(t.target == s.key) & (t["class"] == c)], f"{s.key} {c}")
        return {k: float(r[k]) for k in ("precision", "recall", "f1")} | {"support": int(r.support), "n_predicted": int(r.n_predicted)}

    def comparison(self, s: System, baseline: str) -> dict | None:
        """One of the 18 registered comparisons."""
        if not self.final:
            return None
        t = self.tables["comparisons"]
        r = _one(t[(t.target == s.key) & (t.baseline == baseline)], f"{s.key} against {baseline}")
        ci = self.tables["ci"]
        d = ci[(ci.type == "difference") & (ci.target == s.key) & (ci.minus_baseline == baseline) & (ci.metric == "macro_f1")].set_index("bootstrap")
        a, g = d.loc["pair_stratified"], d.loc["dependency_group"]
        return {"difference": float(r.macro_f1_difference), "low": float(a.ci_low), "high": float(a.ci_high), "group_low": float(g.ci_low),
                "group_high": float(g.ci_high), "p_pairs": float(r.p_holm_pair_level), "p_groups": float(r.p_holm_group_level)}

    def without_later_text(self, s: System) -> tuple[float, float | None, float | None] | None:
        """Macro-F1 of the same predictions on the 185 pairs without verified later text."""
        if self.final:
            t = self.tables["subsets"]
            r = _one(t[(t.subset == "without_later_text") & (t.type == "system") & (t.target == s.key) & (t.metric == "macro_f1")], s.key)
            return float(r.estimate), float(r.ci_low), float(r.ci_high)
        if s.condition:
            return None
        t = self.tables["leakage"]
        r = _one(t[t.is_primary & (t.analysis == "rescored_without_9_pairs") & (t.system == s.key)], s.key)
        return float(r.macro_f1), None, None

    def retrained(self, s: System) -> tuple[float, float] | None:
        """(repeat 0, mean of ten repeats) of a baseline trained without the nine pairs."""
        if s.condition:
            return None
        t = self.tables["leakage"]
        d = t[(t.analysis == "retrained_without_9_pairs") & (t.system == s.key)]
        return float(d.macro_f1[d.is_primary].iloc[0]), float(d.macro_f1.mean())

    def cost(self, s: System, quantity: str) -> dict | None:
        if not self.final or not s.condition:
            return None
        t = self.tables["cost"]
        r = _one(t[(t.target == s.key) & (t.quantity == quantity)], f"{s.key} {quantity}")
        return {k: float(r[k]) for k in ("n_recorded", "median", "q1", "q3", "total")}

    def outcomes(self, s: System) -> dict | None:
        if not self.final or not s.condition:
            return None
        r = _one(self.tables["coverage"].query("target == @s.key"), s.key)
        return {k: int(r[k]) for k in ("answered", "abstained", "rejected", "no_response", "not_sent", "missing_row")}

    def matrix(self, s: System) -> pd.DataFrame | None:
        return self.matrices.get(s.key)


def _one(d: pd.DataFrame, what: str) -> pd.Series:
    if len(d) != 1:
        raise ValueError(f"expected exactly one stored value for {what}, found {len(d)}")
    return d.iloc[0]


def _matrix(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0).loc[CLASSES, [*CLASSES, "Uncovered"]]


def registered(rules: Path = score_llm.EVALUATION) -> list[dict]:
    return score_llm.read_rules(rules)["comparison_families"]["llm_vs_baseline"]["llm_configurations"]


def load(llm: Path | None = None, rules: Path = score_llm.EVALUATION) -> Results:
    """``llm=None`` gives the pending state. Otherwise the folder must hold the complete scoring output, unchanged since it was written."""
    baselines = [System(s, BASELINE_NAMES[s], "", "baseline") for s in SYSTEMS]
    base = {"baseline_ci": pd.read_csv(TABLES / "baseline_confidence_intervals.csv"), "baseline_per_class": pd.read_csv(TABLES / "baseline_per_class_metrics.csv"),
            "leakage": pd.read_csv(TABLES / "leakage_sensitivity_metrics.csv")}
    matrices = {s: _matrix(TABLES / f"confusion_matrix_{s}.csv") for s in SYSTEMS}
    config = registered(rules)
    order = {c: i for i, c in enumerate(CONDITIONS)}
    config = sorted(config, key=lambda c: (c["system"], order.get(c["condition"], 9)))
    provider = lambda c: "anthropic" if "claude" in c["system"].lower() or "anthropic" in c["system"].lower() else "openai"  # noqa: E731
    if llm is None:
        return Results(baselines + [System(f"{c['model_version']} / {c['condition']}", MODEL_NAMES.get(c["model_version"], c["model_version"]), c["condition"], provider(c)) for c in config],
                       tables=base, matrices=matrices)
    llm = Path(llm)
    manifest = json.loads((llm / "score_manifest.json").read_text(encoding="utf-8"))
    if manifest["interim"] or manifest["scored"] != manifest["registered"] or manifest["registered"] != len(config):
        raise ValueError("the scoring is interim or incomplete, so it cannot be reported")
    changed = [n for n, h in manifest["outputs"].items() if sha256_file(llm / n) != h]
    if changed:
        raise ValueError(f"files changed after the scoring: {changed}")
    t = {n: pd.read_csv(llm / f"{n}.csv", keep_default_na=True) for n in FILES}
    cov = t["llm_coverage"].set_index(["model_version", "condition"]).target
    llms = [System(cov[c["model_version"], c["condition"]], MODEL_NAMES.get(c["model_version"], c["model_version"]), c["condition"], provider(c)) for c in config]
    matrices |= {s.key: _matrix(llm / f"confusion_matrix_{score_llm.slug(s.key)}.csv") for s in llms}
    return Results(baselines + llms, True, bool(manifest["synthetic_test_data"]),
                   {**base, "ci": t["llm_confidence_intervals"], "per_class": t["llm_per_class_metrics"], "comparisons": t["llm_vs_baseline_comparisons"],
                    "subsets": t["llm_common_subset_metrics"], "coverage": t["llm_coverage"], "cost": t["llm_cost_and_latency"]}, matrices)


def audited_runs() -> dict[str, dict]:
    """Totals of the two runs, summed again from the archived response records."""
    out = {}
    for provider, slot in (("claude", "anthropic"), ("gpt", "openai")):
        records = [r for c in CONDITIONS for r in llm_runs.read_responses(provider, c)]
        out[slot] = {"requests": len(records), "answered": sum(r["response_status"] == "answered" for r in records),
                     "cost_usd": sum(r["cost_usd"] for r in records),
                     **{k: sum(r["usage"][k] for r in records) for k in ("input_tokens", "output_tokens", "reasoning_tokens")}}
    return out
