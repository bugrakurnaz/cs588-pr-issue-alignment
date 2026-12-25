"""Count how often each baseline predicts Missing and Tangling, and how often it is right.

"Never correct" and "never predicted" are different statements; F1 is 0 in both cases.
Reads the saved prediction files directly. Run:  ``python -m src.rq1.count_minority_predictions``
"""
from __future__ import annotations

import pandas as pd

from src.common.project import PROCESSED, ROOT, RQ1_RESULTS

CLASS = "Missing and Tangling"
TABLES = RQ1_RESULTS / "baselines"


def load() -> pd.DataFrame:
    truth = pd.read_csv(PROCESSED / "labels.csv").set_index("pair_id").label
    parts = []
    for experiment, pattern in (("primary", "baselines/*/oof_repeat*.csv"), ("masked_ids", "sensitivity/masked_ids/*/oof_repeat*.csv"),
                                ("filtered_corpus", "sensitivity/filtered_corpus/*/oof_repeat*.csv"), ("robustness", "robustness/*/*/oof.csv")):
        for f in sorted((ROOT / "predictions").glob(pattern)):
            parts.append(pd.read_csv(f).assign(experiment=experiment))
    d = pd.concat(parts, ignore_index=True)
    d["set_id"] = d.set_id.fillna("")
    d["true_label"] = d.pair_id.map(truth)
    return d


def counts(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (e, s), g in d.groupby(["experiment", "system"], sort=False):
        hit = g[g.predicted_label == CLASS]
        rows.append({"experiment": e, "system": s, "cv_runs": len(g.drop_duplicates(["set_id", "run_id"])), "predictions": len(g),
                     "predicted_missing_and_tangling": len(hit), "of_these_correct": int((hit.true_label == CLASS).sum()),
                     "cv_runs_with_such_a_prediction": len(hit.drop_duplicates(["set_id", "run_id"])),
                     "distinct_pairs": hit.pair_id.nunique(), "true_missing_and_tangling_predictions": int((g.true_label == CLASS).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    d = load()
    table = counts(d)
    table.to_csv(TABLES / "missing_and_tangling_prediction_counts.csv", index=False, lineterminator="\n")
    d[d.predicted_label == CLASS][["experiment", "set_id", "system", "run_id", "outer_fold", "pair_id", "true_label", "predicted_label"]].to_csv(
        TABLES / "missing_and_tangling_predictions.csv", index=False, lineterminator="\n")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
