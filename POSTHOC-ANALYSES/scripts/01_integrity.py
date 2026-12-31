"""Integrity of the reference labels, the 1,164 archived answers, the baseline predictions, and the RQ1-RQ2 package files."""
import hashlib
import json

import openpyxl
import pandas as pd

from common import BASELINES, CLASSES, CONDITIONS, MODELS, PKG, llm, reference, responses, save

checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "result": "pass" if ok else "FAIL", "detail": detail})


y, group = reference()
sheet = openpyxl.load_workbook(PKG / "data/original/Transformer_Labels.xlsx")["PR Issue Pairs"]
swapped, original = {"20055", "29475", "22222"}, {}  # PR and issue are reversed in these three rows
for r in sheet.iter_rows(min_row=2, max_row=195, values_only=True):
    pr, issue = str(r[0]).strip(), str(r[1]).strip()
    pr, issue = (issue, pr) if pr in swapped else (pr, issue)
    original[f"tr-pr{pr}-is{issue}"] = next(c for c in CLASSES if c.lower() == str(r[9]).strip().lower())
check("194 reference labels equal the original spreadsheet", original == y.label.to_dict(), str(y.label.value_counts().to_dict()))
check("189 dependency groups", group.nunique() == 189, str(group.nunique()))
check("binary decisions follow from the label", all((a, b) == (int("Missing" in c), int("Tangling" in c)) for c, a, b in zip(y.label, y.requirements_missing, y.unrelated_changes)))

total = 0
for m in MODELS:
    for c in CONDITIONS:
        table, raw = llm(m, c), responses(m, c)
        parsed = {k: json.loads(r["raw_response"]) for k, r in raw.items()}
        total += len(raw)
        ok = len(table) == len(raw) == 194 and set(raw) == set(y.index) and all(parsed[k]["label"] == table.label[k] for k in raw)
        check(f"{m}/{c}: 194 answers, one per pair, label equals the raw answer", ok)
        check(f"{m}/{c}: one attempt each, model name as registered", all(r["attempt"] == 1 for r in raw.values()) and len({r["returned_model"] for r in raw.values()}) == 1)
        if c == "decomposed":
            ok = all((p["requirements_missing"], p["unrelated_changes"]) == ("Missing" in p["label"], "Tangling" in p["label"])
                     and bool(p["missing_requirements"]) == p["requirements_missing"] and bool(p["unrelated_change_evidence"]) == p["unrelated_changes"] for p in parsed.values())
            check(f"{m}/{c}: decisions, evidence lists and label agree with each other", ok)
check("1,164 archived answers", total == 1164, str(total))
for b in BASELINES:
    ok = True
    for i in range(10):
        d = pd.read_csv(PKG / f"predictions/baselines/{b}/oof_repeat{i}.csv")
        ok &= bool(len(d) == d.pair_id.nunique() == 194 and set(d.pair_id) == set(y.index) and d.predicted_label.isin(CLASSES).all())
    check(f"{b}: 10 repeats with one out-of-fold prediction per pair", ok)

manifest = pd.read_csv(PKG / "ARTIFACT_MANIFEST.csv")
path, digest = manifest.columns[0], next(c for c in manifest.columns if "sha256" in c.lower())
bad = [r[path] for _, r in manifest.iterrows() if not (PKG / r[path]).exists() or hashlib.sha256((PKG / r[path]).read_bytes()).hexdigest() != r[digest]]
# Drawing a figure again changes its bytes, so run this on an unchanged copy of the package
check(f"{len(manifest)} files of the released package equal its manifest", not bad, f"different: {bad}" if bad else "")
t = save(checks, "integrity_checks.csv")
print(t.to_string(index=False))
raise SystemExit(int((t.result == "FAIL").any()))
