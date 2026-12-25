"""The RQ1 tables (LaTeX) and figures (PDF) in the form prepared for the manuscript.

``python -m src.rq1.paper_outputs``    writes tables/rq1/tab_*.tex, numbers.tex, llm_facts.tex and figures/rq1/fig_*.pdf
"""
from __future__ import annotations

from src.common.project import ROOT
from src.rq1 import paper_figures, paper_tables, score_llm
from src.rq1.paper_results import load

TABLES, FIGURES = ROOT / "tables" / "rq1", ROOT / "figures" / "rq1"


def main() -> None:
    r = load(score_llm.OUT)
    for folder in (TABLES, FIGURES):
        folder.mkdir(parents=True, exist_ok=True)
    texts = paper_tables.build(r)
    texts.pop("acceptance.tex")  # a sentence about the group's decision, not a result
    for name, text in texts.items():
        (TABLES / name).write_text(text, encoding="utf-8", newline="\n")
    paper_figures.build(r, FIGURES)
    print(f"{len(texts)} LaTeX files in tables/rq1 and {len(list(FIGURES.glob('fig_*.pdf')))} figures in figures/rq1.")


if __name__ == "__main__":
    main()
