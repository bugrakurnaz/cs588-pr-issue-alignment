"""Turn a pair and a prompt template into the exact text that is sent. Deterministic and label-free.

The text goes into one user message. No system prompt is used, so ``rendered_input`` is all that the model gets.
Truncation is off unless ``truncation.max_source_chars`` is set. The rule is described in DISTRIBUTED_EXPERIMENT_PROTOCOL_FINAL.md, section 4.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from src.common import CONDITIONS, PACKAGE, SOURCE_FIELDS, Stop, sha256_bytes, sha256_text

TEMPLATES = [*CONDITIONS, "format_retry"]
EMPTY = "[empty]"
OMITTED = "[... {n} hunk(s) of this file left out by the truncation rule ...]"
OMITTED_FILES = "[... {n} file(s) left out by the truncation rule ...]"
_TOKEN = re.compile(r"[A-Za-z][a-z]+|[A-Z]+(?![a-z])|\d+")


def template(name: str) -> str:
    return (PACKAGE / "prompts" / f"{name}.txt").read_bytes().decode("utf-8")


def template_hashes() -> dict[str, str]:
    """SHA-256 of each template file, before a pair is inserted."""
    return {n: sha256_bytes((PACKAGE / "prompts" / f"{n}.txt").read_bytes()) for n in TEMPLATES}


@dataclass(frozen=True)
class Source:
    fields: dict
    status: str   # none or truncated
    details: str


def _tokens(text: str) -> Counter:
    return Counter(t.lower() for t in _TOKEN.findall(text))


def _similarity(query: str, docs: list[str]) -> list[float]:
    """TF-IDF cosine similarity. The hunks of this pair are the documents, with a smoothed IDF."""
    counts, q = [_tokens(d) for d in docs], _tokens(query)
    df = Counter(t for c in counts for t in c)
    idf = lambda t: math.log((1 + len(docs)) / (1 + df[t])) + 1  # noqa: E731
    norm = lambda c: math.sqrt(math.fsum((n * idf(t)) ** 2 for t, n in sorted(c.items())))  # noqa: E731
    nq = norm(q)
    out = []
    for c in counts:
        nc = norm(c)
        dot = math.fsum(q[t] * c[t] * idf(t) ** 2 for t in sorted(q.keys() & c.keys()))
        out.append(round(dot / (nq * nc), 12) if nq and nc else 0.0)
    return out


def split_diff(diff: str) -> list[tuple[str, list[str]]]:
    """[(file header, [hunk, ...])]. Joining everything gives back the diff exactly."""
    files = []
    for part in re.split(r"(?m)^(?=diff --git )", diff):
        if part:
            head, *hunks = re.split(r"(?m)^(?=@@ )", part)
            files.append((head, hunks))
    return files


def truncate(record: dict, budget: int | None) -> Source:
    fields = {f: record[f] for f in SOURCE_FIELDS}
    total = sum(map(len, fields.values()))
    if budget is None or total <= budget:
        return Source(fields, "none", "")
    marker = max(len(OMITTED), len(OMITTED_FILES)) + 8  # room for one marker line
    room = budget - sum(len(fields[f]) for f in SOURCE_FIELDS if f != "diff") - marker
    if room < 0:
        raise Stop(f"{record['pair_id']}: the budget of {budget} characters cannot hold the issue and the PR text")
    files = split_diff(fields["diff"])
    # A file without hunks (rename, mode change, binary) counts as one unit that is only its header.
    units = [(i, j, h) for i, (_, hunks) in enumerate(files) for j, h in enumerate(hunks or [""])]
    score = _similarity(fields["issue_title"] + "\n" + fields["issue_body"], [h or files[i][0] for i, _, h in units])
    kept, open_files = set(), set()
    for k in sorted(range(len(units)), key=lambda k: (-score[k], k)):
        i, j, h = units[k]
        size = len(h) + 1 + (0 if i in open_files else len(files[i][0]) + 1 + 2 * marker)
        if size <= room:  # a hunk that does not fit is skipped and the next one is tried
            kept.add((i, j))
            open_files.add(i)
            room -= size
    line = lambda s: s if not s or s.endswith("\n") else s + "\n"  # noqa: E731
    out, skipped = [], 0
    for i, (head, hunks) in enumerate(files):
        if i not in open_files:
            skipped += 1
            continue
        if skipped:
            out.append(OMITTED_FILES.format(n=skipped) + "\n")
            skipped = 0
        out.append(line(head) + "".join(line(h) for j, h in enumerate(hunks) if (i, j) in kept))
        gone = sum((i, j) not in kept for j in range(len(hunks)))
        if gone:
            out.append(OMITTED.format(n=gone) + "\n")
    if skipped:
        out.append(OMITTED_FILES.format(n=skipped) + "\n")
    fields["diff"] = "".join(out)
    details = f"kept {len(kept)} of {len(units)} hunks by TF-IDF similarity to the issue; budget {budget} source characters; full text {total}"
    return Source(fields, "truncated", details)


def render(record: dict, condition: str, budget: int | None, retry: bool = False) -> tuple[str, Source]:
    """The exact text for one request. The format retry is the same text plus formatting instructions."""
    source = truncate(record, budget)
    data = "\n\n".join(f"<{f}>\n{source.fields[f] if source.fields[f].strip() else EMPTY}\n</{f}>" for f in SOURCE_FIELDS)
    before, mark, after = template(condition).partition("{{INPUT}}")
    if not mark or "{{INPUT}}" in after:
        raise Stop(f"prompts/{condition}.txt must contain {{{{INPUT}}}} exactly once")
    return before + data + after + (template("format_retry") if retry else ""), source


def rendered_hash(text: str) -> str:
    return sha256_text(text)
