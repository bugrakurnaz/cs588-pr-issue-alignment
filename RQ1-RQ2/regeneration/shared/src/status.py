"""One rule for the final status of a reply. The runner, the exporter, the merge and Stage B all use it.

The provider's own verdict comes first, the text second:

* ``refused``     the provider or the model declared a refusal, whatever text came with it
* ``incomplete``  the provider did not report a normal end (output limit, context limit, any unknown reason)
* otherwise       the RQ1 parser decides: ``answered``, ``abstained`` or ``rejected``

The RQ1 importer reads text only. It cannot know that ``{"label": "Exact"}`` belongs to a refusal or to an answer that was
cut off. For these two cases the delivery puts the unedited text into a small JSON envelope without a label, so that the
importer rejects it. The unedited text also stays in ``provider_text`` and in the complete provider response.
"""
from __future__ import annotations

import json

from src.common import Stop
from src.response_parser import parse_response

REFUSED, INCOMPLETE = "refused", "incomplete"
USABLE = ("answered", "abstained")
IMPORTED_AS = {"answered": "answered", "abstained": "abstained", "rejected": "rejected", REFUSED: "rejected", INCOMPLETE: "rejected",
               "no_response": "no_response", "not_sent": "not_sent"}


def declared(refused: bool, complete: bool) -> str | None:
    return REFUSED if refused else None if complete else INCOMPLETE


def final_status(text: str, refused: bool, complete: bool, require_decisions: bool) -> tuple[str, str]:
    """(status, reason)."""
    if verdict := declared(refused, complete):
        return verdict, f"provider_declared_{verdict}"
    p = parse_response(text, "json", require_decisions)
    return p.status, p.reason


def text_for_importer(text: str | None, refused: bool, complete: bool, finish_reason: str | None) -> str | None:
    """The unedited text, or the envelope if the provider declared a refusal or an incomplete answer."""
    verdict = declared(refused, complete)
    if text is None or verdict is None:
        return text
    return json.dumps({"provider_status": verdict, "finish_reason": finish_reason, "provider_text": text}, ensure_ascii=False)


def check_statuses(rows: list[dict], records: list[dict], imported: dict[str, str], require_decisions: bool, what: str) -> None:
    """``rows``: the predictions file. ``records``: the responses. ``imported``: pair id -> outcome of the RQ1 importer.
    Stops if any of them disagrees about a pair."""
    last: dict[str, tuple[int, str]] = {}
    for r in records:
        if r["raw_response"] != text_for_importer(r["provider_text"], r["refused"], r["complete"], r["finish_reason"]):
            raise Stop(f"{what}: {r['pair_id']}: raw_response does not follow from the provider's text and status")
        status = "no_response" if r["provider_text"] is None else final_status(r["provider_text"], r["refused"], r["complete"], require_decisions)[0]
        if status != r["response_status"]:
            raise Stop(f"{what}: {r['pair_id']}: the recorded status {r['response_status']!r} should be {status!r}")
        if r["attempt"] > last.get(r["pair_id"], (0, ""))[0]:
            last[r["pair_id"]] = (r["attempt"], status)
    for row in rows:
        status = last.get(row["pair_id"], (0, "not_sent"))[1]
        if row["response_status"] != status or imported[row["pair_id"]] != IMPORTED_AS[status]:
            raise Stop(f"{what}: {row['pair_id']}: status {row['response_status']!r}, importer outcome {imported[row['pair_id']]!r}, "
                       f"responses say {status!r}")
