"""Paths, hashes, the canonical inputs and the configuration."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
CLASSES = ["Exact", "Missing", "Tangling", "Missing and Tangling"]
CONDITIONS = ["minimal", "rubric", "decomposed"]
SOURCE_FIELDS = ["issue_title", "issue_body", "pr_title", "pr_body", "diff"]
N_PAIRS = 194
# SHA-256 of the two data files as delivered. A changed input file stops every command.
DATA_SHA256 = {
    "pairs_inputs.jsonl": "b772cd6b0f38e6ef6b710ebcebf64b052f37c388e072dfb423fa1c039275874f",
    "input_manifest.csv": "d57fba7bc52e41f675eed7683fdf375c8c4aeb6aafca2008621525324d6e7c27",
}
PROVIDER_CHOICES = ["model_version", "effort", "max_input_tokens", "context_window"]


class Stop(RuntimeError):
    """A blocker. The message is for the person; nothing was invented to get around it."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def slug(text: str) -> str:
    return re.sub(r"[^\w.\-]+", "_", text)


def source_input_hash(record: dict) -> str:
    return sha256_text(json.dumps([record[f] for f in SOURCE_FIELDS], ensure_ascii=False))


def load_manifest() -> list[dict]:
    with open(PACKAGE / "data" / "input_manifest.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_pairs() -> dict[str, dict]:
    """The 194 records by pair_id, after checking both files and every source hash."""
    for name, digest in DATA_SHA256.items():
        if sha256_file(PACKAGE / "data" / name) != digest:
            raise Stop(f"data/{name} differs from the delivered file. Restore it from the original ZIP.")
    lines = (PACKAGE / "data" / "pairs_inputs.jsonl").read_text(encoding="utf-8").split("\n")
    pairs = {r["pair_id"]: r for r in map(json.loads, filter(None, lines))}
    manifest = {m["pair_id"]: m["source_input_hash"] for m in load_manifest()}
    if len(pairs) != N_PAIRS or {p: source_input_hash(r) for p, r in pairs.items()} != manifest:
        raise Stop("the inputs do not match the manifest")
    return pairs


@dataclass(frozen=True)
class Workspace:
    """Where configs are read and outputs are written. It is the package folder except in tests."""
    root: Path = PACKAGE

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def deliverables(self) -> Path:
        return self.root / "deliverables"

    @property
    def configs(self) -> Path:
        return self.root / "configs"

    @property
    def lock_file(self) -> Path:
        return self.configs / "protocol_lock.json"

    @property
    def stage_a_lock(self) -> Path:
        return self.runs / "STAGE_A_LOCK.json"

    def provider(self) -> dict:
        return read_json(self.configs / "provider.json")

    def approval(self) -> dict:
        return read_json(self.configs / "group_approval.json")

    def config(self) -> dict:
        """The shared protocol, plus the choices that the group approved for this member's provider."""
        c, p, choices = read_json(self.configs / "shared_protocol.json"), self.provider(), self.approval()["choices"]
        chars = choices["truncation_max_source_chars"]
        c["truncation"] = {"max_source_chars": None if chars in (None, "none") else chars}
        c["model"] = {**p, **{k: choices[p["slot"]][k] for k in PROVIDER_CHOICES}, "max_output_tokens": choices["max_output_tokens"],
                      "temperature": c["temperature"]}
        return c


@dataclass(frozen=True)
class Run:
    """One model with one prompt condition and one run id."""
    model: dict
    condition: str
    run_id: str
    prompt_version: str

    @property
    def key(self) -> str:
        return slug(f"{self.model['model_version']}__{self.condition}__{self.run_id}")

    @property
    def keys(self) -> dict:  # the four run keys of the RQ1 importer
        return {"system": self.model["system"], "model_version": self.model["model_version"],
                "condition": self.condition, "run_id": self.run_id}


def runs_of(config: dict, stage: str) -> list[Run]:
    ids = [config["run_id"]] if stage == "primary" else [f"rep{i}" for i in range(1, config["repeatability"]["repetitions"] + 1)]
    return [Run(config["model"], c, r, config["prompt_versions"][c]) for c in CONDITIONS for r in ids]


def csv_text(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, rows[0], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def load_env(path: Path = PACKAGE / ".env") -> None:
    """Read KEY=VALUE lines. A variable that is already set wins. The values are never printed or stored elsewhere."""
    for line in path.read_text(encoding="utf-8-sig").splitlines() if path.exists() else []:
        key, eq, value = line.strip().partition("=")
        value = value.strip().strip("\"'")
        if eq and not key.startswith("#") and value:
            os.environ.setdefault(key.strip(), value)
