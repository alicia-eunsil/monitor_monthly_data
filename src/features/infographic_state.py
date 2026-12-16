from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4


VERSIONS = dict.fromkeys(("statistics", "topic", "references", "design", "render", "review", "selection"), 1)
VERSIONS["statistics"] = 2
VERSIONS.update(dict.fromkeys(("content_evidence","insights","documents"),1))


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class StageRun:
    def __init__(self, directory, recipe, mode=None):
        self.directory = directory
        generations = directory / "generations.json"
        seeds = load_json(generations) if generations.is_file() else {"statistics_seed":None,"design_seed":None}
        if mode is not None:
            generation = uuid4().hex
            seeds["design_seed"] = generation
            if mode == "all":
                seeds["statistics_seed"] = generation
        self.active = directory / "active" / (digest({"recipe":recipe,**seeds}) + ".json")
        if mode is None and self.active.is_file():
            self.path = directory / "runs" / (load_json(self.active)["id"] + ".json")
            self.state = load_json(self.path)
        else:
            run_id = uuid4().hex
            self.path = directory / "runs" / (run_id + ".json")
            self.state = {"id":run_id,"recipe":recipe,"status":"in_progress","stages":{},**seeds}
            save_json(self.path, self.state)
            save_json(self.active, {"id": run_id})
            if mode is not None:
                save_json(generations,seeds)

    def update(self, **values):
        self.state.update(values)
        save_json(self.path, self.state)

    def step(self, label, stage, inputs, action):
        signature = {"version": VERSIONS[stage], "inputs": inputs}
        key = digest(signature)
        folder = self.directory / "stages" / stage / key
        input_path, result_path = folder / "input.json", folder / "result.json"
        if not input_path.is_file():
            save_json(input_path, signature)
        item = {"stage": stage, "key": key, "directory": folder.relative_to(self.directory).as_posix()}
        stages = self.state["stages"]
        if label in stages and stages[label]["key"] != key:
            for stale in list(stages)[list(stages).index(label)+1:]:
                del stages[stale]
        self.state["stages"][label] = item | {"status": "running"}
        self.update(status="in_progress")
        try:
            record = load_json(result_path) if result_path.is_file() else None
        except (json.JSONDecodeError, UnicodeDecodeError):
            record = None
        if (record is None or record.get("status") != "complete" or record.get("result_sha256") != digest(record["result"])
                or not all((folder / name).is_file() and file_digest(folder / name) == checksum
                           for name, checksum in record["artifacts"].items())):
            result, names = action(folder)
            record = {"status": "complete", "result":result,"result_sha256":digest(result),
                      "artifacts": {name: file_digest(folder / name) for name in names}}
            save_json(result_path, record)
        self.state["stages"][label] = item | {"status": "complete",
                                               "artifacts": list(record["artifacts"]),
                                               "outcome": "invalid" if "error" in record["result"] else "ok"}
        self.update()
        return record["result"], key, folder


def status_rows(output, month=None):
    base = output / ".pipeline"
    for path in sorted(base.glob("*/runs/*.json"), key=lambda path: path.stat().st_mtime, reverse=True):
        state = load_json(path)
        if month is None or state["recipe"]["period"] == month:
            yield path, state
