"""Archive formal target-detrended artifacts from JASMIN without changing the source runs."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

_HERE = Path(__file__).resolve().parent
for _path in (_HERE.parent, _HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from combined_config import (
    ARCHIVE_CASES, BATCH_WINDOWS, EXTENDED_STRIDE, HADISST_BATCH, ROOT, SEARCH_FILES,
    SEED, STATUS, TL_BATCH, TL_CASE, result_paths,
)
from shared_core.pipeline_utils import file_hash, read_json


# Configuration
JASMIN_HOST = "jasmin-sci"
SNAPSHOT = STATUS / "jasmin_snapshot.json"
# Legacy JASMIN Slurm batch directory names and array Job IDs.
BATCHES = {"DT01": 11447762, "DT01_Extended": 11616379, "DT01_20CMIP6": 12041977,
           HADISST_BATCH: 13021675, TL_BATCH: 15893970}


# Runs on the login host using only the standard library and Slurm accounting.
REMOTE_SCRIPT = r'''
import gzip
import io
import json
from datetime import datetime, timezone
from pathlib import Path
import re
import subprocess
import sys
import tarfile

study = Path.home() / "study"
result = subprocess.check_output(
    ["sacct", "-X", "-n", "-P", "-j", ",".join(map(str, batches.values())),
     "--format=JobID,State,ExitCode"], text=True
)
snapshot = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "batches": {}}
with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", compresslevel=2) as compressed, \
     tarfile.open(fileobj=compressed, mode="w|", dereference=True) as archive:
    for batch, job in batches.items():
        root = study / batch
        records = [line.split("|") for line in result.splitlines() if line.startswith(f"{job}_")]
        states = {int(task.split("_")[1]): [state, code] for task, state, code in records
                  if re.fullmatch(r"[0-9]+_[0-9]+", task)}
        for task, state, code in records:
            if "[" in task:
                for group in task.split("[")[1].split("]")[0].split("%")[0].split(","):
                    bounds = list(map(int, group.split("-")))
                    for slot in range(bounds[0], bounds[-1] + 1):
                        states.setdefault(slot, [state, code])
        snapshot["batches"][batch] = {"job": job, "accounting": states, "runs": {}}
        if batch == tl_batch:
            root = study / "Chapter1_Sensitivity" / "Five_Window_Full_Detrending" / batch
            for slot, (start, end) in enumerate(windows[batch]):
                period = f"{start}_{end}"
                tag = f"{batch}_{tl_case}_{period}_seed0"
                run = root / "Optuna" / tl_case / f"{period}_seed0"
                out = root / "Predictions" / tl_case
                best = json.loads((run / "best_params.json").read_text(encoding="utf-8-sig"))
                files = [run / name for name in search_files]
                files.extend(out / (period + suffix) for suffix in (".pickle", "_weights.pt", "_refit_manifest.json"))
                if (states.get(slot) != ["COMPLETED", "0:0"] or best["completed_trials"] != 1000
                        or not all(path.is_file() for path in files)):
                    raise RuntimeError(f"Incomplete transfer rerun: {tag}")
                snapshot["batches"][batch]["runs"][tag] = [1000, True]
                if tag not in archived:
                    for path in files:
                        archive.add(path, arcname=str(Path(batch) / path.relative_to(root)), recursive=False)
            continue
        for run in sorted((root / "runs").glob(f"{batch}_*_seed0")):
            tag = run.name
            if batch == "DT01_Extended" and tag.startswith(f"{batch}_{tl_case}_"):
                continue
            has_prediction = (run / f"{tag}_predictions.pickle").is_file()
            best_path = run / f"{tag}_best_params.json"
            if not best_path.is_file():
                continue
            try:
                trials = json.loads(best_path.read_text(encoding="utf-8-sig"))["completed_trials"]
            except (FileNotFoundError, json.JSONDecodeError):
                continue
            snapshot["batches"][batch]["runs"][tag] = [trials, has_prediction]
            if trials != 1000 or (has_prediction and tag in archived):
                continue
            if any(run.glob("*-wal")) or any(run.glob("*-journal")):
                continue
            case, start, end, seed = tag.removeprefix(batch + "_").rsplit("_", 3)
            cases = case_orders[batch]
            stride = extended_stride if batch == "DT01_Extended" else len(cases)
            slot = windows[batch].index((int(start), int(end))) * stride + cases.index(case)
            state = states.get(slot, [""])[0].split()[0] if states.get(slot) else ""
            if state in ("", "RUNNING", "PENDING", "COMPLETING", "CONFIGURING", "REQUEUED"):
                continue
            names = ("best_params.json", "trial_summary.csv", "optuna_study.db", "sampler_state.pkl",
                     "run_config.json", "weights.pt", "predictions.pickle")
            for name in names:
                path = run / f"{tag}_{name}"
                if path.is_file():
                    archive.add(path, arcname=str(Path(batch) / path.relative_to(root)), recursive=False)
    raw = json.dumps(snapshot, indent=2).encode()
    member = tarfile.TarInfo("jasmin_snapshot.json")
    member.size = len(raw)
    archive.addfile(member, io.BytesIO(raw))
'''


def retain_archived_batches(snapshot, previous):
    """Keep dated records for completed batches whose remote run trees were retired."""
    for batch, old in previous["batches"].items():
        current = snapshot["batches"].get(batch)
        if batch == TL_BATCH or current is None:
            continue
        if set(old["runs"]) - set(current["runs"]) or not current["accounting"]:
            snapshot["batches"][batch] = dict(old, checked_at_utc=old.get("checked_at_utc", previous["checked_at_utc"]))
    return snapshot


def main():
    archived = []
    checksums = read_json(STATUS / "provenance.json")["batches"][TL_BATCH]["artifact_sha256"]
    destinations = {SNAPSHOT.name: SNAPSHOT}
    for batch, cases in ARCHIVE_CASES.items():
        for window in BATCH_WINDOWS[batch]:
            for case in cases:
                tag = f"{batch}_{case}_{window[0]}_{window[1]}_seed{SEED}"
                optuna, prediction, weights = result_paths(case, window)
                paths = {name: optuna / name for name in SEARCH_FILES}
                paths.update({"predictions.pickle": prediction, "weights.pt": weights})
                if batch == TL_BATCH:
                    paths["manifest"] = prediction.with_name(prediction.stem + "_refit_manifest.json")
                    destinations.update({f"{batch}/{path.relative_to(ROOT).as_posix()}": path for path in paths.values()})
                else:
                    destinations.update({f"{batch}/runs/{tag}/{tag}_{name}": path for name, path in paths.items()})
                if all(path.is_file() for path in paths.values()):
                    archived.append(tag)
    setup = {"batches": BATCHES, "archived": archived, "case_orders": ARCHIVE_CASES, "windows": BATCH_WINDOWS,
             "tl_batch": TL_BATCH, "tl_case": TL_CASE, "extended_stride": EXTENDED_STRIDE, "search_files": SEARCH_FILES}
    remote_code = "\n".join(f"{key} = {value!r}" for key, value in setup.items()) + "\n" + REMOTE_SCRIPT
    transfer = ROOT / ".jasmin_transfer.tar.gz"
    with transfer.open("wb") as stream:
        subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=50", JASMIN_HOST,
                        "python3", "-"], input=remote_code.encode(), stdout=stream, check=True)
    with tarfile.open(transfer, "r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            if not member.isfile() or member.name not in destinations:
                raise ValueError(f"Unexpected transfer member: {member.name}")
            target = destinations[member.name]
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source:
                temporary = target.with_suffix(target.suffix + ".incoming")
                with temporary.open("wb") as output:
                    while block := source.read(1024 * 1024):
                        output.write(block)
                if target == SNAPSHOT and SNAPSHOT.exists():
                    merged = retain_archived_batches(read_json(temporary), read_json(SNAPSHOT))
                    temporary.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
                if member.name.startswith(TL_BATCH + "/") and file_hash(temporary) != checksums[target.relative_to(ROOT).as_posix()]:
                    raise ValueError(f"Unexpected rerun checksum: {target}")
                os.replace(temporary, target)
    transfer.unlink()
    print(f"Archived {sum(m.name.endswith('.pickle') for m in members)} new formal predictions.")


if __name__ == "__main__":
    main()
