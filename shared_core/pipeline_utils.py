"""Small portable helpers for provenance, atomic outputs and process locks."""

from contextlib import contextmanager
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import hashlib
import json
import os
import pickle
import signal
import time
import uuid


SHARED_CORE_DIR = Path(__file__).resolve().parent
CORE_SOURCE_FILES = (
    "data_utils.py",
    "models.py",
    "optuna_tpe_search.py",
    "pipeline_utils.py",
    "read_data.py",
    "training.py",
)


def canonical_json(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        default=str,
    )


def json_hash(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def replace_output(temporary, destination):
    """Bounded retry for short OneDrive/antivirus rename contention on Windows."""
    for attempt in range(6):
        try:
            Path(temporary).replace(destination)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 5:
                raise
            time.sleep(0.1 * (2**attempt))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(
                value,
                stream,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
                default=str,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        replace_output(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_pickle(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as stream:
            pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        replace_output(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def file_lock(path):
    """Persistent file, transient OS lock: existence is not an active-lock test."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another task holds the lock: {path}") from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@contextmanager
def transaction_lock(path, timeout=120):
    """Wait briefly for a queue transaction; study ownership stays nonblocking."""
    deadline = time.monotonic() + timeout
    while True:
        lock = file_lock(path)
        try:
            lock.__enter__()
            break
        except RuntimeError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)
    try:
        yield
    finally:
        lock.__exit__(None, None, None)


def package_versions():
    result = {}
    for name in (
        "torch",
        "optuna",
        "skorch",
        "numpy",
        "pandas",
        "xarray",
        "scikit-learn",
        "scipy",
        "netCDF4",
    ):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            raise RuntimeError(f"Required package is missing: {name}")
    return result


def source_hashes(stage="search", extra_files=()):
    """Hash all six shared_core modules plus any caller-specified scripts."""
    hashes = {
        f"shared_core/{name}": file_hash(SHARED_CORE_DIR / name)
        for name in CORE_SOURCE_FILES
    }
    for label, path in extra_files:
        hashes[label] = file_hash(path)
    return hashes


_DATA_FINGERPRINT_CACHE = {}


def data_fingerprints(paths):
    result = {}
    for name, raw_path in paths.items():
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Required data file is missing: {path}")
        # Contents, not just timestamps: detect changed data with identical names.
        stat = path.stat()
        key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
        if key not in _DATA_FINGERPRINT_CACHE:
            _DATA_FINGERPRINT_CACHE[key] = file_hash(path)
        result[name] = {
            "path": str(path.resolve()),
            "size_bytes": stat.st_size,
            "sha256": _DATA_FINGERPRINT_CACHE[key],
        }
    return result


def runtime_manifest(config, paths, stage="search"):
    return {
        "schema_version": 1,
        "config": config,
        "data_files": data_fingerprints(paths),
        "source_sha256": source_hashes(stage),
        "packages": package_versions(),
    }


def ensure_manifest(directory, manifest):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = artifact(directory, "run_config.json")
    if path.exists():
        if read_json(path) != manifest:
            raise ValueError(
                f"Configuration/source/data/environment conflict: {path}. Use a new VERSION."
            )
    elif any(
        p != artifact(directory, "study.lock") for p in directory.iterdir()
    ):
        raise ValueError(f"Unverified outputs without a manifest: {directory}")
    else:
        atomic_json(path, manifest)


def artifact(directory, suffix):
    return Path(directory) / suffix


def task_index(manual_index, total):
    raw = os.environ.get("SLURM_ARRAY_TASK_ID")
    index = manual_index if raw is None else int(raw)
    if type(index) is not int or not 0 <= index < total:
        raise ValueError(f"Task index must be in 0..{total - 1}, got {index!r}")
    return index


class TaskInterrupted(RuntimeError):
    pass


@contextmanager
def interruption_handler():
    def stop(signum, frame):
        raise TaskInterrupted(
            f"Received signal {signum}; preserve completed work and resume later"
        )

    old = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)
