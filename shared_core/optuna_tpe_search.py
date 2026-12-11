"""Serial complete-space TPE with persisted RNG and retryable pending trials."""

from contextlib import ExitStack, closing
from pathlib import Path
import json, pickle, sqlite3, time, os, socket
import numpy as np
import pandas as pd
import optuna
import torch
from . import pipeline_utils as utils
from .training import prepare_data, fit_and_predict, resolve_params


def calculate_metrics(y_true, y_pred):
    if (
        y_pred.shape != y_true.shape
        or y_pred.ndim != 2
        or not np.isfinite(y_pred).all()
        or not np.isfinite(y_true).all()
    ):
        raise ValueError(
            "Predictions/targets must be finite [sample, lead] arrays of the same shape"
        )
    mse_by_lead = ((y_true - y_pred) ** 2).mean(axis=0)
    if not np.isfinite(mse_by_lead).all():
        raise ValueError(
            "MSE overflowed; inspect the failed trial instead of exporting an infinite score"
        )
    correlations = []
    for lead in range(y_true.shape[1]):
        actual, predicted = y_true[:, lead], y_pred[:, lead]
        correlations.append(
            None
            if np.std(actual) == 0 or np.std(predicted) == 0
            else float(np.corrcoef(actual, predicted)[0, 1])
        )
    return -float(mse_by_lead.mean()), mse_by_lead, correlations


def _dispose_storage(study):
    """Close pooled SQLite handles, including on Windows and failed runs."""
    backend = getattr(study._storage, "_backend", study._storage)
    backend.remove_session()
    backend.engine.dispose()


def _trial_record(trial):
    return {
        "number": trial.number,
        "state": trial.state.name,
        "value": trial.value,
        "params": trial.params,
        "user_attrs": trial.user_attrs,
        "distributions": {
            name: optuna.distributions.distribution_to_json(value)
            for name, value in trial.distributions.items()
        },
    }


def _trial_records(study):
    return [_trial_record(trial) for trial in study.get_trials(deepcopy=False)]


def _save_checkpoint(study, path, manifest_sha256, phase="ready", **details):
    records = _trial_records(study)
    count = details.pop("baseline_count", len(records))
    baseline_hash = details.pop("baseline_hash", utils.json_hash(records[:count]))
    checkpoint = {
        "schema_version": 1,
        "manifest_sha256": manifest_sha256,
        "phase": phase,
        "generation": count,
        "baseline_hash": baseline_hash,
        "sampler": study.sampler,
        **details,
    }
    utils.atomic_pickle(path, checkpoint)
    return checkpoint


def _load_checkpoint(path, manifest_sha256):
    try:
        with Path(path).open("rb") as stream:
            checkpoint = pickle.load(stream)
    except Exception as error:
        raise ValueError(f"Cannot read the persisted sampler state: {path}") from error
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("schema_version") != 1
        or checkpoint.get("manifest_sha256") != manifest_sha256
        or not isinstance(checkpoint.get("sampler"), optuna.samplers.TPESampler)
        or checkpoint.get("phase")
        not in ("ready", "generating", "suggested", "result_ready")
    ):
        raise ValueError(
            "Sampler state schema, manifest or phase does not match this study"
        )
    return checkpoint


def _verify_prefix(study, checkpoint):
    records = _trial_records(study)
    count = checkpoint["generation"]
    if type(count) is not int or count < 0 or len(records) < count:
        raise ValueError(
            "Sampler generation is ahead of the database; RNG reset is forbidden"
        )
    if utils.json_hash(records[:count]) != checkpoint["baseline_hash"]:
        raise ValueError(
            "Committed trial history differs from the sampler generation marker"
        )
    return records, count


def _pending_trial(study, checkpoint):
    records, count = _verify_prefix(study, checkpoint)
    if len(records) != count + 1 or records[-1]["number"] != checkpoint["trial_number"]:
        raise ValueError("Pending sampler generation has a different database trial")
    record = records[-1]
    if (
        record["params"] != checkpoint["params"]
        or record["distributions"] != checkpoint["distributions"]
    ):
        raise ValueError(
            "Pending trial parameters differ from the persisted sampler state"
        )
    return record


def _commit_outcome(study, checkpoint, state_path, manifest_sha256):
    """Idempotently finish a write-ahead result after a crash during DB commit."""
    record = _pending_trial(study, checkpoint)
    outcome = checkpoint["outcome"]
    if record["state"] == "RUNNING":
        if any(
            key not in outcome["attrs"] or outcome["attrs"][key] != value
            for key, value in record["user_attrs"].items()
        ):
            raise ValueError("Pending trial has unrecognized partial attributes")
        trial = optuna.trial.Trial(
            study, study.get_trials(deepcopy=False)[-1]._trial_id
        )
        for key, value in outcome["attrs"].items():
            trial.set_user_attr(key, value)
        if outcome["state"] == "COMPLETE":
            study.tell(checkpoint["trial_number"], outcome["value"])
        else:
            study.tell(checkpoint["trial_number"], state=optuna.trial.TrialState.FAIL)
    elif (
        record["state"] != outcome["state"]
        or record["value"] != outcome["value"]
        or record["user_attrs"] != outcome["attrs"]
    ):
        raise ValueError("Committed result differs from its write-ahead checkpoint")
    return _save_checkpoint(study, state_path, manifest_sha256)


def _read_database(database, expected_name):
    """Read trial provenance without allowing SQLite to create/write files."""
    if not Path(database).is_file():
        raise FileNotFoundError(database)
    with closing(
        sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True)
    ) as connection:
        connection.execute("PRAGMA query_only=ON")
        studies = connection.execute(
            "SELECT study_id, study_name FROM studies"
        ).fetchall()
        if len(studies) != 1 or studies[0][1] != expected_name:
            raise ValueError("Unexpected study identity in the SQLite database")
        study_id = studies[0][0]
        directions = connection.execute(
            "SELECT direction FROM study_directions WHERE study_id=?",
            (study_id,),
        ).fetchall()
        if directions != [("MAXIMIZE",)]:
            raise ValueError("Study must contain one maximizing objective")
        rows = []
        trials = connection.execute(
            "SELECT trial_id, number, state FROM trials WHERE study_id=? ORDER BY number",
            (study_id,),
        ).fetchall()
        for trial_id, number, state in trials:
            values = connection.execute(
                "SELECT objective,value,value_type FROM trial_values WHERE trial_id=?",
                (trial_id,),
            ).fetchall()
            value = None
            if state == "COMPLETE":
                if (
                    len(values) != 1
                    or values[0][0] != 0
                    or values[0][2] != "FINITE"
                    or not np.isfinite(values[0][1])
                ):
                    raise ValueError("A COMPLETE trial has an invalid objective")
                value = values[0][1]
            params, distributions = {}, {}
            for name, internal, raw in connection.execute(
                "SELECT param_name,param_value,distribution_json FROM trial_params WHERE trial_id=?",
                (trial_id,),
            ):
                distribution = optuna.distributions.json_to_distribution(raw)
                params[name] = distribution.to_external_repr(internal)
                distributions[name] = optuna.distributions.distribution_to_json(
                    distribution
                )
            attrs = {
                key: json.loads(raw)
                for key, raw in connection.execute(
                    "SELECT key,value_json FROM trial_user_attributes WHERE trial_id=?",
                    (trial_id,),
                )
            }
            rows.append(
                {
                    "number": number,
                    "state": state,
                    "value": value,
                    "params": params,
                    "user_attrs": attrs,
                    "distributions": distributions,
                }
            )
    return rows


def completed_trials(study):
    return len(
        study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
    )


def study_name(config):
    a, b = config["validation_period"]
    return f"hamcnn_{config['search_version']}_{config['experiment']}_{a}_{b}_seed{config['seed']}"


def suggest_params(trial, space):
    return {
        "lr": trial.suggest_float("lr", *space["lr"], log=True),
        **{k: trial.suggest_categorical(k, v) for k, v in space.items() if k != "lr"},
    }


def execution_info():
    return {
        "host": socket.gethostname(),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "partition": os.environ.get("SLURM_JOB_PARTITION", "local"),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }


def reconcile_sampler(study, checkpoint, state_path, manifest_hash):
    rows, count = _verify_prefix(study, checkpoint)
    phase = checkpoint["phase"]
    if phase == "ready":
        if len(rows) != count or any(r["state"] == "RUNNING" for r in rows):
            raise ValueError("Database advanced beyond persisted RNG checkpoint")
        return checkpoint
    if phase == "generating":
        if len(rows) != count:
            raise ValueError(
                "Interrupted during suggestion: exact RNG position cannot be verified; retain files"
            )
        return _save_checkpoint(study, state_path, manifest_hash)
    record = _pending_trial(study, checkpoint)
    if phase == "suggested":
        if record["state"] != "RUNNING" or set(record["user_attrs"]) - {"execution_attempts"}:
            raise ValueError("Pending retry was modified without a result journal")
        return checkpoint  # Retry exactly the same trial and sampled parameters.
    return _commit_outcome(study, checkpoint, state_path, manifest_hash)


def export_results(study, directory, config):
    count = completed_trials(study)
    best = {
        "config": config,
        "completed_trials": count,
        "best_trial": None,
        "best_score": None,
        "best_params": None,
    }
    if count:
        best.update(
            best_trial=study.best_trial.number,
            best_score=study.best_value,
            sampled_params=study.best_params,
            best_params=resolve_params(study.best_params, config),
        )
    utils.atomic_json(utils.artifact(directory, "best_params.json"), best)
    rows = []
    for trial in study.get_trials(deepcopy=False):
        params = (
            resolve_params(trial.params, config)
            if set(trial.params) == set(config["search_space"])
            else {}
        )
        rows.append(
            {
                "trial_number": trial.number,
                "state": trial.state.name,
                "score": trial.value,
                "mean_mse": -trial.value if trial.value is not None else None,
                **trial.params,
                **params,
                **trial.user_attrs,
            }
        )
    frame = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["trial_number", "state", "score", "mean_mse"])
    temporary = utils.artifact(directory, "trial_summary.csv.tmp")
    frame.to_csv(temporary, index=False)
    utils.replace_output(temporary, utils.artifact(directory, "trial_summary.csv"))
    return best


def run_search(
    config,
    paths,
    run_dir,
    device="cuda",
    *,
    datasets=None,
    fit_predict=None,
    manifest=None,
    after_trial=None,
    should_continue=None,
    publish_results=False,
):
    directory = Path(run_dir)
    fit_predict = fit_and_predict if fit_predict is None else fit_predict
    manifest = utils.runtime_manifest(config, paths) if manifest is None else manifest
    digest = utils.json_hash(manifest)
    state_path = utils.artifact(directory, "sampler_state.pkl")
    with (
        utils.file_lock(utils.artifact(directory, "study.lock")),
        utils.interruption_handler(),
        ExitStack() as resources,
    ):
        utils.ensure_manifest(directory, manifest)
        database = utils.artifact(directory, "optuna_study.db")
        checkpoint = (
            _load_checkpoint(state_path, digest) if state_path.exists() else None
        )
        if checkpoint is not None and not database.exists():
            raise ValueError("Missing database with existing RNG state")
        sampler = (
            checkpoint["sampler"]
            if checkpoint
            else optuna.samplers.TPESampler(
                seed=config["seed"],
                n_startup_trials=config["startup_trials"],
                multivariate=True,
            )
        )
        study = optuna.create_study(
            study_name=study_name(config),
            storage=f"sqlite:///{database.resolve().as_posix()}",
            sampler=sampler,
            load_if_exists=True,
            direction="maximize",
            pruner=optuna.pruners.NopPruner(),
        )
        resources.callback(_dispose_storage, study)
        if checkpoint is None:
            if study.trials:
                raise ValueError("Existing trials without persisted RNG state")
            checkpoint = _save_checkpoint(study, state_path, digest)
        checkpoint = reconcile_sampler(study, checkpoint, state_path, digest)
        if completed_trials(study) > config["target_complete_trials"]:
            raise ValueError("Budget exceeded")
        if completed_trials(study) < config["target_complete_trials"]:
            datasets = prepare_data(config, paths) if datasets is None else datasets
        try:
            while completed_trials(study) < config["target_complete_trials"]:
                if checkpoint["phase"] == "ready":
                    # Boundary check before asking preserves RNG when a worker yields.
                    if should_continue is not None and not should_continue(study, None):
                        break
                    checkpoint = _save_checkpoint(
                        study, state_path, digest, "generating"
                    )
                    trial = study.ask()
                    params = suggest_params(trial, config["search_space"])
                    record = _trial_record(study.get_trials(deepcopy=False)[-1])
                    checkpoint = _save_checkpoint(
                        study,
                        state_path,
                        digest,
                        "suggested",
                        baseline_count=checkpoint["generation"],
                        baseline_hash=checkpoint["baseline_hash"],
                        trial_number=trial.number,
                        params=params,
                        distributions=record["distributions"],
                    )
                sampled = checkpoint["params"]
                number = checkpoint["trial_number"]
                if should_continue is not None and not should_continue(study, sampled):
                    break
                start = time.monotonic()
                info = execution_info()
                trial = optuna.trial.Trial(study, study.get_trials(deepcopy=False)[-1]._trial_id)
                attempts = list(trial.user_attrs.get("execution_attempts", []))
                if attempts and attempts[-1]["state"] == "running":
                    attempts[-1] = {**attempts[-1], "state": "interrupted_on_resume"}
                attempts.append({"state": "running", "started_at": time.time(), **info})
                trial.set_user_attr("execution_attempts", attempts)
                try:
                    prediction, target = fit_predict(sampled, config, datasets, device)
                    if np.shape(prediction) != (
                        config["validation_samples"],
                        config["leading_time"],
                    ):
                        raise ValueError(
                            "Prediction shape differs from configured samples/leads"
                        )
                    score, mse, corr = calculate_metrics(target, prediction)
                    attempts[-1] = {**attempts[-1], "state": "complete",
                                    "elapsed_seconds": time.monotonic() - start}
                    trial.set_user_attr("execution_attempts", attempts)
                    attrs = {
                        "execution_attempts": attempts,
                        "training_mode": config["mode"],
                        "train_samples": len(datasets[0]),
                        "pretrain_samples": len(datasets[1])
                        if datasets[1] is not None
                        else 0,
                        "validation_samples": len(datasets[2]),
                        "fit_and_score_seconds": time.monotonic() - start,
                        "execution": info,
                        "sampling_phase": "random_startup"
                        if completed_trials(study) < config["startup_trials"]
                        else "tpe",
                    }
                    for lead, (error, correlation) in enumerate(zip(mse, corr), 1):
                        attrs[f"mse_lead_{lead:02d}"] = float(error)
                        attrs[f"corr_lead_{lead:02d}"] = correlation
                    checkpoint = _save_checkpoint(
                        study,
                        state_path,
                        digest,
                        "result_ready",
                        baseline_count=checkpoint["generation"],
                        baseline_hash=checkpoint["baseline_hash"],
                        trial_number=number,
                        params=sampled,
                        distributions=checkpoint["distributions"],
                        outcome={"state": "COMPLETE", "value": score, "attrs": attrs},
                    )
                    checkpoint = _commit_outcome(study, checkpoint, state_path, digest)
                except BaseException as error:
                    # Once the result journal exists, leave attributes untouched:
                    # an interrupted tell/ready transition is finished on resume.
                    if checkpoint["phase"] == "suggested":
                        attempts[-1] = {**attempts[-1], "state": "retry_required",
                                        "elapsed_seconds": time.monotonic() - start,
                                        "error": f"{type(error).__name__}: {error}"}
                        trial.set_user_attr("execution_attempts", attempts)
                    raise  # Resource errors never become low objective values or new samples.
                export_results(study, directory, config)
                if after_trial is not None and after_trial(study) is False:
                    break
        finally:
            best = export_results(study, directory, config)
        if best["completed_trials"] == config["target_complete_trials"]:
            validate_search(directory, config)
    return best


def validate_search(directory, config):
    directory = Path(directory)
    manifest = utils.read_json(utils.artifact(directory, "run_config.json"))
    if manifest["config"] != config:
        raise ValueError("Scientific configuration mismatch")
    rows = _read_database(utils.artifact(directory, "optuna_study.db"), study_name(config))
    complete = [r for r in rows if r["state"] == "COMPLETE"]
    if len(complete) != config["target_complete_trials"] or len(complete) != len(rows):
        raise ValueError(
            "Expected exactly the complete budget and no unfinished/failed trials"
        )
    for row in complete:
        resolve_params(row["params"], config)
    best = utils.read_json(utils.artifact(directory, "best_params.json"))
    selected = min(complete, key=lambda r: (-r["value"], r["number"]))
    if (
        best["best_trial"] != selected["number"]
        or best["best_score"] != selected["value"]
        or best["best_params"] != resolve_params(selected["params"], config)
    ):
        raise ValueError("Export differs from database best trial")
    checkpoint = _load_checkpoint(
        utils.artifact(directory, "sampler_state.pkl"), utils.json_hash(manifest)
    )
    if (
        checkpoint["phase"] != "ready"
        or checkpoint["generation"] != len(rows)
        or checkpoint["baseline_hash"] != utils.json_hash(rows)
    ):
        raise ValueError("Final sampler journal is inconsistent")
    return best
