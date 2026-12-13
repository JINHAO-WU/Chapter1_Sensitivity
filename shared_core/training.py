"""FP32 model fitting, data preparation, and transfer-learning helpers for HamCNN."""

import numpy as np
import torch
from skorch import NeuralNet
from skorch.helper import SliceDataset
from torch.utils.data import ConcatDataset

from . import data_utils as du, read_data
from .models import HamCNN


def configure_torch(config):
    torch.set_num_threads(config["cpu_threads"])
    torch.backends.cudnn.deterministic = config["cudnn_deterministic"]
    torch.backends.cudnn.benchmark = config["cudnn_benchmark"]
    torch.backends.cudnn.allow_tf32 = config["cudnn_allow_tf32"]
    torch.backends.cuda.matmul.allow_tf32 = config["matmul_allow_tf32"]


def validate_fields(data, config, label, reference=None, expected_months=None):
    enso = data["enso"]
    months = np.asarray(enso.time.dt.year) * 12 + np.asarray(enso.time.dt.month)
    if enso.ndim != 1 or enso.dims != ("time",) or np.any(np.diff(months) != 1):
        raise ValueError(f"{label}: target must have consecutive unique months")
    if len(months) <= config["input_length"] + config["leading_time"]:
        raise ValueError(f"{label}: insufficient months")
    if expected_months is not None and len(months) != expected_months:
        raise ValueError(f"{label}: unexpected month count")
    for name in config["variables"]:
        field = data[name]
        if (
            field.ndim != 3
            or field.dims[0] != "time"
            or tuple(field.shape[1:]) != tuple(config["field_shape"])
        ):
            raise ValueError(f"{label}/{name}: unexpected grid")
        if not np.array_equal(field.time.values, enso.time.values):
            raise ValueError(f"{label}/{name}: predictor and target timestamps differ")
        for axis in (1, 2):
            other = data["sst"] if reference is None else reference
            if not np.array_equal(
                field[field.dims[axis]].values, other[other.dims[axis]].values
            ):
                raise ValueError(f"{label}/{name}: spatial coordinates differ")
        if not np.isfinite(field.values).all():
            raise ValueError(f"{label}/{name}: nonfinite predictor")
    if not np.isfinite(enso.values).all():
        raise ValueError(f"{label}: nonfinite target")


def align_ohc_months(data):
    if "ohc" not in data:
        return data
    months = {}
    for name in ("enso", "ohc"):
        months[name] = np.asarray(data[name].time.dt.year) * 12 + np.asarray(
            data[name].time.dt.month
        )
        if len(months[name]) < 2 or np.any(np.diff(months[name]) != 1):
            raise ValueError(
                f"{name}: missing/duplicate/nonconsecutive calendar months"
            )
    if not np.array_equal(months["ohc"], months["enso"]):
        raise ValueError(
            "OHC and ENSO year/month sequences differ; refusing relabeling"
        )
    return {**data, "ohc": data["ohc"].assign_coords(time=data["enso"].time)}


def _load_and_close(data):
    for field in data.values():
        field.load()
        field.close()
    return data


def compose_training_datasets(mode, observation_datasets, cmip6_datasets):
    if mode == "obs_only":
        return ConcatDataset(observation_datasets), None
    if mode == "obs_cmip6":
        return ConcatDataset([*observation_datasets, *cmip6_datasets]), None
    if mode == "cmip6_only":
        return ConcatDataset(cmip6_datasets), None
    if mode == "transfer":
        return ConcatDataset(observation_datasets), ConcatDataset(cmip6_datasets)
    raise ValueError(f"Unknown mode: {mode}")


def prepare_data(config, paths):
    obs = _load_and_close(
        read_data.read_observation_data(
            paths["obs_sst"],
            paths["obs_enso"],
            paths.get("obs_ohc"),
            config["lat_range"],
            config["lon_range"],
            config["time_range"],
            include_sst=True,
            include_ohc="ohc" in config["variables"],
        )
    )
    # Legacy "DT01" archive configs require calendar-month alignment between SST and labels.
    if config["experiment"] == "DT01" or config.get("align_sst_months"):
        sst_months = obs["sst"].time.dt.strftime("%Y-%m").values
        label_months = obs["enso"].time.dt.strftime("%Y-%m").values
        if not np.array_equal(sst_months, label_months):
            raise ValueError("Observation SST fields and ENSO labels have different calendar months")
        obs["sst"] = obs["sst"].assign_coords(time=obs["enso"].time)
    obs = align_ohc_months(obs)
    validate_fields(obs, config, "observations", expected_months=1860)
    observations, members = [], []
    if config["mode"] != "cmip6_only":
        for a, b in config["train_periods"]:
            cut = {k: v.sel(time=slice(a, b)) for k, v in obs.items()}
            validate_fields(
                cut,
                config,
                f"training {a}-{b}",
                expected_months=(int(b) - int(a) + 1) * 12,
            )
            observations.append(
                du.make_dataset(
                    cut,
                    config["variables"],
                    config["input_length"],
                    config["leading_time"],
                )
            )
    for member in config["members"]:
        data = _load_and_close(
            read_data.read_observation_data(
                paths[f"sst:{member}"],
                paths[f"enso:{member}"],
                None,
                config["lat_range"],
                config["lon_range"],
                (None, None),  # Read the complete CMIP6 member time range.
            )
        )
        validate_fields(data, config, member, reference=obs["sst"], expected_months=1980)
        members.append(
            du.make_dataset(
                data,
                config["variables"],
                config["input_length"],
                config["leading_time"],
            )
        )
    a, b = config["validation_period"]
    validation = {k: v.sel(time=slice(a, b)) for k, v in obs.items()}
    validate_fields(validation, config, "target window", expected_months=360)
    valid = du.make_dataset(
        validation, config["variables"], config["input_length"], config["leading_time"]
    )
    if len(valid) != config["validation_samples"]:
        raise ValueError("Unexpected validation sample count")
    train, pretrain = compose_training_datasets(config["mode"], observations, members)
    return train, pretrain, valid


def resolve_params(sampled, config):
    if set(sampled) != set(config["search_space"]):
        raise ValueError("Sampled parameter keys differ from common space")
    if (
        not config["search_space"]["lr"][0]
        <= sampled["lr"]
        <= config["search_space"]["lr"][1]
    ):
        raise ValueError("Learning rate outside common space")
    if not np.isfinite(sampled["lr"]):
        raise ValueError("Learning rate must be finite")
    for name in config["search_space"]:
        if name == "lr":
            continue
        if sampled[name] not in config["search_space"][name]:
            raise ValueError(f"{name} outside common space")
    return dict(sampled)


def make_net(params, config, device):
    return NeuralNet(
        module=HamCNN,
        module__input_channels=config["input_length"] * len(config["variables"]),
        module__leading_time=config["leading_time"],
        module__field_shape=tuple(config["field_shape"]),
        **{f"module__{k}": params[k] for k in ("M_1", "M_2", "M_3", "N_Num")},
        criterion=torch.nn.MSELoss,
        optimizer={"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}[params["optimizer"]],
        lr=params["lr"],
        optimizer__weight_decay=config["optimizer_settings"][params["optimizer"]]["weight_decay"],
        optimizer__betas=tuple(config["optimizer_settings"][params["optimizer"]]["betas"]),
        optimizer__eps=config["optimizer_settings"][params["optimizer"]]["eps"],
        max_epochs=params["max_epochs"],
        batch_size=params["batch_size"],
        iterator_train__shuffle=True,
        train_split=None,
        device=device,
        verbose=0,
    )


def fit_trial(net, train, pretrain, config, params):
    """Fit one trial; for transfer learning, pretrain on CMIP6 then reset optimizer/history before fine-tuning."""
    if pretrain is not None:
        # Match pretraining epochs to sampled max_epochs when same_as_finetuning is enabled.
        pretrain_epochs = (
            params["max_epochs"]
            if config.get("pretrain_epoch_rule") == "same_as_finetuning"
            else config["pretrain_epochs"]
        )
        net.set_params(
            max_epochs=pretrain_epochs, iterator_train__shuffle=False
        )
        net.fit(SliceDataset(pretrain, idx=0), SliceDataset(pretrain, idx=1))
        net.max_epochs = params["max_epochs"]
        net.iterator_train__shuffle = True
        net.initialize_optimizer()
        net.initialize_history()
        net.partial_fit(SliceDataset(train, idx=0), SliceDataset(train, idx=1))
    else:
        net.fit(SliceDataset(train, idx=0), SliceDataset(train, idx=1))


def fit_and_predict(sampled, config, datasets, device):
    configure_torch(config)
    du.set_random_seed(config["seed"])
    params = resolve_params(sampled, config)
    net = make_net(params, config, device)
    try:
        fit_trial(net, *datasets[:2], config, params)
        prediction = np.asarray(net.predict(SliceDataset(datasets[2], idx=0)))
        target = np.stack([datasets[2][i][1].numpy() for i in range(len(datasets[2]))])
        return prediction, target
    finally:
        del net
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
