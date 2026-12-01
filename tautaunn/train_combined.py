# coding: utf-8

from __future__ import annotations

import os
import re
import json
import time
import pickle
import shutil
import hashlib
from collections import defaultdict
from getpass import getuser
from copy import deepcopy
from typing import Any
import matplotlib.pyplot as plt
import shap
import ternary
from sklearn.metrics import roc_curve, auc, confusion_matrix, classification_report
import seaborn as sns

import numpy as np
import tensorflow as tf
from law.util import human_duration
from tabulate import tabulate

from tautaunn.multi_dataset import MultiDataset
from tautaunn.tf_util import (
    get_device, ClassificationModelWithValidationBuffers, L2Metric, ReduceLRAndStop, CycleLR, EmbeddingEncoder,
    LivePlotWriter, FadeInLayer,
)
from tautaunn.util import load_sample_root, calc_new_columns, create_model_name, transform_data_dir_cache, get_indices
from tautaunn.config import (
    Sample, activation_settings, dynamic_columns, dynamic_columns_2024, embedding_expected_inputs, regression_sets, cont_feature_sets,
    cat_feature_sets, lbn_sets, sample_sets
)
from tautaunn.lbn import LBNLayer, LBNInputSelection
from tensorflow.keras import backend as K
from sklearn.utils.class_weight import compute_class_weight

this_dir = os.path.dirname(os.path.realpath(__file__))

# whether to use a gpu
use_gpu: bool = True
# forces deterministic behavior on gpus, which can be slower, but it is observed on some gpus that weird numeric effects
# can occur (e.g. all batches are fine, and then one batch leads to a tensor being randomly transposed, or operations
# not being applied at all), and whether the flag is needed or not might also depend on the tf and cuda version
deterministic_ops: bool = True
# run in eager mode (for proper debugging, also consider decorating methods in question with @util.debug_layer)
eager_mode: bool = False
# whether to jit compile via xla (not working on GPU right now)
jit_compile: bool = False
# limit the cpu to a reduced number of threads
limit_cpus: bool | int = False
# profile the training
run_profiler: bool = False
# data directories per year
data_dirs: dict[str, str] = {
    "2016": os.environ["TN_SKIMS_2016"],
    "2016APV": os.environ["TN_SKIMS_2016APV"],
    "2017": os.environ["TN_SKIMS_2017"],
    "2018": os.environ["TN_SKIMS_2018"],
    "2022": os.environ["TN_SKIMS_2022"],
    "2022EE": os.environ["TN_SKIMS_2022EE"],
    "2023": os.environ["TN_SKIMS_2023"],
    "2023BPix": os.environ["TN_SKIMS_2023BPix"],
    "2024": os.environ["TN_SKIMS_2024"]
}
precounter_dirs: dict[str, str] = {
    "2022": os.environ["PRECOUNTER_2022"],
    "2022EE": os.environ["PRECOUNTER_2022EE"],
    "2023": os.environ["PRECOUNTER_2023"],
    "2023BPix": os.environ["PRECOUNTER_2023BPix"],
    "2024": os.environ["PRECOUNTER_2024"],
}
dense_prev: tf.keras.layers.Layer | None = None
# cache dir for data
cache_dir: str | None = os.path.join(os.environ["TN_DATA_DIR"], "cache")
# where tensorboard logs should be written
tensorboard_dir: str | None = os.getenv("TN_TENSORBOARD_DIR", os.path.join(os.environ["TN_DATA_DIR"], "tensorboard"))
# model save dir
model_dir: str = os.getenv("TN_MODEL_DIR", os.path.join(this_dir, "models"))
# fallback model save dir (in case kerberos permissions were lost in the meantime)
model_fallback_dir: str | None = f"/tmp/{getuser()}/models"

# apply settings
device = get_device(device="gpu" if use_gpu else "cpu", num_device=0)
if use_gpu and "gpu" not in device._device_name.lower():
    use_gpu = False
if use_gpu and deterministic_ops:
    tf.config.experimental.enable_op_determinism()
if limit_cpus:
    tf.config.threading.set_intra_op_parallelism_threads(int(limit_cpus))
    tf.config.threading.set_inter_op_parallelism_threads(int(limit_cpus))
if eager_mode:
    # note: running the following with False would still trigger partial eager mode in keras
    tf.config.run_functions_eagerly(eager_mode)

def train(
    model_name: str | None = None,
    model_prefix: str = "hbtres",
    model_suffix: str = "",
    data_dirs: dict[str, str] = data_dirs,
    cache_dir: str | None = cache_dir,
    tensorboard_dir: str | None = tensorboard_dir,
    tensorboard_version: str | None = None,
    clear_existing_tensorboard: bool = True,
    model_dir: str = model_dir,
    model_fallback_dir: str | None = model_fallback_dir,
    samples: list[Sample] = [],
    #     Sample("ggHH_kl_1_kt_1_c2_0_hbbhtt", year="2022EE", category="boosted", version="Prod_26_03", label=0, spin=0, mass=250.0),
    #     Sample("DYto2L-2Jets_MLL-50_ext1", year="2022EE", category="boosted", version="Prod_26_03", label=1),
    #     # Sample("DYto2L-2Jets_MLL-50_0J", year="2022EE", category="boosted_loose", version="miniProd_25_03", label=1),
    #     Sample("DYto2L-2Jets_MLL-50_1J", year="2022EE", category="boosted", version="Prod_26_03", label=1),
    #     Sample("DYto2L-2Jets_MLL-50_2J", year="2022EE", category="boosted", version="Prod_26_03", label=1),
    #     # Sample("DYto2L-2Jets_MLL-50_PTLL-40to100_1J", year="2022EE", category="boosted_loose", version="miniProd_25_03", label=1),
    #     Sample("DYto2L-2Jets_MLL-50_PTLL-40to100_2J", year="2022EE", category="boosted", version="Prod_26_03", label=1),
    #     # Sample("DYto2L-2Jets_MLL-50_PTLL-100to200_1J", year="2022EE", category="boosted_loose", version="miniProd_25_03", label=1),
    #     Sample("DYto2L-2Jets_MLL-50_PTLL-100to200_2J", year="2022EE", category="boosted", version="Prod_26_03", label=1),
    #     Sample("DYto2L-2Jets_MLL-50_PTLL-200to400_1J", year="2022EE", category="boosted", version="Prod_26_03", label=1),
    #     Sample("DYto2L-2Jets_MLL-50_PTLL-200to400_2J", year="2022EE", category="boosted", version="Prod_26_03", label=1),
    #     Sample("DYto2L-2Jets_MLL-50_PTLL-400to600_1J", year="2022EE", category="boosted", version="Prod_26_03", label=1),
    #     Sample("DYto2L-2Jets_MLL-50_PTLL-400to600_2J", year="2022EE", category="boosted", version="Prod_26_03", label=1),
    #     Sample("DYto2L-2Jets_MLL-50_PTLL-600_1J", year="2022EE", category="boosted", version="Prod_26_03", label=1),
    #     Sample("DYto2L-2Jets_MLL-50_PTLL-600_2J", year="2022EE", category="boosted", version="Prod_26_03", label=1),
    #     Sample("TTto2L2Nu", year="2022EE", category="boosted", version="Prod_26_03", label=1),
    #     Sample("TTtoLNu2Q", year="2022EE", category="boosted", version="Prod_26_03", label=1),
    #     Sample("TTto4Q", year="2022EE", category="boosted", version="Prod_26_03", label=1),
    #     # Sample("WtoLNu-2Jets", year="2022EE", category="boosted_loose", version="miniProd_25_03", label=1),
    #     # Sample("WtoLNu-2Jets_PTLNu-40to100_1J", year="2022EE", category="boosted_loose", version="miniProd_25_03", label=1),
    #     Sample("WtoLNu-2Jets_PTLNu-40to100_2J", year="2022EE", category="boosted", version="Prod_26_03", label=1),
    #     # Sample("WtoLNu-2Jets_PTLNu-100to200_1J", year="2022EE", category="boosted_loose", version="miniProd_25_03", label=1),
    #     Sample("WtoLNu-2Jets_PTLNu-100to200_2J", year="2022EE", category="boosted", version="Prod_26_03", label=1),
    #     # Sample("WtoLNu-2Jets_PTLNu-200to400_1J", year="2022EE", category="boosted_loose", version="miniProd_25_03", label=1),
    #     Sample("WtoLNu-2Jets_PTLNu-200to400_2J", year="2022EE", category="boosted", version="Prod_26_03", label=1),
    #     # Sample("WtoLNu-2Jets_PTLNu-400to600_1J", year="2022EE", category="boosted_loose", version="miniProd_25_03", label=1),
    #     Sample("WtoLNu-2Jets_PTLNu-400to600_2J", year="2022EE", category="boosted", version="Prod_26_03", label=1),
    #     Sample("WtoLNu-2Jets_PTLNu-600_1J", year="2022EE", category="boosted", version="Prod_26_03", label=1),
    #     Sample("WtoLNu-2Jets_PTLNu-600_2J", year="2022EE", category="boosted", version="Prod_26_03", label=1),
    # ],
    # names of classes
    class_names: dict[int, str] = {
        0: "HH",
        1: "Bkg",
    },
    # additional columns to load
    extra_columns: list[str] = [
        "event", "genWeight", "puWeight",
        # 'trigSF',"DYstitchWeight", 
        "idAndIsoAndFakeSF", "bTagweightReshape", "PrescaleWeight_PNetTauTau0p03"
    ],
    # selections to apply before training
    selections: str | list[str] | dict[str, list[str]] = [
        "nbjetscand > 1",
        "nleps == 0",
        "isOS == 1",
        "PuppiMET_covXX >= 0",
        "PuppiMET_covYY >= 0",
        "dau2_tauIdVSjet >= 5",
        (
            "(pairType == 0) | "
            "(pairType == 1) | "
            "((pairType == 2) & (dau1_tauIdVSjet >= 5))"
        ),
    ],
    # categorical input features for the network
    cat_input_names: list[str] = [
        "dau1_DM", "dau2_DM", "dau1_charge", "dau2_charge", "hasBoostedAK8",
    ],
    # continuous input features to the network
    cont_input_names: list[str] = [
        "dau1_pt", "dau1_eta", "dau2_pt", "dau2_eta",
        "Htt_svfit_mass", "Htt_svfit_pt", "fatbjet_pt", "fatbjet_msoftdrop",
        "HH_svfit_mass_msoftdrop", "HH_svfit_pt", "HH_svfit_eta",
        "Htt_svfit_Hbb_softdrop_deltaEta", "Htt_svfit_Hbb_softdrop_deltaPhi", "dau1_dau2_deltaEta", "dau1_dau2_deltaPhi", 
        "Hbb_dau1_deltaR", "Hbb_dau2_deltaR"
    ],
    # number of layers and units
    units: list[int] = [128] * 5,
    # connection type, "fcn", "res", or "dense"
    connection_type: str = "fcn",
    # dimension of the embedding layer output will be embedding_output_dim x len(cat_input_names)
    embedding_output_dim: int = 5,
    # activation function after each hidden layer
    activation: str = "elu",
    # scale for the l2 loss term (which is already normalized to the number of weights)
    l2_norm: float = 500.0,
    # dropout percentage
    dropout_rate: float = 0.3,
    # batch norm between layers
    batch_norm: bool = True,
    # batch size
    batch_size: int = 4096,
    # validation batch size, when 0, use the same as batch_size
    validation_batch_size: int = 0,
    # name of the optimizer to use
    optimizer: str = "adam",
    # learning rate to start with
    learning_rate: float = 1e-3,
    # half the learning rate if the validation loss hasn't improved in this many validation steps
    learning_rate_patience: int = 10,
    # stop training if the validation loss hasn't improved since this many validation steps
    early_stopping_patience: int = 15,
    # whether or not to use cyclical learning rate with default settings
    cycle_lr: bool = False,
    # maximum number of epochs to even cap early stopping
    max_epochs: int = 10000,
    # how frequently to calulcate the validation loss
    validate_every: int = 1200,
    # add the year of the sample as a categorical input
    parameterize_year: bool = False,
    # add the generator spin for the signal samples as categorical input -> network parameterized in spin
    parameterize_spin: bool = False,
    # add the generator mass for the signal samples as continuous input -> network parameterized in mass
    parameterize_mass: bool = False,
    # add the generator kl for the signal samples as continuous input -> network parameterized in kl
    parametrize_kl: bool = True,
    # the name of a regression config set to use
    regression_set: str | None = None,
    # the name of the lbn set to use
    lbn_set: str | None = None,
    # number of folds
    n_folds: int = 5,
    # number of the fold to train for
    fold_index: int = 0,
    # fraction of events to use for validation, relative to number of events in the training folds
    validation_fraction: float = 0.25,
    # seed for random number generators, if None, uses fold_index + 1
    seed: int | None = None,
    # whether to skip shap plot production
    skip_shap_plots: bool = False,
    # whether to plot loss
    plot_loss: bool = True,
    # whether to plot ternary plot
    plot_ternary: bool = False,
    # whether to plot ROC curve
    plot_roc: bool = True,
    # whether to plot confusion matrix
    plot_cm: bool = True,
    # whether to save history
    save_history: bool = True,
) -> tuple[tf.keras.Model, str] | None:
    # some checks
    assert units
    unique_labels: set[int] = {sample.label for sample in samples}
    n_classes: int = len(unique_labels)
    assert n_classes > 1
    assert len(class_names) == n_classes
    assert all(label in class_names for label in unique_labels)
    assert "mass" not in cont_input_names
    assert "spin" not in cat_input_names
    assert "year" not in cat_input_names
    assert 0 <= fold_index < n_folds
    assert 0 < validation_fraction < 1
    assert optimizer in ["adam", "adamw"]
    assert len(samples) == len(set(samples))
    assert all(sample.year in data_dirs for sample in samples)
    regression_cfg = regression_sets[regression_set] if regression_set else None
    if regression_cfg:
        assert fold_index in regression_cfg.model_files
        assert os.path.exists(regression_cfg.model_files[fold_index])
        reg_cont_input_names = list(cont_feature_sets[regression_cfg.cont_feature_set])
        reg_cat_input_names = list(cat_feature_sets[regression_cfg.cat_feature_set])
        assert "mass" not in reg_cont_input_names
        assert "spin" not in reg_cat_input_names
        assert "year" not in reg_cat_input_names
    lbn_cfg = lbn_sets[lbn_set] if lbn_set else None

    # combined parametrization decisions
    parameterize_year_any = parameterize_year or (regression_cfg and regression_cfg.parameterize_year)
    parameterize_spin_any = parameterize_spin or (regression_cfg and regression_cfg.parameterize_spin)
    parameterize_mass_any = parameterize_mass or (regression_cfg and regression_cfg.parameterize_mass)
    parametrize_kl_any = parametrize_kl or (regression_cfg and regression_cfg.parametrize_kl)

    # conditionally change arguments
    if seed is None:
        seed = fold_index + 1

    # copy mutables to avoid side effects
    samples = deepcopy(samples)
    class_names = deepcopy(class_names)
    extra_columns = deepcopy(extra_columns)
    selections = deepcopy(selections)
    cat_input_names = deepcopy(cat_input_names)
    cont_input_names = deepcopy(cont_input_names)
    units = deepcopy(units)

    # construct a model name
    model_name = create_model_name(
        model_name=model_name,
        model_prefix=model_prefix,
        model_suffix=model_suffix,
        embedding_output_dim=embedding_output_dim,
        units=units,
        connection_type=connection_type,
        activation=activation,
        batch_norm=batch_norm,
        l2_norm=l2_norm,
        dropout_rate=dropout_rate,
        batch_size=batch_size,
        learning_rate=learning_rate,
        cycle_lr=cycle_lr,
        optimizer=optimizer,
        parameterize_year=parameterize_year,
        parameterize_spin=parameterize_spin,
        parameterize_mass=parameterize_mass,
        parametrize_kl=parametrize_kl,
        regression_set=regression_set,
        lbn_set=lbn_set,
        fold_index=fold_index,
        seed=seed,
    )

    # some logs
    print(f"building and training model {model_name}")
    if cache_dir:
        print(f"using cache directory {cache_dir}")
    print("")

    # set the seed to everything (Python, NumPy, TensorFlow, Keras)
    tf.keras.utils.set_random_seed(fold_index * 100 + seed)

    # join selections int strings, mapped to years
    years = sorted(set(sample.year for sample in samples))
    if not isinstance(selections, dict):
        selections = {year: selections for year in years}
    for year, _selections in selections.items():
        if isinstance(_selections, list):
            _selections = " & ".join(map("({})".format, _selections))
        selections[year] = _selections
    if (uncovered_years := set(years) - set(selections)):
        raise ValueError(f"selections for years {uncovered_years} are missing")

    # extend input names by that of regression and lbn
    combined_cont_input_names = list(cont_input_names)
    combined_cat_input_names = list(cat_input_names)
    if regression_cfg:
        for name in reg_cont_input_names:
            if name not in combined_cont_input_names:
                combined_cont_input_names.append(name)
        for name in reg_cat_input_names:
            if name not in combined_cat_input_names:
                combined_cat_input_names.append(name)
    if lbn_cfg:
        for name in lbn_cfg.input_features:
            if name and name not in combined_cont_input_names:
                combined_cont_input_names.append(name)
    # check for duplicates
    assert len(combined_cont_input_names) == len(set(combined_cont_input_names))
    assert len(combined_cat_input_names) == len(set(combined_cat_input_names))

    # determine which columns to read
    columns_to_read = set()
    for name in combined_cont_input_names + combined_cat_input_names:
        columns_to_read.add(name)
    # column names in selections strings
    for selection_str in selections.values():
        columns_to_read |= set(re.findall(r"[a-zA-Z_][\w_]*", selection_str))
    # extra columns
    columns_to_read |= set(extra_columns)
    # expand dynamic columns, keeping track of those that are needed
    if "2024" in years:
        print("Using 2024 dynamic columns")
        all_dyn_names = set(dynamic_columns_2024)
        dyn_names = set()
        while (to_expand := columns_to_read & all_dyn_names):
            for name in to_expand:
                columns_to_read |= set(dynamic_columns_2024[name][0])
            columns_to_read -= to_expand
            dyn_names |= to_expand

        # order dynamic columns to be added
        all_dyn_names = list(dynamic_columns_2024)
        dyn_names = sorted(dyn_names, key=all_dyn_names.index)
    else:
        all_dyn_names = set(dynamic_columns)
        dyn_names = set()
        while (to_expand := columns_to_read & all_dyn_names):
            for name in to_expand:
                columns_to_read |= set(dynamic_columns[name][0])
            columns_to_read -= to_expand
            dyn_names |= to_expand

        # order dynamic columns to be added
        all_dyn_names = list(dynamic_columns)
        dyn_names = sorted(dyn_names, key=all_dyn_names.index)

    # scan samples and their labels to construct relative weights such that each class starts with equal importance
    labels_to_samples: dict[int, list[str]] = defaultdict(list)
    for sample in samples:
        labels_to_samples[sample.label].append(sample.name)

    # lists for collection data to be forwarded into the MultiDataset
    cont_inputs_train, cont_inputs_valid = [], []
    cat_inputs_train, cat_inputs_valid = [], []
    labels_train, labels_valid = [], []
    event_weights_train, event_weights_valid = [], []

    # keep track of yield factors
    yield_factors: dict[str, float] = {}

    # prepare fold indices to use
    train_fold_indices: list[int] = [i for i in range(n_folds) if i != fold_index]

    # helper to flatten rec arrays
    flatten_rec = lambda r, t: r.astype([(n, t) for n in r.dtype.names], copy=False).view(t).reshape((-1, len(r.dtype)))

    # check if data is cached
    data_is_cached = False
    if cache_dir:
        cache_key = [
            tuple(sample.hash_values for sample in samples),
            tuple(transform_data_dir_cache(data_dirs[year]) for year in sorted(years)),
            tuple(sorted(selections[year]) for year in sorted(years)),
            sorted(columns_to_read),
            combined_cont_input_names,
            combined_cat_input_names,
            n_classes,
            parameterize_year_any,
            parameterize_mass_any,
            parametrize_kl_any,
            parameterize_spin_any,
            n_folds,
            fold_index,
            validation_fraction,
            seed,
        ]
        cache_hash = hashlib.sha256(str(cache_key).encode("utf-8")).hexdigest()[:10]
        cache_file = os.path.join(cache_dir, f"alldata_{cache_hash}.pkl")
        data_is_cached = os.path.exists(cache_file)

    if data_is_cached:
        # read data from cache
        print(f"loading all data from {cache_file}")
        with open(cache_file, "rb") as f:
            (
                cont_inputs_train,
                cont_inputs_valid,
                cat_inputs_train,
                cat_inputs_valid,
                labels_train,
                labels_valid,
                event_weights_train,
                event_weights_valid,
                yield_factors,
            ) = pickle.load(f)

    else:
        print(f"dataset is not cached, loading samples to write {cache_file}")

        # loop through samples
        for sample in samples:
            rec = load_sample_root(
                data_dirs[sample.year],
                precounter_dirs[sample.year],
                sample,
                list(columns_to_read),
                selections[sample.year],
                cache_dir=cache_dir,
            )
            n_events = len(rec)

            # add dynamic columns
            if sample.year=='2024':
                rec = calc_new_columns(rec, {name: dynamic_columns_2024[name] for name in dyn_names})
            else:
                rec = calc_new_columns(rec, {name: dynamic_columns[name] for name in dyn_names})

            # prepare arrays
            cont_inputs = flatten_rec(rec[combined_cont_input_names], np.float32)
            cat_inputs = flatten_rec(rec[combined_cat_input_names], np.int32)
            labels = np.zeros((n_events, n_classes), dtype=np.float32)
            labels[:, sample.label] = 1

            # add year, spin and mass if given
            if parameterize_year_any:
                cat_inputs = np.append(
                    cat_inputs,
                    (np.ones(n_events, dtype=np.int32) * sample.year_flag)[:, None],
                    axis=1,
                )
            if parameterize_mass_any:
                cont_inputs = np.append(
                    cont_inputs,
                    (np.ones(n_events, dtype=np.float32) * sample.mass)[:, None],
                    axis=1,
                )
            if parametrize_kl_any:
                cont_inputs = np.append(
                    cont_inputs,
                    (np.ones(n_events, dtype=np.float32) * sample.kl)[:, None],
                    axis=1,
                )
            if parameterize_spin_any:
                cat_inputs = np.append(
                    cat_inputs,
                    (np.ones(n_events, dtype=np.int32) * sample.spin)[:, None],
                    axis=1,
                )

            # lookup all number of events used during training using event number and fold indices
            last_digit = rec["event"] % n_folds
            all_train_indices = np.where(np.any(last_digit[..., None] == train_fold_indices, axis=1))[0]
            # randomly split according to validation_fraction into actual training and validation indices
            val_frac_set = validation_fraction
            if len(all_train_indices) < 2:
                continue
            if len(all_train_indices) < 4:
                val_frac_set = 0.5
            valid_indices = np.random.choice(
                all_train_indices,
                size=int(len(all_train_indices) *  val_frac_set),
                replace=False,
            )
            train_indices = np.setdiff1d(all_train_indices, valid_indices)

            # fill dataset lists
            cont_inputs_train.append(cont_inputs[train_indices])
            cont_inputs_valid.append(cont_inputs[valid_indices])

            cat_inputs_train.append(cat_inputs[train_indices])
            cat_inputs_valid.append(cat_inputs[valid_indices])

            labels_train.append(labels[train_indices])
            labels_valid.append(labels[valid_indices])

            event_weights = np.array([sample.loss_weight] * len(rec), dtype="float32")
            event_weights_train.append(event_weights[train_indices][..., None])
            event_weights_valid.append(event_weights[valid_indices][..., None])

            # store the yield factor for later use
            yield_factors[sample.name] = np.abs((rec["puWeight"] * rec["genWeight"] / rec["sum_weights"]).sum())

        if cache_dir:
            # cache data
            print(f"caching all data to {cache_file}")
            cache_data = (
                cont_inputs_train,
                cont_inputs_valid,
                cat_inputs_train,
                cat_inputs_valid,
                labels_train,
                labels_valid,
                event_weights_train,
                event_weights_valid,
                yield_factors,
            )
            os.makedirs(os.path.dirname(cache_file), exist_ok=True)
            with open(cache_file, "wb") as f:
                pickle.dump(cache_data, f)

    # compute batch weights that ensures that each class is equally represented in each batch
    # and that samples within a class are weighted according to their yield
    batch_weights: list[float] = []
    for label, _samples in labels_to_samples.items():
        if label == 0 or label == 3:
            # signal samples are to be drawn equally often
            batch_weights += [1 / len(_samples)] * len(_samples)
        else:
            # repeat backgrounds according to their yield in that class
            sum_yield_factors = sum(yield_factors[sample] if sample in yield_factors else 0. for sample in _samples)
            for sample in _samples:
                batch_weights.append((yield_factors[sample] if sample in yield_factors else 0.) / sum_yield_factors)

    # compute weights to be applied to validation events to resemble the batch composition seen during training
    n_events_valid = list(map(len, event_weights_valid))
    sum_events_valid = sum(n_events_valid)
    sum_batch_weights = sum(batch_weights)
    composition_weights_valid: list[float] = [
        batch_weight / len(event_weights) * sum_events_valid / sum_batch_weights
        for batch_weight, event_weights in zip(batch_weights, event_weights_valid)
    ]
    # multiply to the original weights
    for i in range(len(event_weights_valid)):
        event_weights_valid[i] = event_weights_valid[i] * composition_weights_valid[i]

    # count number of training and validation events per class
    events_per_class = {
        label: (
            int(sum(sum(labels[:, label]) for labels in labels_train)),
            int(sum(sum(labels[:, label]) for labels in labels_valid)),
        )
        for label in unique_labels
    }

    # indices of dnn input names
    dnn_cont_input_indices = get_indices(combined_cont_input_names, cont_input_names)
    dnn_cat_input_indices = get_indices(combined_cat_input_names, cat_input_names)

    # determine contiuous input means and variances for the dnn inputs
    dnn_input_gen = lambda: ((inp[:, dnn_cont_input_indices], bw) for inp, bw in zip(cont_inputs_train, batch_weights))
    dnn_cont_input_means = (
        np.sum(np.concatenate([inp * bw / inp.shape[0] for inp, bw in dnn_input_gen()]), axis=0) /
        sum(batch_weights)
    )
    dnn_cont_input_vars = (
        np.sum(np.concatenate([inp**2 * bw / inp.shape[0] for inp, bw in dnn_input_gen()]), axis=0) /
        sum(batch_weights)
    ) - dnn_cont_input_means**2

    # finite check
    if np.any(~np.isfinite(dnn_cont_input_means)) or np.any(~np.isfinite(dnn_cont_input_vars)):
        print("WARNING: non-finite means or variances detected in continuous inputs, starting debugger")
        from IPython import embed; embed()  # noqa

    # get lists of embedded feature values
    possible_cat_input_values = [deepcopy(embedding_expected_inputs[name]) for name in cat_input_names]

    # handle year
    if parameterize_year_any:
        combined_cat_input_names.append("year")
    if parameterize_year:
        cat_input_names.append("year")
        dnn_cat_input_indices.append(len(combined_cat_input_names) - 1)
        # add to possible embedding values
        possible_cat_input_values.append(embedding_expected_inputs["year"])
    if regression_cfg and regression_cfg.parameterize_year:
        reg_cat_input_names.append("year")

    # handle masses
    masses = sorted(float(sample.mass) for sample in samples if sample.mass >= 0)
    if parameterize_mass_any:
        assert len(masses) > 0
        combined_cont_input_names.append("mass")
    if parameterize_mass:
        cont_input_names.append("mass")
        dnn_cont_input_indices.append(len(combined_cont_input_names) - 1)
        # add unweighted means and variances assuming a completely uniform mass distribution
        mass_mean = (max(masses) + min(masses)) / 2
        mass_var = (max(masses) - min(masses)) ** 2 / 12
        dnn_cont_input_means = np.append(dnn_cont_input_means, [mass_mean], axis=0)
        dnn_cont_input_vars = np.append(dnn_cont_input_vars, [mass_var], axis=0)
    if regression_cfg and regression_cfg.parameterize_mass:
        reg_cont_input_names.append("mass")

     # handle kls
    kls = sorted(float(sample.kl) for sample in samples)
    if parametrize_kl_any:
        assert len(kls) > 0
        combined_cont_input_names.append("kl")
    if parametrize_kl:
        cont_input_names.append("kl")
        dnn_cont_input_indices.append(len(combined_cont_input_names) - 1)
        # add unweighted means and variances assuming a completely uniform kl distribution
        kl_mean = (max(kls) + min(kls)) / 2
        kl_var = (max(kls) - min(kls)) ** 2 / 12
        dnn_cont_input_means = np.append(dnn_cont_input_means, [kl_mean], axis=0)
        dnn_cont_input_vars = np.append(dnn_cont_input_vars, [kl_var], axis=0)
    if regression_cfg and regression_cfg.parametrize_kl:
        reg_cont_input_names.append("kl")

    # handle spins
    spins = sorted(int(sample.spin) for sample in samples if sample.spin >= 0)
    if parameterize_spin_any:
        assert len(spins) > 0
        combined_cat_input_names.append("spin")
    if parameterize_spin:
        cat_input_names.append("spin")
        dnn_cat_input_indices.append(len(combined_cat_input_names) - 1)
        # add to possible embedding values
        possible_cat_input_values.append(embedding_expected_inputs["spin"])
    if regression_cfg and regression_cfg.parameterize_spin:
        reg_cat_input_names.append("spin")

    with device:
        # live transformation of inputs to inject spin and mass for backgrounds
        def transform(inst, cont_inputs, cat_inputs, labels, weights):
            if parameterize_spin:
                # the mass is the last continuous feature
                neg_mass = cont_inputs[:, -1] < 0
                cont_inputs[:, -1][neg_mass] = np.random.choice(masses, size=neg_mass.sum())
            if parameterize_spin:
                # the spin is the last categorical feature
                neg_spin = cat_inputs[:, -1] < 0
                cat_inputs[:, -1][neg_spin] = np.random.choice(spins, size=neg_spin.sum())
            if parametrize_kl:
                neg_kl = cont_inputs[:,-1] < -100
                cont_inputs[:, -1][neg_kl] = np.random.choice(kls, size=neg_kl.sum())
            return cont_inputs, cat_inputs, labels, weights

        # build datasets
        dataset_train = MultiDataset(
            data=zip(zip(cont_inputs_train, cat_inputs_train, labels_train, event_weights_train), batch_weights),
            batch_size=batch_size,
            kind="train",
            transform_data=transform,
            seed=seed,
        )
        dataset_valid = MultiDataset(
            data=zip(zip(cont_inputs_valid, cat_inputs_valid, labels_valid, event_weights_valid), batch_weights),
            batch_size=validation_batch_size or batch_size,
            kind="valid",
            yield_valid_rest=True,
            transform_data=transform,
            seed=seed,
        )

        # get indices of inputs for regression pre-NN, plus additional data
        regression_data = None
        if regression_cfg:
            regression_data = {
                "model_file": regression_cfg.model_files[fold_index],
                "regression_cfg": regression_cfg,
                "reg_cont_input_indices": get_indices(combined_cont_input_names, reg_cont_input_names),
                "reg_cat_input_indices": get_indices(combined_cat_input_names, reg_cat_input_names),
            }

        # get indices of inputs for lbn, plus additional data
        lbn_data = None
        if lbn_cfg:
            lbn_input_indices = get_indices(combined_cont_input_names, lbn_cfg.input_features, allow_none=True)
            # print lbn input names for validation based on selected indices
            headers = ["e", "px", "py", "pz"]
            rows = []
            for i in range(0, len(lbn_cfg.input_features), 4):
                rows.append(["-" if j < 0 else combined_cont_input_names[j] for j in lbn_input_indices[i:i + 4]])
            if regression_cfg and regression_cfg.feed_lbn:
                rows.append(["-", "reg_nu1_px", "reg_nu1_py", "reg_nu1_pz"])
                rows.append(["-", "reg_nu2_px", "reg_nu2_py", "reg_nu2_pz"])
            print("LBN input names:")
            print(tabulate(rows, headers=headers, tablefmt="github"))
            # store data
            lbn_data = {
                "lbn_cfg": lbn_cfg,
                "lbn_cont_input_indices": lbn_input_indices,
            }

        # create the model
        model, regression_weight_range = create_model(
            dnn_cont_input_indices=dnn_cont_input_indices,
            dnn_cat_input_indices=dnn_cat_input_indices,
            regression_data=regression_data,
            lbn_data=lbn_data,
            n_classes=n_classes,
            embedding_expected_inputs=possible_cat_input_values,
            embedding_output_dim=embedding_output_dim,
            dnn_cont_input_means=dnn_cont_input_means,
            dnn_cont_input_vars=dnn_cont_input_vars,
            units=units,
            connection_type=connection_type,
            activation=activation,
            batch_norm=batch_norm,
            l2_norm=l2_norm,
            dropout_rate=dropout_rate,
        )
        if regression_cfg:
            reg_models = [layer for layer in model.layers if layer.name == "htautau_regression"]
            assert len(reg_models) == 1
            reg_model = reg_models[0]  # noqa

        # compile
        opt_cls = {
            "adam": tf.keras.optimizers.Adam,
            "adamw": tf.keras.optimizers.AdamW,
        }[optimizer]

        model.compile(
            loss="categorical_crossentropy",
            optimizer=opt_cls(
                learning_rate=learning_rate,
                jit_compile=jit_compile,
            ),
            weighted_metrics=[
                tf.keras.metrics.CategoricalCrossentropy(name="ce"),
                # tf.keras.metrics.CategoricalAccuracy(name="acc"),
            ],
            metrics=[
                L2Metric(
                    model,
                    select_layers=(lambda model: model.l2_layers["main"]),
                    name="l2",
                ),
                tf.keras.metrics.AUC(
                    num_thresholds=200,
                    curve='ROC',
                    summation_method='interpolation',
                    name="AUC",
                    thresholds=None,
                    multi_label=True,
                    num_labels=n_classes,
                    from_logits=False
                )
            ],
            jit_compile=jit_compile,
            run_eagerly=eager_mode,
        )

        # prepare the tensorboard dir
        full_tensorboard_dir = None
        if tensorboard_dir:
            full_tensorboard_dir = os.path.join(tensorboard_dir, model_name)
            if tensorboard_version:
                full_tensorboard_dir = os.path.join(full_tensorboard_dir, tensorboard_version)
            if clear_existing_tensorboard and os.path.exists(full_tensorboard_dir):
                shutil.rmtree(full_tensorboard_dir)

        class RegressionFader(tf.keras.callbacks.Callback):

            def __init__(
                self,
                model: tf.keras.Model,
                fadein: tuple[int, int],
                dense_index_start: int,
                dense_index_stop: int,
                lres_callback: ReduceLRAndStop | None = None,
                name="regression_fader",
                **kwargs,
            ) -> None:
                super().__init__(**kwargs)

                # get fade-in layers and first dense layer
                self.dense_layer = None
                self.fadein_layer = None
                self.fadein_lbn_layer = None
                for layer in model.layers:
                    if "dense_1" in layer.name and self.dense_layer is None:
                        self.dense_layer = layer
                    elif "reg_fadein" in layer.name and self.fadein_layer is None:
                        self.fadein_layer = layer
                    elif "reg_lbn_fadein" in layer.name and self.fadein_lbn_layer is None:
                        self.fadein_lbn_layer = layer

                # dense layer and fade-in layer are mandatory, lbn fade-in layer is optional
                assert self.dense_layer is not None
                assert self.fadein_layer is not None

                # store initial weights of first dense layer that connect to the regression network
                self.dense_index_start = dense_index_start
                self.dense_index_stop = dense_index_stop
                self.dense_weights_reg = self.dense_layer.kernel[self.dense_index_start:self.dense_index_stop]

                # fade-in range check (the es patience value is not needed here)
                assert fadein[0] > 0
                assert fadein[1] > 0
                self.fadein = fadein
                self.fadein_start, self.fadein_duration = self.fadein[:2]

                # store callbacks
                self.lres_callback = lres_callback

                # state
                self.name = name
                self.counter: int = 0

            @property
            def fadein_factor(self):
                return self.fadein_layer.factor

            @property
            def fadein_lbn_factor(self):
                return None if self.fadein_lbn_layer is None else self.fadein_lbn_layer.factor

            def on_test_end(self, logs: dict[str, Any] | None = None) -> None:
                self.counter += 1

                # inject initial weights
                if self.counter == self.fadein_start:
                    self.dense_layer.kernel[self.dense_index_start:self.dense_index_stop].assign(self.dense_weights_reg)
                    print(f"\n{self.name}: injected initial weights")

                    if self.lres_callback:
                        self.lres_callback._reset_best()
                        print(f"\n{self.name}: reset best state of LRES callback")

                if self.fadein_start <= self.counter < self.fadein_start + self.fadein_duration:
                    # ramp up factor
                    f = (self.counter - self.fadein_start) / self.fadein_duration
                    self.fadein_factor.assign(f)
                    if self.fadein_lbn_factor is not None:
                        self.fadein_lbn_factor.assign(f)
                    print(f"\n{self.name}: set fade-in factor to {f:.3f}")

                elif self.counter == self.fadein_start + self.fadein_duration:
                    # fix factor at 1
                    self.fadein_factor.assign(1.0)
                    if self.fadein_lbn_factor is not None:
                        self.fadein_lbn_factor.assign(1.0)
                    print(f"\n{self.name}: fix fade-in factor to 1.0")

                    if self.lres_callback:
                        self.lres_callback._reset_best()
                        print(f"\n{self.name}: reset best state of LRES callback")

        # from tautaunn.tf_util import LRFinder
        # x_train_lr_find = dataset_train.get_n_batches(500)
        # lr_callback = LRFinder(
        #     num_samples=500*batch_size,
        #     batch_size=batch_size,
        #     lr_bounds=(1e-6, 1e-2),
        #    save_dir=os.path.join(os.path.join(model_dir, model_name), "LRFinder"),
        # )
        # model.fit(x=x_train_lr_find, epochs=1, batch_size=4096, callbacks=[lr_callback])
        # lr_callback.plot_schedule()

        # callbacks
        if cycle_lr:
            lres_callback = CycleLR(
                steps_per_epoch=validate_every,
                epoch_per_cycle=50,
                policy="triangular2",
                lr_range=[5e-6, 1e-3],
                final_lr=1e-5,
                max_cycles=1,
                lr_factor=0.8,
                reduce_on_end=True,
                monitor="val_ce",
                mode="min",
                invert=False,
                es_patience=early_stopping_patience,
                verbose=2,
            )
        else:
            # learning rate dropping followed by early stopping, optionally followed by enabling fine-tuning
            lres_callback = ReduceLRAndStop(
                monitor="val_ce",
                mode="min",
                lr_patience=learning_rate_patience,
                lr_factor=0.5,  # TODO: test 0.333
                es_start_epoch=(regression_cfg.fadein[0] + regression_cfg.fadein[1]) if regression_cfg else 0,
                es_patience=early_stopping_patience,
                verbose=1,
            )

        fit_callbacks = {
            # tensorboard
            "tensorboard": tf.keras.callbacks.TensorBoard(
                log_dir=full_tensorboard_dir,
                histogram_freq=1,
                write_graph=True,
                profile_batch=(500, 1500) if run_profiler else 0,
            ) if full_tensorboard_dir else None,
            # confusion matrix and output plots
            "liveplotter": LivePlotWriter(
                log_dir=full_tensorboard_dir,
                class_names=list(class_names.values()),
                validate_every=validate_every,
            ) if full_tensorboard_dir else None,
            # lres
            "lres": lres_callback,
            # regression fader
            "reg_fader": RegressionFader(
                model=model,
                fadein=regression_cfg.fadein,
                dense_index_start=regression_weight_range[0],
                dense_index_stop=regression_weight_range[1],
                lres_callback=lres_callback,
            ) if regression_cfg and regression_cfg.fadein[0] >= 0 else None,
        }

        fit_callbacks.update({
        })

        # some logs
        model.summary()
        headers = ["Class (label)", "Total", "train", "valid"]
        rows = []
        for (label, (n_train, n_valid)), class_name in zip(events_per_class.items(), class_names.values()):
            rows.append([f"{class_name} ({label})", n_train + n_valid, n_train, n_valid])
        rows.append(["Total", len(dataset_train) + len(dataset_valid), len(dataset_train), len(dataset_valid)])
        print("")
        print(tabulate(rows, headers=headers, tablefmt="github", intfmt="_"))
        print("")

        # training
        t_start = time.perf_counter()
        try:
            history = model.fit(
                x=dataset_train.create_keras_generator(input_names=["cont_input", "cat_input"]),
                validation_data=dataset_valid.create_keras_generator(input_names=["cont_input", "cat_input"]),
                shuffle=False,  # the custom generators already shuffle
                epochs=max_epochs,
                steps_per_epoch=validate_every,
                validation_freq=1,
                validation_steps=dataset_valid.batches_per_cycle,
                callbacks=list(filter(None, fit_callbacks.values())),
            )

            # fine tuning
            # see https://keras.io/guides/transfer_learning/#finetuning
            if regression_cfg and (ft_cfg := regression_cfg.fine_tune):
                print("\nstarting fine-tuning adjustments")

                # verify that the regression fade-in took place
                epoch = tf.keras.backend.get_value(model.optimizer.iterations) // validate_every
                if epoch < regression_cfg.fadein[0] + regression_cfg.fadein[1]:
                    raise RuntimeError("regression fade-in did not fully take place yet")

                # obtain updated hyper-parameters from the fine-tuning config
                # l2 norm
                reg_l2_norm = l2_norm
                if "l2_norm" in ft_cfg:
                    _reg_l2_norm = ft_cfg["l2_norm"]
                    if callable(_reg_l2_norm):
                        _reg_l2_norm = _reg_l2_norm(reg_l2_norm)
                    reg_l2_norm = _reg_l2_norm
                # learning rate
                ft_learning_rate = tf.keras.backend.get_value(model.optimizer.lr)
                if "learning_rate" in ft_cfg:
                    reg_learning_rate = ft_cfg["learning_rate"]
                    if callable(reg_learning_rate):
                        reg_learning_rate = reg_learning_rate(learning_rate, ft_learning_rate)
                    ft_learning_rate = reg_learning_rate

                # make the reg_model trainable
                reg_model.trainable = True

                # adjust l2 norm on regression layers
                if reg_l2_norm > 0:
                    n_reg_weights_total = sum(map(
                        tf.keras.backend.count_params,
                        [layer.kernel for layer in model.l2_layers["reg"]],
                    ))
                    l2_norm_scaled = reg_l2_norm / n_reg_weights_total
                    print(
                        f"scaled reg l2 norm from {reg_l2_norm:.1f} to {l2_norm_scaled:5f} based on "
                        f"{n_reg_weights_total} weights",
                    )
                    for layer in model.l2_layers["reg"]:
                        layer.kernel_regularizer.l2[...] = l2_norm_scaled

                # re-compile
                opt1 = model.optimizer
                model.compile(
                    loss="categorical_crossentropy",
                    optimizer=opt_cls(
                        learning_rate=ft_learning_rate,
                        jit_compile=jit_compile,
                    ),
                    weighted_metrics=[
                        tf.keras.metrics.CategoricalCrossentropy(name="ce"),
                        # tf.keras.metrics.CategoricalAccuracy(name="acc"),
                    ],
                    metrics=[
                        L2Metric(
                            model,
                            select_layers=(lambda model: model.l2_layers["main"] + model.l2_layers["reg"]),
                            name="l2",
                        ),
                        tf.keras.metrics.AUC(
                            num_thresholds=200,
                            curve='ROC',
                            summation_method='interpolation',
                            name="AUC",
                            thresholds=None,
                            multi_label=True,
                            num_labels=n_classes,
                            from_logits=False
                        )
                    ],
                    jit_compile=jit_compile,
                    run_eagerly=eager_mode,
                )
                model.optimizer.iterations.assign(opt1.iterations)

                # reset learning rate and early stopping monitor
                lres_callback._reset_for_fine_tuning()

                print(f"\nenabled fine-tuning of {reg_model.name} layers")

                history = model.fit(
                    x=dataset_train.create_keras_generator(input_names=["cont_input", "cat_input"]),
                    validation_data=dataset_valid.create_keras_generator(input_names=["cont_input", "cat_input"]),
                    shuffle=False,  # the custom generators already shuffle
                    initial_epoch=int(round(model.optimizer.iterations.numpy() / validate_every)),
                    epochs=max_epochs,
                    steps_per_epoch=validate_every,
                    validation_freq=1,
                    validation_steps=dataset_valid.batches_per_cycle,
                    callbacks=list(filter(None, (cb for key, cb in fit_callbacks.items() if key != "reg_fader"))),
                )

            t_end = time.perf_counter()
        except KeyboardInterrupt:
            t_end = time.perf_counter()
            print("\n\ndetected manual interrupt!")
            try:
                while True:
                    print("\ntype 's' to gracefully stop training and save the model,")
                    inp = input("or any other key to terminate directly without saving: ")
                    if inp.strip():
                        break
            except KeyboardInterrupt:
                inp = ""
            if inp.lower() != "s":
                print("model not saved")
                return
            print("")
        # manually restore best weights
        lres_callback.restore_best_weights()
        print(f"training took {human_duration(seconds=t_end - t_start)}")

        # perform one final validation round for verification of the best model
        print("performing final round of validation")
        results_valid = model.evaluate(
            x=dataset_valid.create_keras_generator(input_names=["cont_input", "cat_input"]),
            steps=dataset_valid.batches_per_cycle,
            return_dict=True,
        )

        if plot_cm or plot_roc:
            y_true_list = []
            y_pred_list = []
            s = 0
            i = 0

            for batch in dataset_valid.create_keras_generator(input_names=["cont_input", "cat_input"]):
                pred = model.predict(batch[0])
                y_true_list.append(batch[1])
                y_pred_list.append(pred)
                if s > len(batch[1]) or i > 5:
                    break
                s = len(batch[1])
                i += 1

            y_true = np.concatenate(y_true_list, axis=0)
            y_pred = np.concatenate(y_pred_list, axis=0)
        

        if not os.path.exists(model_dir):
            print(model_dir)
            os.makedirs(model_dir)

        if save_history:
            try:
                with open(os.path.join(model_dir, 'training_history.json'), 'w') as f:
                    json.dump(history.history, f)
            except Exception as e:
                print("No history saved due to exception: ", e)

        if plot_roc:
            try:
                fpr = [i for i in range(n_classes)]
                tpr = [i for i in range(n_classes)]
                roc_auc = [i for i in range(n_classes)]
                colors = ['blue', 'red', 'green', 'purple', 'orange', 'brown']
                cats = ["ggHH", "TT", "DY", "qqHH"]
                
                for i in range(n_classes):
                    fpr[i], tpr[i], _ = roc_curve(y_true[:, i], y_pred[:, i])
                    roc_auc[i] = auc(fpr[i], tpr[i])

                plt.figure(figsize=(8, 6))

                for i, color in zip(range(n_classes), colors):
                    plt.plot(fpr[i], tpr[i], color=color, lw=2,
                    label=f'Class {cats[i]} (AUC = {roc_auc[i]:.2f})')

                # plt.clf()
                # plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC Curve (AUC = {roc_auc:.2f})')
                plt.plot([0, 1], [0, 1], color='gray', linestyle='--')  # Diagonal line
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel('False Positive Rate')
                plt.ylabel('True Positive Rate')
                plt.title('ROC Curve')
                plt.legend(loc='lower right')
                plt.savefig(os.path.join(model_dir, 'auc.png'))

            except Exception as e:
                print("No plot saved due to exception: ", e)

        if plot_cm:
            try: 
                y_pred_classes = np.argmax(y_pred, axis=1)
                y_true_classes = np.argmax(y_true, axis=1)
                # Classification report
                print("\nClassification Report:\n")
                print(classification_report(y_true_classes, y_pred_classes))
                plt.clf()
                conf_matrix = confusion_matrix(y_true_classes, y_pred_classes)
                # Normalise
                cmrow = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis]
                plt.figure(figsize=(10, 8))
                sns.heatmap(cmrow, annot=True, fmt='.2f', cmap='Blues', xticklabels=["ggHH", "TT", "DY", "qqHH"], yticklabels=["ggHH", "TT", "DY", "qqHH"])
                plt.xlabel('Predicted Label')
                plt.ylabel('True Label')
                plt.title('Confusion Matrix')
                plt.savefig(os.path.join(model_dir, 'confusion_matrix_row_normalized.png'))

                plt.clf()
                cmcol = conf_matrix.astype('float') / conf_matrix.sum(axis=0)[np.newaxis, :]
                plt.figure(figsize=(10, 8))
                sns.heatmap(cmcol, annot=True, fmt='.2f', cmap='Blues', xticklabels=["ggHH", "TT", "DY", "qqHH"], yticklabels=["ggHH", "TT", "DY", "qqHH"])
                plt.xlabel('Predicted Label')
                plt.ylabel('True Label')
                plt.title('Confusion Matrix')
                plt.savefig(os.path.join(model_dir, 'confusion_matrix_col_normalized.png'))
            
            except Exception as e:
                print("No plot saved due to exception: ", e)
            
        if plot_ternary:
            try:
                plt.clf()
                HH_like_events = y_pred[y_true[:, 0] == 1]
                DY_like_events = y_pred[y_true[:, 1] == 1]
                # TT_like_events = y_pred[y_true[:, 2] == 1]

                HH_like_events = HH_like_events / HH_like_events.sum(axis=1)[:, None]
                DY_like_events = DY_like_events / DY_like_events.sum(axis=1)[:, None]
                TT_like_events = TT_like_events / TT_like_events.sum(axis=1)[:, None]
                fig, ax = plt.subplots(figsize=(8, 8))
                ternary_ax = ternary.TernaryAxesSubplot(scale=1, ax=ax)
                ternary_ax.boundary()
                ternary_ax.gridlines(multiple=0.2, color="gray", linestyle="dotted")
                ternary_ax.scatter(HH_like_events, marker="o", s=10, color="red", alpha=0.5)
                ternary_ax.scatter(DY_like_events, marker="o", s=10, color="green", alpha=0.5)
                ternary_ax.scatter(TT_like_events, marker="o", s=10, color="blue", alpha=0.5)
                ternary_ax.ticks(axis='lbr', multiple=0.2, fontsize=15, linewidth=1, tick_formats="%.1f", offset=0.015)
                ternary_ax.bottom_axis_label("HH score (x-axis)", color="black", fontsize=20, offset=-0.02)
                ternary_ax.right_axis_label("DY score (y-axis)", color="black", fontsize=20, offset=0.12)
                ternary_ax.left_axis_label("TT score (z-axis)", color="black", fontsize=20, offset=0.12)
                ternary_ax.set_axis_limits({'b': (0, 1), 'l': (0, 1), 'r': (0, 1)})
                ternary_ax.get_axes().axis('off')
                ternary_ax.clear_matplotlib_ticks()
                plt.tight_layout()
                plt.savefig(os.path.join(model_dir, 'ternary.png'))
            except Exception as e:
                print("No plot saved due to exception: ", e)

        if plot_loss:
            try:
                plt.clf()
                plt.plot(history.history['loss'], label='Train Loss')
                plt.plot(history.history['val_loss'], label='Validation Loss')
                plt.title('Training History')
                plt.xlabel('Epochs')
                plt.ylabel('Loss')
                plt.legend()
                plt.savefig(os.path.join(model_dir, 'loss.png'))
            except Exception as e:
                print("No plot save due to exception: ", e)

        # model saving
        def save_model(path):
            print(f"saving model at {path}")
            if not os.path.exists(os.path.dirname(path)):
                os.makedirs(os.path.dirname(path))

            # save the model using tf's savedmodel format
            tf.keras.saving.save_model(
                model,
                path,
                overwrite=True,
                save_format="tf",
                include_optimizer=False,
            )

            # and in the new .keras high-level format
            keras_path = os.path.join(path, "model.keras")
            if os.path.exists(keras_path):
                os.remove(keras_path)
            model.save(
                keras_path,
                overwrite=True,
                save_format="keras",
            )

            # save an accompanying json file with hyper-parameters, input names and other info
            meta = {
                "model_name": model_name,
                "sample_names": [sample.skim_name for sample in samples],
                "class_names": class_names,
                "input_names": {
                    "cont": combined_cont_input_names,
                    "cat": combined_cat_input_names,
                },
                "n_classes": n_classes,
                "n_folds": n_folds,
                "fold_index": fold_index,
                "validation_fraction": validation_fraction,
                "seed": seed,
                "architecture": {
                    "units": units,
                    "embedding_output_dim": embedding_output_dim,
                    "activation": activation,
                    "connection_type": connection_type,
                    "l2_norm": l2_norm,
                    "drop_out": dropout_rate,
                    "batch_norm": batch_norm,
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "optimizer": optimizer,
                    "final_learning_rate": float(model.optimizer.lr.numpy()),
                    "parameterize_spin": parameterize_spin,
                    "parameterize_mass": parameterize_mass,
                    "parametrize_kl": parametrize_kl,
                    "regression_set": regression_set,
                    "lbn_set": lbn_set,
                },
                "result": {
                    **results_valid,
                    "steps_trained": int(model.optimizer.iterations.numpy()),
                },
            }
            if regression_cfg:
                meta["input_names"]["reg_cont"] = reg_cont_input_names
                meta["input_names"]["reg_cat"] = reg_cat_input_names
            if lbn_cfg:
                meta["input_names"]["lbn_cont"] = lbn_cfg.input_features
            with open(os.path.join(path, "meta.json"), "w") as f:
                json.dump(meta, f, indent=4)

            return path

        # save at actual location, fallback to tmp dir
        try:
            model_path = save_model(os.path.join(model_dir, model_name))
        except (OSError, ValueError) as e:
            if not model_fallback_dir:
                raise e
            print(f"saving at default path failed: {e}")
            model_path = save_model(os.path.join(model_fallback_dir, model_name))

    # create shap plot
    if not skip_shap_plots:
        # this only takes the first batch for now since that already takes soo long
        x_val = np.hstack([np.concatenate(cont_inputs_valid, axis=0), np.concatenate(cat_inputs_valid, axis=0)])
        # y_val = np.concatenate(labels_valid, axis=0)
        event_weights_val = np.concatenate(event_weights_valid, axis=0)

        # x_val, y_val, weights = dataset_valid.get_validation_data()
        feature_names = cont_input_names + cat_input_names

        def caller(X, model=model, n_cont=len(cont_input_names)):
            X_cont, X_cat = X[:, :n_cont], X[:, n_cont:]
            return model([X_cont, X_cat], training=False)

        explainer = shap.explainers.Permutation(caller, x_val, feature_names=feature_names)
        shap_values = explainer(x_val)

        # only plot for first class
        shap.plots.bar(shap_values[:, :, 0], show=False, max_display=15)
        plt.tight_layout()
        plt.savefig(os.path.join(model_path, "shap_feat_hh_importances.pdf"))

        # shap.plots.bar(shap_values[:, :, 1], show=False, max_display=15)
        # plt.tight_layout()
        # plt.savefig(os.path.join(model_path, "shap_feat_dy_importances.pdf"))

        # shap.plots.bar(shap_values[:, :, 2], show=False, max_display=15)
        # plt.tight_layout()
        # plt.savefig(os.path.join(model_path, "shap_feat_tt_importances.pdf"))

        plt.clf()
        shap.plots.bar(shap_values[:, :, 0], show=False, max_display=150)
        plt.tight_layout()
        plt.savefig(os.path.join(model_path, "shap_feat_hh_importances_all.pdf"))

        # shap.plots.bar(shap_values[:, :, 1], show=False, max_display=150)
        # plt.tight_layout()
        # plt.savefig(os.path.join(model_path, "shap_feat_dy_importances_all.pdf"))

        # shap.plots.bar(shap_values[:, :, 2], show=False, max_display=150)
        # plt.tight_layout()
        # plt.savefig(os.path.join(model_path, "shap_feat_tt_importances_all.pdf"))

    return model, model_path


# functional model builder for later use with hyperparameter optimization tools
# via https://www.tensorflow.org/tutorials/keras/keras_tuner
def create_model(
    *,
    dnn_cont_input_indices: list[int],
    dnn_cat_input_indices: list[int],
    regression_data: dict[str, Any] | None,
    lbn_data: dict[str, Any] | None,
    n_classes: int,
    embedding_expected_inputs: list[list[int]],
    embedding_output_dim: int,
    dnn_cont_input_means: np.ndarray,
    dnn_cont_input_vars: np.ndarray,
    units: list[int],
    connection_type: str,
    activation: str,
    batch_norm: bool,
    l2_norm: float,
    dropout_rate: float
):
    """
    ResNet: https://arxiv.org/pdf/1512.03385.pdf
    DenseNet: https://arxiv.org/pdf/1608.06993.pdf
    """
    # checks
    assert len(dnn_cont_input_means) == len(dnn_cont_input_vars) == len(dnn_cont_input_indices)
    assert connection_type in ["fcn", "res", "dense"]
    assert len(units) > 0

    # get activation settings
    act_settings = activation_settings[activation]

    # determine input dimensions
    combined_cont_indices = set(dnn_cont_input_indices)
    combined_cat_indices = set(dnn_cat_input_indices)
    if regression_data:
        combined_cont_indices |= set(regression_data["reg_cont_input_indices"])
        combined_cat_indices |= set(regression_data["reg_cat_input_indices"])
    if lbn_data:
        combined_cont_indices |= set(lbn_data["lbn_cont_input_indices"]) - {-1}
    n_cont_inputs = len(combined_cont_indices)
    n_cat_inputs = len(combined_cat_indices)

    # input layers
    x_cont = tf.keras.Input(n_cont_inputs, dtype=tf.float32, name="cont_input")
    x_cat = tf.keras.Input(n_cat_inputs, dtype=tf.int32, name="cat_input")

    # layers that define the total input in the DNN that are concatenated
    dnn_input_layers = []

    #
    # continuous dnn inputs
    #

    # select from full list of inputs
    dnn_cont = tf.gather(x_cont, dnn_cont_input_indices, axis=1, name="select_dnn_cont_inputs")

    # normalize
    dnn_cont_norm = tf.keras.layers.Normalization(
        mean=dnn_cont_input_means,
        variance=dnn_cont_input_vars,
        name="dnn_cont_norm",
    )(dnn_cont)

    # define as input
    dnn_input_layers.append(dnn_cont_norm)

    #
    # categorical dnn inputs
    #

    # select from full list of inputs
    dnn_cat = tf.gather(x_cat, dnn_cat_input_indices, axis=1, name="select_dnn_cat_inputs")

    # encode categorical inputs to indices
    dnn_cat_encoded = EmbeddingEncoder(embedding_expected_inputs, name="cat_encoder")(dnn_cat)

    # actual embedding
    dnn_cat_embedded = tf.keras.layers.Embedding(
        input_dim=sum(map(len, embedding_expected_inputs)),
        output_dim=embedding_output_dim,
        input_length=n_cat_inputs,
        name="dnn_cat_embedded",
    )(dnn_cat_encoded)

    # flatten
    dnn_cat_embedded_flat = tf.keras.layers.Flatten(name="dnn_cat_embedded_flat")(dnn_cat_embedded)

    # define as input
    dnn_input_layers.append(dnn_cat_embedded_flat)

    #
    # regression pre-NN
    #

    regression_weight_range = None
    reg_neutrinos = None
    if regression_data:
        regression_cfg = regression_data["regression_cfg"]

        # load the model
        reg_model = tf.keras.models.load_model(regression_data["model_file"], compile=False)

        # add back empty kernel regualizers to all dense layers
        for layer in reg_model.layers:
            if isinstance(layer, tf.keras.layers.Dense):
                layer.kernel_regularizer = tf.keras.regularizers.l2(0.0) if l2_norm > 0 else None

        # make layers non-trainable at first, except for batch norm layers
        reg_model.trainable = False
        for layer in reg_model.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = True

        # get the pre-NN inputs
        reg_cont = tf.gather(x_cont, regression_data["reg_cont_input_indices"], axis=1, name="select_reg_cont_inputs")
        reg_cat = tf.gather(x_cat, regression_data["reg_cat_input_indices"], axis=1, name="select_reg_cat_inputs")

        # run the pre-NN
        reg_pred = reg_model({"cat_input": reg_cat, "cont_input": reg_cont})
        reg_out_reg_nn = reg_pred.get("regression_output")
        reg_out_reg_hep = reg_pred.get("regression_output_hep")
        reg_out_cls_logits = reg_pred.get("classification_output")
        reg_out_cls = reg_pred.get("classification_output_softmax")
        reg_out_reg_last = reg_pred.get("regression_last_layer")
        reg_out_cls_last = reg_pred.get("classification_last_layer")

        # concatenate all regression outputs
        reg_concat_layers = []
        if regression_cfg.use_reg_outputs:
            reg_concat_layers.append(reg_out_reg_nn)
        if regression_cfg.use_cls_outputs:
            reg_concat_layers.append(reg_out_cls_logits if reg_out_cls_logits is not None else reg_out_cls)
        if regression_cfg.use_reg_last_layer:
            reg_concat_layers.append(reg_out_reg_last)
        if regression_cfg.use_cls_last_layer:
            reg_concat_layers.append(reg_out_cls_last)
        assert reg_concat_layers, "no regression outputs selected"
        reg_out = tf.keras.layers.Concatenate(name="reg_concat")(reg_concat_layers)

        # modulate through fade-in layer
        if regression_cfg.fadein[0] > 0:
            reg_out = FadeInLayer(name="reg_fadein")(reg_out)

        # store the range where the regression output is positioned in the overall dnn input for the fade-in later on
        regression_weight_range = (
            (start := sum(t.shape[1] for t in dnn_input_layers)),
            start + reg_out.shape[1],
        )

        # define as input
        dnn_input_layers.append(reg_out)

        # prepare neutrinos passed to the lbn if requested
        if regression_cfg.feed_lbn and reg_out_reg_hep is not None:
            p_nu1 = reg_out_reg_hep[:, 0:3]
            p_nu2 = reg_out_reg_hep[:, 3:6]
            reg_neutrinos = tf.concat(
                [tf.reduce_sum(p_nu1**2, axis=1)[:, None], p_nu1, tf.reduce_sum(p_nu2**2, axis=1)[:, None], p_nu2],
                axis=1,
            )

            if regression_cfg.fadein[0] > 0:
                reg_neutrinos = FadeInLayer(name="reg_lbn_fadein")(reg_neutrinos)

    #
    # LBN
    #

    if lbn_data:
        lbn_cfg = lbn_data["lbn_cfg"]

        # lbn input selection and pre-processing
        lbn_selector = LBNInputSelection(lbn_data["lbn_cont_input_indices"])
        lbn_input_shape = list(lbn_selector.lbn_input_shape)
        lbn_inputs = lbn_selector(x_cont)

        # add regressed neutrinos if set
        if reg_neutrinos is not None:
            lbn_inputs = tf.concat([lbn_inputs, tf.reshape(reg_neutrinos, (-1, 2, 4))], axis=1)
            lbn_input_shape[0] += 2

        # the lbn layer itself
        lbn_outputs = LBNLayer(
            tuple(lbn_input_shape),
            n_particles=lbn_cfg.n_particles,
            n_restframes=lbn_cfg.n_restframes,
            boost_mode=lbn_cfg.boost_mode,
            features=lbn_cfg.output_features,
            name="lbn",
        )(lbn_inputs)

        # batch norm
        lbn_outputs_norm = tf.keras.layers.BatchNormalization(dtype=tf.float32, name="lbn_norm")(lbn_outputs)

        # define as input
        dnn_input_layers.append(lbn_outputs_norm)

    #
    # combine inputs and start DNN
    #

    # concatenate all inputs
    shape_elems = (f"{layer.name}({i})->{layer.shape[1]}" for i, layer in enumerate(dnn_input_layers))
    print(f"using {len(dnn_input_layers)} DNN inputs with shapes {', '.join(shape_elems)}")
    a = tf.keras.layers.Concatenate(name="input_concat")(dnn_input_layers)

    # previous resnet layer for pairwise addition
    res_prev: tf.keras.layers.Layer | None = None

    # previous dense layer for concatenation
    dense_prev: tf.keras.layers.Layer | None = None

    # add layers programatically
    for i, n_units in enumerate(units, 1):
        # dense
        a = tf.keras.layers.Dense(
            n_units,
            use_bias=True,
            kernel_initializer=act_settings.weight_init,
            kernel_regularizer=tf.keras.regularizers.l2(0.0) if l2_norm > 0 else None,
            name=f"dense_{i}",
        )(a)

        # batch norm before activation if requested
        batchnorm_layer = tf.keras.layers.BatchNormalization(dtype=tf.float32, name=f"batchnorm_{i}")
        batch_norm_before, batch_norm_after = act_settings.batch_norm
        if batch_norm and batch_norm_before:
            a = batchnorm_layer(a)

        # add with previous resnet layer on next even layer
        if connection_type == "res" and i % 2 == 0 and res_prev is not None:
            a = tf.keras.layers.Add(name=f"res_add_{i}")([a, res_prev])

        # activation
        a = tf.keras.layers.Activation(act_settings.name, name=f"act_{i}")(a)

        # batch norm after activation if requested
        if batch_norm and batch_norm_after:
            a = batchnorm_layer(a)

        # add random unit dropout
        if dropout_rate:
            dropout_cls = getattr(tf.keras.layers, act_settings.dropout_name)
            a = dropout_cls(dropout_rate, name=f"do_{i}")(a)

        # save for resnet
        if connection_type == "res" and i % 2 == 0:
            res_prev = a

        # concatenate with previous dense layer to define new output
        if connection_type == "dense":
            if dense_prev is not None:
                a = tf.keras.layers.Concatenate(name=f"dense_concat_{i}")([a, dense_prev])
            dense_prev = a

    # add the output layer
    a = tf.keras.layers.Dense(
        n_classes,
        use_bias=True,
        kernel_initializer=activation_settings["softmax"].weight_init,
        kernel_regularizer=tf.keras.regularizers.l2(0.0) if l2_norm > 0 else None,
        name=f"dense_{i + 1}",
    )(a)
    y = tf.keras.layers.Activation("softmax", name="output")(a)

    #
    # model
    #

    # build the model
    log_live_plots = False
    model_cls = ClassificationModelWithValidationBuffers if log_live_plots else tf.keras.Model
    model = model_cls(inputs=[x_cont, x_cat], outputs=[y], name="bbtautau_classifier")

    #
    # scaled l2 regularization
    #

    # lookup layers whose kernels should be subject to l2
    l2_layers = {
        "main": [
            layer for layer in model.layers
            if isinstance(layer, tf.keras.layers.Dense) and layer.kernel_regularizer is not None
        ],
    }
    if regression_data:
        l2_layers["reg"] = [
            layer for layer in reg_model.layers
            if isinstance(layer, tf.keras.layers.Dense) and layer.kernel_regularizer is not None
        ]
    # add them as attributes to the model which enables keras to track them to compute the overall l2 loss
    # (note: they will be listed in model.layers as well, and main l2 layers are not counted twice)
    model.l2_layers = l2_layers

    # scale the l2 regularization to the number of weights in dense layers of the main network
    # (the pre-nn is not included yet as it is not trainable at first by default, so once fine-tuning is enabled,
    # the l2 regularization should be updated accordingly)
    if l2_norm > 0:
        # compute number of weights in the main network
        n_weights_main = sum(map(
            tf.keras.backend.count_params,
            [layer.kernel for layer in l2_layers["main"]],
        ))
        # compute the scaled l2 norm
        l2_norm_scaled = l2_norm / n_weights_main
        print(f"scaled l2 norm from {l2_norm:.1f} to {l2_norm_scaled:5f} based on {n_weights_main} weights")
        # update regularizers
        for layer in l2_layers["main"]:
            layer.kernel_regularizer.l2[...] = l2_norm_scaled

    return model, regression_weight_range


def main() -> None:
    train()


if __name__ == "__main__":
    main()
