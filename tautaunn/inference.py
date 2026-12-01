from __future__ import annotations

import os
import re
# import json
# import time
import pickle
# import shutil
# import hashlib
from collections import defaultdict
from getpass import getuser
from copy import deepcopy
from typing import Any
import matplotlib.pyplot as plt
# import shap
# import ternary
from sklearn.metrics import roc_curve, auc, confusion_matrix, classification_report
import seaborn as sns

import numpy as np
import tensorflow as tf
# from law.util import human_duration
from tabulate import tabulate

from tautaunn.multi_dataset import MultiDataset
from tautaunn.tf_util import (
    get_device, ClassificationModelWithValidationBuffers, L2Metric, ReduceLRAndStop, CycleLR, EmbeddingEncoder,
    LivePlotWriter, FadeInLayer,
)
from tautaunn.util import load_sample_root, calc_new_columns, create_model_name, transform_data_dir_cache, get_indices
from tautaunn.config import (
    Sample, activation_settings, dynamic_columns, embedding_expected_inputs, regression_sets, cont_feature_sets,
    cat_feature_sets, lbn_sets, sample_sets, label_sets
)
from tautaunn.lbn import LBNLayer, LBNInputSelection
from tensorflow.keras import backend as K
from sklearn.utils.class_weight import compute_class_weight

this_dir = os.path.dirname(os.path.realpath(__file__))

data_dirs: dict[str, str] = {
    "2016": os.environ["TN_SKIMS_2016"],
    "2016APV": os.environ["TN_SKIMS_2016APV"],
    "2017": os.environ["TN_SKIMS_2017"],
    "2018": os.environ["TN_SKIMS_2018"],
    "2022": os.environ["TN_SKIMS_2022"],
    #"2022_TTto2L2Nu": os.environ["TN_SKIMS_2022_TTto2L2Nu"],
    "2022EE": os.environ["TN_SKIMS_2022EE"],
    #"2022EE_TTto2L2Nu": os.environ["TN_SKIMS_2022EE_TTto2L2Nu"],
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

############### 

training_path = '/eos/user/l/leamaria/taunn_data/store/Training/'

model_dir = training_path

versions = {"unparametrized_kl1": "unparametrized_kl1_2023", 
           "unparametrized_mix": "kl_mix_unparametrized_2023",
           "parametrized": "preliminary_parametrized_2023",
           "parametrized_bkgFix": "parametrized_2023_randomBkg"}

JavaColors = ["#663171", "#cf3a36", "#ea7428", "#e2998a", "#0c7156"]

def inference(
    version,
    kl_name: str = 'kl1',
    kl: float = 1.,
    sample_set: str = "ggf",
    n_folds= 5,
    fold_index = 0,
    label_set = 'multi3',
    background_weight=1.0,
    
    class_names: dict[int, str] = {
        0: "HH",
        1: "TT",
        2: "DY"
    },

    extra_columns: list[str] = [
        "event", "genWeight", "puWeight",
        # 'trigSF',"DYstitchWeight", 
        "idAndIsoAndFakeSF", "bTagweightReshape", "PrescaleWeight_PNetTauTau0p03"
    ],
    selections: str | list[str] | dict[str, list[str]] = [
        "n_btagged_jets > 1",
       # "nleps == 0",
        "isOS == 1",
        "PuppiMET_covXX >= 0",
        "PuppiMET_covYY >= 0",
        # # "fwMoment_eta_2 >= -1", 
        # # "fwMoment_eta_2 < 100",
        # # "relHtt_pt_mass < 100000", "relHbb_pt_mass < 100000",
        # # "dau2_tauIdVSjet >= 5",
        (
        "((pairType == 0) & (dau2_tauIdVSjet >= 5)) | "
        "((pairType == 1) & (dau2_tauIdVSjet >= 5)) | "
        "((pairType == 2) & (dau2_tauIdVSjet >= 5) & (dau1_tauIdVSjet >= 5)) | "
        "((pairType == 6) & (dau2_tauIdVSjet >= 0.984) & (dau1_tauIdVSjet >= 0.984) & (deltaRtautau > 0.05))"
        )
    ],

    cat_input_names: list[str] = cat_feature_sets["full"],
    # continuous input features to the network
    cont_input_names: list[str] = cont_feature_sets["default_daurot_fatjet"],

    batch_size: int = 4096,
    n_classes: int = 3
):
    # class_names: dict[int, str] = {}
    samples: list[Sample] = sample_sets[sample_set]
    # print(label_set)
    # print(label_sets[label_set])

    # print(sample_set)
    # print(sample_sets[sample_set])
    # for label, data in label_sets[label_set].items():
    #     class_names[label] = data["name"]
    #     loss_weight = 1.0 if label == 0 else background_weight
    #     for sample in sample_sets[sample_set]:
    #         if any(re.match(sample.name, pattern) for pattern in data["sample_patterns"]):
    #             samples.append(sample.with_label_and_loss_weight(label, loss_weight))
    #             continue


    samples = deepcopy(samples)
    class_names = deepcopy(class_names)
    extra_columns = deepcopy(extra_columns)
    selections = deepcopy(selections)
    cat_input_names = deepcopy(cat_input_names)
    cont_input_names = deepcopy(cont_input_names)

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
    cont_inputs_infer = []
    cat_inputs_infer = []
    labels_infer = []
    event_weights_infer = []

    # keep track of yield factors
    yield_factors: dict[str, float] = {}

    # prepare fold indices to use
    train_fold_indices: list[int] = [i for i in range(n_folds) if i != fold_index]

    # helper to flatten rec arrays
    flatten_rec = lambda r, t: r.astype([(n, t) for n in r.dtype.names], copy=False).view(t).reshape((-1, len(r.dtype)))

    # check if data is cached
    data_is_cached = False
    # if cache_dir:
    #     cache_key = [
    #         tuple(sample.hash_values for sample in samples),
    #         tuple(transform_data_dir_cache(data_dirs[year]) for year in sorted(years)),
    #         tuple(sorted(selections[year]) for year in sorted(years)),
    #         sorted(columns_to_read),
    #         combined_cont_input_names,
    #         combined_cat_input_names,
    #         n_classes,
    #         parameterize_year_any,
    #         parameterize_mass_any,
    #         parameterize_spin_any,
    #         n_folds,
    #         fold_index,
    #         validation_fraction,
    #         seed,
    #         signal_fraction
    #     ]
    #     cache_hash = hashlib.sha256(str(cache_key).encode("utf-8")).hexdigest()[:10]
    #     cache_file = os.path.join(cache_dir, f"alldata_{cache_hash}.pkl")
    #     data_is_cached = os.path.exists(cache_file)

    if False:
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

        # loop through samples
        print(len(samples))
        # print(samples)

        for sample in samples:
            data_dir = data_dirs[sample.year]
            if sample.name=="TTto2L2Nu" and '2022' in sample.year:
                print("LOOPING THROUGH TTto2L2Nu")
                if sample.year == '2022':
                    data_dir = data_dirs["2022_TTto2L2Nu"]
                    print(data_dir)
                elif sample.year =='2022EE':
                    data_dir = data_dirs["2022EE_TTto2L2Nu"]
                    print(data_dir)
            
            rec = load_sample_root(
                data_dir,
                precounter_dirs[sample.year],
                sample,
                list(columns_to_read),
                selections[sample.year],
                cache_dir=cache_dir,
            )
            n_events = len(rec)

            # add dynamic columns
            rec = calc_new_columns(rec, {name: dynamic_columns[name] for name in dyn_names})

            # prepare arrays
            cont_inputs = flatten_rec(rec[combined_cont_input_names], np.float32)
            cat_inputs = flatten_rec(rec[combined_cat_input_names], np.int32)
            labels = np.zeros((n_events, n_classes), dtype=np.float32)
            labels[:, sample.label] = 1

            kls=np.array([0., 1., 2.45, 5.])

            if sample.name.startswith('ggHH'):
                cont_inputs = np.append(
                        cont_inputs,
                        (np.ones(n_events, dtype=np.float32) * kl)[:, None],
                        axis=1,
                    )
            else:
                cont_inputs = np.append(
                        cont_inputs,
                        (np.random.choice(kls, size=n_events))[:, None],
                        axis=1,
                    )
            
            # print(cont_inputs.shape)
            # print(cat_inputs.shape)

            #deal with the fold indices
            last_digit = rec["event"] % n_folds

            inference_indices = np.where(np.any(last_digit[..., None] == fold_index, axis=1))[0]

            #fill dataset lists
            cont_inputs_infer.append(cont_inputs[inference_indices])
            cat_inputs_infer.append(cat_inputs[inference_indices])
            labels_infer.append(labels[inference_indices])

            event_weights = np.array([sample.loss_weight] * len(rec), dtype="float32")
            event_weights_infer.append(event_weights[inference_indices][..., None])

            yield_factors[sample.name] = np.abs((rec["puWeight"] * rec["genWeight"] / rec["sum_weights"]).sum())

    ## Do I need the weights and indices? wtf is the x I want to test?
    # still have no understanding of what is needed solely for the training and what is needed for the inference...

    # indices of dnn input names
    dnn_cont_input_indices = get_indices(combined_cont_input_names, cont_input_names)
    dnn_cat_input_indices = get_indices(combined_cat_input_names, cat_input_names)

### Do I really need these weights? What are they useful for?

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

    dirs = [path for path in os.listdir(training_path+version+f'_fold{fold_index}') if path.startswith('hbtres')]
    print(training_path+version+f'_fold{fold_index}')
    print(os.listdir(training_path+version+f'_fold{fold_index}'))
    print(dirs[0])

    ####### load model
    model = tf.keras.models.load_model(
        training_path+version+f'_fold{fold_index}'+ '/' + dirs[0],
        custom_objects = {"L2Metric": L2Metric}
    )
    # print(zip(cont_inputs_infer, cat_inputs_infer, labels_infer, event_weights_infer))
    # print(cont_inputs_infer)
    # print(cat_inputs_infer)
    # print(labels_infer)
    # print(event_weights_infer)

    def transform(inst, cont_inputs, cat_inputs, labels, weights):
        return cont_inputs, cat_inputs, labels, weights

    dataset_infer = MultiDataset(
        data=zip(zip(cont_inputs_infer, cat_inputs_infer, labels_infer, event_weights_infer), batch_weights),
        batch_size=batch_size,
        kind="valid",
        transform_data=transform,
        seed=None,
    )

    y_true_list = []
    y_pred_list = []
    s = 0
    i = 0
    
    for batch in dataset_infer.create_keras_generator(input_names=["cont_input", "cat_input"]):
        pred = model.predict(batch[0])
        y_true_list.append(batch[1])
        y_pred_list.append(pred)
        if s > len(batch[1]) or i > 5:
            break
        s = len(batch[1])
        i += 1

    y_true = np.concatenate(y_true_list, axis=0)
    y_pred = np.concatenate(y_pred_list, axis=0)
    print(np.unique(y_pred[y_true[:,0]==1][:,0]))

    np.save(os.path.join(model_dir, "y_true" + version + "_" + kl_name + "_fold{}".format(fold_index) + ".npy"), y_true)
    np.save(os.path.join(model_dir, "y_pred" + version + "_" + kl_name + "_fold{}".format(fold_index) + ".npy"), y_pred)

        ## plot ROC

    fpr = [i for i in range(n_classes)]
    tpr = [i for i in range(n_classes)]
    roc_auc = [i for i in range(n_classes)]
    colors=["#5790fc", "#f89c20", "#e42536", "#964a8b", "#9c9ca1", "#7a21dd"]
    cats = ["ggHH", "TT", "DY"]
    
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true[:, i], y_pred[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    plt.figure(figsize=(8, 6))

    for i, color in zip(range(n_classes), JavaColors):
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
    plt.savefig(os.path.join(model_dir, 'inferenceAUC_' + version + '_' + kl_name + '_fold{}'.format(fold_index) + '.png'))

    #Plot confusion matrix

    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_true, axis=1)

    #Statistics
    # headers = ["Class", "Events"]
    # rows = []
    # for i in range(3):
    #     rows.append([class_names[i], len([y_true[:,i]==1])])
    # #rows.append(["Total", len(dataset_train) + len(dataset_valid), len(dataset_train), len(dataset_valid)])
    # print("")
    # print(tabulate(rows, headers=headers, tablefmt="github", intfmt="_"))
    # print("")
    
    # Classification report
    print("\nClassification Report:\n")
    print(classification_report(y_true_classes, y_pred_classes))
    plt.clf()
    conf_matrix = confusion_matrix(y_true_classes, y_pred_classes)
    # Normalise
    cmrow = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(10, 8))
    sns.heatmap(cmrow, annot=True, fmt='.2f', cmap='Blues', xticklabels=["ggHH", "TT", "DY"], yticklabels=["ggHH", "TT", "DY"])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    plt.savefig(os.path.join(model_dir, 'inference_confusion_matrix_row_normalized_' + version + '_' + kl_name + '_fold{}'.format(fold_index) + '.png'))

    plt.clf()
    cmcol = conf_matrix.astype('float') / conf_matrix.sum(axis=0)[np.newaxis, :]
    plt.figure(figsize=(10, 8))
    sns.heatmap(cmcol, annot=True, fmt='.2f', cmap='Blues', xticklabels=["ggHH", "TT", "DY"], yticklabels=["ggHH", "TT", "DY"])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    plt.savefig(os.path.join(model_dir, 'inference_confusion_matrix_col_normalized_' + version + '_' + kl_name + '_fold{}'.format(fold_index) + '.png'))
    
    #plot DNN score

    plt.clf()
    plt.figure()

    plt.hist(y_pred[y_true[:,0]==1][:,0], bins=100, label=r"ggHH", color= JavaColors[0])
    plt.hist(y_pred[y_true[:,1]==1][:,0], bins=100, label=r"TT", color = JavaColors[1])
    plt.hist(y_pred[y_true[:,2]==1][:,0], bins=100, label=r"DY", color = JavaColors[2])

    plt.xlim(0, 1.0)
    plt.ylim(0)
    plt.grid()
    plt.legend(loc = "best")
    plt.xlabel("DNN score")
    plt.tight_layout()
    plt.savefig(os.path.join(model_dir,'DNNscore_' + version + '_' + kl_name + '_fold{}'.format(fold_index) + '.pdf'))
    #x=dataset_infer.create_keras_generator(input_names=["cont_input", "cat_input"])
    #y_pred = model.predict(x)

#test 
    # plt.clf()
    # plt.figure()

    # plt.hist(y_pred[y_true[:,0]==1][:,0], bins=100, label=r"ggHH", color= JavaColors[0])
    # plt.hist(y_pred[y_true[:,1]==1][:,0], bins=100, label=r"TT", color = JavaColors[1])
    # plt.hist(y_pred[y_true[:,2]==1][:,0], bins=100, label=r"DY", color = JavaColors[2])

    # plt.xlim(0, 1.1)
    # plt.ylim(0, 1000)
    # plt.grid()
    # plt.legend(loc = "best")
    # plt.xlabel("DNN score")
    # plt.tight_layout()
    # plt.savefig(os.path.join(model_dir,'DNNscore_cropped_' + version + '_' + kl_name + '_fold{}'.format(fold_index) + '.pdf'))

    # return y_true, y_pred



inference(version = versions["parametrized_bkgFix"], kl_name = "kl1", kl = 1., sample_set = 'ggf', n_folds=5, fold_index=1)