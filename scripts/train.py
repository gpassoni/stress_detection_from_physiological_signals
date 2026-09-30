"""Train and evaluate classifiers with repeated random subject-wise splits.

For each feature table and each fold, validation and test subjects are drawn at random
and never seen during training. Test metrics are bootstrapped over the test windows, and
one summary row per (table, model) is appended to results/global_results.csv.

Example:
    python scripts/train.py --model rf bigru --no-all-df
"""

import argparse
import warnings
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stress_detection import models
from stress_detection.data import (
    create_sequence_sets,
    create_sets,
    create_subjective_sets,
    random_patient_split,
)
from stress_detection.models.metrics import bootstrap_summary
from stress_detection.paths import (
    FEATURES_DIR,
    GLOBAL_RESULTS_FILE,
    PREPROCESSED_DIR,
    ROOT,
    run_dir,
)

warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.filterwarnings("ignore")

RESULT_COLUMNS = [
    "file",
    "f1_mean",
    "f1_std",
    "f1_ci",
    "auc_mean",
    "auc_std",
    "auc_ci",
    "acc_mean",
    "acc_std",
    "acc_ci",
    "n_labels",
    "model_name",
]
# Fixed split used only for the tree models' hyper-parameter search.
GRID_SEARCH_SPLIT = ([2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [13, 14, 15], [16, 17])


@dataclass
class Experiment:
    kind: str  # "tree", "dense", "sequence" or "subjective"
    run_name: str
    n_validation: int = 2
    n_test: int = 3
    grid_search_split: tuple = field(default=GRID_SEARCH_SPLIT)


EXPERIMENTS = {
    "rf": Experiment("tree", "rf"),
    "xgb": Experiment(
        "tree", "xgb", grid_search_split=([2, 4, 5, 6, 7, 8, 9, 10, 11], [3, 13, 14, 15], [16, 17])
    ),
    "ada": Experiment("tree", "ada"),
    "nn": Experiment("dense", "nn"),
    "lstm": Experiment("sequence", "lstm", n_validation=1, n_test=2),
    "gru": Experiment("sequence", "gru", n_validation=1, n_test=4),
    "bilstm": Experiment("sequence", "bilstm"),
    "bigru": Experiment("sequence", "bigru"),
    "nn_subjective": Experiment("subjective", "nn_subjective", n_validation=2, n_test=2),
}


def build_model(name, args):
    if name == "rf":
        return models.RandomForest(grid=True, n_jobs=args.n_jobs)
    if name == "xgb":
        return models.XGBoost(grid=True, n_jobs=args.n_jobs)
    if name == "ada":
        return models.AdaBoost(grid=args.grid, n_jobs=args.n_jobs)
    if name == "nn":
        return models.NeuralClassifier(batch_size=128)
    recurrent = {
        "lstm": models.LSTMClassifier,
        "gru": models.GRUClassifier,
        "bilstm": models.BiLSTMClassifier,
        "bigru": models.BiGRUClassifier,
    }
    return recurrent[name](batch_size=128)


def feature_tables(all_df):
    """Pre-processed tables, preceded by the single-signal tables when ``all_df``."""
    tables = [PREPROCESSED_DIR / f for f in sorted(p.name for p in PREPROCESSED_DIR.iterdir())]
    if all_df:
        tables = [FEATURES_DIR / f for f in sorted(p.name for p in FEATURES_DIR.iterdir())] + tables
    return [t for t in tables if t.suffix == ".csv"]


def append_results(rows):
    df_results = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    GLOBAL_RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    header = not GLOBAL_RESULTS_FILE.exists()
    df_results.to_csv(GLOBAL_RESULTS_FILE, mode="a", header=header, index=False)


def save_bootstrap_scores(run_name, model_name, f1_bt, auc_bt, accuracy_bt):
    path = run_dir(run_name)
    np.save(path / f"{model_name}_cv_f1_bt.npy", np.array(f1_bt))
    np.save(path / f"{model_name}_cv_auc_bt.npy", np.array(auc_bt))
    np.save(path / f"{model_name}_cv_accuracy_bt.npy", np.array(accuracy_bt))


def bootstrap_indices(rng, index):
    """Resample with replacement and keep each drawn element once."""
    return np.unique(rng.choice(index, size=len(index), replace=True))


def print_fold(fold, f1_bt, auc_bt, accuracy_bt):
    print(f"------------------fold number {fold}----------------")
    print(
        "F1 Mean: ", np.mean(f1_bt),
        "Accuracy Mean: ", np.mean(accuracy_bt),
        "AUC Mean: ", np.mean(auc_bt),
    )  # fmt: skip


def result_row(table, f1_bt, auc_bt, accuracy_bt, n_iterations, y_train, model_name):
    return [
        table.relative_to(ROOT).as_posix(),
        *bootstrap_summary(f1_bt, auc_bt, accuracy_bt, n_iterations),
        len(np.unique(np.array(y_train))),
        model_name,
    ]


def run_tree(name, experiment, args):
    """Grid search once on a fixed split, then refit and evaluate on each random split."""
    for table in feature_tables(args.all_df):
        print(f"------------------ {table.name} ------------------")
        _, _, _, _, x_validation, y_validation = create_sets(table, *experiment.grid_search_split)

        f1_bt, auc_bt, accuracy_bt = [], [], []
        model = build_model(name, args)
        for fold in range(args.n_folds):
            if model.grid and fold == 0:
                model.optimize(x_validation, y_validation)

            splits = random_patient_split(experiment.n_validation, experiment.n_test)
            x_train, y_train, x_test, y_test, _, _ = create_sets(table, *splits)

            rng = np.random.default_rng()
            model.fit(x_train, y_train)
            for _ in range(args.n_iterations):
                idx = bootstrap_indices(rng, x_test.index)
                x_test_bt, y_test_bt = x_test.loc[idx], y_test.loc[idx]

                model.predict(x_test_bt)
                f1, auc, accuracy = model.score(x_test_bt, y_test_bt)
                f1_bt.append(f1)
                auc_bt.append(auc)
                accuracy_bt.append(accuracy)

            print_fold(fold, f1_bt, auc_bt, accuracy_bt)

        append_results(
            [
                result_row(
                    table, f1_bt, auc_bt, accuracy_bt, args.n_iterations, y_train, model.model_name
                )
            ]
        )
        save_bootstrap_scores(experiment.run_name, model.model_name, f1_bt, auc_bt, accuracy_bt)


def run_neural(name, experiment, args):
    """Train a fresh network per fold; early stopping uses the validation subjects."""
    rows = []
    for table in feature_tables(args.all_df):
        print(f"------------------ {table.name} ------------------")

        f1_bt, auc_bt, accuracy_bt = [], [], []
        for fold in range(args.n_folds):
            model = build_model(name, args)
            splits = random_patient_split(experiment.n_validation, experiment.n_test)
            if experiment.kind == "sequence":
                x_train, y_train, x_test, y_test, x_validation, y_validation = create_sequence_sets(
                    table, *splits, args.sequence_length, args.steps
                )
            else:
                x_train, y_train, x_test, y_test, x_validation, y_validation = create_sets(
                    table, *splits
                )

            rng = np.random.default_rng()
            model.fit(x_train, y_train, x_validation, y_validation)
            for _ in range(args.n_iterations):
                if experiment.kind == "sequence":
                    idx = bootstrap_indices(rng, range(x_test.shape[0]))
                    x_test_bt, y_test_bt = x_test[idx, :, :], y_test[idx]
                else:
                    idx = bootstrap_indices(rng, x_test.index)
                    x_test_bt, y_test_bt = x_test.loc[idx], y_test.loc[idx]

                model.predict(x_test_bt)
                f1, auc, accuracy = model.score(y_test_bt)
                f1_bt.append(f1)
                auc_bt.append(auc)
                accuracy_bt.append(accuracy)

            print_fold(fold, f1_bt, auc_bt, accuracy_bt)
            model.save_best_model(np.mean(f1_bt))

        plt.clf()
        plt.close()
        model.save_confusion_matrix(y_test_bt)
        plt.clf()
        plt.close()

        rows.append(
            result_row(
                table, f1_bt, auc_bt, accuracy_bt, args.n_iterations, y_train, model.model_name
            )
        )

    append_results(rows)
    save_bootstrap_scores(experiment.run_name, model.model_name, f1_bt, auc_bt, accuracy_bt)


def run_subjective(experiment, args):
    """Predict the questionnaire score from the features, then classify with it as an extra
    feature. The score regressor is fitted on the validation subjects."""
    for table in feature_tables(args.all_df):
        print(f"------------------ {table.name} ------------------")

        f1_bt, auc_bt, accuracy_bt = [], [], []
        for fold in range(args.n_folds):
            regressor = models.SubjectiveScoreRegressor(batch_size=128)
            predictor = models.NeuralClassifier(batch_size=128)

            splits = random_patient_split(experiment.n_validation, experiment.n_test)
            (
                x_train, _, y_train,
                x_test, _, y_test,
                x_validation, y_validation_quest, _,
            ) = create_subjective_sets(table, *splits)  # fmt: skip

            regressor.fit(x_validation, y_validation_quest)
            x_train["emotional_state"] = regressor.predict(x_train).flatten()
            x_test["emotional_state"] = regressor.predict(x_test).flatten()

            rng = np.random.default_rng()
            predictor.fit(x_train, y_train, x_test, y_test)
            for _ in range(args.n_iterations):
                idx = bootstrap_indices(rng, x_test.index)
                x_test_bt, y_test_bt = x_test.loc[idx], y_test.loc[idx]

                predictor.predict(x_test_bt)
                f1, auc, accuracy = predictor.score(y_test_bt)
                f1_bt.append(f1)
                auc_bt.append(auc)
                accuracy_bt.append(accuracy)

            print_fold(fold, f1_bt, auc_bt, accuracy_bt)

        append_results(
            [
                result_row(
                    table, f1_bt, auc_bt, accuracy_bt, args.n_iterations, y_train, "NN_Subjective"
                )
            ]
        )
        save_bootstrap_scores(experiment.run_name, regressor.model_name, f1_bt, auc_bt, accuracy_bt)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model",
        nargs="+",
        choices=[*EXPERIMENTS, "all"],
        default=["all"],
        help="models to train (default: all)",
    )
    parser.add_argument("--n-iterations", type=int, default=50, help="bootstrap resamples")
    parser.add_argument("--n-folds", type=int, default=3, help="random subject splits")
    parser.add_argument(
        "--all-df",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="also evaluate the single-signal tables in data/csvs",
    )
    parser.add_argument(
        "--grid",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="grid search for AdaBoost (RF and XGBoost always search)",
    )
    parser.add_argument("--n-jobs", type=int, default=3, help="parallel jobs for grid search")
    parser.add_argument("--steps", type=int, default=4, help="stride between sequences")
    parser.add_argument("--sequence-length", type=int, default=240, help="windows per sequence")
    return parser.parse_args()


def main():
    args = parse_args()
    plt.switch_backend("Agg")  # figures are only saved to disk
    names = list(EXPERIMENTS) if "all" in args.model else args.model

    for name in names:
        experiment = EXPERIMENTS[name]
        print(f"=============== {name} ===============")
        if experiment.kind == "tree":
            run_tree(name, experiment, args)
        elif experiment.kind == "subjective":
            run_subjective(experiment, args)
        else:
            run_neural(name, experiment, args)


if __name__ == "__main__":
    main()
