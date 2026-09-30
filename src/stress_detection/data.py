"""Subject-wise train/test/validation sets built from the feature tables.

Labels in the CSVs follow WESAD (1 baseline, 2 stress, 3 amusement, 4 meditation)
and are shifted to start at 0.
"""

import numpy as np
import pandas as pd

from stress_detection.paths import QUEST_FEATURES_FILE

PATIENTS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 16, 17]


def random_patient_split(n_validation, n_test):
    """Draw validation and test subjects at random; the rest are used for training."""
    validation_patients = np.random.choice(PATIENTS, size=n_validation, replace=False)
    remaining = np.setdiff1d(PATIENTS, validation_patients)
    test_patients = np.random.choice(remaining, size=n_test, replace=False)
    train_patients = np.setdiff1d(remaining, test_patients)
    print(
        "train patients", train_patients,
        "test patients", test_patients,
        "validation patients", validation_patients,
    )  # fmt: skip
    return train_patients, test_patients, validation_patients


def _read_features(path):
    df = pd.read_csv(path)
    df["patient"] = round(df["patient"], 0)
    return df


def create_sets(path, train_split, test_split, validation_split):
    """Tabular features, one row per window."""
    df = _read_features(path)

    sets = []
    for split in (train_split, test_split, validation_split):
        subset = df[df["patient"].isin(split)]
        x = subset.drop(columns=["label", "patient"])
        y = subset["label"].astype(int) - 1
        sets += [x, y]
    return sets


def create_sequences(df, sequence_length, step=12):
    """Slide over each subject's consecutive windows, keeping only single-label sequences."""
    sequences = []
    labels = []

    for _, group in df.groupby("patient"):
        for start in range(0, len(group) - sequence_length + 1, step):
            end = start + sequence_length
            sequence_labels = np.unique(group.iloc[start:end, :]["label"])
            if len(sequence_labels) != 1:
                continue

            sequences.append(group.iloc[start:end, :].drop(columns=["label", "patient"]).values)
            labels.append(sequence_labels[0])

    return np.array(sequences), np.array(labels)


def create_sequence_sets(path, train_split, test_split, validation_split, length=480, steps=12):
    """Sequences of ``length`` consecutive windows for the recurrent models."""
    df = _read_features(path)

    sets = []
    for split in (train_split, test_split, validation_split):
        subset = df[df["patient"].isin(split)].copy()
        subset["label"] = subset["label"] - 1
        sets += list(create_sequences(subset, length, steps))
    return sets


def create_subjective_sets(path, train_split, test_split, validation_split):
    """Tabular features aligned with the per-window questionnaire score.

    Returns, for train/test/validation: features, emotional score and class label.
    """
    df = _read_features(path)
    original_columns = df.columns
    quest = pd.read_csv(QUEST_FEATURES_FILE)

    # align feature and questionnaire rows position-wise within each subject
    df_complete = pd.DataFrame()
    for patient_number in range(2, 18):
        patient_quest = quest[quest["patient_number"] == patient_number].reset_index(drop=True)
        patient_df = df[df["patient"] == patient_number].reset_index(drop=True)

        joined = pd.concat([patient_df, patient_quest], axis=1, join="inner")
        df_complete = pd.concat([df_complete, joined], axis=0).reset_index(drop=True)
        df_complete = df_complete.dropna()

    df = df_complete.loc[:, ~df_complete.columns.duplicated()]

    sets = []
    for split in (train_split, test_split, validation_split):
        subset = df[df["patient"].isin(split)]
        score = subset["emotional_score"]
        label = subset["label"].astype(int) - 1
        x = subset[original_columns].drop(columns=["label", "patient"])
        sets += [x, score, label]
    return sets
