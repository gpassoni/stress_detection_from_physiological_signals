"""Settings used to build the feature tables in data/csvs."""

# WESAD labels kept: 1 baseline, 2 stress, 3 amusement, 4 meditation.
# Use [1, 2, 3] for the 3-class experiments.
SECTIONS = [1, 2, 3, 4]
WINDOW_SIZE = 60  # seconds
WINDOW_SHIFT = 0.25  # seconds
LABELS_PRECISION = 1  # fraction of a window that must share the majority label

# Signals to extract. "TEMPW" (wrist temperature) was not in the original run list;
# add it to regenerate temp_wrist_features.csv.
SIGNALS = ["ECG", "BVP", "EDA", "TEMP", "EMG1", "EMG2", "ACC", "ACCW", "RESP", "EDAW"]
