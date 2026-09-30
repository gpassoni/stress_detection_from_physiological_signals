"""Shared plumbing for the per-signal feature extractors."""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from stress_detection.paths import FEATURES_DIR, RAW_DIR

LABELS_FS = 700  # WESAD labels are sampled at the RespiBAN (chest) rate
PATIENTS = [p for p in range(2, 18) if p != 12]  # S12 does not exist in WESAD


def get_signal(signal_name, position, patient_number):
    """Load one signal and the label stream of a subject from its WESAD pickle."""
    data = pd.read_pickle(RAW_DIR / f"S{patient_number}" / f"S{patient_number}.pkl")

    if signal_name in ("ACC", "ACCW"):
        signal = data["signal"][position][signal_name]
    else:
        signal = data["signal"][position][signal_name].flatten()

    print(f"Retrieved signal {signal_name} from position {position} of patient {patient_number}")
    return signal, data["label"]


class FeatureExtractor:
    """Slides a window over one signal of every subject and writes the features to CSV.

    Subclasses set ``fs``, ``columns`` and ``output_file`` and implement
    ``compute_patient_features``, which appends one feature row per window to ``self.features``.
    """

    fs: int
    columns: list[str]
    output_file: str
    write_index = True

    def __init__(self, sections, window_size, window_shift, labels_precision=1):
        self.sections = sections
        self.window_size = window_size
        self.window_shift = window_shift
        self.labels_precision = labels_precision
        self.features = []

    def compute_labels(self, label_window):
        """Majority label of the window, or 0 if it is not pure enough."""
        counts = np.bincount(label_window)
        if counts.max() / len(label_window) >= self.labels_precision:
            return counts.argmax()
        return 0

    def downsample_labels(self, labels):
        """Nearest-neighbour resampling of the 700 Hz labels to the signal rate."""
        time_stamps = np.arange(0, len(labels) / LABELS_FS, 1 / LABELS_FS)
        new_time_stamps = np.linspace(
            time_stamps[0], time_stamps[-1], len(labels) * self.fs // LABELS_FS
        )
        interpolated_function = interp1d(time_stamps, labels, kind="nearest")
        return interpolated_function(new_time_stamps).astype(int)

    def compute_patient_features(self, patient_number):
        raise NotImplementedError

    def start(self):
        for patient in PATIENTS:
            print(f"Processing patient {patient}")
            self.compute_patient_features(patient)
            print(f"Patient {patient} processed, {len(self.features)} windows processed")

        FEATURES_DIR.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(self.features, columns=self.columns).reset_index(drop=True)
        df.to_csv(FEATURES_DIR / self.output_file, index=self.write_index)


def calculate_tinn(rr_intervals, bin_width=8):
    """Triangular interpolation of the NN-interval histogram (TINN)."""
    num_bins = int(np.ceil((np.max(rr_intervals) - np.min(rr_intervals)) / bin_width))
    hist, bin_edges = np.histogram(rr_intervals, bins=num_bins)
    area = np.sum(hist) * (bin_edges[1] - bin_edges[0])
    return area / np.max(hist)


def resample_hrv(hrv, dtype):
    """Cubic resampling of an inter-beat-interval series to 4 Hz (needed for Welch)."""
    time_stamps = np.cumsum(hrv.astype(dtype))
    total_duration = time_stamps[-1]
    new_time_stamps = np.linspace(time_stamps[0], total_duration, int(total_duration * 4))
    interpolated_function = interp1d(time_stamps, hrv, kind="cubic", fill_value="extrapolate")
    return interpolated_function(new_time_stamps)
