"""Skin-temperature features from the chest (700 Hz) and wrist (4 Hz) sensors."""

import numpy as np
from scipy.interpolate import interp1d

from stress_detection.features.base import FeatureExtractor, get_signal


def _temperature_features(window):
    """Mean, standard deviation, mean slope and dynamic range of a window."""
    return [
        np.mean(window),
        np.std(window),
        np.mean(np.diff(window)),
        np.max(window) - np.min(window),
    ]


class TempFeaturesCreator(FeatureExtractor):
    fs = 700
    output_file = "temp_features.csv"
    columns = [
        "temp_chest_mean",
        "temp_chest_std",
        "temp_chest_slope",
        "temp_chest_dynamic_range",
        "label",
        "patient",
    ]

    def compute_patient_features(self, patient_number):
        temp, labels = get_signal("Temp", "chest", patient_number)

        for i in range(0, len(temp) - self.fs * self.window_size, int(self.fs * self.window_shift)):
            window = temp[i : i + int(self.fs * self.window_size)]
            label_window = labels[i : i + int(self.fs * self.window_size)]

            label = self.compute_labels(label_window)
            if label not in self.sections:
                continue

            self.features.append(
                np.array([*_temperature_features(window), int(label), patient_number])
            )


class TempWFeaturesCreator(FeatureExtractor):
    """Wrist temperature, upsampled from 4 Hz to 20 Hz before windowing."""

    fs = 4
    resampled_fs = 20
    output_file = "temp_wrist_features.csv"
    # Column names after the first were originally saved with a "temp_chest" prefix;
    # kept as-is so the generated CSVs match the ones used for the reported results.
    columns = [
        "temp_wrist_mean",
        "temp_chest_std",
        "temp_chest_slope",
        "temp_chest_dynamic_range",
        "label",
        "patient",
    ]

    def resample_signal(self, signal, new_fs):
        """Cubic resampling from the native 4 Hz; also updates ``self.fs`` to ``new_fs``."""
        self.fs = 4
        time_stamps = np.arange(0, len(signal) / self.fs, 1 / self.fs)
        new_time_stamps = np.linspace(
            time_stamps[0], time_stamps[-1], len(signal) * new_fs // self.fs
        )
        interpolated_function = interp1d(time_stamps, signal, kind="cubic")
        self.fs = new_fs
        return interpolated_function(new_time_stamps)

    def compute_patient_features(self, patient_number):
        temp, labels = get_signal("TEMP", "wrist", patient_number)
        temp = self.resample_signal(temp, self.resampled_fs)
        labels = self.downsample_labels(labels)  # to self.fs, i.e. the resampled rate

        for i in range(0, len(temp) - self.fs * self.window_size, int(self.fs * self.window_shift)):
            window = temp[i : i + int(self.fs * self.window_size)]
            label_window = labels[i : i + int(self.fs * self.window_size)]

            label = self.compute_labels(label_window)
            if label not in self.sections:
                continue

            self.features.append(
                np.array([*_temperature_features(window), int(label), patient_number])
            )
