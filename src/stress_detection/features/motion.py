"""Accelerometer features from the chest (700 Hz) and wrist (32 Hz) sensors.

Each 60 s window is split into 12 sub-windows; features are computed per sub-window
and smoothed with an exponentially weighted mean (span 8), keeping the last value.
"""

import numpy as np
import pandas as pd
from scipy.signal import welch

from stress_detection.features.base import FeatureExtractor, get_signal

N_SUB_WINDOWS = 12
FEATURE_NAMES = [
    "mean_x",
    "mean_y",
    "mean_z",
    "std_x",
    "std_y",
    "std_z",
    "mean_magnitude",
    "std_magnitude",
    "peak_frequencies_x",
    "peak_frequencies_y",
    "peak_frequencies_z",
    "total_energy_x",
    "total_energy_y",
    "total_energy_z",
]


class _ACCFeaturesCreator(FeatureExtractor):
    position: str
    percentile_axis: int
    write_index = False

    def compute_patient_features(self, patient_number):
        acc, labels = get_signal("ACC", self.position, patient_number)
        if self.position == "wrist":
            labels = self.downsample_labels(labels)

        for i in range(0, len(acc) - self.fs * 60, int(self.fs * self.window_shift)):
            window = acc[i : i + int(self.fs * self.window_size)]
            label_window = labels[i : i + int(self.fs * self.window_size)]

            label = self.compute_labels(label_window)
            if label not in self.sections:
                continue

            sub_window_features = []
            for window_part in np.array_split(window, N_SUB_WINDOWS):
                mean_acc = np.mean(window_part, axis=0)
                std_acc = np.std(window_part, axis=0)

                magnitude_acc = np.linalg.norm(window_part, axis=1)
                mean_magnitude_acc = np.mean(magnitude_acc)
                std_magnitude_acc = np.std(magnitude_acc)

                percentile_10_mean = np.mean(
                    np.percentile(window_part, 10, axis=self.percentile_axis)
                )
                percentile_90_mean = np.mean(
                    np.percentile(window_part, 90, axis=self.percentile_axis)
                )

                nperseg = len(window_part[:, 0]) // 2
                freqs_acc, psd_acc = zip(
                    *(
                        welch(window_part[:, axis], fs=self.fs, nperseg=nperseg)
                        for axis in range(window_part.shape[1])
                    )
                )
                peak_frequencies = [
                    freqs_acc[axis][np.argmax(psd_acc[axis])]
                    for axis in range(window_part.shape[1])
                ]

                sub_window_features.append(
                    np.array(
                        [
                            *mean_acc[:3],
                            *std_acc[:3],
                            mean_magnitude_acc,
                            std_magnitude_acc,
                            *peak_frequencies[:3],
                            np.sum(psd_acc[0]),
                            np.sum(psd_acc[1]),
                            np.sum(psd_acc[2]),
                            percentile_10_mean,
                            percentile_90_mean,
                            label,
                            patient_number,
                        ]
                    )
                )

            ewm_df = pd.DataFrame(np.array(sub_window_features)).ewm(span=8).mean()
            self.features.append(np.array(ewm_df.iloc[-1].values))


class ACCFeaturesCreator(_ACCFeaturesCreator):
    fs = 700
    position = "chest"
    percentile_axis = 0  # per-axis percentiles
    output_file = "acc_features.csv"
    # The 90th-percentile column was originally saved under the "percentile10" name;
    # kept as-is so the generated CSVs match the ones used for the reported results.
    columns = [
        *[f"acc_chest_{name}" for name in FEATURE_NAMES],
        "acc_chest_percentile10",
        "acc_chest_percentile10",
        "label",
        "patient",
    ]


class ACCWFeaturesCreator(_ACCFeaturesCreator):
    fs = 32
    position = "wrist"
    percentile_axis = 1  # per-sample percentiles across axes
    output_file = "acc_wrist_features.csv"
    columns = [
        *[f"acc_wrist_{name}" for name in FEATURE_NAMES],
        "acc_wrist_percentile10",
        "acc_wrist_percentile90",
        "label",
        "patient",
    ]
