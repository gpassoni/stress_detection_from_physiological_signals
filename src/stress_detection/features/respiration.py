"""Respiration features from the chest belt."""

import numpy as np
from scipy import signal
from scipy.signal import find_peaks

from stress_detection.features.base import FeatureExtractor, get_signal


class RespFeaturesCreator(FeatureExtractor):
    fs = 700
    output_file = "resp_features.csv"
    columns = [
        "resp_chest_mean_inhalation_duration",
        "resp_chest_std_inhalation_duration",
        "resp_chest_mean_exhalation_duration",
        "resp_chest_std_exhalation_duration",
        "resp_chest_respiration_duration",
        "resp_chest_ie_ratio",
        "resp_chest_mean_stretch_range",
        "resp_chest_breath_rate",
        "resp_chest_win_mean",
        "resp_chest_win_std",
        "resp_chest_win_median",
        "resp_chest_dynamic_range",
        "resp_chest_percentile_80",
        "resp_chest_percentile_20",
        "label",
        "patient",
    ]

    def compute_patient_features(self, patient_number):
        resp, labels = get_signal("Resp", "chest", patient_number)

        # 0.1-0.35 Hz band-pass to isolate the breathing cycle
        nyquist = 0.5 * self.fs
        b, a = signal.butter(2, [0.1 / nyquist, 0.35 / nyquist], btype="band")
        resp = signal.filtfilt(b, a, resp)

        for i in range(0, len(resp) - self.fs * self.window_size, int(self.fs * self.window_shift)):
            window = resp[i : i + int(self.fs * self.window_size)]
            label_window = labels[i : i + int(self.fs * self.window_size)]

            label = self.compute_labels(label_window)
            if label not in self.sections:
                continue

            # peaks at least 1.5 s apart
            height = np.mean(window)
            inh_indices, _ = find_peaks(window, height=height, distance=1050)
            exh_indices, _ = find_peaks(-window, height=height, distance=1050)

            # time between an inhalation peak and the next exhalation peak, and vice versa
            peaks = np.sort(np.concatenate((inh_indices, exh_indices)))
            inh_exh_durations = np.diff(peaks) / self.fs
            inhalation_duration = inh_exh_durations[0::2]
            exhalation_duration = inh_exh_durations[1::2]
            n_cycles = min(len(inhalation_duration), len(exhalation_duration))

            respiration_duration = np.mean(
                [inhalation_duration[k] + exhalation_duration[k] for k in range(n_cycles)]
            )
            ie_ratio = np.mean(
                [inhalation_duration[k] / exhalation_duration[k] for k in range(n_cycles)]
            )

            inh_values = np.abs(window[inh_indices])
            exh_values = np.abs(window[exh_indices])
            mean_stretch_range = np.mean(
                [
                    np.abs(inh_values[k]) + np.abs(exh_values[k])
                    for k in range(min(len(inh_values), len(exh_values)))
                ]
            )

            # number of breath cycles in the window
            breath_rate = len(inhalation_duration)

            self.features.append(
                np.array(
                    [
                        np.mean(inhalation_duration),
                        np.std(inhalation_duration),
                        np.mean(exhalation_duration),
                        np.std(exhalation_duration),
                        respiration_duration,
                        ie_ratio,
                        mean_stretch_range,
                        breath_rate,
                        np.mean(window),
                        np.std(window),
                        np.median(window),
                        np.max(window) - np.min(window),
                        np.percentile(window, 80),
                        np.percentile(window, 20),
                        label,
                        patient_number,
                    ]
                )
            )
