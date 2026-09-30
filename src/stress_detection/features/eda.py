"""Electrodermal-activity features from the chest (700 Hz) and wrist (4 Hz) sensors."""

import numpy as np
import scipy.sparse as sp
from scipy.integrate import simps
from scipy.signal import butter, filtfilt, find_peaks
from scipy.stats import pearsonr

from stress_detection.features.base import FeatureExtractor, get_signal


class EDAFeaturesCreator(FeatureExtractor):
    """Chest EDA, split into tonic (SCL) and phasic (SCR) components."""

    fs = 700
    output_file = "eda_features.csv"
    columns = [
        "eda_chest_mean",
        "eda_chest_std",
        "eda_chest_min",
        "eda_chest_max",
        "eda_chest_dynamic_range",
        "eda_chest_mean_scr",
        "eda_chest_std_scr",
        "eda_chest_mean_scl",
        "eda_chest_std_scl",
        "eda_chest_corr_coef",
        "eda_chest_p_value",
        "eda_chest_sum_magnitudes",
        "eda_chest_sum_durations",
        "eda_chest_sum_areas",
        "label",
        "patient",
    ]

    def apply_filter(self, eda_signal):
        """4th-order 0.05 Hz low-pass Butterworth."""
        b, a = butter(4, 0.05 / (0.5 * self.fs), btype="low")
        return filtfilt(b, a, eda_signal)

    @staticmethod
    def decompose_eda(x_eda, lambd):
        """Split EDA into SCL (smooth trend) and SCR (residual) with a second-difference penalty."""
        n = len(x_eda)
        e = np.ones(n)
        d2 = sp.diags([e, -2 * e, e], [0, 1, 2], shape=(n - 2, n))

        a = sp.eye(n) + lambd**2 * d2.T @ d2
        x_scl = sp.linalg.spsolve(a, x_eda)
        return x_scl, x_eda - x_scl

    def startle_responses(self, signal, peaks):
        """Summed magnitude, duration and area of the skin-conductance responses at ``peaks``."""
        startle_magnitudes = []
        response_durations = []
        response_areas = []

        for peak in peaks:
            baseline_window = self.fs // 10
            if peak >= baseline_window:
                baseline = np.min(signal[peak - baseline_window : peak])
            else:
                baseline = signal[0]

            startle_magnitudes.append(signal[peak] - baseline)

            end = peak
            while end < len(signal) and signal[end] > baseline:
                end += 1
            response_durations.append((end - peak) / self.fs)

            if end > peak:
                response_areas.append(simps(signal[peak:end] - baseline, dx=1 / self.fs))

        return (
            np.sum(startle_magnitudes),
            np.sum(response_durations),
            np.sum(response_areas),
        )

    def compute_patient_features(self, patient_number):
        eda, labels = get_signal("EDA", "chest", patient_number)
        scl_full, scr_full = self.decompose_eda(eda, 1500)

        for i in range(0, len(eda) - self.fs * self.window_size, int(self.fs * self.window_shift)):
            end = i + int(self.fs * self.window_size)
            window = eda[i:end].flatten()
            scl = scl_full[i:end].flatten()
            scr = scr_full[i:end].flatten()

            label = self.compute_labels(labels[i:end])
            if label not in self.sections:
                continue

            filtered_window = self.apply_filter(window)
            mean_eda = np.mean(filtered_window)
            std_eda = np.std(filtered_window)
            min_eda = np.min(filtered_window)
            max_eda = np.max(filtered_window)
            dynamic_range = max_eda - min_eda

            mean_scr = np.mean(scr)
            std_scr = np.std(scr)
            mean_scl = np.mean(scl)
            std_scl = np.std(scl)

            time = np.linspace(0, len(scl) / self.fs, len(scl))
            correlation_coef, p_value = pearsonr(time, scl)

            height = np.percentile(scr, 99.9)
            peaks_up, _ = find_peaks(scr, height=height, distance=self.fs // 2)
            peaks_down, _ = find_peaks(-scr, height=height, distance=self.fs // 2)
            peaks = np.sort(np.concatenate([peaks_up, peaks_down]))
            sum_magnitudes, sum_durations, sum_areas = self.startle_responses(scr, peaks)

            self.features.append(
                np.array(
                    [
                        mean_eda,
                        std_eda,
                        min_eda,
                        max_eda,
                        dynamic_range,
                        mean_scr,
                        std_scr,
                        mean_scl,
                        std_scl,
                        correlation_coef,
                        p_value,
                        sum_magnitudes,
                        sum_durations,
                        sum_areas,
                        int(label),
                        patient_number,
                    ]
                )
            )


class EDAWFeaturesCreator(FeatureExtractor):
    """Wrist EDA (Empatica E4)."""

    fs = 4
    output_file = "eda_wrist_features.csv"
    columns = [
        "eda_wrist_mean_scl",
        "eda_wrist_std_scl",
        "eda_wrist_min_scl",
        "eda_wrist_max_scl",
        "eda_wrist_dynamic_range_scl",
        "eda_wrist_corr_coef",
        "eda_wrist_p_value",
        "label",
        "patient",
    ]

    def __init__(self, sections, window_size, window_shift, labels_precision=1):
        # The wrist extractor always requires label-pure windows.
        super().__init__(sections, window_size, window_shift, labels_precision=1)

    def compute_patient_features(self, patient_number):
        eda, labels = get_signal("EDA", "wrist", patient_number)
        labels = self.downsample_labels(labels)

        for i in range(0, len(eda) - self.fs * self.window_size, int(self.fs * self.window_shift)):
            window = eda[i : i + int(self.fs * self.window_size)]
            label_window = labels[i : i + int(self.fs * self.window_size)]

            label = self.compute_labels(label_window)
            if label not in self.sections:
                continue

            mean_eda = np.mean(window)
            std_eda = np.std(window)
            min_eda = np.min(window)
            max_eda = np.max(window)
            dynamic_range = max_eda - min_eda

            time = np.linspace(0, len(window) / self.fs, len(window))
            correlation_coef, p_value = pearsonr(time, window)

            self.features.append(
                np.array(
                    [
                        mean_eda,
                        std_eda,
                        min_eda,
                        max_eda,
                        dynamic_range,
                        correlation_coef,
                        p_value,
                        int(label),
                        patient_number,
                    ]
                )
            )
