"""Electromyography features from the chest sensor.

Two complementary views of the same signal:
- ``EMG1FeaturesCreator``: 20 Hz high-pass, spectral and statistical features per
  sub-window, smoothed with an exponentially weighted mean.
- ``EMG2FeaturesCreator``: 50 Hz low-pass, amplitude and peak statistics per window.
"""

import numpy as np
import pandas as pd
import scipy.signal
import scipy.stats
from scipy.signal import butter, filtfilt, find_peaks

from stress_detection.features.base import FeatureExtractor, get_signal

N_SUB_WINDOWS = 12
N_BANDS = 7


class EMG1FeaturesCreator(FeatureExtractor):
    fs = 700
    output_file = "emg1_features.csv"
    columns = [
        "emg1_chest_mean",
        "emg1_chest_std",
        "emg1_chest_skewness",
        *[f"emg1_chest_band{b}" for b in range(1, N_BANDS + 1)],
        "emg1_chest_peak_frequency",
        "label",
        "patient",
        "emg1_chest_median",
        "emg1_chest_dynamic_range",
        "emg1_chest_rms",
        "emg1_chest_mean_total_frequency",
        "emg1_chest_median_total_frequency",
        "emg1_chest_mean_total_power",
        "emg1_chest_median_total_power",
        *[f"emg1_chest_band{b}_relative_power" for b in range(1, N_BANDS + 1)],
        "emg1_chest_percentile10",
        "emg1_chest_percentile90",
    ]

    def apply_filter(self, signal):
        """4th-order 20 Hz high-pass Butterworth."""
        b, a = butter(4, 20 / (0.5 * self.fs), btype="highpass")
        return filtfilt(b, a, signal)

    def compute_patient_features(self, patient_number):
        emg, labels = get_signal("EMG", "chest", patient_number)
        emg = self.apply_filter(emg)

        for i in range(0, len(emg) - self.fs * 60, int(self.fs * self.window_shift)):
            window = emg[i : i + int(self.fs * self.window_size)]
            label_window = labels[i : i + int(self.fs * self.window_size)]

            label = self.compute_labels(label_window)
            if label not in self.sections:
                continue

            sub_window_features = []
            for window_part in np.array_split(window, N_SUB_WINDOWS):
                mean = np.mean(window_part)
                std = np.std(window_part)
                median = np.median(window_part)
                dynamic_range = np.max(window_part) - np.min(window_part)
                rms = np.sqrt(np.mean(window_part**2))
                percentile10 = np.percentile(window_part, 10)
                percentile90 = np.percentile(window_part, 90)
                skewness = scipy.stats.skew(window_part)

                f, Pxx = scipy.signal.welch(
                    window_part,
                    self.fs,
                    nperseg=self.fs,
                    window="hann",
                    nfft=self.fs * 2,
                )
                Pxx = Pxx[(f >= 0) & (f <= 350)]
                f = f[(f >= 0) & (f <= 350)]

                bands = [np.mean(band) for band in np.array_split(Pxx, N_BANDS)]

                mean_total_frequency = np.sum(f * Pxx) / np.sum(Pxx)
                median_total_frequency = f[np.argsort(Pxx)[len(Pxx) // 2]]
                mean_total_power = np.sum(Pxx)
                median_total_power = np.median(Pxx)

                bands_relative_power = [np.sum(band) for band in bands] / np.sum(Pxx)

                peak_freq = f[np.argmax(Pxx)]
                sub_window_features.append(
                    np.array(
                        [
                            mean,
                            std,
                            skewness,
                            *bands,
                            peak_freq,
                            int(label),
                            patient_number,
                            median,
                            dynamic_range,
                            rms,
                            mean_total_frequency,
                            median_total_frequency,
                            mean_total_power,
                            median_total_power,
                            *bands_relative_power,
                            percentile10,
                            percentile90,
                        ]
                    )
                )

            ewm_df = pd.DataFrame(np.array(sub_window_features)).ewm(span=8).mean()
            self.features.append(np.array(ewm_df.iloc[-1].values))


class EMG2FeaturesCreator(FeatureExtractor):
    fs = 700
    output_file = "emg2_features.csv"
    columns = [
        "emg2_chest_mean",
        "emg2_chest_median",
        "emg2_chest_std",
        "emg2_chest_amplitude",
        "emg2_chest_10th_percentile",
        "emg2_chest_90th_percentile",
        "emg2_chest_number_of_peaks",
        "emg2_chest_peaks_mean",
        "emg2_chest_peaks_std",
        "emg2_chest_peaks_range_amplitude",
        "label",
        "patient",
        "emg2_chest_sum_peaks_amplitude",
    ]

    def apply_filter(self, signal):
        """4th-order 50 Hz low-pass Butterworth."""
        b, a = butter(4, 50 / (0.5 * self.fs), btype="low")
        return filtfilt(b, a, signal)

    def compute_patient_features(self, patient_number):
        emg, labels = get_signal("EMG", "chest", patient_number)
        emg = self.apply_filter(emg)
        threshold = np.percentile(emg, 99)

        for i in range(0, len(emg) - self.fs * self.window_size, int(self.fs * self.window_shift)):
            window = emg[i : i + int(self.fs * self.window_size)]
            label_window = labels[i : i + int(self.fs * self.window_size)]

            label = self.compute_labels(label_window)
            if label not in self.sections:
                continue

            distance = int(0.05 * self.fs)
            peaks_up, _ = find_peaks(window, height=threshold, distance=distance)
            peaks_down, _ = find_peaks(-window, height=threshold, distance=distance)
            peaks = np.sort(np.concatenate((peaks_up, peaks_down)))

            if len(peaks) != 0:
                number_of_peaks = len(peaks)
                peaks_mean = np.mean(window[peaks])
                peaks_std = np.std(window[peaks])
                peaks_range_amplitude = np.max(window[peaks]) - np.min(window[peaks])
                sum_peaks_amplitude = np.sum(np.abs(window[peaks]))
            else:
                number_of_peaks = 0
                peaks_mean = 0
                peaks_std = 0
                peaks_range_amplitude = 0
                sum_peaks_amplitude = 0

            self.features.append(
                np.array(
                    [
                        np.mean(window),
                        np.median(window),
                        np.std(window),
                        np.max(window) - np.min(window),
                        np.percentile(window, 10),
                        np.percentile(window, 90),
                        number_of_peaks,
                        peaks_mean,
                        peaks_std,
                        peaks_range_amplitude,
                        label,
                        patient_number,
                        sum_peaks_amplitude,
                    ]
                )
            )
