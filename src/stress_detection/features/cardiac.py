"""Heart-rate-variability features from chest ECG and wrist BVP."""

import numpy as np
from scipy import signal
from scipy.signal import find_peaks

from stress_detection.features.base import (
    FeatureExtractor,
    calculate_tinn,
    get_signal,
    resample_hrv,
)

HRV_FEATURES = [
    "mean_hrv",
    "std_hrv",
    "mean_signal_height",
    "std_signal_height",
]
FREQUENCY_FEATURES = [
    "ulf",
    "lf",
    "hf",
    "uhf",
    "lf_hf",
    "l50_percentage",
    "sum_frequencies",
    "rel_ulf",
    "rel_lf",
    "rel_hf",
    "rel_uhf",
    "tinn",
]


class ECGFeaturesCreator(FeatureExtractor):
    fs = 700
    output_file = "ecg_features.csv"
    columns = [
        "ecg_chest_hr",
        *[f"ecg_chest_{name}" for name in HRV_FEATURES],
        "ecg_chest_rms_hrv_hrv",
        "patient",
        *[f"ecg_chest_{name}" for name in FREQUENCY_FEATURES],
        "label",
    ]

    def compute_patient_features(self, patient_number):
        ecg, labels = get_signal("ECG", "chest", patient_number)

        for i in range(0, len(ecg) - self.fs * self.window_size, int(self.fs * self.window_shift)):
            window = ecg[i : i + int(self.fs * self.window_size)]
            label_window = labels[i : i + int(self.fs * self.window_size)]

            label = self.compute_labels(label_window)
            if label not in self.sections:
                continue

            height = np.max(window) * 0.5
            peaks, properties = find_peaks(window, height=height, distance=int(self.fs * 0.5))

            hr = len(peaks)

            hrv = np.diff(peaks) / self.fs
            tinn = calculate_tinn(hrv)

            rms_hrv = np.sqrt(np.mean(hrv**2))
            mean_hrv = np.mean(hrv)
            std_hrv = np.std(hrv)

            n_pairs_l50 = np.sum(np.abs(hrv[1:] - hrv[:-1]) > 0.05)
            percentage_l50 = n_pairs_l50 / (len(hrv) - 1) * 100

            mean_height = np.mean(list(properties.values()))
            std_height = np.std(list(properties.values()))

            try:
                # Welch needs an evenly sampled series
                resampled_hrv = resample_hrv(hrv, np.float32)
                nperseg = len(resampled_hrv)
                f, Pxx = signal.welch(
                    resampled_hrv,
                    fs=4,
                    window="hann",
                    nfft=2 * nperseg,
                    nperseg=nperseg,
                )

                ulf = np.sum(Pxx[(f >= 0.01) & (f < 0.04)])
                lf = np.sum(Pxx[(f >= 0.04) & (f < 0.15)])
                hf = np.sum(Pxx[(f >= 0.15) & (f < 0.4)])
                uhf = np.sum(Pxx[(f >= 0.4) & (f <= 1)])

                sum_freq = ulf + lf + hf + uhf
                lf_hf = lf / hf if hf != 0 else 0

                rel_ulf = ulf / sum_freq
                rel_lf = lf / sum_freq
                rel_hf = hf / sum_freq
                rel_uhf = uhf / sum_freq

            except Exception:
                print("Not enough hrv samples")
                ulf = 0
                lf = 0
                hf = 0
                uhf = 0

            self.features.append(
                np.array(
                    [
                        hr,
                        mean_hrv,
                        std_hrv,
                        mean_height,
                        std_height,
                        rms_hrv,
                        patient_number,
                        ulf,
                        lf,
                        hf,
                        uhf,
                        lf_hf,
                        percentage_l50,
                        sum_freq,
                        rel_ulf,
                        rel_lf,
                        rel_hf,
                        rel_uhf,
                        tinn,
                        int(label),
                    ]
                )
            )


class BVPFeaturesCreator(FeatureExtractor):
    fs = 64
    output_file = "bvp_features.csv"
    columns = [
        "bvp_wrist_heart_rate",
        *[f"bvp_wrist_{name}" for name in HRV_FEATURES],
        "bvp_wrist_rms_hrv",
        "patient",
        *[f"bvp_wrist_{name}" for name in FREQUENCY_FEATURES],
        "label",
    ]

    def compute_patient_features(self, patient_number):
        bvp, labels = get_signal("BVP", "wrist", patient_number)
        labels = self.downsample_labels(labels)

        for i in range(0, len(bvp) - self.fs * self.window_size, int(self.fs * self.window_shift)):
            window = bvp[i : i + int(self.fs * self.window_size)]
            label_window = labels[i : i + int(self.fs * self.window_size)]

            label = self.compute_labels(label_window)
            if label not in self.sections:
                continue

            height = np.mean(window)
            peaks, properties = find_peaks(window, height=height, distance=int(self.fs * 0.5))

            hr = len(peaks)  # number of peaks per minute

            hrv = np.diff(peaks) / self.fs
            tinn = calculate_tinn(hrv)

            rms_hrv = np.sqrt(np.mean(hrv**2))
            mean_hrv = np.mean(hrv)
            std_hrv = np.std(hrv)

            n_pairs_l50 = np.sum(np.abs(hrv[1:] - hrv[:-1]) > 0.05)
            percentage_l50 = n_pairs_l50 / (len(hrv) - 1) * 100

            mean_height = np.mean(list(properties.values()))
            std_height = np.std(list(properties.values()))

            try:
                # Welch needs an evenly sampled series
                resampled_hrv = resample_hrv(hrv, np.float16)
                nperseg = len(resampled_hrv)
                f, Pxx = signal.welch(
                    resampled_hrv,
                    fs=4,
                    window="hann",
                    nfft=2 * nperseg,
                    nperseg=nperseg,
                )

                ulf = np.sum(Pxx[(f >= 0.01) & (f < 0.04)])
                lf = np.sum(Pxx[(f >= 0.04) & (f < 0.15)])
                hf = np.sum(Pxx[(f >= 0.15) & (f < 0.4)])
                uhf = np.sum(Pxx[(f >= 0.4) & (f <= 1)])

                sum_freq = ulf + lf + hf + uhf
                lf_hf = lf / hf if hf != 0 else 0

                rel_ulf = ulf / sum_freq
                rel_lf = lf / sum_freq
                rel_hf = hf / sum_freq
                rel_uhf = uhf / sum_freq

            except Exception:
                print("Not enough hrv samples")
                ulf = 0
                lf = 0
                hf = 0
                uhf = 0

            self.features.append(
                np.array(
                    [
                        hr,
                        mean_hrv,
                        std_hrv,
                        mean_height,
                        std_height,
                        rms_hrv,
                        patient_number,
                        ulf,
                        lf,
                        hf,
                        uhf,
                        lf_hf,
                        percentage_l50,
                        sum_freq,
                        rel_ulf,
                        rel_lf,
                        rel_hf,
                        rel_uhf,
                        tinn,
                        int(label),
                    ]
                )
            )
