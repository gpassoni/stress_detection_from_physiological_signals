# Stress Detection from Wearable Physiological Signals

Recognising stress, amusement, meditation and baseline states from chest and wrist sensors, with handcrafted biosignal features and recurrent deep learning, evaluated on people the model has never seen.

![Python 3.10-3.11](https://img.shields.io/badge/python-3.10%E2%80%933.11-blue)

![Weighted F1 per model](.github/cover.png)

## What it is

An end-to-end machine-learning pipeline on [WESAD](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection), a multimodal dataset recorded with a chest RespiBAN and a wrist Empatica E4.
- **Features:** ten sensor streams from the chest and wrist (ECG, EDA, EMG, respiration, temperature, blood-volume pulse and accelerometer) are cut into 60-second windows and turned into physiologically grounded features. The result is **161,832 labelled windows × 146 features**.
- **Selection:** a feature-selection pipeline reduces this set.
- **Models:** nine models are compared, from tree ensembles to bidirectional GRUs.

Developed as my bachelor thesis in Data Science and Artificial Intelligence (2024).

## Why it matters

Stress is on the rise and linked to chronic physical and mental illness, so detecting it early from everyday wearables is valuable. The difficulty is **generalising to new people**, whose physiological baselines differ widely. Every model here is trained and tested on **different subjects**, so the scores reflect how the system would behave on a new user. The project also explores two less common ideas:
- **Temporal models** that read a sequence of consecutive windows.
- **A "subjective" network** that learns the subject's self-reported emotional state from questionnaires and uses it as an extra signal.

## Results

Weighted F1 and accuracy on held-out subjects, 4 affective states. Values are mean ± std over 150 bootstrapped predictions (3 subject-wise folds × 50 resamples). Full table: [`results/thesis_results.csv`](results/thesis_results.csv).

| Model | F1 (%) | Accuracy (%) |
|---|---:|---:|
| **Bidirectional GRU** | **84.92 ± 3.70** | **85.27 ± 4.03** |
| Subjective Neural Network | 83.27 ± 6.69 | 84.83 ± 5.26 |
| Bidirectional LSTM | 80.62 ± 4.54 | 78.94 ± 5.75 |
| GRU | 79.96 ± 3.63 | 81.06 ± 4.01 |
| Random Forest | 79.90 ± 5.16 | 82.54 ± 4.75 |
| LSTM | 77.36 ± 11.53 | 78.09 ± 11.49 |
| XGBoost | 75.45 ± 7.39 | 76.39 ± 6.92 |
| Neural Network | 75.08 ± 6.44 | 74.76 ± 6.06 |
| AdaBoost | 71.22 ± 5.65 | 68.09 ± 8.02 |

*Selected feature set.*

**Against the WESAD reference paper** (Schmidt et al., 2018):

| | Reference paper | This project |
|---|---:|---:|
| Best model F1 | 72.48 (LDA) | **84.92** (BiGRU) |
| Best model accuracy | 78.19 (LDA) | **85.27** (BiGRU) |
| Random Forest F1 | 64.08 | **81.82** |
| Random Forest accuracy | 74.97 | **82.73** |

**Key findings**
- **Sequence models win.** The bidirectional GRU, reading sequences of consecutive windows, is the best model overall at 85% F1 and accuracy.
- **Self-reports add signal.** Adding the predicted questionnaire score lifts the same network from 75.1 to 83.3 F1.
- **Feature selection halves the input.** It removed between a third and a half of the features without a significant change in scores, cutting training time and compute.
- **Meditation data improves most models.** Adding the meditation phase raised F1 by 5.5% on average on the selected features and 9.0% on the full set, with gains of up to 38%.
- **Motion and BVP are the most informative signals.** The accelerometer and blood-volume-pulse features give the highest and most consistent single-signal scores.

## How it works

- **Signal processing and features** ([`src/stress_detection/features`](src/stress_detection/features)): 60 s sliding windows with a 0.25 s shift, keeping only windows with a single label.
  - **Heart:** heart-rate variability from ECG and BVP in the time and frequency domain (ULF/LF/HF/UHF power, LF/HF ratio, pNN50, TINN).
  - **EDA:** decomposed into tonic (SCL) and phasic (SCR) components; skin-conductance response magnitude, duration and area.
  - **Respiration:** inhalation and exhalation timing, I:E ratio and breath rate.
  - **EMG and accelerometer:** spectral band powers per 5 s sub-window, smoothed with an exponentially weighted mean.
- **Pre-processing** ([`notebooks/03`](notebooks/03_preprocessing_feature_selection.ipynb)): subject-level merge of all signals, standardisation, then feature selection combining ANOVA, correlation-based agglomerative clustering and recursive feature elimination.
- **Models** ([`src/stress_detection/models`](src/stress_detection/models)):
  - **Tree ensembles:** Random Forest, AdaBoost and XGBoost, with grid-searched hyperparameters.
  - **A regularised dense network.**
  - **Recurrent classifiers:** LSTM, GRU, BiLSTM and BiGRU over sequences of windows.
  - **Subjective Neural Network:** a two-stage model that first regresses the self-reported score.
- **Evaluation** ([`scripts/train.py`](scripts/train.py)):
  - **Subject-wise splits:** no subject appears in both training and test, which prevents identity leakage.
  - **Class-balanced training.**
  - **Bootstrapped metrics:** weighted F1, accuracy and AUC.
- **Stack:** Python, NumPy, pandas, SciPy, scikit-learn, XGBoost, TensorFlow/Keras, matplotlib, seaborn.

## How to run it

```bash
git clone https://github.com/gpassoni/stress_detection_from_physiological_signals.git
cd stress_detection_from_physiological_signals

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[notebooks]"
```

1. **Get the data.** Download WESAD and place the subject pickles under `data/raw/` as described in [`data/README.md`](data/README.md).
2. **Extract features.** This writes `data/csvs/*_features.csv`:
   ```bash
   python scripts/extract_features.py
   ```
3. **Pre-process and select features.** Run `notebooks/03_preprocessing_feature_selection.ipynb`. It writes `data/pre_processed/complete_df.csv` and `final.csv`.
4. **Train and evaluate.** Results are appended to `results/global_results.csv`:
   ```bash
   python scripts/train.py --model bigru rf     # or --model all
   python scripts/train.py --help               # folds, bootstrap iterations, sequence length...
   ```
5. **Explore the results** in `notebooks/05_results.ipynb`.

## Project structure

```
├── src/stress_detection/
│   ├── features/        # one extractor per signal + shared windowing/labelling
│   ├── models/          # tree ensembles, dense and recurrent networks, metrics
│   ├── data.py          # subject-wise splits and sequence building
│   └── paths.py         # data/ and results/ locations
├── scripts/
│   ├── extract_features.py
│   ├── train.py         # training/evaluation CLI for all nine models
│   └── make_cover.py
├── notebooks/           # 01 EDA decomposition … 05 results
├── results/             # final results table and all recorded runs
└── data/                # download instructions (data not tracked)
```

## Next steps

- **Learned features:** combine the handcrafted features with features learned by a CNN directly from the raw signals.
- **Self-reports in the sequence model:** bring the self-report signal into the bidirectional GRU.
- **A larger cohort:** validate on more, and more diverse, participants.

## References

- P. Schmidt, A. Reiss, R. Duerichen, C. Marberger, K. Van Laerhoven. *Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection.* ICMI 2018. [doi:10.1145/3242969.3242985](https://doi.org/10.1145/3242969.3242985)
- Task Force of the ESC and NASPE. *Heart rate variability: standards of measurement, physiological interpretation and clinical use.* Circulation 93, 1043-1065, 1996.
