"""Keras models: a feed-forward classifier, recurrent sequence classifiers and the
questionnaire-score regressor used by the "subjective" pipeline."""

import os

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import backend as K
from tensorflow.keras import regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    GRU,
    LSTM,
    BatchNormalization,
    Bidirectional,
    Dense,
    Dropout,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.regularizers import l1_l2

from stress_detection.models.metrics import (
    classification_scores,
    save_confusion_matrix,
    save_loss_curve,
)
from stress_detection.paths import run_dir


def _recall(y_true, y_pred):
    true_positives = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
    possible_positives = K.sum(K.round(K.clip(y_true, 0, 1)))
    return true_positives / (possible_positives + K.epsilon())


def _precision(y_true, y_pred):
    true_positives = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
    predicted_positives = K.sum(K.round(K.clip(y_pred, 0, 1)))
    return true_positives / (predicted_positives + K.epsilon())


def f1_m(y_true, y_pred):
    """Batch-wise F1, used as a Keras training metric."""
    precision = _precision(y_true, y_pred)
    recall = _recall(y_true, y_pred)
    return 2 * ((precision * recall) / (precision + recall + K.epsilon()))


class KerasClassifier:
    """Common fit/predict/score logic for the softmax classifiers."""

    model_name: str
    run_name: str
    epochs: int
    early_stopping_patience: int
    lr_patience: int
    clipnorm = None

    def __init__(self, initial_learning_rate=0.001, batch_size=128):
        self.initial_learning_rate = initial_learning_rate
        self.batch_size = batch_size
        self.l1_reg = 0.1
        self.l2_reg = 0.1
        self.model = None
        self.history = None
        self.preds = None
        self.unique_labels = None

    @property
    def output_dir(self):
        return run_dir(self.run_name)

    def build(self, input_shape, n_classes):
        raise NotImplementedError

    def fit(self, x_train, y_train, x_validation, y_validation):
        self.unique_labels = pd.unique(y_train)
        self.model = self.build(x_train.shape[1:], len(np.unique(y_train)))

        optimizer_kwargs = {} if self.clipnorm is None else {"clipnorm": self.clipnorm}
        optimizer = tf.keras.optimizers.Adam(
            learning_rate=self.initial_learning_rate, **optimizer_kwargs
        )
        self.model.compile(
            optimizer=optimizer,
            loss="categorical_crossentropy",
            metrics=["accuracy", f1_m],
        )

        class_weights = compute_class_weight(
            class_weight="balanced", classes=np.unique(y_train), y=y_train
        )
        callbacks = [
            EarlyStopping(
                monitor="val_loss",
                patience=self.early_stopping_patience,
                restore_best_weights=True,
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.2,
                patience=self.lr_patience,
                min_lr=0.00001,
            ),
        ]

        self.history = self.model.fit(
            x_train,
            tf.keras.utils.to_categorical(y_train),
            epochs=self.epochs,
            class_weight=dict(enumerate(class_weights)),
            batch_size=self.batch_size,
            validation_data=(x_validation, tf.keras.utils.to_categorical(y_validation)),
            callbacks=callbacks,
            verbose=1,
            shuffle=True,
        )
        save_loss_curve(self.history, self.model_name, self.output_dir / "training_loss.png")

    def predict(self, x):
        self.preds = self.model.predict(x).argmax(axis=1)
        return self.preds

    def score(self, y):
        """Return weighted F1, weighted OvR AUC and accuracy of the last predictions."""
        f1, auc = classification_scores(y, self.preds, len(self.unique_labels))
        return f1, auc, np.mean(y == self.preds)

    def save_confusion_matrix(self, y_true):
        save_confusion_matrix(y_true, self.preds, self.output_dir / "confusion_matrix.png")

    def save_best_model(self, f1_score):
        """Keep a checkpoint of the model with the best mean F1 seen so far."""
        checkpoint = self.output_dir / "best_model.h5"
        history_file = self.output_dir / f"{self.model_name}_results.csv"

        if not checkpoint.exists():
            self.model.save(checkpoint)
        elif os.path.exists(history_file):
            f1_history = pd.read_csv(history_file, usecols=range(9))["f1_mean"]
            if f1_score > f1_history.max():
                self.model.save(checkpoint)
                print("Model saved")


class NeuralClassifier(KerasClassifier):
    """Two-layer MLP on the tabular window features."""

    model_name = "NN Model"
    run_name = "nn"
    epochs = 200
    early_stopping_patience = 10
    lr_patience = 5

    def __init__(self, l2_strenght=0.01, initial_learning_rate=0.001, batch_size=128):
        super().__init__(initial_learning_rate=initial_learning_rate, batch_size=batch_size)
        self.l2_strength = l2_strenght
        self.dropout_out = 0.4

    def build(self, input_shape, n_classes):
        reg = l1_l2(l1=self.l1_reg, l2=self.l2_reg)
        model = Sequential()
        model.add(Dense(8, activation="relu", input_dim=input_shape[0], kernel_regularizer=reg))
        model.add(Dropout(self.dropout_out))
        model.add(BatchNormalization())
        model.add(Dense(4, activation="relu", input_dim=input_shape[0], kernel_regularizer=reg))
        model.add(Dropout(self.dropout_out))
        model.add(BatchNormalization())
        model.add(
            Dense(
                n_classes,
                activation="softmax",
                kernel_regularizer=regularizers.l1(self.l2_strength),
            )
        )
        return model


class RecurrentClassifier(KerasClassifier):
    """Single 3-unit recurrent layer followed by a 16-unit dense head."""

    cell: type
    bidirectional = False
    epochs = 75
    early_stopping_patience = 5
    lr_patience = 3
    clipnorm = 1.0
    recurrent_dropout = 0.2
    dropout_in = 0.2
    dropout_out = 0.3

    def __init__(self, initial_learning_rate=0.001, batch_size=64):
        super().__init__(initial_learning_rate=initial_learning_rate, batch_size=batch_size)

    def build(self, input_shape, n_classes):
        tf.keras.backend.clear_session()

        reg = l1_l2(l1=self.l1_reg, l2=self.l2_reg)
        recurrent = self.cell(
            3,
            return_sequences=False,
            input_shape=tuple(input_shape),
            kernel_regularizer=reg,
            recurrent_dropout=self.recurrent_dropout,
            dropout=self.dropout_in,
        )

        model = Sequential()
        model.add(Bidirectional(recurrent) if self.bidirectional else recurrent)
        model.add(Dropout(self.dropout_out))
        model.add(BatchNormalization())
        model.add(Dense(16, activation="relu", kernel_regularizer=reg))
        model.add(Dropout(self.dropout_out))
        model.add(BatchNormalization())
        model.add(Dense(n_classes, activation="softmax", kernel_regularizer=reg))
        return model


class LSTMClassifier(RecurrentClassifier):
    model_name = "LSTM Model"
    run_name = "lstm"
    cell = LSTM
    recurrent_dropout = 0.3
    dropout_in = 0.3


class GRUClassifier(RecurrentClassifier):
    model_name = "GRU Model"
    run_name = "gru"
    cell = GRU


class BiLSTMClassifier(RecurrentClassifier):
    model_name = "BiLSTM Model"
    run_name = "bilstm"
    cell = LSTM
    bidirectional = True


class BiGRUClassifier(RecurrentClassifier):
    model_name = "BiGRU Model"
    run_name = "bigru"
    cell = GRU
    bidirectional = True
    early_stopping_patience = 10
    lr_patience = 5


class SubjectiveScoreRegressor:
    """Small MLP that predicts the self-reported emotional score from the features.

    Its predictions are appended as an extra feature for ``NeuralClassifier``.
    """

    model_name = "NN Model"

    def __init__(self, initial_learning_rate=0.001, batch_size=128):
        self.initial_learning_rate = initial_learning_rate
        self.batch_size = batch_size
        self.dropout_out = 0.4
        self.l1_reg = 0.1
        self.l2_reg = 0.1
        self.model = None
        self.history = None
        self.preds = None

    def fit(self, x, y):
        reg = l1_l2(l1=self.l1_reg, l2=self.l2_reg)
        self.model = Sequential()
        self.model.add(Dense(2, activation="relu", input_dim=x.shape[1], kernel_regularizer=reg))
        self.model.add(Dropout(self.dropout_out))
        self.model.add(BatchNormalization())
        self.model.add(Dense(1, activation="linear", kernel_regularizer=reg))

        optimizer = tf.keras.optimizers.Adam(learning_rate=self.initial_learning_rate)
        self.model.compile(optimizer=optimizer, loss="mean_squared_error", metrics=["mae"])

        callbacks = [
            EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=5, min_lr=0.00001),
        ]
        self.history = self.model.fit(
            x,
            y,
            epochs=200,
            batch_size=self.batch_size,
            validation_split=0.2,
            callbacks=callbacks,
            verbose=1,
            shuffle=True,
        )

    def predict(self, x):
        self.preds = self.model.predict(x).flatten()
        return self.preds

    def score(self, y):
        """Return RMSE, MAE and R^2 of the last predictions."""
        residuals = y - self.preds
        rmse = np.sqrt(np.mean(residuals**2))
        mae = np.mean(np.abs(residuals))
        r2 = 1 - np.sum(residuals**2) / np.sum((y - np.mean(y)) ** 2)
        return rmse, mae, r2
