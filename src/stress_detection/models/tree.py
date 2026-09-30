"""Tree-based baselines: Random Forest, AdaBoost and XGBoost.

When ``grid`` is enabled, ``optimize`` runs a 2-fold grid search (on the validation
subjects) and ``fit`` then trains a fresh model with the best parameters.
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

from stress_detection.models.metrics import classification_scores


class TreeClassifier:
    model_name: str

    def __init__(self, grid=False, n_jobs=-1):
        self.grid = grid
        self.n_jobs = n_jobs
        self.model = None
        self.preds = None
        self.unique_labels = None
        self.grid_best_params = None

    def optimize(self, x_val, y_val):
        raise NotImplementedError

    def fit(self, x_train, y_train):
        raise NotImplementedError

    def predict(self, x):
        self.preds = self.model.predict(x)
        return self.preds

    def score(self, x, y):
        """Return weighted F1, weighted OvR AUC and accuracy of the last predictions."""
        f1, auc = classification_scores(y, self.preds, len(self.unique_labels))
        return f1, auc, self.model.score(x, y)


class RandomForest(TreeClassifier):
    model_name = "Random Forest"

    def optimize(self, x_val, y_val):
        param_grid = {
            "max_depth": [3, 5, 8],
            "n_estimators": [50, 100, 300],
            "bootstrap": [True, False],
            "min_samples_split": [5, 10, 20],
            "min_samples_leaf": [1, 2, 4],
        }
        self.model = RandomForestClassifier(n_jobs=self.n_jobs, random_state=0)
        grid_search = GridSearchCV(
            estimator=self.model,
            param_grid=param_grid,
            cv=2,
            n_jobs=self.n_jobs,
            verbose=1,
        )
        grid_search.fit(x_val, y_val)
        print(grid_search.best_params_)
        self.grid_best_params = grid_search

    def fit(self, x_train, y_train):
        self.unique_labels = pd.unique(y_train)

        if self.grid_best_params is not None:
            best = self.grid_best_params.best_params_
            self.model = RandomForestClassifier(
                n_estimators=best["n_estimators"],
                max_depth=best["max_depth"],
                min_samples_split=best["min_samples_split"],
                min_samples_leaf=best["min_samples_leaf"],
                criterion="entropy",
                n_jobs=self.n_jobs,
                bootstrap=best["bootstrap"],
                random_state=0,
            )
        else:
            self.model = RandomForestClassifier(
                n_jobs=self.n_jobs, random_state=0, min_samples_leaf=20
            )
        self.model.fit(x_train, y_train)


class AdaBoost(TreeClassifier):
    model_name = "AdaBoost Model"

    def optimize(self, x_val, y_val):
        param_grid = {
            "n_estimators": [50, 100, 300],
            "learning_rate": [0.1, 0.5, 1.0],
            "estimator__max_depth": [2, 3, 5, 10],
            "estimator__min_samples_split": [5, 10, 20],
            "estimator__min_samples_leaf": [1, 2, 4],
        }
        self.model = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(criterion="entropy", random_state=0)
        )
        grid_search = GridSearchCV(self.model, param_grid, cv=2, n_jobs=self.n_jobs, verbose=1)
        grid_search.fit(x_val, y_val)
        print("Best parameters found: ", grid_search.best_params_)
        self.grid_best_params = grid_search

    def fit(self, x_train, y_train):
        self.unique_labels = np.unique(y_train)

        if self.grid_best_params is not None:
            best = self.grid_best_params.best_params_
            self.model = AdaBoostClassifier(
                n_estimators=best["n_estimators"],
                learning_rate=best["learning_rate"],
                estimator=DecisionTreeClassifier(
                    max_depth=best["estimator__max_depth"],
                    min_samples_split=best["estimator__min_samples_split"],
                    min_samples_leaf=best["estimator__min_samples_leaf"],
                    criterion="entropy",
                    random_state=0,
                ),
                random_state=0,
            )
        else:
            self.model = AdaBoostClassifier(
                estimator=DecisionTreeClassifier(
                    min_samples_split=20,
                    min_samples_leaf=4,
                    criterion="entropy",
                    random_state=0,
                )
            )
        self.model.fit(x_train, y_train)

    def predict(self, x):
        self.preds = np.round(self.model.predict(x), 0)
        return self.preds


class XGBoost(TreeClassifier):
    model_name = "XGBoost Model"

    def __init__(self, grid=False, n_jobs=1):
        super().__init__(grid=grid, n_jobs=n_jobs)

    def optimize(self, x_val, y_val):
        param_grid = {
            "max_depth": [3, 7],
            "learning_rate": [0.01, 0.1],
            "gamma": [0, 0.2],
            "subsample": [0.7, 1.0],
            "colsample_bytree": [0.7, 1.0],
            "reg_alpha": [0, 0.5],
            "reg_lambda": [1, 2],
            "n_estimators": [100, 300],
        }
        self.model = xgb.XGBClassifier(objective="multi:softmax", num_class=len(np.unique(y_val)))
        grid_search = GridSearchCV(self.model, param_grid, cv=2, n_jobs=self.n_jobs, verbose=1)
        grid_search.fit(x_val, y_val)
        print("Best parameters found: ", grid_search.best_params_)
        self.grid_best_params = grid_search

    def fit(self, x_train, y_train):
        self.unique_labels = np.unique(y_train)

        if self.grid_best_params is not None:
            best = self.grid_best_params.best_params_
            self.model = xgb.XGBClassifier(
                n_estimators=best["n_estimators"],
                learning_rate=best["learning_rate"],
                max_depth=best["max_depth"],
                gamma=best["gamma"],
                reg_alpha=best["reg_alpha"],
                reg_lambda=best["reg_lambda"],
                subsample=best["subsample"],
                colsample_bytree=best["colsample_bytree"],
                objective="multi:softmax",
                num_class=len(self.unique_labels),
            )
        else:
            self.model = xgb.XGBClassifier(
                n_estimators=100,
                objective="multi:softmax",
                num_class=len(self.unique_labels),
            )
        self.model.fit(x_train, y_train)

    def predict(self, x):
        self.preds = np.round(self.model.predict(x), 0)
        return self.preds
