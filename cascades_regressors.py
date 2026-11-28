"""Meta-aware cascade for regression estimators."""

from typing import List, Optional

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import KFold
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted


class MetaAwareCascadeRegressor(RegressorMixin, BaseEstimator):
    """A regression cascade that routes rows based on predicted absolute error.

    Each base regressor is trained on the rows that reached its stage. For
    every stage except the last, a meta-regressor is trained to predict the
    base regressor's absolute error. Those error targets are computed from
    out-of-fold base predictions. Rows whose predicted error is greater than
    ``error_threshold`` are deferred to the next stage.

    Parameters
    ----------
    base_regressors : list of estimators
        One regression estimator per cascade stage. Each must implement
        ``fit`` and ``predict``.
    meta_regressors : list of estimators
        One error-prediction regressor per transition between stages. The
        list must have one fewer element than ``base_regressors``.
    error_threshold : float, default=0.0
        Defer a row when the meta-regressor predicts an absolute error greater
        than this value. The threshold uses the units of ``y`` passed to
        ``fit``; normalize ``y`` before fitting for a scale-independent value.
    cv : int, default=5
        Number of folds used to obtain out-of-fold residuals. At a stage with
        fewer than ``cv`` rows, the number of folds is reduced to the row
        count. At least two rows are required at every trained stage.
    min_samples_fraction : float, default=0.05
        Stop adding stages when fewer than this fraction of the original
        training rows remain. A stage is also stopped when fewer rows remain
        than the number of input features.
    random_state : int, default=None
        Seed used to shuffle folds and, when supported, initialize cloned
        estimators. Each stage and fold receives a different derived seed.

    Attributes
    ----------
    cascade_ : list of fitted estimators
        Fitted base regressors, in stage order.
    meta_cascade_ : list of fitted estimators
        Fitted error-prediction regressors, one per trained transition.
    n_cascade_levels_ : int
        Number of base regressors that were fitted.
    training_indices_ : list of ndarrays
        Original row indices that reached each fitted stage during training.
    """

    def __init__(
        self,
        base_regressors: List[BaseEstimator],
        meta_regressors: List[BaseEstimator],
        error_threshold: float = 0.0,
        cv: int = 5,
        random_state: Optional[int] = None,
        min_samples_fraction: float = 0.05,
    ):
        self.base_regressors = base_regressors
        self.meta_regressors = meta_regressors
        self.error_threshold = error_threshold
        self.cv = cv
        self.random_state = random_state
        self.min_samples_fraction = min_samples_fraction

    def fit(self, X, y):
        """Fit stages in sequence, passing deferred training rows forward."""
        X, y = check_X_y(X, y, y_numeric=True)
        X = np.asarray(X)
        y = np.asarray(y)

        if not self.base_regressors:
            raise ValueError("base_regressors must contain at least one estimator")
        if len(self.meta_regressors) != len(self.base_regressors) - 1:
            raise ValueError(
                "meta_regressors must contain one fewer estimator than "
                "base_regressors (the final stage has no next stage)"
            )
        try:
            error_threshold = float(self.error_threshold)
        except (TypeError, ValueError):
            raise ValueError("error_threshold must be a non-negative finite scalar")
        if not np.isfinite(error_threshold) or error_threshold < 0:
            raise ValueError("error_threshold must be a non-negative finite scalar")
        if not isinstance(self.cv, (int, np.integer)) or self.cv < 2:
            raise ValueError("cv must be an integer greater than or equal to 2")
        try:
            min_samples_fraction = float(self.min_samples_fraction)
        except (TypeError, ValueError):
            raise ValueError("min_samples_fraction must be between 0 and 1")
        if not np.isfinite(min_samples_fraction) or not 0 <= min_samples_fraction <= 1:
            raise ValueError("min_samples_fraction must be between 0 and 1")

        self.n_features_in_ = X.shape[1]
        self.error_threshold_ = error_threshold
        self.min_samples_fraction_ = min_samples_fraction
        self.cascade_ = []
        self.meta_cascade_ = []
        self.training_indices_ = []

        X_current = X
        y_current = y
        indices_current = np.arange(len(y))

        for stage, base_template in enumerate(self.base_regressors):
            # Every OOF training split must have enough rows for the fuzzy
            # rule count, in addition to the final stage fit itself.
            n_splits = min(int(self.cv), len(y_current))
            n_rules = getattr(base_template, "n_rules", 1)
            minimum_rows = max(
                2,
                int(n_rules),
                X.shape[1],
                int(np.ceil(min_samples_fraction * len(y))),
            )
            if stage < len(self.base_regressors) - 1 and n_splits >= 2:
                minimum_rows = max(
                    minimum_rows,
                    int(np.ceil(n_rules * n_splits / (n_splits - 1))),
                )
            if len(y_current) < minimum_rows:
                break

            self.training_indices_.append(indices_current.copy())
            base = self._clone_with_seed(base_template, stage)
            base.fit(X_current, y_current)
            self.cascade_.append(base)

            if stage == len(self.base_regressors) - 1:
                break

            residuals = self._out_of_fold_absolute_errors(
                base_template, X_current, y_current, stage
            )
            meta = self._clone_with_seed(self.meta_regressors[stage], 10000 + stage)
            meta.fit(X_current, residuals)
            self.meta_cascade_.append(meta)

            estimated_errors = self._predict_vector(meta, X_current, "meta-regressor")
            estimated_errors = np.maximum(estimated_errors, 0.0)
            deferred = estimated_errors > self.error_threshold_
            X_current = X_current[deferred]
            y_current = y_current[deferred]
            indices_current = indices_current[deferred]

        self.n_cascade_levels_ = len(self.cascade_)
        if self.n_cascade_levels_ == 0:
            raise ValueError("No cascade stage could be trained; at least two rows are required")
        return self

    def predict(self, X):
        """Predict values, using each later stage only for deferred rows."""
        check_is_fitted(self, attributes=["cascade_", "meta_cascade_"])
        X = check_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but this estimator was fitted "
                f"with {self.n_features_in_} features"
            )

        predictions = np.empty(X.shape[0], dtype=float)
        remaining = np.arange(X.shape[0])

        for stage, base in enumerate(self.cascade_):
            if remaining.size == 0:
                break

            X_remaining = X[remaining]
            stage_predictions = self._predict_vector(base, X_remaining, "base regressor")

            if stage >= len(self.meta_cascade_):
                predictions[remaining] = stage_predictions
                break

            estimated_errors = self._predict_vector(
                self.meta_cascade_[stage], X_remaining, "meta-regressor"
            )
            estimated_errors = np.maximum(estimated_errors, 0.0)
            deferred = estimated_errors > self.error_threshold_
            predictions[remaining[~deferred]] = stage_predictions[~deferred]
            remaining = remaining[deferred]

        # If training stopped before all supplied stages, its last fitted
        # stage is the terminal stage for any rows still remaining.
        if remaining.size:
            predictions[remaining] = self._predict_vector(
                self.cascade_[-1], X[remaining], "base regressor"
            )
        return predictions

    def predict_with_depth(self, X):
        """Return predictions and the zero-based stage that produced each one."""
        check_is_fitted(self, attributes=["cascade_", "meta_cascade_"])
        X = check_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but this estimator was fitted "
                f"with {self.n_features_in_} features"
            )

        predictions = np.empty(X.shape[0], dtype=float)
        depths = np.full(X.shape[0], -1, dtype=int)
        remaining = np.arange(X.shape[0])

        for stage, base in enumerate(self.cascade_):
            if remaining.size == 0:
                break

            stage_predictions = self._predict_vector(base, X[remaining], "base regressor")
            if stage >= len(self.meta_cascade_):
                predictions[remaining] = stage_predictions
                depths[remaining] = stage
                break

            estimated_errors = self._predict_vector(
                self.meta_cascade_[stage], X[remaining], "meta-regressor"
            )
            estimated_errors = np.maximum(estimated_errors, 0.0)
            deferred = estimated_errors > self.error_threshold_
            committed_indices = remaining[~deferred]
            predictions[committed_indices] = stage_predictions[~deferred]
            depths[committed_indices] = stage
            remaining = remaining[deferred]

        if remaining.size:
            predictions[remaining] = self._predict_vector(
                self.cascade_[-1], X[remaining], "base regressor"
            )
            depths[remaining] = len(self.cascade_) - 1
        return predictions, depths

    def _out_of_fold_absolute_errors(self, estimator, X, y, stage):
        n_splits = min(int(self.cv), len(y))
        seed = None if self.random_state is None else self.random_state + stage
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        oof_predictions = np.empty(len(y), dtype=float)

        for fold, (train_indices, validation_indices) in enumerate(splitter.split(X)):
            fold_estimator = self._clone_with_seed(
                estimator, 20000 + stage * int(self.cv) + fold
            )
            fold_estimator.fit(X[train_indices], y[train_indices])
            oof_predictions[validation_indices] = self._predict_vector(
                fold_estimator, X[validation_indices], "base regressor"
            )

        return np.abs(y - oof_predictions)

    def _clone_with_seed(self, estimator, seed_offset):
        fitted = clone(estimator)
        if self.random_state is not None and "random_state" in fitted.get_params(deep=False):
            fitted.set_params(random_state=self.random_state + seed_offset)
        return fitted

    @staticmethod
    def _predict_vector(estimator, X, estimator_name):
        predictions = np.asarray(estimator.predict(X))
        if predictions.ndim == 2 and predictions.shape[1] == 1:
            predictions = predictions[:, 0]
        if predictions.ndim != 1 or len(predictions) != len(X):
            raise ValueError(
                f"{estimator_name} must predict one numeric value per sample"
            )
        return predictions.astype(float, copy=False)
