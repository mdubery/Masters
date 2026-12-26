# tf_models.py
from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # skip CUDA probe on CPU-only/iGPU machines
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")   # hide INFO/WARNING/ERROR C++ startup logs
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0") 
from numpy.typing import ArrayLike, NDArray
from sklearn.model_selection import train_test_split
from tensorflow import keras


class EpochLogger(keras.callbacks.Callback):
    """Print training metrics every `every` epochs."""

    def __init__(self, every: int) -> None:
        super().__init__()
        self.every = every

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        if (epoch + 1) % self.every == 0:
            metrics = " - ".join(f"{k}: {v:.5g}" for k, v in (logs or {}).items())
            print(f"Epoch {epoch + 1}: {metrics}")


class TFMLPClassifier:
    """Sklearn-compatible wrapper around a binary TensorFlow/Keras MLP."""

    def __init__(
        self,
        model: keras.Sequential,
        n_features: int,
        predict_batch_size: int = 4096,
    ) -> None:
        self.model = model
        self.n_features = n_features
        self.predict_batch_size = predict_batch_size

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        X_arr = np.asarray(X, dtype=np.float32)
        p1 = self.model.predict(
            X_arr,
            batch_size=self.predict_batch_size,
            verbose=0,
        ).ravel().astype(np.float64)
        return np.column_stack((1.0 - p1, p1))

    def predict(self, X: ArrayLike) -> NDArray[np.int64]:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int64)

    def __getstate__(self) -> dict[str, Any]:
        """Serialize architecture + weights cleanly for joblib.dump."""
        return {
            "config": self.model.get_config(),
            "weights": self.model.get_weights(),
            "n_features": self.n_features,
            "predict_batch_size": self.predict_batch_size,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.n_features = state["n_features"]
        self.predict_batch_size = state["predict_batch_size"]
        self.model = keras.Sequential.from_config(state["config"])
        self.model.build((None, self.n_features))
        self.model.set_weights(state["weights"])


def train_tf_classifier(
    X_train: ArrayLike,
    y_train: ArrayLike,
    *,
    hidden_layer_sizes: Sequence[int] = (64, 32),
    activation: str = "relu",
    batch_size: int = 512,
    early_stopping: bool = True,
    validation_fraction: float = 0.1,
    n_iter_no_change: int = 15,
    max_iter: int = 3000,
    learning_rate: float = 1e-3,
    l2_reg: float = 0.0,
    tol: float = 1e-4,
    random_state: int | None = None,
    verbose: int = 0,
    log_every: int | None = None,
) -> TFMLPClassifier:
    """Train a binary Keras MLP mirroring sklearn.neural_network.MLPClassifier."""
    if random_state is not None:
        keras.utils.set_random_seed(random_state)

    X_arr = np.asarray(X_train, dtype=np.float32)
    y_arr = np.asarray(y_train, dtype=np.float32)

    # Stratified split matches sklearn's early_stopping behavior
    if early_stopping:
        X_fit, X_val, y_fit, y_val = train_test_split(
            X_arr,
            y_arr,
            test_size=validation_fraction,
            random_state=random_state,
            stratify=y_arr,
        )
        validation_data = (X_val, y_val)
        callbacks: list[keras.callbacks.Callback] = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=n_iter_no_change,
                min_delta=tol,
                restore_best_weights=True,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=max(8, n_iter_no_change // 3),
                min_delta=0.0,
                min_lr=1e-7,
            ),
        ]
    else:
        X_fit, y_fit = X_arr, y_arr
        validation_data = None
        callbacks = []

    reg = keras.regularizers.L2(l2_reg) if l2_reg > 0.0 else None
    layers: list[keras.layers.Layer] = [keras.Input(shape=(X_arr.shape[1],))]
    for units in hidden_layer_sizes:
        layers.append(
            keras.layers.Dense(
                units,
                activation=activation,
                kernel_regularizer=reg,
            )
        )
    layers.append(keras.layers.Dense(1, activation="sigmoid"))

    model = keras.Sequential(layers)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        # Focal loss trade-off: slightly compresses probabilities toward 0.5 vs. standard BCE.
        # loss=keras.losses.BinaryFocalCrossentropy(gamma=2.0),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=["accuracy"],
        steps_per_execution=64,
        jit_compile=True,
    )

    if log_every is not None and log_every > 0:
        callbacks.append(EpochLogger(log_every))
        verbose = 0

    model.fit(
        X_fit,
        y_fit,
        batch_size=batch_size,
        epochs=max_iter,
        validation_data=validation_data,
        callbacks=callbacks,
        shuffle=True,
        verbose=verbose,
    )

    return TFMLPClassifier(model=model, n_features=X_arr.shape[1])


class TFMLPRegressor:
    """Sklearn-compatible wrapper around a multi-output TensorFlow/Keras MLP."""

    def __init__(
        self,
        model: keras.Model,
        n_features: int,
        squeeze_output: bool = False,
        predict_batch_size: int = 4096,
    ) -> None:
        self.model = model
        self.n_features = n_features
        self.squeeze_output = squeeze_output
        self.predict_batch_size = predict_batch_size

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        X_arr = np.asarray(X, dtype=np.float32)
        preds = self.model.predict(
            X_arr,
            batch_size=self.predict_batch_size,
            verbose=0,
        ).astype(np.float64)
        return preds.ravel() if self.squeeze_output else preds

    def __getstate__(self) -> dict[str, Any]:
        """Serialize architecture + weights cleanly for joblib.dump."""
        return {
            "config": self.model.get_config(),
            "weights": self.model.get_weights(),
            "n_features": self.n_features,
            "squeeze_output": self.squeeze_output,
            "predict_batch_size": self.predict_batch_size,
            "is_sequential": isinstance(self.model, keras.Sequential),
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.n_features = state["n_features"]
        self.squeeze_output = state["squeeze_output"]
        self.predict_batch_size = state["predict_batch_size"]
        is_sequential = state.get("is_sequential", True)  # True keeps older .joblib files loadable
        model_cls = keras.Sequential if is_sequential else keras.Model
        self.model = model_cls.from_config(state["config"])
        if is_sequential:
            self.model.build((None, self.n_features))
        self.model.set_weights(state["weights"])


def train_tf_regressor(
    X_train: ArrayLike,
    y_train: ArrayLike,
    *,
    hidden_layer_sizes: Sequence[int] = (100, 100, 50, 15),
    activation: str = "relu",
    output_bounds: Sequence[str | None] | None = None,
    batch_size: int = 1024,
    early_stopping: bool = True,
    validation_fraction: float = 0.1,
    n_iter_no_change: int = 20,
    max_iter: int = 3000,
    learning_rate: float = 1e-3,
    reduce_lr: bool = True,
    l2_reg: float = 0.0,
    tol: float = 1e-6,  # kept for signature compatibility; callbacks use min_delta=0.0
    loss: str = "mse",
    random_state: int | None = None,
    verbose: int = 0,
    log_every: int | None = None,
) -> TFMLPRegressor:
    """Train a Keras MLP mirroring sklearn.neural_network.MLPRegressor.

    `output_bounds` optionally assigns a per-target output transform matching
    the columns of `y_train`:
      - `None`: linear output
      - `"sigmoid"`: bounded in (0, 1) (e.g., linear stripping fluence f_strip)
      - `"neg_softplus"`: bounded in (-inf, 0] via -softplus(z) (e.g., delta_log10_X)
    """
    if random_state is not None:
        keras.utils.set_random_seed(random_state)

    X_arr = np.asarray(X_train, dtype=np.float32)
    y_arr = np.asarray(y_train, dtype=np.float32)

    squeeze_output = y_arr.ndim == 1
    if squeeze_output:
        y_arr = y_arr[:, None]
    n_targets = y_arr.shape[1]

    if early_stopping:
        X_fit, X_val, y_fit, y_val = train_test_split(
            X_arr,
            y_arr,
            test_size=validation_fraction,
            random_state=random_state,
        )
        validation_data = (X_val, y_val)
        monitor = "val_loss"
    else:
        X_fit, y_fit = X_arr, y_arr
        validation_data = None
        monitor = "loss"

    callbacks: list[keras.callbacks.Callback] = [
        keras.callbacks.EarlyStopping(
            monitor=monitor,
            patience=n_iter_no_change,
            min_delta=0.0,
            restore_best_weights=True,
        )
    ]
    if reduce_lr:
        callbacks.append(
            keras.callbacks.ReduceLROnPlateau(
                monitor=monitor,
                factor=0.5,
                patience=max(8, n_iter_no_change // 3),
                min_delta=0.0,
                min_lr=1e-7,
            )
        )

    reg = keras.regularizers.L2(l2_reg) if l2_reg > 0.0 else None
    inputs = keras.Input(shape=(X_arr.shape[1],))
    x = inputs
    for units in hidden_layer_sizes:
        x = keras.layers.Dense(
            units,
            activation=activation,
            kernel_regularizer=reg,
        )(x)

    if output_bounds is None:
        outputs = keras.layers.Dense(n_targets)(x)
    else:
        if len(output_bounds) != n_targets:
            raise ValueError(
                f"Expected {n_targets} output_bounds, got {len(output_bounds)}."
            )
        heads: list[Any] = []
        for mode in output_bounds:
            if mode is None:
                heads.append(keras.layers.Dense(1)(x))
            elif mode == "sigmoid":
                heads.append(keras.layers.Dense(1, activation="sigmoid")(x))
            elif mode == "neg_softplus":
                pos = keras.layers.Dense(1, activation="softplus")(x)
                heads.append(keras.layers.Rescaling(-1.0)(pos))
            else:
                raise ValueError(
                    f"Unknown output bound: {mode!r}. "
                    "Expected None, 'sigmoid', or 'neg_softplus'."
                )
        outputs = heads[0] if len(heads) == 1 else keras.layers.Concatenate()(heads)

    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss,
        metrics=["mae"],
        steps_per_execution=64,
        jit_compile=True,
    )

    if log_every is not None and log_every > 0:
        callbacks.append(EpochLogger(log_every))
        verbose = 0

    model.fit(
        X_fit,
        y_fit,
        batch_size=batch_size,
        epochs=max_iter,
        validation_data=validation_data,
        callbacks=callbacks,
        shuffle=True,
        verbose=verbose,
    )

    return TFMLPRegressor(
        model=model,
        n_features=X_arr.shape[1],
        squeeze_output=squeeze_output,
    )