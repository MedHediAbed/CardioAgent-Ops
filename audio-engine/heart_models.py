"""
The 5 heart-sound classifiers compared in train.py:

    ML (on the 62 window features):  random_forest, svm, xgboost
    DL (on the window itself):       cnn_1d (filtered signal), cnn_2d (log-mel spectrogram)

Training is balanced by recording source: the dataset mixes several hospitals /
stethoscopes, and one source holds 2/3 of the normal recordings. Without
balancing, the models learn to recognize that source instead of the heart
sounds. train.py gives every (source, label) group the same total weight.

Every model is wrapped in HeartSoundModel, so they all take the same input
(preprocessed 5 s windows, shape (n, 10000)) and return the probability of
"abnormal" for each window. The probability of a recording is the mean over its
windows (recording_probability). The audio-engine can serve any of them
without knowing which one it is.
"""
import mlflow
import mlflow.pyfunc
import numpy as np

from benchmark_audio_processing import extract_features, extract_logmel


ML_MODELS = ("random_forest", "svm", "xgboost")
DL_MODELS = ("cnn_1d", "cnn_2d")
ALL_MODELS = ML_MODELS + DL_MODELS

# What each model is trained on (computed once per kind in train.py)
INPUT_KIND = {
    "random_forest": "features",
    "svm": "features",
    "xgboost": "features",
    "cnn_1d": "signal",
    "cnn_2d": "logmel"
}

DEFAULT_PARAMS = {
    "random_forest": {"n_estimators": 300, "max_depth": None},
    "svm": {"C": 10.0, "gamma": "scale"},
    "xgboost": {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05},
    "cnn_1d": {"epochs": 20, "batch_size": 64, "learning_rate": 1e-3, "weight_decay": 1e-4},
    "cnn_2d": {"epochs": 25, "batch_size": 64, "learning_rate": 1e-3, "weight_decay": 1e-4}
}

PREDICT_BATCH = 256


def prepare_inputs(kind: str, windows: np.ndarray):
    if kind == "features":
        return extract_features(windows)

    if kind == "logmel":
        return extract_logmel(windows)

    return windows


def recording_probability(window_probabilities: np.ndarray):
    """
    Probability that a recording is abnormal = mean over its windows.
    """

    return float(np.mean(window_probabilities))


def torch_device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- ML models

def build_ml_model(name: str, params: dict):
    """
    Scaler + classifier. The class / source imbalance is handled by the sample
    weights given to fit() (see train.py).
    """

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    if name == "random_forest":
        classifier = RandomForestClassifier(random_state=42, n_jobs=-1, **params)

    elif name == "svm":
        classifier = SVC(kernel="rbf", probability=True, random_state=42,
                         cache_size=2000, **params)

    elif name == "xgboost":
        from xgboost import XGBClassifier

        classifier = XGBClassifier(
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
            **params
        )

    else:
        raise ValueError(f"Unknown ML model: {name}")

    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", classifier)
    ])


def train_ml_model(name: str, params: dict, features: np.ndarray, labels: np.ndarray, weights: np.ndarray):
    model = build_ml_model(name, params)
    model.fit(features, labels, classifier__sample_weight=weights)

    return HeartSoundModel(name, model)


# ---------------------------------------------------------------- DL models

def build_cnn(name: str):
    import torch.nn as nn

    if name == "cnn_1d":
        # (n, 1, 10000) filtered signal
        def block(c_in, c_out):
            return [nn.Conv1d(c_in, c_out, kernel_size=9, padding=4), nn.BatchNorm1d(c_out), nn.ReLU()]

        return nn.Sequential(
            *block(1, 16), nn.MaxPool1d(4),
            *block(16, 32), nn.MaxPool1d(4),
            *block(32, 64), nn.MaxPool1d(4),
            *block(64, 64), nn.AdaptiveAvgPool1d(1),
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 1)
        )

    if name == "cnn_2d":
        # (n, 1, 32 mel bands, 251 frames) log-mel spectrogram, read as an image
        def block(c_in, c_out):
            return [nn.Conv2d(c_in, c_out, kernel_size=3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
                    nn.Conv2d(c_out, c_out, kernel_size=3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU()]

        return nn.Sequential(
            *block(1, 32), nn.MaxPool2d(2), nn.Dropout2d(0.1),
            *block(32, 64), nn.MaxPool2d(2), nn.Dropout2d(0.1),
            *block(64, 128), nn.MaxPool2d((2, 2)),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(), nn.Dropout(0.4), nn.Linear(128, 1)
        )

    raise ValueError(f"Unknown DL model: {name}")


def train_dl_model(name: str, params: dict, inputs: np.ndarray, labels: np.ndarray, weights: np.ndarray,
                   log_prefix: str = ""):
    """
    Train a CNN (on the GPU when there is one) with a per-window weighted loss
    (class + source balance), AdamW and a cosine learning-rate schedule.
    The training loss of every epoch is logged to the active MLflow run.
    The trained network is moved back to the CPU, so it can be served without a GPU.
    """

    import gc
    import time

    import torch

    # Start every training (fold or final) with an empty GPU: leftovers of the previous
    # fold made the 4 GB card spill into shared memory and train 6x slower
    gc.collect()
    torch.cuda.empty_cache()

    torch.manual_seed(42)
    device = torch_device()

    wrapper = HeartSoundModel(name, build_cnn(name))

    if name == "cnn_2d":
        # Standardize each mel band with the training-set statistics
        wrapper.mfcc_mean = inputs.mean(axis=(0, 2), keepdims=True)[0]
        wrapper.mfcc_std = inputs.std(axis=(0, 2), keepdims=True)[0] + 1e-6

    X = wrapper.to_tensor(inputs)
    y = torch.from_numpy(labels.astype(np.float32)).unsqueeze(1)
    w = torch.from_numpy((weights / weights.mean()).astype(np.float32)).unsqueeze(1)

    # The whole training set on the GPU when it fits (~2x faster than copying every batch)
    try:
        X, y, w = X.to(device), y.to(device), w.to(device)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()

    network = wrapper.estimator.to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=params["learning_rate"], weight_decay=params.get("weight_decay", 0))
    steps = params["epochs"] * ((len(X) + params["batch_size"] - 1) // params["batch_size"])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=params["learning_rate"], total_steps=steps)
    loss_function = torch.nn.BCEWithLogitsLoss(reduction="none")

    for epoch in range(params["epochs"]):
        epoch_start = time.perf_counter()
        network.train()
        permutation = torch.randperm(len(X), device=X.device)
        total_loss = 0.0

        for start in range(0, len(X), params["batch_size"]):
            batch = permutation[start:start + params["batch_size"]]

            optimizer.zero_grad()
            batch_weights = w[batch].to(device)
            loss = (loss_function(network(X[batch].to(device)), y[batch].to(device)) * batch_weights).sum() / batch_weights.sum()
            loss.backward()
            optimizer.step()
            scheduler.step()

            total_loss += loss.item() * len(batch)

        mlflow.log_metric(f"{log_prefix}train_loss", total_loss / len(X), step=epoch)
        print(f"    {log_prefix}epoch {epoch + 1}/{params['epochs']}: loss {total_loss / len(X):.4f}, "
              f"{time.perf_counter() - epoch_start:.0f} s, data on {X.device}", flush=True)

    network.eval()
    wrapper.estimator = network.cpu()

    del X, y, w, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()

    return wrapper


def train_model(name: str, params: dict, inputs: np.ndarray, labels: np.ndarray, weights: np.ndarray,
                log_prefix: str = ""):
    """
    inputs = prepare_inputs(INPUT_KIND[name], windows), one row per window;
    weights = one sample weight per window (train.py: balance_weights).
    """

    if name in ML_MODELS:
        return train_ml_model(name, params, inputs, labels, weights)

    return train_dl_model(name, params, inputs, labels, weights, log_prefix)


# ---------------------------------------------------------------- MLflow wrapper

class HeartSoundModel(mlflow.pyfunc.PythonModel):
    """
    Common interface of the 5 models, saved to MLflow as a pyfunc model.
    Input: preprocessed windows (n, 10000). Output: probability of "abnormal" per window.
    """

    def __init__(self, name: str, estimator):
        self.name = name
        self.estimator = estimator
        self.mfcc_mean = None
        self.mfcc_std = None

    def to_tensor(self, inputs: np.ndarray):
        import torch

        if self.name == "cnn_1d":
            x = inputs[:, np.newaxis, :]
        else:
            x = ((inputs - self.mfcc_mean) / self.mfcc_std)[:, np.newaxis, :, :]

        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))

    def predict_inputs(self, inputs: np.ndarray):
        """
        Probabilities from already prepared inputs (features / signal / MFCC).
        """

        if self.name in ML_MODELS:
            return self.estimator.predict_proba(inputs)[:, 1]

        import torch

        device = torch_device()
        network = self.estimator.to(device)
        X = self.to_tensor(inputs)
        probabilities = []

        with torch.no_grad():
            for start in range(0, len(X), PREDICT_BATCH):
                logits = network(X[start:start + PREDICT_BATCH].to(device))
                probabilities.append(torch.sigmoid(logits).squeeze(1).cpu().numpy())

        self.estimator = network.cpu()

        return np.concatenate(probabilities)

    def predict_proba(self, windows: np.ndarray):
        windows = np.asarray(windows, dtype=np.float32)

        return self.predict_inputs(prepare_inputs(INPUT_KIND[self.name], windows))

    def predict(self, context, model_input, params=None):
        if hasattr(model_input, "to_numpy"):
            model_input = model_input.to_numpy()

        return self.predict_proba(model_input)
