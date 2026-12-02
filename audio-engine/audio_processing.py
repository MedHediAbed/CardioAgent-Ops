import os
import tempfile
from pathlib import Path

# Numba must not try to write caches into a read-only site-packages directory.
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "cardioagent-numba"))

import numpy as np
import librosa
import soundfile as sf
from librosa.util.exceptions import ParameterError


TARGET_SAMPLE_RATE = 2000
TARGET_DURATION = 5  # seconds
N_MFCC = 13


def load_audio(file_path: str):
    """
    Load an audio file and resample it to 2000 Hz.
    """

    with sf.SoundFile(file_path) as source:
        if source.format not in {"WAV", "WAVEX", "RF64"}:
            raise ValueError("Only WAV audio is supported")
        if source.frames == 0 or source.channels > 8 or source.frames / source.samplerate > 300:
            raise ValueError("WAV must contain audio, at most 8 channels and at most 300 seconds")
    if hasattr(file_path, "seek"):
        file_path.seek(0)
    try:
        signal, sample_rate = librosa.load(file_path, sr=TARGET_SAMPLE_RATE, mono=True)
    except ParameterError as exc:
        raise ValueError("Audio must contain valid finite samples") from exc

    if signal.size == 0 or not np.isfinite(signal).all():
        raise ValueError("Audio must contain finite samples")
    return signal, sample_rate


def normalize_audio(signal: np.ndarray):
    """
    Normalize the signal between -1 and 1.
    """

    if signal.size == 0 or not np.isfinite(signal).all():
        raise ValueError("Audio must contain finite samples")
    max_value = np.max(np.abs(signal))

    if max_value == 0:
        return signal

    return signal / max_value


def fix_audio_length(signal: np.ndarray):
    """
    Make every audio signal exactly 5 seconds long.
    """

    target_length = TARGET_SAMPLE_RATE * TARGET_DURATION

    # Audio too short -> add zeros
    if len(signal) < target_length:
        padding = target_length - len(signal)

        signal = np.pad(
            signal,
            (0, padding),
            mode="constant"
        )

    # Audio too long -> cut it
    elif len(signal) > target_length:
        signal = signal[:target_length]

    return signal


def extract_mfcc(signal: np.ndarray):
    """
    Extract MFCC features from the audio.
    """

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=TARGET_SAMPLE_RATE,
        n_mfcc=N_MFCC
    )

    return mfcc


def preprocess_audio(file_path: str):
    """
    Complete preprocessing pipeline.
    """

    signal, sample_rate = load_audio(file_path)

    signal = normalize_audio(signal)

    signal = fix_audio_length(signal)

    mfcc = extract_mfcc(signal)

    return {
        "signal": signal,
        "sample_rate": sample_rate,
        "mfcc": mfcc
    }


def mfcc_to_vector(mfcc: np.ndarray):
    """Version 1 features: 13 temporal means followed by 13 standard deviations."""
    if mfcc.ndim != 2 or mfcc.shape[0] != N_MFCC or mfcc.shape[1] == 0:
        raise ValueError("Expected a nonempty 13-row MFCC matrix")
    vector = np.concatenate((mfcc.mean(axis=1), mfcc.std(axis=1))).astype(np.float32)
    if not np.isfinite(vector).all():
        raise ValueError("Audio features contain non-finite values")
    return vector


def extract_features(mfcc: np.ndarray):
    """Feature interface used by the MLflow benchmark models."""
    # Older MLflow model artifacts import this module by its original name.
    # Their window input is distinguishable from the local SVM's MFCC matrix.
    if mfcc.ndim == 2 and mfcc.shape[1] == 10000:
        from benchmark_audio_processing import extract_features as window_features
        return window_features(mfcc)
    return mfcc_to_vector(mfcc)


def extract_logmel(windows: np.ndarray):
    from benchmark_audio_processing import extract_logmel as window_logmel
    return window_logmel(windows)


def extract_feature_vector(file_path: str):
    """Shared training and inference entry point; preserves existing preprocessing."""
    return mfcc_to_vector(preprocess_audio(file_path)["mfcc"])
