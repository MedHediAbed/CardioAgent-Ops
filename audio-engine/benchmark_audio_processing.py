"""
Preprocessing of heart-sound (PCG) recordings, shared by training (train.py)
and inference (main.py) so both always see exactly the same input.

    .wav -> resample to 2000 Hz -> band-pass 25-400 Hz -> 5 s windows -> normalize each window

A recording is never truncated: it is covered by 5 s windows with 50% overlap,
the last window is aligned on the end of the recording, and a recording shorter
than 5 s gives one zero-padded window. Every model scores each window and the
probability of the recording is the mean over its windows.
"""
import os
import tempfile
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "cardioagent-numba"))

import numpy as np
import librosa
import soundfile as sf
from scipy.signal import butter, sosfiltfilt


TARGET_SAMPLE_RATE = 2000

# Longest accepted recording (the dataset's longest is ~122 s)
MAX_DURATION_S = 300

# Heart sounds and murmurs live in 25-400 Hz (PhysioNet/CinC 2016 preprocessing)
BANDPASS_HZ = (25, 400)
BANDPASS_ORDER = 4

WINDOW_DURATION = 5      # seconds
WINDOW_HOP = 2.5         # seconds (50% overlap)
WINDOW_LENGTH = int(TARGET_SAMPLE_RATE * WINDOW_DURATION)
HOP_LENGTH = int(TARGET_SAMPLE_RATE * WINDOW_HOP)

# MFCC frames of 50 ms every 20 ms: S1 / S2 last ~100 ms, so they span several frames.
# n_fft > win_length only zero-pads the frame (finer frequency grid for the mel filters).
N_MFCC = 13
MFCC_PARAMS = {
    "n_fft": 512,
    "win_length": 100,
    "hop_length": 40,
    "n_mels": 32,
    "fmin": BANDPASS_HZ[0],
    "fmax": BANDPASS_HZ[1]
}

# Batch size of the vectorized feature extraction (memory vs speed)
FEATURE_BATCH = 256

_BANDPASS = butter(BANDPASS_ORDER, BANDPASS_HZ, btype="bandpass", fs=TARGET_SAMPLE_RATE, output="sos")


def preprocessing_config():
    """
    Logged with every MLflow run: a model is only comparable to models
    trained on the same preprocessing.
    """

    return {
        "sample_rate": TARGET_SAMPLE_RATE,
        "bandpass_hz": f"{BANDPASS_HZ[0]}-{BANDPASS_HZ[1]}",
        "window_s": WINDOW_DURATION,
        "window_hop_s": WINDOW_HOP,
        "n_mfcc": N_MFCC,
        **{f"mfcc_{key}": value for key, value in MFCC_PARAMS.items()}
    }


def load_audio(file_path: str):
    """
    Load a WAV file (any sample rate) as mono, resampled to 2000 Hz.
    Rejects files that are not WAV, empty, longer than MAX_DURATION_S or not finite.
    """

    info = sf.info(file_path)

    if info.format not in {"WAV", "WAVEX", "RF64"}:
        raise ValueError("Only WAV audio is supported")

    if info.frames == 0:
        raise ValueError("The recording contains no audio samples")

    if info.duration > MAX_DURATION_S:
        raise ValueError(f"The recording is longer than {MAX_DURATION_S} s")

    if info.channels > 8:
        raise ValueError("WAV audio must have at most 8 channels")

    if hasattr(file_path, "seek"):
        file_path.seek(0)

    signal, sample_rate = librosa.load(file_path, sr=TARGET_SAMPLE_RATE, mono=True)

    if signal.size == 0 or not np.isfinite(signal).all():
        raise ValueError("The recording contains invalid (non-finite) samples")

    return signal.astype(np.float32), sample_rate


def bandpass_filter(signal: np.ndarray):
    """
    Zero-phase Butterworth band-pass: removes breathing / movement noise
    (< 25 Hz) and high-frequency noise (> 400 Hz) without shifting the heart sounds.
    """

    if len(signal) <= 27:
        signal = np.pad(signal, (0, 28 - len(signal)))
    return sosfiltfilt(_BANDPASS, signal).astype(np.float32)


def split_windows(signal: np.ndarray):
    """
    Cover the whole signal with 5 s windows (50% overlap) -> (n_windows, 10000).
    """

    if len(signal) <= WINDOW_LENGTH:
        return np.pad(signal, (0, WINDOW_LENGTH - len(signal)))[np.newaxis, :]

    starts = list(range(0, len(signal) - WINDOW_LENGTH + 1, HOP_LENGTH))

    # Last window aligned on the end, so the tail of the recording is never lost
    if starts[-1] + WINDOW_LENGTH < len(signal):
        starts.append(len(signal) - WINDOW_LENGTH)

    return np.stack([signal[start:start + WINDOW_LENGTH] for start in starts])


def normalize_windows(windows: np.ndarray):
    """
    Zero mean, unit variance per window: removes the gain differences between
    stethoscopes. (Dividing by the maximum would let one click squash the whole window.)
    """

    centered = windows - windows.mean(axis=1, keepdims=True)
    std = centered.std(axis=1, keepdims=True)

    return np.divide(centered, std, out=np.zeros_like(centered), where=std > 1e-8).astype(np.float32)


def preprocess_audio(file_path: str):
    """
    Complete pipeline for one recording.
    """

    signal, sample_rate = load_audio(file_path)

    if len(signal) == 0:
        raise ValueError("The recording contains no audio samples")

    signal = bandpass_filter(signal)
    windows = normalize_windows(split_windows(signal))

    return {
        "windows": windows,
        "sample_rate": sample_rate,
        "duration_s": len(signal) / sample_rate
    }


# ---------------------------------------------------------------- features

def _batches(windows: np.ndarray):
    for start in range(0, len(windows), FEATURE_BATCH):
        yield windows[start:start + FEATURE_BATCH]


def extract_mfcc(windows: np.ndarray):
    """
    (n, 10000) windows -> (n, 13, 251) MFCC matrices (input of the 2D-CNN).
    """

    return np.concatenate([
        librosa.feature.mfcc(y=batch, sr=TARGET_SAMPLE_RATE, n_mfcc=N_MFCC, **MFCC_PARAMS)
        for batch in _batches(windows)
    ]).astype(np.float32)


def extract_logmel(windows: np.ndarray):
    """
    (n, 10000) windows -> (n, 32, 251) log-mel spectrograms in dB (input of the 2D-CNN):
    the time-frequency "image" of the window, 32 mel bands between 25 and 400 Hz.
    """

    frame = {key: MFCC_PARAMS[key] for key in ("n_fft", "win_length", "hop_length", "n_mels", "fmin", "fmax")}

    return np.concatenate([
        librosa.power_to_db(librosa.feature.melspectrogram(y=batch, sr=TARGET_SAMPLE_RATE, **frame), ref=1.0, top_db=None)
        for batch in _batches(windows)
    ]).astype(np.float32)


def extract_features(windows: np.ndarray):
    """
    (n, 10000) windows -> (n, 62) feature vectors (input of the ML models):
        mean + std over time of the 13 MFCCs, of their 13 deltas,
        and of 5 spectral descriptors (centroid, bandwidth, roll-off, zero-crossing rate, RMS).
    """

    frame = {key: MFCC_PARAMS[key] for key in ("n_fft", "win_length", "hop_length")}
    vectors = []

    for batch in _batches(windows):
        mfcc = librosa.feature.mfcc(y=batch, sr=TARGET_SAMPLE_RATE, n_mfcc=N_MFCC, **MFCC_PARAMS)
        delta = librosa.feature.delta(mfcc)

        spectrum = np.abs(librosa.stft(batch, **frame))
        spectral = np.concatenate([
            librosa.feature.spectral_centroid(S=spectrum, sr=TARGET_SAMPLE_RATE),
            librosa.feature.spectral_bandwidth(S=spectrum, sr=TARGET_SAMPLE_RATE),
            librosa.feature.spectral_rolloff(S=spectrum, sr=TARGET_SAMPLE_RATE),
            librosa.feature.zero_crossing_rate(batch, frame_length=frame["win_length"], hop_length=frame["hop_length"]),
            librosa.feature.rms(S=spectrum, frame_length=frame["n_fft"], hop_length=frame["hop_length"])
        ], axis=1)

        # zero_crossing_rate / rms may differ by one frame from the STFT: align on the shortest
        frames = min(mfcc.shape[-1], spectral.shape[-1])
        series = np.concatenate([mfcc[..., :frames], delta[..., :frames], spectral[..., :frames]], axis=1)

        vectors.append(np.concatenate([series.mean(axis=2), series.std(axis=2)], axis=1))

    return np.concatenate(vectors).astype(np.float32)
