"""
Unit tests of the preprocessing:  python -m pytest test_audio_processing.py
"""
import numpy as np

from benchmark_audio_processing import (
    HOP_LENGTH, N_MFCC, TARGET_SAMPLE_RATE, WINDOW_LENGTH,
    bandpass_filter, extract_features, extract_mfcc, normalize_windows, split_windows
)


def test_short_recording_gives_one_padded_window():
    windows = split_windows(np.ones(3000, dtype=np.float32))

    assert windows.shape == (1, WINDOW_LENGTH)
    assert windows[0, :3000].sum() == 3000 and windows[0, 3000:].sum() == 0


def test_windows_cover_the_whole_recording():
    signal = np.arange(23 * TARGET_SAMPLE_RATE + 123, dtype=np.float32)   # 23.06 s
    windows = split_windows(signal)

    covered = np.zeros(len(signal), dtype=bool)

    for window in windows:
        covered[int(window[0]):int(window[0]) + WINDOW_LENGTH] = True

    assert covered.all()
    assert windows[-1, -1] == signal[-1]                      # tail kept
    assert windows[1, 0] == HOP_LENGTH                         # 50% overlap


def test_bandpass_removes_out_of_band_noise():
    t = np.arange(10 * TARGET_SAMPLE_RATE) / TARGET_SAMPLE_RATE
    in_band = np.sin(2 * np.pi * 100 * t)
    noise = np.sin(2 * np.pi * 5 * t) + np.sin(2 * np.pi * 800 * t)

    filtered = bandpass_filter((in_band + noise).astype(np.float32))

    assert np.abs(filtered - in_band)[2000:-2000].max() < 0.1


def test_normalize_windows():
    windows = normalize_windows(np.stack([np.random.randn(WINDOW_LENGTH) * 7 + 3, np.zeros(WINDOW_LENGTH)]))

    assert abs(windows[0].mean()) < 1e-4 and abs(windows[0].std() - 1) < 1e-3
    assert not np.isnan(windows).any() and windows[1].sum() == 0   # silent window stays 0


def test_rejects_invalid_files(tmp_path):
    import pytest
    import soundfile as sf
    from benchmark_audio_processing import load_audio

    not_wav = tmp_path / "x.wav"
    not_wav.write_bytes(b"not audio at all")

    too_long = tmp_path / "long.wav"
    sf.write(str(too_long),np.zeros(301 * TARGET_SAMPLE_RATE, dtype=np.float32), TARGET_SAMPLE_RATE)

    for path in (not_wav, too_long):
        with pytest.raises(Exception):
            load_audio(str(path))


def test_feature_shapes():
    windows = normalize_windows(np.random.randn(3, WINDOW_LENGTH).astype(np.float32))

    mfcc = extract_mfcc(windows)
    features = extract_features(windows)

    assert mfcc.shape == (3, N_MFCC, 251)
    assert features.shape == (3, 62)
    assert np.isfinite(features).all()
