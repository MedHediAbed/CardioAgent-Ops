"""Regression test for the bundled WAV; also retains the standalone demo."""
from pathlib import Path
from audio_processing import preprocess_audio

FILE_PATH = Path(__file__).with_name("test.wav")


def test_bundled_audio():
    result = preprocess_audio(str(FILE_PATH))
    assert result["sample_rate"] == 2000
    assert len(result["signal"]) == 10000
    assert result["mfcc"].shape == (13, 20)


if __name__ == "__main__":
    result = preprocess_audio(str(FILE_PATH))
    print("Sample rate:", result["sample_rate"])
    print("Signal length:", len(result["signal"]))
    print("MFCC shape:", result["mfcc"].shape)
    test_bundled_audio()
