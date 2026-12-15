"""R-tepe dedektoru ve filtre testleri (sentetik sinyal; veri dosyasi gerekmez).

Calistirma (repo kokunden):  python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from beatkrypt.preprocess.ecg import (  # noqa: E402
    bandpass, detect_rpeaks, match_peaks, rescale_peaks, resample, segment_beats,
)

FS = 250


def synth_ecg(bpm=75, seconds=15, fs=FS, seed=0, noise=0.02):
    """R tepesi dar Gauss, T dalgasi genis Gauss olan basit EKG. Donus: (sinyal, gercek tepe indeksleri)."""
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    t = np.arange(n) / fs
    rr = 60 / bpm
    beat_times = np.arange(0.3, seconds - 0.3, rr)
    x = np.zeros(n)
    for bt in beat_times:
        x += 1.0 * np.exp(-0.5 * ((t - bt) / 0.012) ** 2)          # R
        x += 0.25 * np.exp(-0.5 * ((t - bt - 0.26) / 0.05) ** 2)   # T
    x += 0.1 * np.sin(2 * np.pi * 0.2 * t)                          # taban kaymasi
    x += rng.normal(0, noise, n)
    return x, np.round(beat_times * fs).astype(int)


class TestRpeaks(unittest.TestCase):
    def test_detects_known_peaks(self):
        x, truth = synth_ecg()
        det = detect_rpeaks(x, FS)
        tp, fp, fn = match_peaks(det, truth, tol=3)
        self.assertEqual((fp, fn), (0, 0))

    def test_inverted_polarity(self):
        x, truth = synth_ecg()
        det = detect_rpeaks(-x, FS)
        tp, fp, fn = match_peaks(det, truth, tol=3)
        self.assertEqual((fp, fn), (0, 0))

    def test_robust_to_large_artifact(self):
        """Tek bir buyuk artefakt esigi yukseltip normal vuruslari kaciramaz (Heartprint 014 S3L vakasi)."""
        x, truth = synth_ecg()
        x[1500:1520] += 60.0  # ~R genliginin 60 kati
        det = detect_rpeaks(x, FS)
        far = truth[(truth < 1450) | (truth > 1600)]
        tp, fp, fn = match_peaks(det[(det < 1450) | (det > 1600)], far, tol=3)
        self.assertLessEqual(fn, 1)

    def test_other_sampling_rates(self):
        x, truth = synth_ecg(fs=500)
        det = detect_rpeaks(x, 500)
        tp, fp, fn = match_peaks(det, truth, tol=6)
        self.assertEqual((fp, fn), (0, 0))

    def test_bandpass_removes_drift(self):
        t = np.arange(0, 15, 1 / FS)
        drift = 5 * np.sin(2 * np.pi * 0.05 * t)
        out = bandpass(drift, FS)
        self.assertLess(np.abs(out[250:-250]).max(), 0.5)  # kenar etkisi disinda neredeyse silinir

    def test_segment_beats_shape(self):
        x, truth = synth_ecg()
        B = segment_beats(x, truth, FS, pre=0.2, post=0.3)
        self.assertEqual(B.shape[1], int(0.2 * FS) + int(0.3 * FS))
        self.assertGreater(len(B), 10)


class TestResample(unittest.TestCase):
    def test_length_250_to_100(self):
        x, _ = synth_ecg(seconds=15)
        y = resample(x, 250, 100)
        self.assertEqual(len(y), len(x) * 2 // 5)  # 3750 -> 1500 ornek

    def test_same_rate_is_copy(self):
        x, _ = synth_ecg()
        y = resample(x, 250, 250)
        np.testing.assert_array_equal(x, y)
        self.assertIsNot(x, y)  # kopya: orijinal korunur

    def test_no_aliasing(self):
        """100 Hz'te Nyquist 50 Hz; 80 Hz'lik bir bilesen filtrelenip yok olmali (katlanmamali)."""
        t = np.arange(0, 10, 1 / 250)
        y = resample(np.sin(2 * np.pi * 80 * t), 250, 100)
        self.assertLess(np.abs(y[20:-20]).max(), 0.05)

    def test_rescaled_peaks_still_detected(self):
        """250 Hz'te bulunan tepeler olceklenince 100 Hz sinyalin gercek tepelerine denk gelmeli."""
        x, truth = synth_ecg()
        det = detect_rpeaks(x, 250)
        y = resample(x, 250, 100)
        scaled = rescale_peaks(det, 250, 100, len(y))
        tp, fp, fn = match_peaks(scaled, rescale_peaks(truth, 250, 100, len(y)), tol=2)
        self.assertEqual((fp, fn), (0, 0))


if __name__ == "__main__":
    unittest.main()
