"""R-tepe dedektoru ve filtre testleri (sentetik sinyal; veri dosyasi gerekmez).

Calistirma (repo kokunden):  python -m unittest discover -s tests -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from beatkrypt.preprocess.ecg import (  # noqa: E402
    bandpass, detect_rpeaks, fix_polarity, match_peaks, qrs_candidates, rescale_peaks, resample, segment_beats,
)
from beatkrypt.preprocess.pipeline import load_beats, process_record, save_beats  # noqa: E402
from beatkrypt.preprocess.beats import (  # noqa: E402
    beat_quality_mask, extract_clean_beats, make_template, make_windows, normalize_beats, remove_baseline, rr_mask,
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


def synth_biphasic(bpm=75, seconds=15, fs=FS, seed=0, noise=0.02, r_amp=1.0, s_amp=0.98):
    """Cift fazli QRS: R (+r_amp) ve S (-s_amp) NEREDEYSE ESIT; T dalgasi pozitif.

    Gercek veride ayni kisinin R/S orani oturumdan oturuma 1'in iki yanina dalgalanir; r_amp/s_amp
    ile iki "oturum" taklit edilir. Eski genlik kurali burada oturumlar arasi farkli isaret secer.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fs)) / fs
    x = np.zeros_like(t)
    for bt in np.arange(0.3, seconds - 0.3, 60 / bpm):
        x += r_amp * np.exp(-0.5 * ((t - bt) / 0.012) ** 2)          # R
        x -= s_amp * np.exp(-0.5 * ((t - bt - 0.04) / 0.012) ** 2)   # S
        x += 0.30 * np.exp(-0.5 * ((t - bt - 0.26) / 0.05) ** 2)     # T
    return x + rng.normal(0, noise, len(t))


class TestPolarity(unittest.TestCase):
    def test_same_person_two_sessions_same_polarity(self):
        """Ayni kisi, iki oturum: biri R baskin, digeri S baskin. Sonuc AYNI sekle gelmeli.

        Eski genlik kurali burada oturumlardan birini ters cevirir (sablon bas asagi); T dalgasi kurali cevirmez.
        """
        a = bandpass(synth_biphasic(r_amp=1.0, s_amp=0.70, seed=1), FS)  # R baskin
        b = bandpass(synth_biphasic(r_amp=1.0, s_amp=1.10, seed=2), FS)  # S baskin
        fa, _ = fix_polarity(a, FS)
        fb, _ = fix_polarity(b, FS)
        self.assertGreater(np.corrcoef(fa, fb)[0, 1], 0.9)       # ayni isaret -> yuksek korelasyon
        la, _ = fix_polarity(a)                                   # karsilastirma: eski kural
        lb, _ = fix_polarity(b)
        self.assertLess(np.corrcoef(la, lb)[0, 1], 0.5)           # eski kural ikisini zit isaretli yapiyor

    def test_flip_invariant(self):
        """x ve -x ayni sonucu vermeli (elektrot isareti ters olsa da)."""
        x = bandpass(synth_biphasic(), FS)
        a, _ = fix_polarity(x, FS)
        b, _ = fix_polarity(-x, FS)
        np.testing.assert_allclose(a, b, atol=1e-9)

    def test_rpeaks_same_for_flipped_biphasic(self):
        """Ters isaretli cift fazli kayitta R-tepe konumlari ayni kalmali (S lobuna kaymamali)."""
        x = synth_biphasic()
        np.testing.assert_array_equal(detect_rpeaks(x, FS), detect_rpeaks(-x, FS))

    def test_t_wave_positive_after_fix(self):
        """Duzeltmeden sonra T dalgasi penceresi taban cizgisinin ustunde olmali."""
        x = synth_biphasic()
        y, _ = fix_polarity(bandpass(-x, FS), FS)  # ters verip duzelttir
        q = qrs_candidates(y, FS)[2]
        self.assertGreater(y[q + int(.12 * FS): q + int(.28 * FS)].mean(), y[q - int(.10 * FS): q - int(.05 * FS)].mean())

    def test_clear_r_with_buried_t_keeps_r_positive(self):
        """Uzun dar R, T dalgasi gurultuye gomulu (Heartprint 194 vakasi): T kurali tek basina yanlis
        isaret secebilirdi; hibrit, R baskin oldugu icin genlik kuralini kullanip R'yi pozitif tutmali."""
        t = np.arange(int(15 * FS)) / FS
        x = np.zeros_like(t)
        for bt in np.arange(0.3, 14.7, 0.8):
            x += 5.0 * np.exp(-0.5 * ((t - bt) / 0.012) ** 2)    # net, uzun R
            x -= 0.5 * np.exp(-0.5 * ((t - bt - 0.04) / 0.012) ** 2)
        x += np.random.default_rng(3).normal(0, 0.8, len(t))     # T yok, gurultu buyuk
        for sign in (1, -1):                                       # ters verilse de R pozitif cikmali
            y, _ = fix_polarity(bandpass(sign * x, FS), FS)
            self.assertGreater(np.percentile(y, 99.5), 2 * abs(np.percentile(y, 0.5)))

    def test_legacy_rule_without_fs(self):
        """fs verilmezse eski genlik kurali: baskin tepe pozitif olur (geriye uyumluluk)."""
        x, _ = synth_ecg()
        y, s = fix_polarity(-x)
        self.assertEqual(s, -1)
        self.assertGreater(np.percentile(y, 99.5), abs(np.percentile(y, 0.5)))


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


class TestBeatRejection(unittest.TestCase):
    def test_clean_signal_keeps_nearly_all(self):
        """Temiz sentetik kayitta neredeyse hicbir vurus atilmamali."""
        x, truth = synth_ecg()
        clean, st = extract_clean_beats(x, truth, FS)
        self.assertGreaterEqual(len(clean), st["n_segmented"] - 1)

    def test_artifact_beat_removed(self):
        """Bir vurusun uzerine buyuk gurultu patlamasi bindirilirse o vurus atilmali."""
        x, truth = synth_ecg(seconds=20)
        bad = truth[5]
        x = x.copy()
        x[bad - 20: bad + 30] += np.random.default_rng(1).normal(0, 3.0, 50)  # R'yi gommek icin
        clean, st = extract_clean_beats(x, truth, FS)
        self.assertLess(st["n_clean"], st["n_segmented"])  # en az bir vurus elendi

    def test_ectopic_peak_removed_by_rr(self):
        """Erken gelen bir tepe (kisa RR) ve ardindaki uzun aralik: o tepe RR maskesinde duser."""
        peaks = np.arange(100, 2000, 200)           # duzenli RR = 200 ornek
        peaks = np.insert(peaks, 5, peaks[4] + 80)  # erken (ektopik) tepe: RR=80
        keep = rr_mask(peaks)
        self.assertFalse(keep[5])                    # ektopik tepe atilir
        self.assertTrue(keep[1:4].all())             # uzaktaki normal tepeler kalir

    def test_too_few_beats_returns_empty(self):
        """3'ten az vurusla sablon cikmaz; sessizce kotu vurus gecirmek yerine hepsi atilir."""
        keep, _ = beat_quality_mask(np.random.default_rng(0).normal(size=(2, 125)))
        self.assertFalse(keep.any())

    def test_flat_beats_do_not_crash(self):
        """Duz (sabit) vurus: korelasyon paydasi 0 olur; hata vermeden elenmeli."""
        beats = np.ones((6, 125))
        keep, corr = beat_quality_mask(beats)
        self.assertFalse(keep.any())
        self.assertTrue(np.isfinite(corr).all())


class TestNormalize(unittest.TestCase):
    def setUp(self):
        x, truth = synth_ecg(seconds=20)
        self.beats = segment_beats(x, truth, FS)  # 250 Hz, pre=0.2 sn -> R indeksi 50

    def test_baseline_zero_in_pr_window(self):
        """Taban cizgisi cikarildiktan sonra PR penceresinin ortalamasi ~0 olmali."""
        out = remove_baseline(self.beats + 7.0, FS)  # her vurusa +7 DC kaymasi ekle
        a, b = 50 - int(round(0.10 * FS)), 50 - int(round(0.05 * FS))
        np.testing.assert_allclose(out[:, a:b].mean(axis=1), 0, atol=1e-9)

    def test_dc_offset_invariant(self):
        """DC kaymasi normalizasyondan sonra sonucu degistirmemeli."""
        for m in ("beat", "record"):
            np.testing.assert_allclose(
                normalize_beats(self.beats, FS, m), normalize_beats(self.beats + 3.0, FS, m), atol=1e-9)

    def test_gain_invariant(self):
        """Kazanc (genlik carpani) farki normalizasyondan sonra silinmeli: farkli cihaz/gun etkisi."""
        for m in ("beat", "record"):
            np.testing.assert_allclose(
                normalize_beats(self.beats, FS, m), normalize_beats(self.beats * 2.5, FS, m), atol=1e-9)

    def test_beat_method_unit_std(self):
        """'beat' yonteminde her vurusun std'si 1 olmali."""
        out = normalize_beats(self.beats, FS, "beat")
        np.testing.assert_allclose(out.std(axis=1), 1.0, atol=1e-9)

    def test_record_keeps_relative_amplitude(self):
        """'record' vurular arasi goreli genligi oldugu gibi birakir ('beat' hepsini 1'e esitler).

        Sentetik vuruslar birebir ayni olmadigi icin oran tam 2 cikmaz; bunun yerine normalizasyonun
        oranı DEGISTIRMEDIGINI (taban cizgisi cikarilmis ham oranla ayni) dogruluyoruz.
        """
        b = self.beats.copy()
        b[0] *= 2.0
        raw = remove_baseline(b, FS)
        rec = normalize_beats(b, FS, "record")
        self.assertAlmostEqual(rec[0].std() / rec[1].std(), raw[0].std() / raw[1].std(), places=9)
        self.assertGreater(rec[0].std() / rec[1].std(), 1.5)  # oran gercekten korunuyor (1'e inmedi)

    def test_flat_and_empty_inputs(self):
        """Duz vurus NaN/inf uretmemeli; bos matris hata vermemeli; bilinmeyen yontem hata vermeli."""
        self.assertTrue(np.isfinite(normalize_beats(np.ones((4, 125)), FS)).all())
        self.assertEqual(len(normalize_beats(np.empty((0, 125)), FS)), 0)
        with self.assertRaises(ValueError):
            normalize_beats(self.beats, FS, "xyz")


class TestWindowsTemplate(unittest.TestCase):
    def setUp(self):
        self.beats = np.arange(10 * 4, dtype=float).reshape(10, 4)  # 10 vurus, 4 ornek; deger = konum

    def test_n_beats_one_is_identity(self):
        np.testing.assert_array_equal(make_windows(self.beats, 1), self.beats)

    def test_window_count_and_median(self):
        w = make_windows(self.beats, 3)                 # 10 vurus -> 3 ortusmeyen grup (9 vurus), 1 atilir
        self.assertEqual(w.shape, (3, 4))
        np.testing.assert_array_equal(w[0], np.median(self.beats[0:3], axis=0))
        np.testing.assert_array_equal(w[2], np.median(self.beats[6:9], axis=0))

    def test_stride_overlap(self):
        self.assertEqual(len(make_windows(self.beats, 3, stride=1)), 8)  # 10-3+1

    def test_too_few_beats_gives_empty(self):
        w = make_windows(self.beats[:2], 5)
        self.assertEqual(w.shape, (0, 4))

    def test_median_suppresses_noise(self):
        """Gurultulu vuruslarin medyani, tek vurusa gore gercek sekle daha yakin olmali."""
        x, truth = synth_ecg(seconds=30, noise=0.2)
        clean, _ = synth_ecg(seconds=30, noise=0.0)
        b = segment_beats(x, truth, FS)
        ref = segment_beats(clean, truth, FS).mean(axis=0)
        err1 = np.abs(make_windows(b, 1) - ref).mean()
        err5 = np.abs(make_windows(b, 5) - ref).mean()
        self.assertLess(err5, err1)

    def test_template_and_unit_std(self):
        t = make_template(self.beats)
        np.testing.assert_array_equal(t, np.median(self.beats, axis=0))
        self.assertAlmostEqual(make_template(self.beats, unit_std=True).std(), 1.0)

    def test_empty_template_raises(self):
        with self.assertRaises(ValueError):
            make_template(np.empty((0, 4)))


class TestPipeline(unittest.TestCase):
    def test_process_record_shape_and_norm(self):
        """250 Hz kayit -> 100 Hz vuruslar: 0.5 sn = 50 ornek, 'beat' normunda std=1."""
        x, _ = synth_ecg(seconds=15)
        beats, st = process_record(x, 250, 100, "beat")
        self.assertEqual(beats.shape[1], 50)
        self.assertGreater(len(beats), 10)
        np.testing.assert_allclose(beats.std(axis=1), 1.0, atol=1e-6)
        self.assertEqual(st["n_clean"], len(beats))

    def test_cache_roundtrip(self):
        """Yaz -> oku ayni vuruslari ve kimlik bilgisini geri vermeli (pickle'siz)."""
        b = np.random.default_rng(0).normal(size=(6, 50))
        meta = dict(record_id=["a"] * 3 + ["b"] * 3, uid=["u1"] * 6, session=["S1"] * 6)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.npz"
            save_beats(p, b, meta, 100, "beat")
            z = load_beats(p)
        np.testing.assert_allclose(z["beats"], b, atol=1e-6)  # float32 yuvarlamasi
        self.assertEqual(list(z["record_id"]), meta["record_id"])
        self.assertEqual(float(z["fs"]), 100)


if __name__ == "__main__":
    unittest.main()
