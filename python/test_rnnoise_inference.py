"""Tests for the Python rnnoise inference module.

These tests validate that:
  - Helper functions (biquad, FFT, band energy, DCT, etc.) produce numerically
    plausible outputs.
  - The full RNNoiseProcessor pipeline runs end-to-end without errors.
  - Output shapes and value ranges are correct.
"""

import os
import sys
import math

import numpy as np
import pytest

# Ensure the python package can be imported from the repo root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from python.rnnoise_inference import (
    FRAME_SIZE,
    FREQ_SIZE,
    NB_BANDS,
    NB_FEATURES,
    WINDOW_SIZE,
    EBAND_20MS,
    HALF_WINDOW,
    HP_A,
    HP_B,
    DCT_TABLE,
    PITCH_BUF_SIZE,
    biquad,
    compute_band_corr,
    compute_band_energy,
    compute_frame_features,
    dct,
    forward_transform,
    interp_band_gain,
    inverse_transform,
    pitch_filter,
    RNNoiseProcessor,
    RNNoiseState,
    _apply_window,
    _frame_analysis,
    _frame_synthesis,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(42)


def _make_sine(freq_hz: float = 440.0, n_frames: int = 10) -> np.ndarray:
    """Generate a 48 kHz sine-wave signal."""
    t = np.arange(n_frames * FRAME_SIZE, dtype=np.float32) / 48000.0
    return (32767.0 * np.sin(2 * math.pi * freq_hz * t)).astype(np.float32)


# ---------------------------------------------------------------------------
# Unit tests – signal processing helpers
# ---------------------------------------------------------------------------


class TestBiquad:
    def test_output_shape(self):
        x = RNG.standard_normal(FRAME_SIZE).astype(np.float32)
        mem = np.zeros(2, dtype=np.float32)
        y = biquad(x, mem, HP_B, HP_A)
        assert y.shape == x.shape

    def test_high_pass_attenuates_dc(self):
        """HP filter should strongly attenuate a DC signal."""
        x = np.ones(FRAME_SIZE * 20, dtype=np.float32) * 1000.0
        mem = np.zeros(2, dtype=np.float32)
        y = biquad(x, mem, HP_B, HP_A)
        # After many samples the output should be near zero
        assert abs(float(y[-1])) < 1.0

    def test_mem_is_updated(self):
        x = RNG.standard_normal(FRAME_SIZE).astype(np.float32)
        mem = np.zeros(2, dtype=np.float32)
        biquad(x, mem, HP_B, HP_A)
        assert not np.all(mem == 0.0)


class TestWindowAndTransform:
    def test_half_window_shape(self):
        assert HALF_WINDOW.shape == (FRAME_SIZE,)

    def test_half_window_range(self):
        assert np.all(HALF_WINDOW >= 0.0)
        assert np.all(HALF_WINDOW <= 1.0)

    def test_forward_transform_shape(self):
        x = RNG.standard_normal(WINDOW_SIZE).astype(np.float32)
        X = forward_transform(x)
        assert X.shape == (FREQ_SIZE,)
        assert X.dtype == np.complex64

    def test_roundtrip(self):
        """IFFT(FFT(x)) ≈ x (ignoring windowing)."""
        x_orig = RNG.standard_normal(WINDOW_SIZE).astype(np.float64)
        X = np.fft.rfft(x_orig)
        x_back = np.fft.irfft(X, n=WINDOW_SIZE)
        np.testing.assert_allclose(x_orig, x_back, atol=1e-5)

    def test_inverse_transform_shape(self):
        X = np.zeros(FREQ_SIZE, dtype=np.complex64)
        x = inverse_transform(X)
        assert x.shape == (WINDOW_SIZE,)


class TestBandEnergy:
    def test_shape(self):
        X = np.ones(FREQ_SIZE, dtype=np.complex64)
        E = compute_band_energy(X)
        assert E.shape == (NB_BANDS,)

    def test_non_negative(self):
        X = (RNG.standard_normal(FREQ_SIZE) +
             1j * RNG.standard_normal(FREQ_SIZE)).astype(np.complex64)
        E = compute_band_energy(X)
        assert np.all(E >= 0.0)

    def test_zero_spectrum(self):
        X = np.zeros(FREQ_SIZE, dtype=np.complex64)
        E = compute_band_energy(X)
        np.testing.assert_array_equal(E, np.zeros(NB_BANDS))

    def test_band_corr_shape(self):
        X = np.ones(FREQ_SIZE, dtype=np.complex64)
        P = np.ones(FREQ_SIZE, dtype=np.complex64)
        C = compute_band_corr(X, P)
        assert C.shape == (NB_BANDS,)


class TestInterpBandGain:
    def test_shape(self):
        g = np.ones(NB_BANDS, dtype=np.float32)
        gf = interp_band_gain(g)
        assert gf.shape == (FREQ_SIZE,)

    def test_constant_gain(self):
        """Constant band gain of 1.0 fills the covered frequency bins with 1."""
        g = np.ones(NB_BANDS, dtype=np.float32)
        gf = interp_band_gain(g)
        # The last entry in EBAND_20MS is 400; bins 400-480 are not written
        # by interp_band_gain (they remain 0, matching the C reference).
        covered = int(EBAND_20MS[NB_BANDS + 1])  # == 400
        np.testing.assert_allclose(gf[:covered], np.ones(covered), atol=1e-6)
        np.testing.assert_array_equal(gf[covered:], np.zeros(FREQ_SIZE - covered))

    def test_zero_gain(self):
        g = np.zeros(NB_BANDS, dtype=np.float32)
        gf = interp_band_gain(g)
        np.testing.assert_array_equal(gf, np.zeros(FREQ_SIZE))


class TestDCT:
    def test_shape(self):
        x = RNG.standard_normal(NB_BANDS).astype(np.float32)
        y = dct(x)
        assert y.shape == (NB_BANDS,)

    def test_constant_input(self):
        """DCT of a constant vector: only the DC component is non-zero."""
        x = np.ones(NB_BANDS, dtype=np.float32)
        y = dct(x)
        # DC bin (j=0) is scaled by sqrt(0.5) and then by sqrt(2/22)
        expected_dc = float(NB_BANDS) * float(np.sqrt(0.5)) * float(np.sqrt(2.0 / 22))
        assert abs(float(y[0]) - expected_dc) < 1e-4
        # All non-DC bins should be near zero
        np.testing.assert_allclose(y[1:], np.zeros(NB_BANDS - 1), atol=1e-5)


# ---------------------------------------------------------------------------
# Frame-level tests
# ---------------------------------------------------------------------------


class TestFrameAnalysisSynthesis:
    def test_analysis_output_shapes(self):
        mem = np.zeros(FRAME_SIZE, dtype=np.float32)
        frame = RNG.standard_normal(FRAME_SIZE).astype(np.float32)
        X, Ex = _frame_analysis(mem, frame)
        assert X.shape == (FREQ_SIZE,)
        assert Ex.shape == (NB_BANDS,)
        assert X.dtype == np.complex64

    def test_synthesis_output_shape(self):
        mem = np.zeros(FRAME_SIZE, dtype=np.float32)
        Y = np.zeros(FREQ_SIZE, dtype=np.complex64)
        out = _frame_synthesis(mem, Y)
        assert out.shape == (FRAME_SIZE,)

    def test_analysis_mem_updated(self):
        mem = np.zeros(FRAME_SIZE, dtype=np.float32)
        frame = np.ones(FRAME_SIZE, dtype=np.float32)
        _frame_analysis(mem, frame)
        np.testing.assert_array_equal(mem, frame)


class TestComputeFrameFeatures:
    def test_output_shapes(self):
        analysis_mem = np.zeros(FRAME_SIZE, dtype=np.float32)
        pitch_buf = np.zeros(PITCH_BUF_SIZE, dtype=np.float32)
        frame = _make_sine(440.0)[:FRAME_SIZE]
        result = compute_frame_features(
            analysis_mem, pitch_buf, 0, 0.0, frame
        )
        X, P, Ex, Ep, Exp, features, pitch_index, pitch_gain, silence = result
        assert X.shape == (FREQ_SIZE,)
        assert P.shape == (FREQ_SIZE,)
        assert Ex.shape == (NB_BANDS,)
        assert Ep.shape == (NB_BANDS,)
        assert Exp.shape == (NB_BANDS,)
        assert features.shape == (NB_FEATURES,)
        assert isinstance(pitch_index, int)
        assert 0.0 <= pitch_gain <= 1.0

    def test_silence_flag_for_zero_input(self):
        """A zero-energy frame should be flagged as silence."""
        from python.rnnoise_inference import PITCH_BUF_SIZE
        analysis_mem = np.zeros(FRAME_SIZE, dtype=np.float32)
        pitch_buf = np.zeros(PITCH_BUF_SIZE, dtype=np.float32)
        frame = np.zeros(FRAME_SIZE, dtype=np.float32)
        *_, silence = compute_frame_features(
            analysis_mem, pitch_buf, 0, 0.0, frame
        )
        assert silence is True


# ---------------------------------------------------------------------------
# Pitch filter test
# ---------------------------------------------------------------------------


class TestPitchFilter:
    def test_output_shape(self):
        X = (RNG.standard_normal(FREQ_SIZE) +
             1j * RNG.standard_normal(FREQ_SIZE)).astype(np.complex64)
        P = (RNG.standard_normal(FREQ_SIZE) +
             1j * RNG.standard_normal(FREQ_SIZE)).astype(np.complex64)
        Ex  = np.abs(RNG.standard_normal(NB_BANDS)).astype(np.float32) + 0.1
        Ep  = np.abs(RNG.standard_normal(NB_BANDS)).astype(np.float32) + 0.1
        Exp = RNG.uniform(0.0, 1.0, NB_BANDS).astype(np.float32)
        g   = RNG.uniform(0.0, 1.0, NB_BANDS).astype(np.float32)
        Xout = pitch_filter(X, P, Ex, Ep, Exp, g)
        assert Xout.shape == (FREQ_SIZE,)
        assert Xout.dtype == np.complex64


# ---------------------------------------------------------------------------
# End-to-end pipeline tests
# ---------------------------------------------------------------------------


class TestRNNoiseProcessor:
    """Integration tests for the complete processing pipeline."""

    @pytest.fixture(scope="class")
    def proc(self):
        """Create a processor with a randomly initialized model."""
        return RNNoiseProcessor(model_path=None, device="cpu")

    def test_process_frame_output_shape(self, proc):
        st = RNNoiseState()
        frame = _make_sine(440.0)[:FRAME_SIZE]
        out, vad = proc.process_frame(st, frame)
        assert out.shape == (FRAME_SIZE,)
        assert out.dtype == np.float32
        assert 0.0 <= vad <= 1.0

    def test_process_frame_state_updated(self, proc):
        st = RNNoiseState()
        frame = _make_sine(440.0)[:FRAME_SIZE]
        proc.process_frame(st, frame)
        # GRU states should have been populated
        assert st.gru_states is not None

    def test_process_audio_output_length(self, proc):
        audio = _make_sine(440.0, n_frames=5)
        out = proc.process_audio(audio)
        assert out.shape == audio.shape
        assert out.dtype == np.float32

    def test_silence_produces_output(self, proc):
        """Silent input should still produce same-length output."""
        audio = np.zeros(FRAME_SIZE * 4, dtype=np.float32)
        out = proc.process_audio(audio)
        assert out.shape == audio.shape

    def test_multiple_frames_maintain_state(self, proc):
        """Running several frames consecutively should not raise."""
        st = RNNoiseState()
        audio = _make_sine(440.0, n_frames=10)
        for i in range(10):
            frame = audio[i * FRAME_SIZE:(i + 1) * FRAME_SIZE]
            out, vad = proc.process_frame(st, frame)
            assert out.shape == (FRAME_SIZE,)
