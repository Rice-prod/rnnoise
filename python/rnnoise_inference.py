"""
/* Copyright (c) 2024 Jean-Marc Valin */
/*
   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

   - Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

   - Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
   OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
   EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
   PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
   PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
   LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
   NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

Python implementation of the RNNoise noise-suppression pipeline.

This module re-implements the preprocessing, model inference and
postprocessing steps from ``src/denoise.c`` in pure Python / NumPy /
PyTorch so that the full pipeline can be used without compiling the C
library.

Typical usage::

    from python.rnnoise_inference import RNNoiseProcessor
    import numpy as np

    proc = RNNoiseProcessor(model_path='path/to/checkpoint.pth')
    audio = np.fromfile('noisy.raw', dtype=np.int16).astype(np.float32)
    denoised = proc.process_audio(audio)
"""

from __future__ import annotations

import os
import sys
from typing import Optional, Tuple

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Constants – must match src/denoise.h
# ---------------------------------------------------------------------------

FRAME_SIZE = 480
WINDOW_SIZE = 2 * FRAME_SIZE   # 960
FREQ_SIZE = FRAME_SIZE + 1     # 481
NB_BANDS = 32
NB_FEATURES = 2 * NB_BANDS + 1  # 65

PITCH_MIN_PERIOD = 60
PITCH_MAX_PERIOD = 768
PITCH_FRAME_SIZE = 960
PITCH_BUF_SIZE = PITCH_MAX_PERIOD + PITCH_FRAME_SIZE  # 1728

# ERB band boundaries – eband20ms[] in denoise.c
EBAND_20MS: np.ndarray = np.array(
    [0, 2, 4, 6, 8, 10, 12, 15, 18, 21, 24, 28, 32, 36, 41,
     47, 53, 60, 68, 77, 87, 98, 110, 124, 140, 157, 176, 198,
     223, 251, 282, 317, 356, 400],
    dtype=np.int32,
)

# ---------------------------------------------------------------------------
# Pre-computed tables
# ---------------------------------------------------------------------------

# Half-window: sin(0.5*pi * sin(0.5*pi*(i+0.5)/FRAME_SIZE)^2)
# This is the overlap-add window used in both analysis and synthesis.
_i_hw = np.arange(FRAME_SIZE, dtype=np.float64)
HALF_WINDOW: np.ndarray = np.sin(
    0.5 * np.pi * np.sin(0.5 * np.pi * (_i_hw + 0.5) / FRAME_SIZE) ** 2
).astype(np.float32)

# DCT-II table for NB_BANDS (matches rnn_dct_table in rnnoise_tables.c)
# dct_table[i*NB_BANDS + j] = cos((i+0.5)*j*pi/NB_BANDS), j==0 scaled by sqrt(0.5)
_i_dct = np.arange(NB_BANDS, dtype=np.float64)
_j_dct = np.arange(NB_BANDS, dtype=np.float64)
DCT_TABLE: np.ndarray = np.cos(
    np.outer(_i_dct + 0.5, _j_dct) * np.pi / NB_BANDS
).astype(np.float32)
DCT_TABLE[:, 0] *= float(np.sqrt(0.5))

# High-pass biquad (HP cut ~80 Hz at 48 kHz) – matches denoise.c
HP_B = np.array([-2.0, 1.0], dtype=np.float32)
HP_A = np.array([-1.99599, 0.99600], dtype=np.float32)

# Second-harmonic check table used in remove_doubling
_SECOND_CHECK = [0, 0, 3, 2, 3, 2, 5, 2, 3, 2, 3, 2, 5, 2, 3, 2]

# ---------------------------------------------------------------------------
# Signal-processing helpers
# ---------------------------------------------------------------------------


def biquad(
    x: np.ndarray,
    mem: np.ndarray,
    b: np.ndarray,
    a: np.ndarray,
) -> np.ndarray:
    """Direct-form I biquad IIR filter (matches rnn_biquad in denoise.c).

    Parameters
    ----------
    x:   input samples, float32 array of length N
    mem: filter state, float32 array of length 2, updated in place
    b:   feed-forward coefficients [b0, b1]
    a:   feedback coefficients [a0, a1]

    Returns
    -------
    y : filtered output, same shape as x
    """
    y = np.empty_like(x)
    for i in range(len(x)):
        xi = float(x[i])
        yi = xi + float(mem[0])
        mem[0] = float(mem[1]) + b[0] * xi - a[0] * yi
        mem[1] = b[1] * xi - a[1] * yi
        y[i] = yi
    return y


def _apply_window(x: np.ndarray) -> None:
    """Apply the half-sine analysis/synthesis window in place."""
    x[:FRAME_SIZE] *= HALF_WINDOW
    x[WINDOW_SIZE - 1:FRAME_SIZE - 1:-1] *= HALF_WINDOW


def forward_transform(x: np.ndarray) -> np.ndarray:
    """Window and FFT a WINDOW_SIZE frame.

    Returns FREQ_SIZE complex values (positive-frequency half).
    """
    _apply_window(x)
    return np.fft.rfft(x).astype(np.complex64)


def inverse_transform(X: np.ndarray) -> np.ndarray:
    """IFFT of FREQ_SIZE complex spectrum to WINDOW_SIZE real samples."""
    return np.fft.irfft(X, n=WINDOW_SIZE).astype(np.float32)


def compute_band_energy(X: np.ndarray) -> np.ndarray:
    """Per-ERB-band energy from complex spectrum (compute_band_energy in C).

    Parameters
    ----------
    X : complex64 spectrum of length FREQ_SIZE

    Returns
    -------
    bandE : float32 array of shape (NB_BANDS,)
    """
    power = X.real ** 2 + X.imag ** 2
    sumE = np.zeros(NB_BANDS + 2, dtype=np.float32)
    for i in range(NB_BANDS + 1):
        band_size = int(EBAND_20MS[i + 1] - EBAND_20MS[i])
        frac = np.arange(band_size, dtype=np.float32) / band_size
        p = power[EBAND_20MS[i]:EBAND_20MS[i] + band_size]
        sumE[i]     += np.dot(1.0 - frac, p)
        sumE[i + 1] += np.dot(frac,       p)
    sumE[1]        = (sumE[0] + sumE[1])          * (2.0 / 3.0)
    sumE[NB_BANDS] = (sumE[NB_BANDS] + sumE[NB_BANDS + 1]) * (2.0 / 3.0)
    return sumE[1:NB_BANDS + 1]


def compute_band_corr(X: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Per-ERB-band cross-correlation (compute_band_corr in C)."""
    corr = X.real * P.real + X.imag * P.imag
    sumC = np.zeros(NB_BANDS + 2, dtype=np.float32)
    for i in range(NB_BANDS + 1):
        band_size = int(EBAND_20MS[i + 1] - EBAND_20MS[i])
        frac = np.arange(band_size, dtype=np.float32) / band_size
        c = corr[EBAND_20MS[i]:EBAND_20MS[i] + band_size]
        sumC[i]     += np.dot(1.0 - frac, c)
        sumC[i + 1] += np.dot(frac,       c)
    sumC[1]        = (sumC[0] + sumC[1])          * (2.0 / 3.0)
    sumC[NB_BANDS] = (sumC[NB_BANDS] + sumC[NB_BANDS + 1]) * (2.0 / 3.0)
    return sumC[1:NB_BANDS + 1]


def interp_band_gain(bandE: np.ndarray) -> np.ndarray:
    """Interpolate NB_BANDS per-band values to FREQ_SIZE per-bin values."""
    g = np.zeros(FREQ_SIZE, dtype=np.float32)
    for i in range(1, NB_BANDS):
        band_size = int(EBAND_20MS[i + 1] - EBAND_20MS[i])
        frac = np.arange(band_size, dtype=np.float32) / band_size
        g[EBAND_20MS[i]:EBAND_20MS[i] + band_size] = (
            (1.0 - frac) * bandE[i - 1] + frac * bandE[i]
        )
    g[:EBAND_20MS[1]] = bandE[0]
    g[EBAND_20MS[NB_BANDS]:EBAND_20MS[NB_BANDS + 1]] = bandE[NB_BANDS - 1]
    return g


def dct(x: np.ndarray) -> np.ndarray:
    """DCT-II of length NB_BANDS (matches dct() in denoise.c).

    out[i] = sqrt(2/22) * sum_j( x[j] * dct_table[j*NB_BANDS + i] )
    """
    return (DCT_TABLE.T @ x.astype(np.float32) * float(np.sqrt(2.0 / 22))).astype(
        np.float32
    )


# ---------------------------------------------------------------------------
# Pitch estimation
# ---------------------------------------------------------------------------


def _autocorr(x: np.ndarray, n: int, max_lag: int) -> np.ndarray:
    """Biased autocorrelation for lags 0..max_lag of x[:n]."""
    x64 = x[:n].astype(np.float64)
    ac = np.array(
        [float(np.dot(x64[:n - k], x64[k:])) for k in range(max_lag + 1)],
        dtype=np.float64,
    )
    return ac


def _lpc(ac: np.ndarray, p: int) -> np.ndarray:
    """Levinson–Durbin LPC of order p from autocorrelation (rnn_lpc in C)."""
    lpc = np.zeros(p, dtype=np.float64)
    error = float(ac[0])
    if error == 0.0:
        return lpc.astype(np.float32)
    for i in range(p):
        rr = float(np.dot(lpc[:i], ac[i:0:-1]))
        rr += float(ac[i + 1])
        r = -rr / error
        # Update reflection
        half = (i + 1) // 2
        tmp = lpc[:i].copy()
        for j in range(half):
            lpc[j]         = tmp[j]         + r * tmp[i - 1 - j]
            lpc[i - 1 - j] = tmp[i - 1 - j] + r * tmp[j]
        lpc[i] = r
        error -= r * r * error
        if error < 0.001 * float(ac[0]):
            break
    return lpc.astype(np.float32)


def _pitch_downsample(x: np.ndarray) -> np.ndarray:
    """Downsample and LPC-whiten a signal for pitch estimation.

    Matches rnn_pitch_downsample() in pitch.c.
    """
    n = len(x)
    n_lp = n >> 1
    x_lp = np.empty(n_lp, dtype=np.float32)
    x_lp[0] = 0.5 * (0.5 * x[1] + x[0])
    for i in range(1, n_lp):
        x_lp[i] = 0.5 * (0.5 * (x[2 * i - 1] + x[2 * i + 1]) + x[2 * i])

    # Autocorrelation with -40 dB noise floor + lag windowing
    ac = _autocorr(x_lp, n_lp, 4)
    ac[0] *= 1.0001
    for i in range(1, 5):
        ac[i] -= ac[i] * (0.008 * i) ** 2

    # LPC order 4 + bandwidth expansion (0.9^k)
    lpc = _lpc(ac, 4).astype(np.float64)
    tmp = 1.0
    for i in range(4):
        tmp *= 0.9
        lpc[i] *= tmp

    # Add a zero to flatten the spectrum (matches lpc2 construction in C)
    c1 = 0.8
    lpc2 = np.array([
        lpc[0] + 0.8,
        lpc[1] + c1 * lpc[0],
        lpc[2] + c1 * lpc[1],
        lpc[3] + c1 * lpc[2],
        c1 * lpc[3],
    ], dtype=np.float32)

    # FIR filter with 5 taps (celt_fir5 in C)
    mem = np.zeros(5, dtype=np.float32)
    y = np.empty(n_lp, dtype=np.float32)
    for i in range(n_lp):
        s = x_lp[i] + float(np.dot(lpc2, mem))
        mem[1:] = mem[:4]
        mem[0] = x_lp[i]
        y[i] = s
    return y


def _find_best_pitch(
    xcorr: np.ndarray,
    y: np.ndarray,
    n: int,
    max_pitch: int,
) -> list:
    """Return the two best pitch-lag candidates (find_best_pitch in C)."""
    Syy = 1.0 + float(np.dot(y[:n].astype(np.float64), y[:n].astype(np.float64)))
    best_num = [-1.0, -1.0]
    best_den = [0.0, 0.0]
    best_pitch = [0, 1]
    for i in range(max_pitch):
        if xcorr[i] > 0:
            xcorr16 = float(xcorr[i]) * 1e-12
            num = xcorr16 * xcorr16
            if num * best_den[1] > best_num[1] * Syy:
                if num * best_den[0] > best_num[0] * Syy:
                    best_num[1] = best_num[0]
                    best_den[1] = best_den[0]
                    best_pitch[1] = best_pitch[0]
                    best_num[0] = num
                    best_den[0] = Syy
                    best_pitch[0] = i
                else:
                    best_num[1] = num
                    best_den[1] = Syy
                    best_pitch[1] = i
        Syy += float(y[i + n]) ** 2 - float(y[i]) ** 2
        Syy = max(1.0, Syy)
    return best_pitch


def _pitch_search(
    x_lp: np.ndarray,
    y: np.ndarray,
    length: int,
    max_pitch: int,
) -> int:
    """Pitch period search (rnn_pitch_search in pitch.c)."""
    lag = length + max_pitch

    # Coarse search at 4x decimation
    x_lp4 = x_lp[::2][:length >> 2].copy()
    y_lp4 = y[::2][:lag >> 2].copy()
    half4 = length >> 2
    xcorr4 = np.array(
        [float(np.dot(x_lp4.astype(np.float64),
                      y_lp4[i:i + half4].astype(np.float64)))
         for i in range(max_pitch >> 2)],
        dtype=np.float64,
    )
    best4 = _find_best_pitch(xcorr4, y_lp4, half4, max_pitch >> 2)

    # Finer search at 2x decimation
    half2 = length >> 1
    xcorr2 = np.zeros(max_pitch >> 1, dtype=np.float64)
    for i in range(max_pitch >> 1):
        if abs(i - 2 * best4[0]) <= 2 or abs(i - 2 * best4[1]) <= 2:
            v = float(np.dot(x_lp[:half2].astype(np.float64),
                             y[i:i + half2].astype(np.float64)))
            xcorr2[i] = max(-1.0, v)

    best2 = _find_best_pitch(xcorr2, y, half2, max_pitch >> 1)

    # Pseudo-interpolation
    bp = best2[0]
    if 0 < bp < (max_pitch >> 1) - 1:
        a, b, c = xcorr2[bp - 1], xcorr2[bp], xcorr2[bp + 1]
        if (c - a) > 0.7 * (b - a):
            offset = 1
        elif (a - c) > 0.7 * (b - c):
            offset = -1
        else:
            offset = 0
    else:
        offset = 0
    return 2 * bp - offset


def _compute_pitch_gain(xy: float, xx: float, yy: float) -> float:
    return xy / float(np.sqrt(1.0 + xx * yy))


def _remove_doubling(
    x_buf: np.ndarray,
    maxperiod: int,
    minperiod: int,
    N: int,
    T0: int,
    prev_period: int,
    prev_gain: float,
) -> Tuple[int, float]:
    """Octave-doubling removal (rnn_remove_doubling in pitch.c).

    All inputs are at the full (not downsampled) rate; the function halves
    them internally to match the C implementation.

    Returns
    -------
    (period, gain) both at full rate
    """
    minperiod0 = minperiod
    maxperiod  = maxperiod  // 2
    minperiod  = minperiod  // 2
    T0         = T0         // 2
    prev_period = prev_period // 2
    N          = N          // 2

    # In C: x += maxperiod (pointer offset)
    x = x_buf[maxperiod:]          # x[0] = x_buf[maxperiod]
    # x[-i] = x_buf[maxperiod - i]
    # x[N-i] = x_buf[maxperiod + N - i]

    if T0 >= maxperiod:
        T0 = maxperiod - 1
    T = T0

    x64 = x.astype(np.float64)
    x_buf64 = x_buf.astype(np.float64)

    # xx = <x[0:N], x[0:N]>,  xy = <x[0:N], x[-T0:N-T0]>
    xx = float(np.dot(x64[:N], x64[:N]))
    xy = float(np.dot(x64[:N], x_buf64[maxperiod - T0:maxperiod - T0 + N]))

    # Build sliding-window energy lookup
    yy_lookup = np.zeros(maxperiod + 1, dtype=np.float64)
    yy_lookup[0] = xx
    yy = xx
    for i in range(1, maxperiod + 1):
        yy = yy + float(x_buf64[maxperiod - i]) ** 2 \
                - float(x_buf64[maxperiod + N - i]) ** 2
        yy_lookup[i] = max(0.0, yy)

    yy = yy_lookup[T0]
    best_xy = xy
    best_yy = yy
    g = g0 = _compute_pitch_gain(xy, xx, yy)

    for k in range(2, 16):
        T1 = (2 * T0 + k) // (2 * k)
        if T1 < minperiod:
            break
        if k == 2:
            T1b = T0 if (T1 + T0 > maxperiod) else T0 + T1
        else:
            T1b = (2 * _SECOND_CHECK[k] * T0 + k) // (2 * k)

        xy_T1  = float(np.dot(x64[:N],
                              x_buf64[maxperiod - T1:maxperiod - T1 + N]))
        xy_T1b = float(np.dot(x64[:N],
                              x_buf64[maxperiod - T1b:maxperiod - T1b + N]))
        xy_k = 0.5 * (xy_T1 + xy_T1b)
        yy_k = 0.5 * (float(yy_lookup[T1]) + float(yy_lookup[T1b]))
        g1 = _compute_pitch_gain(xy_k, xx, yy_k)

        if abs(T1 - prev_period) <= 1:
            cont = prev_gain
        elif abs(T1 - prev_period) <= 2 and 5 * k * k < T0:
            cont = 0.5 * prev_gain
        else:
            cont = 0.0

        thresh = max(0.3, 0.7 * g0 - cont)
        if T1 < 3 * minperiod:
            thresh = max(0.4, 0.85 * g0 - cont)
        elif T1 < 2 * minperiod:
            thresh = max(0.5, 0.9 * g0 - cont)

        if g1 > thresh:
            best_xy = xy_k
            best_yy = yy_k
            T = T1
            g = g1

    best_xy = max(0.0, best_xy)
    pg = 1.0 if best_yy <= best_xy else best_xy / (best_yy + 1.0)

    # Pseudo-interpolation around T
    xcorr3 = np.array([
        float(np.dot(x64[:N],
                     x_buf64[maxperiod - (T + k - 1):maxperiod - (T + k - 1) + N]))
        for k in range(3)
    ], dtype=np.float64)
    if (xcorr3[2] - xcorr3[0]) > 0.7 * (xcorr3[1] - xcorr3[0]):
        offset = 1
    elif (xcorr3[0] - xcorr3[2]) > 0.7 * (xcorr3[1] - xcorr3[2]):
        offset = -1
    else:
        offset = 0

    pg = min(pg, g)
    T0_out = 2 * T + offset
    if T0_out < minperiod0:
        T0_out = minperiod0
    return T0_out, float(pg)


# ---------------------------------------------------------------------------
# Pitch enhancement filter
# ---------------------------------------------------------------------------


def pitch_filter(
    X: np.ndarray,
    P: np.ndarray,
    Ex: np.ndarray,
    Ep: np.ndarray,
    Exp: np.ndarray,
    g: np.ndarray,
) -> np.ndarray:
    """Pitch enhancement filter (rnn_pitch_filter in denoise.c).

    Parameters
    ----------
    X   : current-frame complex spectrum  (FREQ_SIZE,)
    P   : pitch-lag complex spectrum      (FREQ_SIZE,)
    Ex  : per-band energy of X            (NB_BANDS,)
    Ep  : per-band energy of P            (NB_BANDS,)
    Exp : per-band X/P correlation        (NB_BANDS,)
    g   : per-band suppression gains      (NB_BANDS,)

    Returns
    -------
    Modified copy of X.
    """
    r = np.zeros(NB_BANDS, dtype=np.float32)
    for i in range(NB_BANDS):
        if Exp[i] > g[i]:
            r[i] = 1.0
        else:
            num = float(Exp[i]) ** 2 * (1.0 - float(g[i]) ** 2)
            den = 0.001 + float(g[i]) ** 2 * (1.0 - float(Exp[i]) ** 2)
            r[i] = float(np.sqrt(min(1.0, max(0.0, num / den))))
        r[i] *= float(np.sqrt(Ex[i] / (1e-8 + Ep[i])))

    rf = interp_band_gain(r)
    Xout = X + rf * P

    new_E = compute_band_energy(Xout.astype(np.complex64))
    norm = np.sqrt(Ex / (1e-8 + new_E))
    normf = interp_band_gain(norm)
    return (Xout * normf).astype(np.complex64)


# ---------------------------------------------------------------------------
# Frame analysis and synthesis
# ---------------------------------------------------------------------------


def _frame_analysis(
    analysis_mem: np.ndarray,
    in_frame: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Windowed FFT analysis (rnn_frame_analysis in denoise.c).

    Returns (X, Ex) – complex spectrum and per-band energy.
    Updates analysis_mem in place.
    """
    x = np.concatenate([analysis_mem, in_frame]).astype(np.float32)
    analysis_mem[:] = in_frame
    X = forward_transform(x)
    Ex = compute_band_energy(X)
    return X, Ex


def _frame_synthesis(
    synthesis_mem: np.ndarray,
    Y: np.ndarray,
) -> np.ndarray:
    """Overlap-add synthesis (frame_synthesis in denoise.c).

    Returns FRAME_SIZE output samples and updates synthesis_mem in place.
    """
    x = inverse_transform(Y)
    _apply_window(x)
    out = x[:FRAME_SIZE] + synthesis_mem
    synthesis_mem[:] = x[FRAME_SIZE:]
    return out


# ---------------------------------------------------------------------------
# Per-frame feature extraction
# ---------------------------------------------------------------------------


def compute_frame_features(
    analysis_mem: np.ndarray,
    pitch_buf: np.ndarray,
    last_period: int,
    last_gain: float,
    in_frame: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
           np.ndarray, int, float, bool]:
    """Extract features for one FRAME_SIZE audio frame.

    Matches rnn_compute_frame_features() in denoise.c.

    Parameters
    ----------
    analysis_mem : analysis overlap buffer (FRAME_SIZE,), updated in place
    pitch_buf    : pitch history buffer (PITCH_BUF_SIZE,), updated in place
    last_period  : pitch period from previous frame
    last_gain    : pitch gain from previous frame
    in_frame     : current input frame (FRAME_SIZE,)

    Returns
    -------
    X           : complex spectrum            (FREQ_SIZE,)
    P           : pitch-lag complex spectrum  (FREQ_SIZE,)
    Ex          : per-band energy of X        (NB_BANDS,)
    Ep          : per-band energy of P        (NB_BANDS,)
    Exp         : normalised band correlation (NB_BANDS,)
    features    : feature vector              (NB_FEATURES,)
    pitch_index : estimated pitch period
    pitch_gain  : estimated pitch gain
    silence     : True if frame energy is below threshold
    """
    X, Ex = _frame_analysis(analysis_mem, in_frame)

    # Shift pitch buffer and append new frame
    pitch_buf[:-FRAME_SIZE] = pitch_buf[FRAME_SIZE:]
    pitch_buf[-FRAME_SIZE:] = in_frame

    # Pitch estimation
    pitch_buf_ds = _pitch_downsample(pitch_buf)
    pitch_index = _pitch_search(
        pitch_buf_ds[PITCH_MAX_PERIOD >> 1:],
        pitch_buf_ds,
        PITCH_FRAME_SIZE,
        PITCH_MAX_PERIOD - 3 * PITCH_MIN_PERIOD,
    )
    pitch_index = PITCH_MAX_PERIOD - pitch_index

    pitch_index, pitch_gain = _remove_doubling(
        pitch_buf_ds,
        PITCH_MAX_PERIOD,
        PITCH_MIN_PERIOD,
        PITCH_FRAME_SIZE,
        pitch_index,
        last_period,
        last_gain,
    )

    # Build pitch-lag spectrum P
    p_start = PITCH_BUF_SIZE - WINDOW_SIZE - pitch_index
    p = pitch_buf[p_start:p_start + WINDOW_SIZE].copy()
    P = forward_transform(p)
    Ep = compute_band_energy(P)

    # Cross-correlation and normalised pitch correlation
    Exp = compute_band_corr(X, P)
    Exp /= np.sqrt(0.001 + Ex * Ep)

    # Build feature vector
    features = np.zeros(NB_FEATURES, dtype=np.float32)
    features[NB_BANDS:2 * NB_BANDS] = dct(Exp)
    features[2 * NB_BANDS] = 0.01 * (pitch_index - 300)

    E = float(np.sum(Ex))
    silence = E < 0.04
    if silence:
        return X, P, Ex, Ep, Exp, features, pitch_index, pitch_gain, True

    Ly = np.log10(1e-2 + Ex)
    logMax = -2.0
    follow = -2.0
    for i in range(NB_BANDS):
        Ly[i] = max(logMax - 7.0, max(follow - 1.5, float(Ly[i])))
        logMax = max(logMax, float(Ly[i]))
        follow = max(follow - 1.5, float(Ly[i]))

    features[:NB_BANDS] = dct(Ly)
    features[0] -= 12.0
    features[1] -= 4.0

    return X, P, Ex, Ep, Exp, features, pitch_index, pitch_gain, False


# ---------------------------------------------------------------------------
# Processing state
# ---------------------------------------------------------------------------


class RNNoiseState:
    """Per-stream state container (mirrors struct DenoiseState in denoise.c)."""

    # The PyTorch model contains two Conv1d layers (kernel_size=3, no padding).
    # Each reduces the time dimension by 2, so a minimum of 5 frames are needed
    # to produce a single output.  We keep a rolling buffer of the 4 prior
    # feature vectors so that each call to process_frame can always supply the
    # required context without introducing extra latency beyond the look-ahead
    # that already exists in the C reference (one delayed frame).
    _CONV_CONTEXT = 4  # number of prior frames kept in the feature buffer

    def __init__(self) -> None:
        self.analysis_mem  = np.zeros(FRAME_SIZE,     dtype=np.float32)
        self.synthesis_mem = np.zeros(FRAME_SIZE,     dtype=np.float32)
        self.pitch_buf     = np.zeros(PITCH_BUF_SIZE, dtype=np.float32)
        self.last_gain: float = 0.0
        self.last_period: int = 0
        self.mem_hp_x      = np.zeros(2, dtype=np.float32)
        self.lastg         = np.zeros(NB_BANDS, dtype=np.float32)
        # One-frame look-ahead buffers
        self.delayed_X     = np.zeros(FREQ_SIZE, dtype=np.complex64)
        self.delayed_P     = np.zeros(FREQ_SIZE, dtype=np.complex64)
        self.delayed_Ex    = np.zeros(NB_BANDS,  dtype=np.float32)
        self.delayed_Ep    = np.zeros(NB_BANDS,  dtype=np.float32)
        self.delayed_Exp   = np.zeros(NB_BANDS,  dtype=np.float32)
        # Rolling feature buffer for causal Conv1d context
        self.feat_buf = np.zeros(
            (self._CONV_CONTEXT, NB_FEATURES), dtype=np.float32
        )
        # GRU hidden states (managed by RNNoiseProcessor)
        self.gru_states = None


# ---------------------------------------------------------------------------
# Main processor
# ---------------------------------------------------------------------------


class RNNoiseProcessor:
    """Full RNNoise noise-suppression pipeline.

    Wraps the PyTorch model from ``torch/rnnoise/rnnoise.py`` with the
    matching pre- and post-processing from ``src/denoise.c``.

    Parameters
    ----------
    model_path:
        Path to a ``.pth`` checkpoint saved by ``torch/rnnoise/train_rnnoise.py``.
        When *None* an untrained (randomly initialised) model is used, which
        is useful for integration tests.
    device:
        PyTorch device string, e.g. ``'cpu'`` or ``'cuda'``.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cpu",
    ) -> None:
        # Locate the torch package relative to this file
        _torch_dir = os.path.join(os.path.dirname(__file__), "..", "torch")
        if _torch_dir not in sys.path:
            sys.path.insert(0, _torch_dir)
        from rnnoise.rnnoise import RNNoise as _RNNoise  # type: ignore

        self.device = torch.device(device)
        if model_path is not None:
            ckpt = torch.load(model_path, map_location="cpu")
            kwargs = ckpt.get("model_kwargs", {})
            self.model = _RNNoise(**kwargs)
            self.model.load_state_dict(ckpt["state_dict"])
        else:
            self.model = _RNNoise()
        self.model.to(self.device)
        self.model.eval()

    # ------------------------------------------------------------------
    # Frame-level interface
    # ------------------------------------------------------------------

    def process_frame(
        self,
        st: RNNoiseState,
        in_frame: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        """Process one FRAME_SIZE audio frame.

        Parameters
        ----------
        st       : per-stream state (updated in place)
        in_frame : float32 PCM samples of length FRAME_SIZE

        Returns
        -------
        out      : denoised float32 PCM, length FRAME_SIZE
        vad_prob : voice-activity probability in [0, 1]
        """
        # ── Pre-processing ──────────────────────────────────────────────
        x = biquad(in_frame.astype(np.float32), st.mem_hp_x, HP_B, HP_A)

        X, P, Ex, Ep, Exp, features, pitch_index, pitch_gain, silence = \
            compute_frame_features(
                st.analysis_mem, st.pitch_buf,
                st.last_period, st.last_gain, x,
            )
        st.last_period = pitch_index
        st.last_gain   = pitch_gain

        vad_prob = 0.0
        g = np.zeros(NB_BANDS, dtype=np.float32)
        X_out = st.delayed_X.copy()

        # Always update the feature buffer (needed even for silent frames so
        # that the context window stays aligned).
        feat_ctx = np.vstack([st.feat_buf, features[np.newaxis]])  # (5, NB_FEATURES)
        st.feat_buf[:-1] = st.feat_buf[1:]
        st.feat_buf[-1]  = features

        if not silence:
            # ── Model inference ─────────────────────────────────────────
            # Pass the full context window (5 frames) through the model so
            # that the two Conv1d(kernel_size=3, padding='valid') layers each
            # reduce the time dim by 2 and produce exactly 1 output frame.
            feat_t = torch.from_numpy(feat_ctx[np.newaxis]).to(self.device)
            with torch.no_grad():
                gain_t, vad_t, st.gru_states = self.model(
                    feat_t, states=st.gru_states
                )
            g        = gain_t[0, 0, :].cpu().numpy().astype(np.float32)
            vad_prob = float(vad_t[0, 0, 0].cpu())

            # ── Post-processing: pitch filter on delayed frame ───────────
            X_out = pitch_filter(
                st.delayed_X.copy(),
                st.delayed_P,
                st.delayed_Ex,
                st.delayed_Ep,
                st.delayed_Exp,
                g,
            )

            # Gain smoothing (cap decay at 0.6/frame) and apply
            alpha = 0.6
            for i in range(NB_BANDS):
                g[i] = max(float(g[i]), alpha * float(st.lastg[i]))
                delayed_ex_safe = float(st.delayed_Ex[i]) + 1e-3
                ex_safe = float(Ex[i]) + 1e-3
                st.lastg[i] = min(1.0, float(g[i]) * delayed_ex_safe / ex_safe)

            gf = interp_band_gain(g)
            X_out = X_out * gf

        # ── Synthesis: IFFT + overlap-add ──────────────────────────────
        out = _frame_synthesis(st.synthesis_mem, X_out)

        # Save current frame as look-ahead
        st.delayed_X[:]   = X
        st.delayed_P[:]   = P
        st.delayed_Ex[:]  = Ex
        st.delayed_Ep[:]  = Ep
        st.delayed_Exp[:] = Exp

        return out, vad_prob

    # ------------------------------------------------------------------
    # Convenience wrappers
    # ------------------------------------------------------------------

    def process_audio(self, audio: np.ndarray) -> np.ndarray:
        """Denoise a complete audio signal sampled at 48 kHz.

        Parameters
        ----------
        audio : 1-D float32 array of PCM samples (range ±32768 or normalised)

        Returns
        -------
        denoised : float32 array of the same length as *audio*.
            The first frame is silence because of the one-frame look-ahead.
        """
        audio = audio.astype(np.float32)
        st = RNNoiseState()
        n_frames = len(audio) // FRAME_SIZE
        output = np.zeros_like(audio)
        for i in range(n_frames):
            frame = audio[i * FRAME_SIZE:(i + 1) * FRAME_SIZE]
            out, _ = self.process_frame(st, frame)
            output[i * FRAME_SIZE:(i + 1) * FRAME_SIZE] = out
        return output
