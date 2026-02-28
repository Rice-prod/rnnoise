#!/usr/bin/env python3
# Copyright (c) 2024 Jean-Marc Valin
# Copyright (c) 2018 Gregor Richards
# Copyright (c) 2017 Mozilla
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
# - Redistributions of source code must retain the above copyright
#   notice, this list of conditions and the following disclaimer.
#
# - Redistributions in binary form must reproduce the above copyright
#   notice, this list of conditions and the following disclaimer in the
#   documentation and/or other materials provided with the distribution.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE FOUNDATION OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
# LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
# NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# ---------------------------------------------------------------------------
# Python ONNX inference demo for RNNoise
#
# This script replicates the processing pipeline of examples/rnnoise_demo.c
# and src/denoise.c using NumPy for all DSP operations and ONNX Runtime for
# the neural-network inference step.
#
# Usage:
#   python rnnoise_demo.py --model rnnoise.onnx <noisy.pcm> <denoised.pcm>
#
# Audio format: raw 16-bit signed PCM, mono, 16 kHz (same as the C demo).
#
# To obtain the ONNX model run:
#   python torch/rnnoise/export_onnx.py <checkpoint.pth> rnnoise.onnx
# ---------------------------------------------------------------------------

import argparse
import struct
import sys

import numpy as np

# ---------------------------------------------------------------------------
# Constants (must match src/denoise.h)
# ---------------------------------------------------------------------------
FRAME_SIZE       = 480
WINDOW_SIZE      = 2 * FRAME_SIZE       # 960
FREQ_SIZE        = FRAME_SIZE + 1       # 481
NB_BANDS         = 32
NB_FEATURES      = 2 * NB_BANDS + 1    # 65

PITCH_MIN_PERIOD = 60
PITCH_MAX_PERIOD = 768
PITCH_FRAME_SIZE = 960
PITCH_BUF_SIZE   = PITCH_MAX_PERIOD + PITCH_FRAME_SIZE  # 1728

# ERB band boundaries (from src/denoise.c, eband20ms[NB_BANDS+2])
EBAND20MS = np.array([
    0,   2,   4,   6,   8,  10,  12,  15,  18,  21,  24,
   28,  32,  36,  41,  47,  53,  60,  68,  77,  87,  98,
  110, 124, 140, 157, 176, 198, 223, 251, 282, 317, 356, 400
], dtype=np.int32)

# ---------------------------------------------------------------------------
# Half-window (src/dump_rnnoise_tables.c):
#   half_window[i] = sin(pi/2 * sin^2(pi/2 * (i+0.5)/FRAME_SIZE))
# ---------------------------------------------------------------------------
_i = np.arange(FRAME_SIZE)
_s = np.sin(0.5 * np.pi * (_i + 0.5) / FRAME_SIZE)
HALF_WINDOW = np.sin(0.5 * np.pi * _s * _s).astype(np.float32)

# ---------------------------------------------------------------------------
# DCT table (src/dump_rnnoise_tables.c):
#   dct_table[i*NB_BANDS + j] = cos((i+0.5)*j*pi/NB_BANDS)
#   with j==0 column multiplied by sqrt(0.5)
# ---------------------------------------------------------------------------
_ii = np.arange(NB_BANDS)[:, None]
_jj = np.arange(NB_BANDS)[None, :]
DCT_TABLE = np.cos((_ii + 0.5) * _jj * np.pi / NB_BANDS).astype(np.float32)
DCT_TABLE[:, 0] *= np.sqrt(0.5)


# ---------------------------------------------------------------------------
# DSP helpers
# ---------------------------------------------------------------------------

def biquad(y, mem, x, b, a):
    """Direct-form II transposed biquad IIR filter (in-place).

    Equivalent to rnn_biquad() in src/denoise.c.
    mem : float[2] state array (modified in place)
    b   : numerator  [b0, b1]
    a   : denominator [a0, a1]   (both with sign conventions from the C code)
    """
    for i in range(len(x)):
        xi = x[i]
        yi = xi + mem[0]
        mem[0] = mem[1] + b[0] * xi - a[0] * yi
        mem[1] =          b[1] * xi - a[1] * yi
        y[i] = yi


def apply_window(x):
    """Apply the analysis/synthesis window to a WINDOW_SIZE buffer."""
    x[:FRAME_SIZE]  *= HALF_WINDOW
    x[FRAME_SIZE:]  *= HALF_WINDOW[::-1]


def forward_transform(x_windowed):
    """Windowed STFT → complex spectrum of length FREQ_SIZE."""
    X = np.fft.rfft(x_windowed)
    return X.astype(np.complex64)


def inverse_transform(X):
    """IFFT of a FREQ_SIZE complex spectrum → WINDOW_SIZE real signal."""
    return np.fft.irfft(X, n=WINDOW_SIZE).astype(np.float32)


def compute_band_energy(X):
    """Compute per-ERB-band energy from complex spectrum X (FREQ_SIZE,).

    Equivalent to compute_band_energy() in src/denoise.c.
    """
    bandE = np.zeros(NB_BANDS, dtype=np.float32)
    mag2  = X.real**2 + X.imag**2   # |X[k]|^2
    s     = np.zeros(NB_BANDS + 2, dtype=np.float32)
    for i in range(NB_BANDS + 1):
        lo = EBAND20MS[i]
        hi = EBAND20MS[i + 1]
        bs = hi - lo
        for j in range(bs):
            frac = j / bs
            v = mag2[lo + j]
            s[i]     += (1.0 - frac) * v
            s[i + 1] += frac * v
    s[1]       = (s[0] + s[1]) * (2.0 / 3.0)
    s[NB_BANDS] = (s[NB_BANDS] + s[NB_BANDS + 1]) * (2.0 / 3.0)
    bandE[:] = s[1:NB_BANDS + 1]
    return bandE


def compute_band_corr(X, P):
    """Compute per-ERB-band cross-correlation between X and P.

    Equivalent to compute_band_corr() in src/denoise.c.
    """
    s = np.zeros(NB_BANDS + 2, dtype=np.float32)
    for i in range(NB_BANDS + 1):
        lo = EBAND20MS[i]
        hi = EBAND20MS[i + 1]
        bs = hi - lo
        for j in range(bs):
            frac = j / bs
            v = X[lo + j].real * P[lo + j].real + X[lo + j].imag * P[lo + j].imag
            s[i]     += (1.0 - frac) * v
            s[i + 1] += frac * v
    s[1]       = (s[0] + s[1]) * (2.0 / 3.0)
    s[NB_BANDS] = (s[NB_BANDS] + s[NB_BANDS + 1]) * (2.0 / 3.0)
    return s[1:NB_BANDS + 1].copy()


def interp_band_gain(g):
    """Interpolate NB_BANDS gains to FREQ_SIZE bins.

    Equivalent to interp_band_gain() in src/denoise.c.
    """
    gf = np.zeros(FREQ_SIZE, dtype=np.float32)
    for i in range(1, NB_BANDS):
        lo = EBAND20MS[i]
        hi = EBAND20MS[i + 1]
        bs = hi - lo
        for j in range(bs):
            frac = j / bs
            gf[lo + j] = (1.0 - frac) * g[i - 1] + frac * g[i]
    gf[:EBAND20MS[1]]       = g[0]
    gf[EBAND20MS[NB_BANDS]:EBAND20MS[NB_BANDS + 1]] = g[NB_BANDS - 1]
    return gf


def dct(x):
    """Type-II DCT normalised to match rnnoise (uses DCT_TABLE).

    Equivalent to dct() in src/denoise.c.
    out[i] = sqrt(2/22) * sum_j(x[j] * dct_table[j*NB_BANDS + i])
    """
    return (DCT_TABLE.T @ x).astype(np.float32) * np.sqrt(2.0 / 22.0)


# ---------------------------------------------------------------------------
# LPC / pitch analysis helpers
# ---------------------------------------------------------------------------

def _lpc_from_autocorr(ac, order):
    """Levinson-Durbin LPC from autocorrelation.

    Equivalent to rnn_lpc() in src/celt_lpc.c (float path).
    """
    lpc   = np.zeros(order, dtype=np.float64)
    error = float(ac[0])
    if error == 0.0:
        return lpc.astype(np.float32)
    for i in range(order):
        rr = np.dot(lpc[:i], ac[1:i + 1][::-1]) + ac[i + 1]
        r  = -rr / error
        lpc[i] = r
        for j in range((i + 1) >> 1):
            tmp1 = lpc[j]
            tmp2 = lpc[i - 1 - j]
            lpc[j]         = tmp1 + r * tmp2
            lpc[i - 1 - j] = tmp2 + r * tmp1
        error -= r * r * error
        if error < 1e-3 * ac[0]:
            break
    return lpc.astype(np.float32)


def _celt_fir5(x, num, mem):
    """5-tap FIR filter, state in mem[0..4].

    Equivalent to celt_fir5() in src/pitch.c (float path).
    Returns filtered signal and updated mem.
    """
    y = np.empty_like(x)
    m = list(mem)
    n0, n1, n2, n3, n4 = num
    for i in range(len(x)):
        xi    = x[i]
        s     = xi + m[0]*n0 + m[1]*n1 + m[2]*n2 + m[3]*n3 + m[4]*n4
        m[4]  = m[3]; m[3] = m[2]; m[2] = m[1]; m[1] = m[0]
        m[0]  = xi
        y[i]  = s
    return y, np.array(m, dtype=np.float32)


def pitch_downsample(x, length):
    """Downsample pitch buffer by 2 and apply LPC whitening.

    Equivalent to rnn_pitch_downsample() in src/pitch.c (float path).
    x      : float array of length `length`
    Returns: downsampled + whitened array of length length//2
    """
    N    = length >> 1
    x_lp = np.zeros(N, dtype=np.float32)
    for i in range(1, N):
        x_lp[i] = 0.5 * (0.5 * (x[2*i - 1] + x[2*i + 1]) + x[2*i])
    x_lp[0] = 0.5 * (0.5 * x[1] + x[0])

    # Autocorrelation (order 4)
    ac = np.zeros(5, dtype=np.float64)
    for k in range(5):
        ac[k] = float(np.dot(x_lp[:N - k], x_lp[k:N])) if k < N else 0.0
    ac[0] *= 1.0001          # noise floor
    for i in range(1, 5):   # lag windowing
        ac[i] -= ac[i] * (0.008 * i) ** 2

    lpc  = _lpc_from_autocorr(ac, 4)
    # Bandwidth expansion
    tmp  = 1.0
    for i in range(4):
        tmp     *= 0.9
        lpc[i]  *= tmp

    # Build 5-tap FIR coefficients (lpc2)
    c1 = 0.8
    lpc2    = np.zeros(5, dtype=np.float32)
    lpc2[0] = lpc[0] + 0.8
    lpc2[1] = lpc[1] + c1 * lpc[0]
    lpc2[2] = lpc[2] + c1 * lpc[1]
    lpc2[3] = lpc[3] + c1 * lpc[2]
    lpc2[4] =          c1 * lpc[3]

    mem     = np.zeros(5, dtype=np.float32)
    x_lp, _ = _celt_fir5(x_lp, lpc2, mem)
    return x_lp


def _find_best_pitch(xcorr, y, length, max_pitch):
    """Find two best pitch candidates from cross-correlation.

    Equivalent to find_best_pitch() in src/pitch.c (float path).
    """
    Syy        = 1.0
    best_num   = [-1.0, -1.0]
    best_den   = [0.0,   0.0]
    best_pitch = [0, 1]

    Syy = 1.0 + float(np.dot(y[:length], y[:length]))

    for i in range(max_pitch):
        if xcorr[i] > 0.0:
            xcorr16 = xcorr[i] * 1e-12
            num = xcorr16 * xcorr16
            if num * best_den[1] > best_num[1] * Syy:
                if num * best_den[0] > best_num[0] * Syy:
                    best_num[1]   = best_num[0]
                    best_den[1]   = best_den[0]
                    best_pitch[1] = best_pitch[0]
                    best_num[0]   = num
                    best_den[0]   = Syy
                    best_pitch[0] = i
                else:
                    best_num[1]   = num
                    best_den[1]   = Syy
                    best_pitch[1] = i
        i_end = i + length
        if i_end < len(y):
            Syy += y[i_end] ** 2 - y[i] ** 2
        Syy = max(1.0, Syy)
    return best_pitch


def pitch_search(x_lp, y, length, max_pitch):
    """Hierarchical pitch search.

    Equivalent to rnn_pitch_search() in src/pitch.c (float path).
    x_lp : half-rate signal (length//2 samples, frame to analyse)
    y    : half-rate signal (length//2 + max_pitch//2 samples, search range)
    Returns: half-rate offset at which the best pitch match is found in y;
             the caller converts this to a full-rate lag as
             ``PITCH_MAX_PERIOD - returned_value``.
    """
    lag    = length + max_pitch
    x_lp4  = x_lp[::2][:length >> 2]
    y_lp4  = y[::2][:lag >> 2]

    # Coarse search (4× decimation)
    xcorr4 = np.array([float(np.dot(x_lp4, y_lp4[i:i + len(x_lp4)]))
                        for i in range(max_pitch >> 2)], dtype=np.float64)
    best4  = _find_best_pitch(xcorr4, y_lp4, length >> 2, max_pitch >> 2)

    # Fine search (2× decimation)
    half_len  = length >> 1
    xcorr2    = np.zeros(max_pitch >> 1, dtype=np.float64)
    for i in range(max_pitch >> 1):
        if abs(i - 2*best4[0]) > 2 and abs(i - 2*best4[1]) > 2:
            continue
        xcorr2[i] = max(-1.0, float(np.dot(x_lp[:half_len], y[i:i + half_len])))

    best2 = _find_best_pitch(xcorr2, y, half_len, max_pitch >> 1)

    # Pseudo-interpolation
    bp = best2[0]
    if 0 < bp < (max_pitch >> 1) - 1:
        a = xcorr2[bp - 1]
        b = xcorr2[bp]
        c = xcorr2[bp + 1]
        if (c - a) > 0.7 * (b - a):
            offset = 1
        elif (a - c) > 0.7 * (b - c):
            offset = -1
        else:
            offset = 0
    else:
        offset = 0

    return 2 * best2[0] - offset


def remove_doubling(x, maxperiod, minperiod, N, T0, prev_period, prev_gain):
    """Remove pitch doubling errors.

    Equivalent to rnn_remove_doubling() in src/pitch.c (float path).
    x         : half-rate whitened signal (maxperiod + N samples)
    maxperiod : maximum period in half-rate samples
    minperiod : minimum period in half-rate samples
    N         : frame length in half-rate samples
    T0        : initial pitch estimate (half-rate samples)
    prev_period, prev_gain: previous pitch/gain
    Returns: (gain, T0) where T0 is the refined full-rate pitch period
    """
    second_check = [0, 0, 3, 2, 3, 2, 5, 2, 3, 2, 3, 2, 5, 2, 3, 2]

    minperiod0 = minperiod
    maxperiod  = maxperiod >> 1
    minperiod  = minperiod >> 1
    T0         = T0 >> 1
    prev_period = prev_period >> 1
    N          = N >> 1
    x_offset   = maxperiod   # x[x_offset] is the "current" position

    if T0 >= maxperiod:
        T0 = maxperiod - 1

    def inner(a, b):
        return float(np.dot(x[x_offset + a: x_offset + a + N],
                            x[x_offset + b: x_offset + b + N]))

    xx  = inner(0, 0)
    xy  = inner(0, -T0)
    yy_lookup = np.zeros(maxperiod + 1, dtype=np.float64)
    yy_lookup[0] = xx
    yy = xx
    for i in range(1, maxperiod + 1):
        yy = yy + x[x_offset - i] ** 2 - x[x_offset + N - i] ** 2
        yy_lookup[i] = max(0.0, yy)
    yy = yy_lookup[T0]

    def pitch_gain(xy_, xx_, yy_):
        return xy_ / np.sqrt(1.0 + xx_ * yy_)

    best_xy  = xy
    best_yy  = yy
    g        = pitch_gain(xy, xx, yy)
    g0       = g
    T        = T0

    for k in range(2, 16):
        T1 = (2 * T0 + k) // (2 * k)
        if T1 < minperiod:
            break
        if k == 2:
            T1b = T0 if (T1 + T0 > maxperiod) else T0 + T1
        else:
            T1b = (2 * second_check[k] * T0 + k) // (2 * k)
        xy1 = inner(0, -T1)
        xy2 = inner(0, -T1b)
        xy_avg = 0.5 * (xy1 + xy2)
        yy_avg = 0.5 * (yy_lookup[T1] + yy_lookup[T1b])
        g1 = pitch_gain(xy_avg, xx, yy_avg)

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
            best_xy = xy_avg
            best_yy = yy_avg
            T       = T1
            g0      = g1

    best_xy = max(0.0, best_xy)
    if best_yy <= best_xy:
        pg = 1.0
    else:
        pg = best_xy / best_yy

    xcorr = np.zeros(3, dtype=np.float64)
    for k in range(3):
        xcorr[k] = inner(0, -(T + k - 1))
    if (xcorr[2] - xcorr[0]) > 0.7 * (xcorr[1] - xcorr[0]):
        offset = 1
    elif (xcorr[0] - xcorr[2]) > 0.7 * (xcorr[1] - xcorr[2]):
        offset = -1
    else:
        offset = 0

    T0 = 2 * T + offset
    T0 = max(minperiod0, T0)
    return float(pg), int(T0)


# ---------------------------------------------------------------------------
# Frame-level processing
# ---------------------------------------------------------------------------

class DenoiseState:
    """Python equivalent of DenoiseState in src/denoise.c."""

    def __init__(self):
        self.analysis_mem   = np.zeros(FRAME_SIZE,      dtype=np.float32)
        self.synthesis_mem  = np.zeros(FRAME_SIZE,      dtype=np.float32)
        self.pitch_buf      = np.zeros(PITCH_BUF_SIZE,  dtype=np.float32)
        self.last_gain      = 0.0
        self.last_period    = 0
        self.mem_hp_x       = np.zeros(2,               dtype=np.float32)
        self.lastg          = np.zeros(NB_BANDS,        dtype=np.float32)
        self.delayed_X      = np.zeros(FREQ_SIZE,       dtype=np.complex64)
        self.delayed_P      = np.zeros(FREQ_SIZE,       dtype=np.complex64)
        self.delayed_Ex     = np.zeros(NB_BANDS,        dtype=np.float32)
        self.delayed_Ep     = np.zeros(NB_BANDS,        dtype=np.float32)
        self.delayed_Exp    = np.zeros(NB_BANDS,        dtype=np.float32)


def frame_analysis(st, x_in):
    """Windowed FFT analysis of one frame.

    Equivalent to rnn_frame_analysis() in src/denoise.c.
    Returns (X, Ex).
    """
    x = np.concatenate([st.analysis_mem, x_in])
    st.analysis_mem[:] = x_in
    apply_window(x)
    X  = forward_transform(x)
    Ex = compute_band_energy(X)
    return X, Ex


def compute_frame_features(st, x_in):
    """Compute the 65-dimensional feature vector for one frame.

    Equivalent to rnn_compute_frame_features() in src/denoise.c.
    Returns (X, P, Ex, Ep, Exp, features, silence).
    """
    X, Ex = frame_analysis(st, x_in)

    # Update pitch buffer
    st.pitch_buf[:-FRAME_SIZE] = st.pitch_buf[FRAME_SIZE:]
    st.pitch_buf[-FRAME_SIZE:] = x_in

    # Pitch analysis
    x_lp = pitch_downsample(st.pitch_buf, PITCH_BUF_SIZE)
    half_max = PITCH_MAX_PERIOD >> 1
    pitch_index = pitch_search(
        x_lp[half_max:half_max + (PITCH_FRAME_SIZE >> 1)],
        x_lp,
        PITCH_FRAME_SIZE,
        PITCH_MAX_PERIOD - 3 * PITCH_MIN_PERIOD,
    )
    pitch_index = PITCH_MAX_PERIOD - pitch_index

    gain, pitch_index = remove_doubling(
        x_lp,
        PITCH_MAX_PERIOD,
        PITCH_MIN_PERIOD,
        PITCH_FRAME_SIZE,
        pitch_index,
        st.last_period,
        st.last_gain,
    )
    st.last_period = pitch_index
    st.last_gain   = gain

    # Pitch STFT
    p_start = PITCH_BUF_SIZE - WINDOW_SIZE - pitch_index
    p       = st.pitch_buf[p_start: p_start + WINDOW_SIZE].copy()
    apply_window(p)
    P   = forward_transform(p)
    Ep  = compute_band_energy(P)
    Exp = compute_band_corr(X, P)

    for i in range(NB_BANDS):
        Exp[i] /= np.sqrt(0.001 + Ex[i] * Ep[i])

    features = np.zeros(NB_FEATURES, dtype=np.float32)
    features[NB_BANDS:2*NB_BANDS] = dct(Exp)
    features[2*NB_BANDS]          = 0.01 * (pitch_index - 300)

    Ly      = np.log10(1e-2 + Ex)
    logMax  = -2.0
    follow  = -2.0
    E       = 0.0
    for i in range(NB_BANDS):
        Ly[i]  = max(logMax - 7.0, max(follow - 1.5, float(Ly[i])))
        logMax = max(logMax, float(Ly[i]))
        follow = max(follow - 1.5, float(Ly[i]))
        E     += float(Ex[i])

    if E < 0.04:
        features[:] = 0.0
        return X, P, Ex, Ep, Exp, features, True  # silence

    features[:NB_BANDS] = dct(Ly.astype(np.float32))
    features[0] -= 12.0
    features[1] -= 4.0
    return X, P, Ex, Ep, Exp, features, False


def pitch_filter(X, P, Ex, Ep, Exp, g):
    """Apply pitch-coherence filter to spectrum X.

    Equivalent to rnn_pitch_filter() in src/denoise.c.
    Modifies X in place.
    """
    r = np.zeros(NB_BANDS, dtype=np.float32)
    for i in range(NB_BANDS):
        if Exp[i] > g[i]:
            r[i] = 1.0
        else:
            r[i] = (Exp[i]**2 * (1.0 - g[i]**2) /
                    (0.001 + g[i]**2 * (1.0 - Exp[i]**2)))
            r[i] = np.sqrt(min(1.0, max(0.0, r[i])))
        r[i] *= np.sqrt(Ex[i] / (1e-8 + Ep[i]))

    rf = interp_band_gain(r)
    X += rf * P

    new_E = compute_band_energy(X)
    norm  = np.zeros(NB_BANDS, dtype=np.float32)
    for i in range(NB_BANDS):
        norm[i] = np.sqrt(Ex[i] / (1e-8 + new_E[i]))
    normf = interp_band_gain(norm)
    X    *= normf


def frame_synthesis(st, y):
    """Overlap-add synthesis.

    Equivalent to frame_synthesis() in src/denoise.c.
    Returns synthesised frame.
    """
    x = inverse_transform(y)
    apply_window(x)
    out = x[:FRAME_SIZE] + st.synthesis_mem
    st.synthesis_mem[:] = x[FRAME_SIZE:]
    return out


def process_frame(st, session, in_frame, onnx_state):
    """Process one FRAME_SIZE audio frame through the full pipeline.

    Equivalent to rnnoise_process_frame() in src/denoise.c.
    Returns (out_frame, vad_prob, updated_onnx_state).
    """
    # High-pass filter  (b_hp = [-2, 1], a_hp = [-1.99599, 0.99600])
    a_hp = np.array([-1.99599, 0.99600], dtype=np.float32)
    b_hp = np.array([-2.0,      1.0],    dtype=np.float32)
    x    = np.empty(FRAME_SIZE, dtype=np.float32)
    biquad(x, st.mem_hp_x, in_frame, b_hp, a_hp)

    X, P, Ex, Ep, Exp, features, silence = compute_frame_features(st, x)

    g        = np.zeros(NB_BANDS, dtype=np.float32)
    vad_prob = 0.0

    if not silence:
        # ONNX inference
        feat_in = features[None, None, :].astype(np.float32)   # (1,1,65)
        inputs  = {'features': feat_in, **onnx_state}
        outputs = session.run(None, inputs)
        gain_out, vad_out = outputs[0], outputs[1]
        g        = gain_out[0, 0, :]
        vad_prob = float(vad_out[0, 0, 0])

        # Update ONNX state
        onnx_state['conv1_buf'] = outputs[2]
        onnx_state['conv2_buf'] = outputs[3]
        onnx_state['gru1_h']    = outputs[4]
        onnx_state['gru2_h']    = outputs[5]
        onnx_state['gru3_h']    = outputs[6]

        # Apply pitch filter to delayed frame
        pitch_filter(st.delayed_X, st.delayed_P,
                     st.delayed_Ex, st.delayed_Ep, st.delayed_Exp, g)

        # Gain smoothing
        alpha = 0.6
        for i in range(NB_BANDS):
            g[i]         = max(g[i], alpha * st.lastg[i])
            st.lastg[i]  = min(1.0, g[i] * (st.delayed_Ex[i] + 1e-3)
                                         / (Ex[i] + 1e-3))

        gf = interp_band_gain(g)
        st.delayed_X *= gf

    # Overlap-add synthesis from delayed frame
    out = frame_synthesis(st, st.delayed_X)

    # Update delayed buffers
    st.delayed_X[:] = X
    st.delayed_P[:] = P
    st.delayed_Ex[:] = Ex
    st.delayed_Ep[:] = Ep
    st.delayed_Exp[:] = Exp

    return out, vad_prob, onnx_state


# ---------------------------------------------------------------------------
# ONNX session helpers
# ---------------------------------------------------------------------------

def create_session(model_path):
    """Create an ONNX Runtime inference session."""
    try:
        import onnxruntime as ort
    except ImportError:
        sys.exit("onnxruntime is required.  Install it with:  pip install onnxruntime")
    sess = ort.InferenceSession(model_path,
                                providers=['CPUExecutionProvider'])
    return sess


def _get_shape(session, name):
    for inp in session.get_inputs():
        if inp.name == name:
            return inp.shape
    return None


def init_onnx_state(session):
    """Allocate zero-initialised state tensors from model metadata."""
    state = {}
    for inp in session.get_inputs():
        if inp.name == 'features':
            continue
        shape = [d if isinstance(d, int) else 1 for d in inp.shape]
        state[inp.name] = np.zeros(shape, dtype=np.float32)
    return state


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='RNNoise ONNX inference demo  (raw PCM 16-bit, 16 kHz, mono)')
    parser.add_argument('input',  type=str,
                        help='input noisy PCM file')
    parser.add_argument('output', type=str,
                        help='output denoised PCM file')
    parser.add_argument('--model', type=str, default='rnnoise.onnx',
                        help='path to ONNX model file (default: rnnoise.onnx)')
    args = parser.parse_args()

    session    = create_session(args.model)
    onnx_state = init_onnx_state(session)
    st         = DenoiseState()

    first = True
    n_frames = 0

    with open(args.input, 'rb') as f_in, open(args.output, 'wb') as f_out:
        while True:
            raw = f_in.read(FRAME_SIZE * 2)
            if len(raw) < FRAME_SIZE * 2:
                break

            tmp      = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
            out, _, onnx_state = process_frame(st, session, tmp, onnx_state)

            if not first:
                out_s16 = np.clip(out, -32768, 32767).astype(np.int16)
                f_out.write(out_s16.tobytes())
            first = False
            n_frames += 1

    print(f"Processed {n_frames} frames "
          f"({n_frames * FRAME_SIZE / 16000.0:.2f} s)", file=sys.stderr)


if __name__ == '__main__':
    main()
