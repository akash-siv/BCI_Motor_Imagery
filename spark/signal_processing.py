"""
signal_processing.py
--------------------
All EEG signal processing as Spark pandas_udfs.

Each UDF receives a pandas Series where every element is one epoch's
eeg_data: a list of 64 lists of 1000 floats → shape (64, 1000) when
converted to numpy.

Why pandas_udf and not a regular udf?
  - Regular udf: processes one row at a time in pure Python → slow.
  - pandas_udf: Spark batches rows into a pandas Series, ships the
    whole Series to the executor, your function runs on the batch
    using numpy/scipy → 10-100x faster.

One executor handles one Kafka partition (one headset). The UDF runs
on whatever rows Spark batches together within that partition.
"""

import numpy as np
import pandas as pd
from scipy import signal as scipy_signal
from scipy.signal import welch

from pyspark.sql.functions import pandas_udf
from pyspark.sql.types import ArrayType, DoubleType, StringType, MapType


# ── Return type shared by all filter UDFs ─────────────────────────────────────
# Each returns ArrayType(ArrayType(DoubleType())) = list[list[float]]
# representing the filtered (64, 1000) epoch
_SIGNAL_RETURN_TYPE = ArrayType(ArrayType(DoubleType()))


# ─────────────────────────────────────────────────────────────────────────────
# HELPER — used inside every UDF
# ─────────────────────────────────────────────────────────────────────────────

def _to_numpy(epoch_list) -> np.ndarray:
    """Convert a list-of-lists epoch to a float64 numpy array (64, n_samples)."""
    return np.array(epoch_list, dtype=np.float64)


def _to_list(epoch_array: np.ndarray):
    """Convert numpy (64, n_samples) back to list-of-lists for Spark."""
    return [row.tolist() for row in epoch_array]


# ─────────────────────────────────────────────────────────────────────────────
# 1. BANDPASS FILTER  (8–30 Hz  — isolates mu and beta rhythms)
# ─────────────────────────────────────────────────────────────────────────────

@pandas_udf(_SIGNAL_RETURN_TYPE)
def bandpass_filter_udf(epochs: pd.Series) -> pd.Series:
    """
    Butterworth bandpass filter: 8–30 Hz.
    Preserves mu (8–13 Hz) and beta (13–30 Hz) — the motor imagery bands.
    Uses filtfilt (zero-phase) so the filtered signal has no phase delay.
    """
    fs       = 250
    lowcut   = 8.0
    highcut  = 30.0
    order    = 5

    b, a = scipy_signal.butter(
        order,
        [lowcut / (fs / 2), highcut / (fs / 2)],
        btype="band"
    )

    results = []
    for epoch_list in epochs:
        epoch = _to_numpy(epoch_list)                    # (64, 1000)
        filtered = scipy_signal.filtfilt(b, a, epoch, axis=1)
        results.append(_to_list(filtered))

    return pd.Series(results)


# ─────────────────────────────────────────────────────────────────────────────
# 2. LOWPASS FILTER  (< 50 Hz — removes high-frequency muscle artifact)
# ─────────────────────────────────────────────────────────────────────────────

@pandas_udf(_SIGNAL_RETURN_TYPE)
def lowpass_filter_udf(epochs: pd.Series) -> pd.Series:
    """
    Butterworth lowpass filter: cutoff 50 Hz.
    Removes EMG (muscle) artifact which lives above 50 Hz.
    """
    fs      = 250
    cutoff  = 50.0
    order   = 5

    b, a = scipy_signal.butter(
        order,
        cutoff / (fs / 2),
        btype="low"
    )

    results = []
    for epoch_list in epochs:
        epoch    = _to_numpy(epoch_list)
        filtered = scipy_signal.filtfilt(b, a, epoch, axis=1)
        results.append(_to_list(filtered))

    return pd.Series(results)


# ─────────────────────────────────────────────────────────────────────────────
# 3. HIGHPASS FILTER  (> 1 Hz — removes DC drift and slow baseline wander)
# ─────────────────────────────────────────────────────────────────────────────

@pandas_udf(_SIGNAL_RETURN_TYPE)
def highpass_filter_udf(epochs: pd.Series) -> pd.Series:
    """
    Butterworth highpass filter: cutoff 1 Hz.
    Removes DC offset and slow drift (movement artifact, sweat).
    """
    fs     = 250
    cutoff = 1.0
    order  = 5

    b, a = scipy_signal.butter(
        order,
        cutoff / (fs / 2),
        btype="high"
    )

    results = []
    for epoch_list in epochs:
        epoch    = _to_numpy(epoch_list)
        filtered = scipy_signal.filtfilt(b, a, epoch, axis=1)
        results.append(_to_list(filtered))

    return pd.Series(results)


# ─────────────────────────────────────────────────────────────────────────────
# 4. NOTCH FILTER  (50 Hz — removes power line interference)
# ─────────────────────────────────────────────────────────────────────────────

@pandas_udf(_SIGNAL_RETURN_TYPE)
def notch_filter_udf(epochs: pd.Series) -> pd.Series:
    """
    IIR notch filter at 50 Hz (EU power line frequency).
    Change to 60 Hz if your hardware is in North America.
    Q factor controls notch width: higher Q = narrower notch.
    """
    fs           = 250
    notch_freq   = 50.0    # Hz — change to 60.0 for North America
    quality_factor = 30.0  # dimensionless — controls notch bandwidth

    b, a = scipy_signal.iirnotch(
        notch_freq / (fs / 2),
        quality_factor
    )

    results = []
    for epoch_list in epochs:
        epoch    = _to_numpy(epoch_list)
        filtered = scipy_signal.filtfilt(b, a, epoch, axis=1)
        results.append(_to_list(filtered))

    return pd.Series(results)


# ─────────────────────────────────────────────────────────────────────────────
# 5. POWER SPECTRAL DENSITY  (Welch method)
# ─────────────────────────────────────────────────────────────────────────────
# PSD returns two arrays per epoch: frequencies and power per channel.
# We return only the power array here (64 × n_freqs).
# The frequency axis is fixed for a given fs and nperseg — computed once below.

_PSD_FS      = 250
_PSD_NPERSEG = 256   # FFT window length — controls frequency resolution
                     # Resolution = fs / nperseg = 250/256 ≈ 0.98 Hz per bin
_PSD_FREQS, _ = welch(np.zeros(_PSD_NPERSEG), fs=_PSD_FS, nperseg=_PSD_NPERSEG)


@pandas_udf(_SIGNAL_RETURN_TYPE)
def psd_udf(epochs: pd.Series) -> pd.Series:
    """
    Power Spectral Density via Welch's method.
    Returns power array: shape (64, n_freqs) where n_freqs = nperseg//2 + 1 = 129.
    Frequency axis is fixed: 0, 0.98, 1.95, ..., 125 Hz.
    Use psd_freqs_udf() to get the matching frequency labels.

    Welch averages multiple overlapping FFT windows — more stable than
    a single FFT on the whole 4-second epoch.
    """
    results = []
    for epoch_list in epochs:
        epoch = _to_numpy(epoch_list)    # (64, 1000)
        powers = []
        for ch_signal in epoch:          # iterate channels
            _, pwr = welch(ch_signal, fs=_PSD_FS, nperseg=_PSD_NPERSEG)
            powers.append(pwr.tolist())
        results.append(powers)           # (64, 129)

    return pd.Series(results)


@pandas_udf(ArrayType(DoubleType()))
def psd_freqs_udf(epochs: pd.Series) -> pd.Series:
    """
    Returns the PSD frequency axis — same for every epoch.
    Store this once in your Silver table alongside psd_power.
    """
    freq_list = _PSD_FREQS.tolist()
    return pd.Series([freq_list] * len(epochs))


# ─────────────────────────────────────────────────────────────────────────────
# 6. BAND POWER  (one scalar per band per channel)
# ─────────────────────────────────────────────────────────────────────────────
# Returns a map: {"delta": [64 values], "alpha": [64 values], ...}
# This is the most compact feature representation — useful for quick
# downstream ML and dashboarding without unpacking the full PSD.

_BANDS = {
    "delta": (1.0,   4.0),
    "theta": (4.0,   8.0),
    "alpha": (8.0,  13.0),
    "mu":    (8.0,  13.0),   # mu = alpha over motor cortex, same freq range
    "beta":  (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

_BAND_POWER_RETURN_TYPE = MapType(StringType(), ArrayType(DoubleType()))


@pandas_udf(_BAND_POWER_RETURN_TYPE)
def band_power_udf(epochs: pd.Series) -> pd.Series:
    """
    Computes mean band power per channel for each frequency band.
    Uses the PSD from Welch — integrates power within each band's
    frequency limits using the trapezoidal rule (np.trapz).

    Returns map: {band_name: [power_ch0, power_ch1, ..., power_ch63]}
    """
    results = []

    for epoch_list in epochs:
        epoch = _to_numpy(epoch_list)    # (64, 1000)
        band_map = {}

        for band_name, (low, high) in _BANDS.items():
            channel_powers = []

            for ch_signal in epoch:
                freqs, pwr = welch(ch_signal, fs=_PSD_FS, nperseg=_PSD_NPERSEG)

                # Find frequency indices within this band
                idx = np.logical_and(freqs >= low, freqs <= high)

                # Integrate power over band using trapezoidal rule
                band_pwr = float(np.trapz(pwr[idx], freqs[idx]))
                channel_powers.append(round(band_pwr, 6))

            band_map[band_name] = channel_powers

        results.append(band_map)

    return pd.Series(results)