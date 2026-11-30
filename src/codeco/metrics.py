"""Metrics comparing reference and reconstructed audio.

Two families live here: the frozen acoustic-index implementation and the
signal reconstruction metrics (SNR and log-Mel similarity).
"""

from __future__ import annotations

import librosa
import numpy as np
from scipy.signal.windows import hann
from skimage.metrics import structural_similarity

from codeco.protocol import PROTOCOL


# ---------------------------------------------------------------------------
# Signal protocol (shared by both families).
# ---------------------------------------------------------------------------
SR = PROTOCOL.sample_rate_hz

# ---------------------------------------------------------------------------
# Acoustic indices v1 -- FROZEN.
#
# These values, together with the frequency bands and thresholds written
# inside the index functions below, define acoustic-indices-v1. Any change
# alters every index and breaks comparability with earlier results and with
# the literature implementation they reproduce. ACOUSTIC_INDICES_VERSION enters
# the FFmpeg and EnCodec run fingerprints, so a deliberate change must bump it;
# otherwise cached checkpoints computed with the old values would be reused.
# ---------------------------------------------------------------------------
ACOUSTIC_INDICES_VERSION = "1.1.0"
INDEX_N_FFT = 1024
INDEX_HOP = 512
INDEX_EPS = 1e-12

# ---------------------------------------------------------------------------
# Log-Mel reconstruction metrics -- FROZEN.
#
# These values define mel_mae_db, mel_rmse_db, mel_ssim and mel_cosine. They do
# NOT enter any run fingerprint: changing them would silently reuse cached
# FFmpeg/EnCodec results computed with the old values. A deliberate change must
# bump IMPLEMENTATION_VERSION in codeco.ffmpeg and codeco.encodec.
# ---------------------------------------------------------------------------
MEL_N_FFT = 2048
MEL_HOP_LENGTH = 512
N_MELS = 128
FMIN = 0
FMAX = SR // 2
MEL_DB_FLOOR = -100.0


# ---------------------------------------------------------------------------
# Acoustic indices v1.
# ---------------------------------------------------------------------------
def _frames(x: np.ndarray, frame_length: int = INDEX_N_FFT, hop: int = INDEX_HOP) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if len(x) < frame_length:
        return np.empty((0, frame_length), dtype=np.float64)
    view = np.lib.stride_tricks.sliding_window_view(x, frame_length)
    return view[::hop]


def _spectrum(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    frames = _frames(x)
    window = hann(INDEX_N_FFT, sym=False)
    raw = np.fft.rfft(frames * window, axis=1)
    magnitude = np.abs(raw)
    amplitude = magnitude * (2.0 / window.sum())
    amplitude[:, 0] *= 0.5
    amplitude[:, -1] *= 0.5
    amplitude_dbfs = 20.0 * np.log10(np.maximum(amplitude, INDEX_EPS))
    power = magnitude**2
    freqs = np.fft.rfftfreq(INDEX_N_FFT, 1.0 / SR)
    return freqs, magnitude.T, amplitude_dbfs.T, power.T


def _entropy(values: np.ndarray) -> float:
    values = np.maximum(np.asarray(values, dtype=np.float64), 0.0)
    total = values.sum()
    if total <= 0 or len(values) <= 1:
        return 0.0
    probabilities = values / total
    positive = probabilities[probabilities > 0]
    # The zero bins contribute exactly zero to Shannon entropy but remain part
    # of the fixed support used for normalization.  Normalizing by the number
    # of non-zero bins made ADI/Hf depend spuriously on codec-created zeros.
    return float(-np.sum(positive * np.log(positive)) / np.log(len(probabilities)))


def _gini(values: np.ndarray) -> float:
    values = np.sort(np.maximum(np.asarray(values, dtype=np.float64), 0.0))
    if values.size == 0 or values.sum() == 0:
        return 0.0
    count = len(values)
    return float(
        2 * np.sum((np.arange(count) + 1) * values) / (count * values.sum())
        - (count + 1) / count
    )


def _band(freqs: np.ndarray, low: float, high: float) -> np.ndarray:
    return (freqs >= low) & (freqs < high)


def _aci(x: np.ndarray) -> float:
    values = []
    for start in range(0, len(x), SR):
        block = x[start : start + SR]
        if len(block) != SR:
            continue
        freqs, magnitude, _, _ = _spectrum(block)
        selected = magnitude[_band(freqs, 500, 24_000)]
        numerator = np.abs(np.diff(selected, axis=1)).sum(axis=1)
        denominator = selected.sum(axis=1)
        values.append(float(np.sum(numerator / np.maximum(denominator, INDEX_EPS))))
    return float(np.mean(values)) if values else 0.0


def _occupancies(freqs: np.ndarray, amplitude_dbfs: np.ndarray) -> np.ndarray:
    occupancies = []
    for low in range(0, 24_000, 1000):
        values = amplitude_dbfs[_band(freqs, low, low + 1000)]
        occupancies.append(float(np.mean(values > -50.0)) if values.size else 0.0)
    return np.asarray(occupancies)


def _bio(freqs: np.ndarray, amplitude_dbfs: np.ndarray, low: float, high: float) -> float:
    mask = _band(freqs, low, high)
    mean_amplitude = np.mean(10.0 ** (amplitude_dbfs[mask] / 20.0), axis=1)
    mean_db = 20.0 * np.log10(np.maximum(mean_amplitude, INDEX_EPS))
    above_baseline = mean_db - mean_db.min()
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(above_baseline, freqs[mask] / 1000.0))
    return float(np.trapz(above_baseline, freqs[mask] / 1000.0))


def _ndsi(freqs: np.ndarray, power: np.ndarray, bio_high: float) -> float:
    mean_power = power.mean(axis=1)
    anthropophony = mean_power[_band(freqs, 1000, 2000)].sum()
    biophony = mean_power[_band(freqs, 2000, bio_high)].sum()
    denominator = biophony + anthropophony
    return float((biophony - anthropophony) / denominator) if denominator > 0 else 0.0


def acoustic_indices_v1(x: np.ndarray) -> dict[str, float]:
    """Calculate the version-1 indices for one exact four-second clip."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if len(x) != 4 * SR:
        raise ValueError(
            f"acoustic-indices-v1 expects exactly {4 * SR} samples; received {len(x)}"
        )
    freqs, _, amplitude_dbfs, power = _spectrum(x)
    occupancies = _occupancies(freqs, amplitude_dbfs)
    rms_frames = np.sqrt(np.mean(_frames(x) ** 2, axis=1))
    temporal_entropy = _entropy(rms_frames)
    spectral_mask = _band(freqs, 500, 24_000)
    spectral_entropy = _entropy(power[spectral_mask].mean(axis=1))
    return {
        "idx_ACI": _aci(x),
        "idx_ADI": _entropy(occupancies),
        "idx_AEI": _gini(occupancies),
        "idx_Ht": temporal_entropy,
        "idx_Hf": spectral_entropy,
        "idx_H": temporal_entropy * spectral_entropy,
        "idx_BIO_2_24": _bio(freqs, amplitude_dbfs, 2000, 24_000),
        "idx_BIO_2_8": _bio(freqs, amplitude_dbfs, 2000, 8000),
        "idx_NDSI_CLASSIC": _ndsi(freqs, power, 11_000),
        "idx_NDSI_EXTENDED": _ndsi(freqs, power, 24_000),
    }


# ---------------------------------------------------------------------------
# Signal reconstruction metrics.
# ---------------------------------------------------------------------------
def mel_db(x: np.ndarray) -> np.ndarray:
    spectrum = librosa.feature.melspectrogram(
        y=x,
        sr=SR,
        n_fft=MEL_N_FFT,
        hop_length=MEL_HOP_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=2.0,
    )
    return np.maximum(
        librosa.power_to_db(spectrum, ref=1.0, top_db=None),
        MEL_DB_FLOOR,
    )


def mel_similarity(reference: np.ndarray, decoded: np.ndarray) -> dict[str, float]:
    reference_mel = mel_db(reference)
    decoded_mel = mel_db(decoded)
    data_range = -MEL_DB_FLOOR
    reference_vector = (reference_mel - MEL_DB_FLOOR).ravel()
    decoded_vector = (decoded_mel - MEL_DB_FLOOR).ravel()
    return {
        "mel_mae_db": float(np.mean(np.abs(reference_mel - decoded_mel))),
        "mel_rmse_db": float(np.sqrt(np.mean((reference_mel - decoded_mel) ** 2))),
        "mel_ssim": float(
            structural_similarity(reference_mel, decoded_mel, data_range=data_range)
        ),
        "mel_cosine": float(
            reference_vector @ decoded_vector
            / (np.linalg.norm(reference_vector) * np.linalg.norm(decoded_vector) + 1e-12)
        ),
    }


def snr_db(reference: np.ndarray, decoded: np.ndarray) -> float:
    error = np.sum((reference - decoded) ** 2)
    return float(
        10
        * np.log10(
            (np.sum(reference**2) + 1e-20)
            / (error + 1e-20)
        )
    )


def reconstruction_metrics(reference: np.ndarray, decoded: np.ndarray) -> dict[str, float]:
    return {
        "snr_db": snr_db(reference, decoded),
        **mel_similarity(reference, decoded),
        **acoustic_indices_v1(decoded),
    }
