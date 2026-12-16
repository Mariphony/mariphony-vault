"""Hybrid Millidecade Spectra (HMD) converter for calibrated ocean audio.

Computes ISO 18405:2017 power spectral density in ``dB re 1 uPa^2/Hz``
aggregated onto NOAA SoundCoop / MBARI ADEON Hybrid Millidecade frequency
bands (1 Hz linear resolution <= 435 Hz, logarithmic millidecade bands above).
"""

from __future__ import annotations

import csv
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import zarr
from mariphony_spec.schemas.hmd import (
    HMD_DEFAULT_CROSSOVER_HZ,
    HybridMillidecadeSpectrum,
    generate_hmd_bands,
)
from mariphony_spec.standards.iso18405 import ISO18405Quantity
from numpy.typing import NDArray
from scipy import signal

from mariphony_vault.ingest.pipeline import (
    _create_array,
    _open_group_for_write,
    _zarr_array,
    _zarr_group,
)

_REF_PA2 = 1e-12  # ISO 18405:2017 reference pressure squared (1 uPa^2 in Pa^2)


def compute_hmd_spectrum(
    samples_pa: NDArray[np.floating[Any]],
    sample_rate_hz: float,
    *,
    recording_id: str,
    product_id: str,
    start_time_utc: datetime,
    averaging_window_s: float = 60.0,
    f_min_hz: float = 1.0,
    f_max_hz: float | None = None,
    crossover_hz: float = HMD_DEFAULT_CROSSOVER_HZ,
) -> HybridMillidecadeSpectrum:
    """Compute a calibrated Hybrid Millidecade Spectrum from 1D pressure samples.

    Parameters
    ----------
    samples_pa : NDArray[np.floating]
        Calibrated 1D acoustic pressure time series in pascals (Pa).
    sample_rate_hz : float
        Sampling rate in hertz (must be >= 4.0 Hz).
    recording_id : str
        Source recording identifier.
    product_id : str
        Unique HMD product identifier.
    start_time_utc : datetime
        Timezone-aware UTC start timestamp of ``samples_pa``.
    averaging_window_s : float, optional
        Temporal averaging window in seconds (default 60.0 s).
    f_min_hz : float, optional
        Minimum center frequency in hertz (default 1.0 Hz).
    f_max_hz : float, optional
        Maximum center frequency in hertz (defaults to Nyquist ``fs / 2``).
    crossover_hz : float, optional
        Crossover between 1 Hz bins and millidecade bands (default 435.0 Hz).

    Returns
    -------
    HybridMillidecadeSpectrum
        Validated ``mariphony-spec`` HMD spectrum in ``dB re 1 uPa^2/Hz``.
    """
    arr = np.asarray(samples_pa, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("samples_pa must be a non-empty 1D array")
    if sample_rate_hz < 4.0:
        raise ValueError("sample_rate_hz must be >= 4.0 Hz")
    if averaging_window_s <= 0.0:
        raise ValueError("averaging_window_s must be strictly positive")

    nyquist = 0.5 * sample_rate_hz
    upper_hz = nyquist if f_max_hz is None else min(f_max_hz, nyquist)
    bands = generate_hmd_bands(f_min_hz=f_min_hz, f_max_hz=upper_hz, crossover_hz=crossover_hz)

    win_samples = max(round(averaging_window_s * sample_rate_hz), 1)
    n_blocks = max(1, math.ceil(arr.size / win_samples))
    nperseg_target = max(16, round(sample_rate_hz))

    # Precompute band index masks against the Welch FFT frequency grid
    first_block = arr[: min(arr.size, win_samples)]
    nperseg = min(nperseg_target, first_block.size)
    freqs_fft, _ = signal.welch(
        first_block,
        fs=sample_rate_hz,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        scaling="density",
    )

    band_slices: list[NDArray[np.intp]] = []
    for band in bands:
        mask = (freqs_fft >= band.lower_hz) & (freqs_fft < band.upper_hz)
        indices = np.flatnonzero(mask)
        if indices.size == 0:
            nearest = int(np.argmin(np.abs(freqs_fft - band.center_hz)))
            indices = np.array([nearest], dtype=np.intp)
        band_slices.append(indices)

    psd_rows: list[list[float]] = []
    for blk in range(n_blocks):
        seg = arr[blk * win_samples : (blk + 1) * win_samples]
        if seg.size < 4:
            break
        seg_nperseg = min(nperseg, seg.size)
        f_blk, p_blk = signal.welch(
            seg,
            fs=sample_rate_hz,
            window="hann",
            nperseg=seg_nperseg,
            noverlap=seg_nperseg // 2,
            scaling="density",
        )
        # Re-interpolate if final tail block was shorter than nperseg
        if f_blk.size != freqs_fft.size:
            p_blk = np.interp(freqs_fft, f_blk, p_blk)

        row_db: list[float] = []
        for idx_arr in band_slices:
            mean_psd = float(np.mean(p_blk[idx_arr]))
            db_val = 10.0 * math.log10(max(mean_psd, 1e-30) / _REF_PA2)
            row_db.append(round(db_val, 3))
        psd_rows.append(row_db)

    duration_s = arr.size / sample_rate_hz
    end_time_utc = start_time_utc + timedelta(seconds=duration_s)

    return HybridMillidecadeSpectrum(
        product_id=product_id,
        recording_id=recording_id,
        start_time_utc=start_time_utc,
        end_time_utc=end_time_utc,
        averaging_window_s=averaging_window_s,
        quantity=ISO18405Quantity.SOUND_PRESSURE_LEVEL,
        unit="dB re 1 uPa^2/Hz",
        f_min_hz=f_min_hz,
        f_max_hz=upper_hz,
        crossover_hz=crossover_hz,
        frequency_hz=[band.center_hz for band in bands],
        psd_db=psd_rows,
    )


def compute_hmd_from_zarr(
    zarr_path: Path,
    *,
    recording_id: str,
    start_time_utc: datetime,
    sample_rate_hz: float,
    channel_index: int = 0,
    averaging_window_s: float = 60.0,
    f_min_hz: float = 1.0,
    f_max_hz: float | None = None,
    crossover_hz: float = HMD_DEFAULT_CROSSOVER_HZ,
) -> HybridMillidecadeSpectrum:
    """Compute a Hybrid Millidecade Spectrum directly from an ingested Zarr store."""
    group = zarr.open_group(str(zarr_path), mode="r")
    samples_arr = _zarr_array(_zarr_group(group, "audio"), "samples")
    data = np.asarray(samples_arr[:, channel_index], dtype=np.float64)
    return compute_hmd_spectrum(
        data,
        sample_rate_hz=sample_rate_hz,
        recording_id=recording_id,
        product_id=f"hmd-{recording_id}-ch{channel_index}",
        start_time_utc=start_time_utc,
        averaging_window_s=averaging_window_s,
        f_min_hz=f_min_hz,
        f_max_hz=f_max_hz,
        crossover_hz=crossover_hz,
    )


def export_hmd_zarr(spectrum: HybridMillidecadeSpectrum, output_path: Path) -> Path:
    """Export an HMD spectrum to a CF-1.8 / SoundCoop-compatible Zarr store."""
    group = _open_group_for_write(output_path)
    for key, val in spectrum.to_netcdf_attrs().items():
        group.attrs[key] = val

    freq_np = np.asarray(spectrum.frequency_hz, dtype=np.float64)
    psd_np = np.asarray(spectrum.psd_db, dtype=np.float32)

    freq_arr = _create_array(
        group,
        "frequency_hz",
        shape=freq_np.shape,
        dtype=np.float64,
        chunks=freq_np.shape,
    )
    freq_arr[:] = freq_np
    freq_arr.attrs["units"] = "Hz"
    freq_arr.attrs["standard_name"] = "sound_frequency"

    psd_arr = _create_array(
        group,
        "psd_db",
        shape=psd_np.shape,
        dtype=np.float32,
        chunks=psd_np.shape,
    )
    psd_arr[:] = psd_np
    psd_arr.attrs["units"] = spectrum.unit
    psd_arr.attrs["iso18405_quantity"] = spectrum.quantity.value
    return output_path


def export_hmd_csv(spectrum: HybridMillidecadeSpectrum, output_path: Path) -> Path:
    """Export an HMD spectrum to a NOAA SoundCoop / Parquet-ready wide CSV table."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = ["time_bin", *[f"{f:.3f}Hz" for f in spectrum.frequency_hz]]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for idx, row in enumerate(spectrum.psd_db):
            writer.writerow([idx, *row])
    return output_path
