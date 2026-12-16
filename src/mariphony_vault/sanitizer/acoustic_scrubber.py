"""Narrowband acoustic scrubbing and coarse-grained privacy metadata.

The scrubber applies only configured or persistent narrowband notches. It does
not broadband-gate, denoise, or classify biological calls, which avoids
silently removing ecology and geophony. Coordinate and timestamp coarsening is
performed separately on a validated RecordingAsset before a derivative is
published.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
from mariphony_spec.schemas.deployment import DeploymentMetadata
from mariphony_spec.schemas.recording import (
    PrivacySanitizationStatus,
    RecordingAsset,
)
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from scipy import ndimage, signal


class AcousticScrubConfig(BaseModel):
    """Tone selection and privacy-resolution settings for one derivative."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    tonal_frequencies_hz: list[float] = Field(default_factory=list)
    auto_detect_tonals: bool = True
    tonal_prominence_db: float = Field(default=18.0, gt=0.0, le=80.0)
    persistence_fraction: float = Field(default=0.7, gt=0.0, le=1.0)
    minimum_tonal_frequency_hz: float = Field(default=50.0, ge=0.0)
    notch_quality_factor: float = Field(default=35.0, gt=1.0, le=1000.0)
    coordinate_grid_deg: float = Field(default=0.1, gt=0.0, le=180.0)
    depth_grid_m: float = Field(default=50.0, gt=0.0, le=100_000.0)
    timestamp_grid_s: float = Field(default=86_400.0, gt=0.0)


@dataclass(frozen=True, slots=True)
class AcousticScrubResult:
    """Filtered audio and the privacy-coarsened deployment metadata."""

    samples: NDArray[np.float64]
    notched_frequencies_hz: tuple[float, ...]
    sanitized_deployment: DeploymentMetadata


def scrub_audio(
    samples: NDArray[np.floating],
    sample_rate_hz: float,
    recording_asset: RecordingAsset,
    config: AcousticScrubConfig | None = None,
) -> AcousticScrubResult:
    """Remove narrowband tonals and coarsen deployment location and time.

    Automatic tone detection uses persistent STFT peaks; a transient
    broadband or tonal biological call is not selected merely because it has
    a strong instantaneous spectrum. Explicit tone frequencies may be added
    to the detected set. A forward/reverse IIR notch is applied to every
    synchronized channel to preserve relative channel timing.

    Parameters
    ----------
    samples
        Finite time-major audio array shaped ``(samples, channels)``. A
        one-dimensional array is treated as a single channel.
    sample_rate_hz
        Sampling rate in hertz.
    recording_asset
        Source metadata whose deployment coordinates and UTC times are
        coarsened in the returned result.
    config
        Notch, detector, and privacy-grid settings.

    Returns
    -------
    AcousticScrubResult
        Filtered samples, applied center frequencies, and sanitized deployment
        metadata. The caller must store the derivative and use
        :func:`sanitized_recording_asset` to attach its output URI and checksum.

    Raises
    ------
    ValueError
        If samples, sampling rate, channels, or notch frequencies are invalid.
    """
    settings = config or AcousticScrubConfig()
    if not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0.0:
        raise ValueError("sample_rate_hz must be finite and greater than zero")
    values = np.asarray(samples, dtype=np.float64)
    was_mono = values.ndim == 1
    if was_mono:
        values = values[:, np.newaxis]
    if values.ndim != 2 or values.shape[0] < 4:
        raise ValueError("samples must have at least four time samples and one channel")
    if values.shape[1] != len(recording_asset.channels):
        raise ValueError("audio channel count does not match RecordingAsset channels")
    if not np.all(np.isfinite(values)):
        raise ValueError("samples must contain only finite values")

    nyquist_hz = sample_rate_hz / 2.0
    explicit = settings.tonal_frequencies_hz
    if any(not math.isfinite(value) or not 0.0 < value < nyquist_hz for value in explicit):
        raise ValueError("tonal_frequencies_hz must lie strictly below Nyquist")
    detected = (
        detect_persistent_tonals(
            values,
            sample_rate_hz,
            prominence_db=settings.tonal_prominence_db,
            persistence_fraction=settings.persistence_fraction,
            minimum_frequency_hz=settings.minimum_tonal_frequency_hz,
        )
        if settings.auto_detect_tonals
        else ()
    )
    frequencies = tuple(
        sorted(
            {
                round(float(frequency), 6)
                for frequency in (*explicit, *detected)
                if 0.0 < frequency < nyquist_hz
            }
        )
    )
    filtered = values.copy()
    if frequencies:
        sections = notch_filter_sections(
            frequencies,
            settings.notch_quality_factor,
            sample_rate_hz,
        )
        if sections is not None:
            filtered = apply_notch_filter(values, sections)
    if was_mono:
        filtered = filtered[:, 0]
    deployment = _sanitize_deployment(recording_asset.deployment, settings)
    return AcousticScrubResult(
        samples=np.asarray(filtered, dtype=np.float64),
        notched_frequencies_hz=frequencies,
        sanitized_deployment=deployment,
    )


def notch_filter_sections(
    frequencies_hz: Sequence[float],
    quality_factor: float,
    sample_rate_hz: float,
) -> NDArray[np.float64] | None:
    """Build a cascaded second-order notch filter for target tonals."""
    if quality_factor <= 1.0 or not math.isfinite(quality_factor):
        raise ValueError("quality_factor must be finite and greater than one")
    if sample_rate_hz <= 0.0 or not math.isfinite(sample_rate_hz):
        raise ValueError("sample_rate_hz must be finite and greater than zero")
    if not frequencies_hz:
        return None
    nyquist_hz = sample_rate_hz / 2.0
    if any(
        not math.isfinite(frequency) or not 0.0 < frequency < nyquist_hz
        for frequency in frequencies_hz
    ):
        raise ValueError("notch frequencies must lie strictly below Nyquist")
    return np.concatenate(
        [
            signal.tf2sos(*signal.iirnotch(frequency, quality_factor, fs=sample_rate_hz))
            for frequency in frequencies_hz
        ],
        axis=0,
    )


def apply_notch_filter(
    samples: NDArray[np.floating],
    sections: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Apply a zero-phase notch cascade to a one- or two-dimensional block."""
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim not in {1, 2} or values.shape[0] < 2:
        raise ValueError("samples must contain at least two time samples")
    if not np.all(np.isfinite(values)):
        raise ValueError("samples must contain only finite values")
    pad_length = min(3 * (2 * len(sections) + 1), len(values) - 1)
    return np.asarray(
        signal.sosfiltfilt(sections, values, axis=0, padlen=pad_length),
        dtype=np.float64,
    )


def detect_persistent_tonals(
    samples: NDArray[np.floating],
    sample_rate_hz: float,
    *,
    prominence_db: float = 18.0,
    persistence_fraction: float = 0.7,
    minimum_frequency_hz: float = 50.0,
    nperseg: int = 4096,
) -> tuple[float, ...]:
    """Find narrow spectral peaks that persist across most STFT frames."""
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, np.newaxis]
    if values.ndim != 2 or values.shape[0] < 32:
        return ()
    if sample_rate_hz <= 0.0 or not np.isfinite(sample_rate_hz):
        raise ValueError("sample_rate_hz must be finite and greater than zero")
    if not 0.0 < persistence_fraction <= 1.0 or prominence_db <= 0.0:
        raise ValueError("persistence_fraction and prominence_db must be positive")

    window_length = min(nperseg, values.shape[0])
    if window_length < 32:
        return ()
    frequencies: set[float] = set()
    for channel_index in range(values.shape[1]):
        bins_hz, _, transform = signal.stft(
            values[:, channel_index],
            fs=sample_rate_hz,
            window="hann",
            nperseg=window_length,
            noverlap=window_length // 2,
            boundary=None,
            padded=False,
        )
        if transform.shape[1] < 2:
            continue
        power = np.square(np.abs(transform))
        bin_width_hz = sample_rate_hz / window_length
        neighborhood = max(3, 2 * round(2.5 / bin_width_hz) + 1)
        local_floor = ndimage.median_filter(power, size=(neighborhood, 1), mode="nearest")
        excess_db = 10.0 * np.log10(
            np.maximum(power, np.finfo(np.float64).tiny)
            / np.maximum(local_floor, np.finfo(np.float64).tiny)
        )
        persistence = np.mean(excess_db >= prominence_db, axis=1)
        mean_excess = np.median(excess_db, axis=1)
        candidate_bins, _ = signal.find_peaks(
            persistence,
            height=persistence_fraction,
            distance=max(1, round(2.0 / bin_width_hz)),
        )
        for bin_index in candidate_bins:
            frequency = float(bins_hz[bin_index])
            if (
                frequency >= minimum_frequency_hz
                and frequency < sample_rate_hz / 2.0
                and mean_excess[bin_index] >= prominence_db
            ):
                frequencies.add(round(frequency, 6))
    return tuple(sorted(frequencies))


def sanitized_recording_asset(
    source: RecordingAsset,
    config: AcousticScrubConfig,
    *,
    output_file_uri: str,
    output_checksum_sha256: str,
    bit_depth: int | None = None,
) -> RecordingAsset:
    """Create validated sanitized metadata for a stored derivative."""
    deployment = _sanitize_deployment(source.deployment, config)
    data = source.model_dump(mode="json")
    data.update(
        {
            "deployment": deployment.model_dump(mode="json"),
            "stac_bbox": _sanitize_bbox(source.stac_bbox, deployment, config),
            "file_uri": output_file_uri,
            "checksum_sha256": output_checksum_sha256,
            "privacy_status": PrivacySanitizationStatus.DEFENSE_SANITIZED.value,
        }
    )
    if bit_depth is not None:
        data["bit_depth"] = bit_depth
    return RecordingAsset.model_validate(data)


def _sanitize_deployment(
    deployment: DeploymentMetadata,
    config: AcousticScrubConfig,
) -> DeploymentMetadata:
    """Snap coordinates, depths, and timestamps to configured grid cells."""
    latitude = _snap(deployment.latitude_deg, config.coordinate_grid_deg)
    longitude = _snap(deployment.longitude_deg, config.coordinate_grid_deg)
    latitude = min(90.0, max(-90.0, latitude))
    longitude = min(180.0, max(-180.0, longitude))
    start_seconds = (
        math.floor(deployment.deployment_start.timestamp() / config.timestamp_grid_s)
        * config.timestamp_grid_s
    )
    end_seconds = (
        math.ceil(deployment.deployment_end.timestamp() / config.timestamp_grid_s)
        * config.timestamp_grid_s
    )
    if end_seconds <= start_seconds:
        end_seconds = start_seconds + config.timestamp_grid_s

    deployment_data = deployment.model_dump(mode="python")
    deployment_data.update(
        {
            "latitude_deg": latitude,
            "longitude_deg": longitude,
            "sensor_depth_m": min(
                11_000.0, _snap_down(deployment.sensor_depth_m, config.depth_grid_m)
            ),
            "seafloor_depth_m": min(
                11_000.0, _snap_up(deployment.seafloor_depth_m, config.depth_grid_m)
            ),
            "deployment_start": datetime.fromtimestamp(start_seconds, tz=UTC),
            "deployment_end": datetime.fromtimestamp(end_seconds, tz=UTC),
        }
    )
    sanitized = DeploymentMetadata.model_validate(deployment_data)
    return sanitized


def _sanitize_bbox(
    bbox: tuple[float, ...],
    deployment: DeploymentMetadata,
    config: AcousticScrubConfig,
) -> tuple[float, ...]:
    """Replace precise STAC bounds with the coarse deployment grid cell."""
    half_grid = config.coordinate_grid_deg / 2.0
    west = max(-180.0, deployment.longitude_deg - half_grid)
    east = min(180.0, deployment.longitude_deg + half_grid)
    south = max(-90.0, deployment.latitude_deg - half_grid)
    north = min(90.0, deployment.latitude_deg + half_grid)
    if len(bbox) == 4:
        return (west, south, east, north)
    return (
        west,
        south,
        math.floor(bbox[2] / config.depth_grid_m) * config.depth_grid_m,
        east,
        north,
        min(11_000.0, math.ceil(bbox[5] / config.depth_grid_m) * config.depth_grid_m),
    )


def _snap(value: float, grid: float) -> float:
    """Round a scalar to the nearest grid-cell center."""
    return round(value / grid) * grid


def _snap_down(value: float, grid: float) -> float:
    """Round a non-negative depth down to its grid."""
    return max(0.0, math.floor(value / grid) * grid)


def _snap_up(value: float, grid: float) -> float:
    """Round a non-negative depth up to its grid."""
    return math.ceil(value / grid) * grid
