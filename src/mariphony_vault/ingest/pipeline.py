"""Streaming audio ingestion, calibration-aware PSD pyramids, and STAC metadata.

Samples are stored in time-major Zarr arrays. Spectrogram levels use one-sided
Hann-window periodograms with density scaling and are calibrated from the
sensor response and acquisition gain. Pressure-channel output is in dB re
1 µPa²/Hz; vector velocity and geophone channels retain their physical
reference units rather than being mislabeled as pressure.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import shutil
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pystac
import soundfile as sf
import zarr
from mariphony_spec.schemas.recording import RecordingAsset
from mariphony_spec.schemas.sensors import CalibrationCurve, SensorChannelType
from numpy.typing import NDArray
from scipy import signal

FloatArray = NDArray[np.float64]
Float32Array = NDArray[np.float32]

_PRESSURE_CHANNEL = SensorChannelType.HYDROPHONE_PRESSURE
_VELOCITY_CHANNELS = {
    SensorChannelType.VECTOR_PARTICLE_VELOCITY_X,
    SensorChannelType.VECTOR_PARTICLE_VELOCITY_Y,
    SensorChannelType.VECTOR_PARTICLE_VELOCITY_Z,
    SensorChannelType.GEOPHONE_SUBSTRATE_X,
    SensorChannelType.GEOPHONE_SUBSTRATE_Y,
    SensorChannelType.GEOPHONE_SUBSTRATE_Z,
}
_ACCELERATION_CHANNELS = {
    SensorChannelType.VECTOR_PARTICLE_ACCELERATION_X,
    SensorChannelType.VECTOR_PARTICLE_ACCELERATION_Y,
    SensorChannelType.VECTOR_PARTICLE_ACCELERATION_Z,
}


@dataclass(frozen=True, slots=True)
class IngestedRecording:
    """Paths and public metadata produced by one ingestion transaction."""

    recording_id: str
    zarr_path: Path
    item_path: Path
    metadata_path: Path
    recording_asset: RecordingAsset
    stac_item: pystac.Item


@dataclass(frozen=True, slots=True)
class SpectrogramTile:
    """Bounded spectrogram selection for one frequency/time viewport."""

    level: int
    frequency_hz: list[float]
    time_s: list[float]
    channel_types: list[str]
    units_by_channel: list[str]
    psd_db: list[list[list[float]]]


def ingest_recording(
    audio_path: str | Path,
    output_path: str | Path,
    recording_asset: RecordingAsset,
    calibration_curves: Sequence[CalibrationCurve],
    *,
    full_scale_voltage_v: float = 1.0,
    chunk_duration_s: float = 10.0,
    nfft_levels: Sequence[int] = (1024, 4096, 16384),
    recording_id: str | None = None,
    frame_batch_size: int = 128,
) -> IngestedRecording:
    """Convert WAV/FLAC audio into chunked Zarr and a validated STAC Item.

    The source checksum, sample rate, channel count, bit depth, and duration
    are checked against ``recording_asset``. Calibration curves must cover
    every declared channel and share a non-empty frequency range. Spectral
    processing and source reads are batched, so the complete recording is
    never materialized in memory.

    Parameters
    ----------
    audio_path
        Local WAV or FLAC source file.
    output_path
        New local Zarr directory. Existing stores are never overwritten.
    recording_asset
        Valid Mariphony specification metadata. Its file URI and checksum
        describe the source audio.
    calibration_curves
        Frequency-dependent sensitivity curve for each channel in the
        metadata, in the reference units documented by ``CalibrationCurve``.
    full_scale_voltage_v
        ADC input full-scale voltage corresponding to normalized audio value
        1.0. Sensor pressure/motion is derived from this value, hardware gain,
        and each channel's sensitivity curve.
    chunk_duration_s
        Approximate duration of each stored raw-audio Zarr chunk.
    nfft_levels
        Increasing FFT sizes for the multi-resolution PSD pyramid.
    recording_id
        Optional stable ID. A UUID is generated when omitted.
    frame_batch_size
        Maximum number of overlapping STFT frames processed at once.

    Returns
    -------
    IngestedRecording
        Zarr store, sidecar paths, checked RecordingAsset, and STAC Item.

    Raises
    ------
    FileNotFoundError
        If the input audio file does not exist.
    ValueError
        If source properties, metadata, or calibration inputs disagree.
    FileExistsError
        If the requested output store or a metadata sidecar already exists.
    """
    source = Path(audio_path).expanduser().resolve(strict=True)
    target = Path(output_path).expanduser().resolve()
    if source.suffix.lower() not in {".wav", ".flac"}:
        raise ValueError("audio_path must refer to a WAV or FLAC file")
    if not math.isfinite(full_scale_voltage_v) or full_scale_voltage_v <= 0.0:
        raise ValueError("full_scale_voltage_v must be finite and greater than zero")
    if not math.isfinite(chunk_duration_s) or chunk_duration_s <= 0.0:
        raise ValueError("chunk_duration_s must be finite and greater than zero")
    if frame_batch_size < 1:
        raise ValueError("frame_batch_size must be greater than zero")
    levels = tuple(int(level) for level in nfft_levels)
    if not levels or any(level < 2 for level in levels):
        raise ValueError("nfft_levels must contain FFT sizes of at least two samples")
    if tuple(sorted(set(levels))) != levels:
        raise ValueError("nfft_levels must be strictly increasing")

    file_info = sf.info(str(source))
    sample_rate = int(file_info.samplerate)
    sample_count = int(file_info.frames)
    channel_count = int(file_info.channels)
    bit_depth = _subtype_bit_depth(file_info.subtype)
    if sample_count < 2:
        raise ValueError("audio file must contain at least two samples")
    if sample_rate != round(recording_asset.hardware.sample_rate_hz):
        raise ValueError("audio sample rate does not match RecordingAsset hardware metadata")
    if channel_count != len(recording_asset.channels):
        raise ValueError("audio channel count does not match RecordingAsset channels")
    if bit_depth != recording_asset.bit_depth:
        raise ValueError("audio bit depth does not match RecordingAsset metadata")
    duration_s = sample_count / sample_rate
    if abs(duration_s - recording_asset.duration_s) > 1.0 / sample_rate:
        raise ValueError("audio duration does not match RecordingAsset duration_s")

    curves = _validate_calibrations(recording_asset, calibration_curves)
    checksum = _sha256_file(source)
    if checksum.lower() != recording_asset.checksum_sha256.lower():
        raise ValueError("audio checksum does not match RecordingAsset checksum_sha256")

    identifier = recording_id or str(uuid.uuid4())
    if not identifier or any(character in identifier for character in "/\\"):
        raise ValueError("recording_id must be a non-empty path-safe identifier")
    target.parent.mkdir(parents=True, exist_ok=True)
    item_path = _sidecar_path(target, "item.json")
    metadata_path = _sidecar_path(target, "asset.json")
    if target.exists() or item_path.exists() or metadata_path.exists():
        raise FileExistsError(f"Zarr store or sidecar already exists for {target}")

    stage = target.with_name(f".tmp-{uuid.uuid4().hex}")
    stage_item = _sidecar_path(stage, "item.json")
    stage_metadata = _sidecar_path(stage, "asset.json")
    output_created = False
    try:
        root = _open_group_for_write(stage)
        chunk_samples = max(1, round(sample_rate * chunk_duration_s))
        audio_group = root.create_group("audio")
        samples_array = _create_array(
            audio_group,
            "samples",
            shape=(sample_count, channel_count),
            dtype=np.dtype("float32"),
            chunks=(min(chunk_samples, sample_count), channel_count),
        )
        _write_raw_audio(source, samples_array, chunk_samples)
        root.attrs.update(
            {
                "mariphony_recording_id": identifier,
                "sample_rate_hz": sample_rate,
                "sample_count": sample_count,
                "channel_types": [channel.value for channel in recording_asset.channels],
                "privacy_status": recording_asset.privacy_status.value,
                "calibration_curves": [
                    curves[channel].model_dump(mode="json") for channel in recording_asset.channels
                ],
                "full_scale_voltage_v": full_scale_voltage_v,
                "calibration_version": "sensor-response-v1",
            }
        )
        spectrogram_group = root.create_group("spectrograms")
        for index, requested_nfft in enumerate(levels):
            effective_nfft = min(requested_nfft, sample_count)
            _write_spectrogram_level(
                source,
                spectrogram_group,
                index,
                sample_count,
                sample_rate,
                recording_asset,
                curves,
                effective_nfft,
                full_scale_voltage_v,
                frame_batch_size,
            )

        zarr_checksum = _sha256_directory(stage)
        output_asset = RecordingAsset.model_validate(
            {
                **recording_asset.model_dump(mode="json"),
                "file_uri": target.as_uri(),
                "checksum_sha256": zarr_checksum,
                "duration_s": duration_s,
                "bit_depth": bit_depth,
            }
        )
        stac_item = _make_stac_item(identifier, output_asset, target.as_uri(), zarr_checksum)
        stac_item.validate()
        item_json = stac_item.to_dict()
        _write_json(stage_item, item_json)
        _write_json(stage_metadata, output_asset.model_dump(mode="json"))
        os.replace(stage, target)
        output_created = True
        os.replace(stage_item, item_path)
        os.replace(stage_metadata, metadata_path)
        return IngestedRecording(
            recording_id=identifier,
            zarr_path=target,
            item_path=item_path,
            metadata_path=metadata_path,
            recording_asset=output_asset,
            stac_item=stac_item,
        )
    except Exception:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        for sidecar in (stage_item, stage_metadata):
            if sidecar.exists():
                sidecar.unlink()
        if output_created:
            shutil.rmtree(target, ignore_errors=True)
            for sidecar in (item_path, metadata_path):
                if sidecar.exists():
                    sidecar.unlink()
        raise


def read_spectrogram_tile(
    zarr_path: str | Path,
    *,
    t0: float,
    t1: float,
    fmin: float,
    fmax: float,
    level: int | None = None,
    max_time_bins: int = 512,
    max_frequency_bins: int = 512,
    max_cells: int = 262_144,
) -> SpectrogramTile:
    """Read a bounded calibrated-PSD tile, selecting an appropriate pyramid.

    When ``level`` is omitted, the finest pyramid level with no more than
    ``max_time_bins`` samples in the requested interval is selected. Large
    frequency/time windows are decimated before they are read from Zarr, and
    the total returned cell count is capped.
    """
    if not all(math.isfinite(value) for value in (t0, t1, fmin, fmax)):
        raise ValueError("tile bounds must be finite")
    if t0 < 0.0 or t1 <= t0:
        raise ValueError("tile times must satisfy 0 <= t0 < t1")
    if fmin < 0.0 or fmax <= fmin:
        raise ValueError("tile frequencies must satisfy 0 <= fmin < fmax")
    if min(max_time_bins, max_frequency_bins, max_cells) < 1:
        raise ValueError("tile limits must be positive")

    root = zarr.open_group(str(Path(zarr_path).expanduser().resolve(strict=True)), mode="r")
    spectrograms = _zarr_group(root, "spectrograms")
    level_names = sorted(
        (name for name in spectrograms if name.startswith("level_")),
        key=lambda name: int(name.removeprefix("level_")),
    )
    if not level_names:
        raise ValueError("recording has no stored spectrogram pyramid")
    if level is not None:
        if not 0 <= level < len(level_names):
            raise ValueError(f"level must be between 0 and {len(level_names) - 1}")
        selected_index = level
    else:
        selected_index = len(level_names) - 1
        for index, name in enumerate(level_names):
            level_group = _zarr_group(spectrograms, name)
            times = np.asarray(_zarr_array(level_group, "time_s")[:], dtype=np.float64)
            begin = int(np.searchsorted(times, t0, side="left"))
            end = int(np.searchsorted(times, t1, side="right"))
            if end - begin <= max_time_bins:
                selected_index = index
                break

    selected_name = level_names[selected_index]
    group = _zarr_group(spectrograms, selected_name)
    frequency_axis = np.asarray(_zarr_array(group, "frequency_hz")[:], dtype=np.float64)
    time_axis = np.asarray(_zarr_array(group, "time_s")[:], dtype=np.float64)
    if not len(frequency_axis) or not len(time_axis):
        raise ValueError("stored spectrogram level has an empty coordinate axis")
    if t1 < time_axis[0] or t0 > time_axis[-1]:
        raise ValueError("requested time interval does not overlap the spectrogram")
    if fmax < frequency_axis[0] or fmin > frequency_axis[-1]:
        raise ValueError("requested frequency interval does not overlap the spectrogram")
    frequency_start = int(np.searchsorted(frequency_axis, fmin, side="left"))
    frequency_end = int(np.searchsorted(frequency_axis, fmax, side="right"))
    time_start = int(np.searchsorted(time_axis, t0, side="left"))
    time_end = int(np.searchsorted(time_axis, t1, side="right"))
    channel_types = _string_attribute(root, "channel_types")
    channel_count = len(channel_types)
    frequency_count = max(0, frequency_end - frequency_start)
    time_count = max(0, time_end - time_start)
    frequency_stride = max(1, math.ceil(frequency_count / max_frequency_bins))
    time_stride = max(1, math.ceil(time_count / max_time_bins))
    while (
        channel_count
        * math.ceil(frequency_count / frequency_stride)
        * math.ceil(time_count / time_stride)
        > max_cells
    ):
        if frequency_count / frequency_stride >= time_count / time_stride:
            frequency_stride += 1
        else:
            time_stride += 1

    selected_frequency = frequency_axis[frequency_start:frequency_end:frequency_stride]
    selected_time = time_axis[time_start:time_end:time_stride]
    values = np.asarray(
        _zarr_array(group, "psd_db")[
            :,
            frequency_start:frequency_end:frequency_stride,
            time_start:time_end:time_stride,
        ],
        dtype=np.float32,
    )
    return SpectrogramTile(
        level=selected_index,
        frequency_hz=[float(value) for value in selected_frequency],
        time_s=[float(value) for value in selected_time],
        channel_types=channel_types,
        units_by_channel=_string_attribute(group, "units_by_channel"),
        psd_db=[[[float(value) for value in row] for row in channel] for channel in values],
    )


def _validate_calibrations(
    asset: RecordingAsset,
    calibration_curves: Sequence[CalibrationCurve],
) -> dict[SensorChannelType, CalibrationCurve]:
    """Require one finite calibration curve for every recorded channel."""
    curves: dict[SensorChannelType, CalibrationCurve] = {}
    for curve in calibration_curves:
        if curve.channel_type in curves:
            raise ValueError(f"duplicate calibration curve for {curve.channel_type.value}")
        if not all(math.isfinite(value) for value in curve.sensitivity_db):
            raise ValueError("calibration sensitivity values must be finite")
        if curve.frequency_hz[0] <= 0.0:
            raise ValueError("calibration frequencies must be greater than zero")
        curves[curve.channel_type] = curve
    missing = set(asset.channels) - set(curves)
    extra = set(curves) - set(asset.channels)
    if missing or extra:
        missing_codes = ", ".join(sorted(channel.value for channel in missing))
        extra_codes = ", ".join(sorted(channel.value for channel in extra))
        raise ValueError(
            f"calibration curves must match channels exactly (missing: {missing_codes}; "
            f"extra: {extra_codes})"
        )
    return curves


def _write_raw_audio(
    source: Path,
    destination: zarr.Array[Any],
    chunk_samples: int,
) -> None:
    """Stream decoded audio blocks into the raw Zarr array."""
    cursor = 0
    with sf.SoundFile(str(source)) as audio:
        while cursor < destination.shape[0]:
            block = audio.read(
                frames=min(chunk_samples, destination.shape[0] - cursor),
                dtype="float32",
                always_2d=True,
            )
            if block.size == 0:
                break
            destination[cursor : cursor + len(block), :] = block
            cursor += len(block)
    if cursor != destination.shape[0]:
        raise OSError("audio source ended before all declared samples were written")


def _write_spectrogram_level(
    source: Path,
    parent: zarr.Group,
    level_index: int,
    sample_count: int,
    sample_rate: int,
    asset: RecordingAsset,
    curves: dict[SensorChannelType, CalibrationCurve],
    nfft: int,
    full_scale_voltage_v: float,
    frame_batch_size: int,
) -> None:
    """Compute one streaming, calibrated STFT/PSD resolution."""
    hop = max(1, nfft // 2)
    window_count = 1 + max(0, sample_count - nfft) // hop
    frequencies = np.asarray(
        np.fft.rfftfreq(nfft, d=1.0 / sample_rate),
        dtype=np.float64,
    )
    calibration_min_hz = max(float(curves[channel].frequency_hz[0]) for channel in asset.channels)
    calibration_max_hz = min(float(curves[channel].frequency_hz[-1]) for channel in asset.channels)
    keep = (frequencies >= calibration_min_hz) & (frequencies <= calibration_max_hz)
    keep[0] = False
    if not np.any(keep):
        raise ValueError("calibration curves do not cover any positive FFT frequency bins")
    frequencies = frequencies[keep]
    times = (np.arange(window_count, dtype=np.float64) * hop + nfft / 2.0) / sample_rate

    level_group = parent.create_group(f"level_{level_index}")
    frequency_array = _create_array(
        level_group,
        "frequency_hz",
        shape=frequencies.shape,
        dtype=np.dtype("float64"),
        chunks=(min(len(frequencies), 2048),),
    )
    time_array = _create_array(
        level_group,
        "time_s",
        shape=times.shape,
        dtype=np.dtype("float64"),
        chunks=(min(len(times), 4096),),
    )
    psd_array = _create_array(
        level_group,
        "psd_db",
        shape=(len(asset.channels), len(frequencies), window_count),
        dtype=np.dtype("float32"),
        chunks=(1, min(len(frequencies), 256), min(window_count, 128)),
    )
    frequency_array[:] = frequencies
    time_array[:] = times

    window = signal.get_window("hann", nfft, fftbins=True).astype(np.float64)
    normalization = sample_rate * float(np.sum(window**2))
    one_sided = np.ones(nfft // 2 + 1, dtype=np.float64)
    if nfft % 2 == 0:
        one_sided[1:-1] = 2.0
    else:
        one_sided[1:] = 2.0
    channel_scales = [
        _physical_units_per_sample(
            channel,
            curves[channel],
            frequencies,
            asset.hardware.gain_db,
            full_scale_voltage_v,
        )
        for channel in asset.channels
    ]

    write_cursor = 0
    for starts, frames in _iter_frame_batches(
        source,
        nfft,
        hop,
        frame_batch_size,
        sample_count,
    ):
        spectrum = np.fft.rfft(frames * window[:, None, None], axis=0)
        power = np.square(np.abs(spectrum)) / normalization
        power *= one_sided[:, None, None]
        calibrated = power[keep, :, :]
        calibrated = np.transpose(calibrated, (1, 0, 2))
        for channel_index, scale in enumerate(channel_scales):
            calibrated[channel_index] *= np.square(scale)[:, None]
        psd_db = 10.0 * np.log10(np.maximum(calibrated, np.finfo(np.float64).tiny))
        end = write_cursor + frames.shape[2]
        psd_array[:, :, write_cursor:end] = np.asarray(psd_db, dtype=np.float32)
        write_cursor = end
        del starts
    if write_cursor != window_count:
        raise OSError("spectrogram frame count did not match the precomputed time axis")

    level_group.attrs.update(
        {
            "nfft": nfft,
            "hop_length": hop,
            "scaling": "density",
            "window": "hann",
            "units_by_channel": [_reference_unit(channel) for channel in asset.channels],
        }
    )


def _iter_frame_batches(
    source: Path,
    nfft: int,
    hop: int,
    frame_batch_size: int,
    sample_count: int,
) -> Iterator[tuple[NDArray[np.int64], FloatArray]]:
    """Yield overlapping STFT frame batches with bounded working memory."""
    info = sf.info(str(source))
    channel_count = int(info.channels)
    carry = np.empty((0, channel_count), dtype=np.float64)
    next_start = 0
    with sf.SoundFile(str(source)) as audio:
        while next_start + nfft <= sample_count:
            block = audio.read(
                frames=min(max(nfft, hop * frame_batch_size), sample_count - next_start),
                dtype="float64",
                always_2d=True,
            )
            if block.size == 0:
                break
            merged = np.concatenate((carry, block), axis=0)
            complete = 1 + max(0, (len(merged) - nfft) // hop)
            for first_frame in range(0, complete, frame_batch_size):
                last_frame = min(first_frame + frame_batch_size, complete)
                starts = np.arange(first_frame, last_frame, dtype=np.int64) * hop
                frames = np.stack(
                    [merged[int(start) : int(start) + nfft, :] for start in starts],
                    axis=2,
                )
                yield starts + next_start, frames
            consumed = complete * hop
            next_start += consumed
            carry = merged[consumed:, :]


def _physical_units_per_sample(
    channel: SensorChannelType,
    curve: CalibrationCurve,
    frequencies_hz: FloatArray,
    gain_db: float,
    full_scale_voltage_v: float,
) -> FloatArray:
    """Convert normalized digital amplitude to the channel's physical unit."""
    sensitivity_db = np.interp(
        frequencies_hz,
        np.asarray(curve.frequency_hz, dtype=np.float64),
        np.asarray(curve.sensitivity_db, dtype=np.float64),
    )
    sensitivity_v_per_unit = np.power(10.0, sensitivity_db / 20.0)
    gain = 10.0 ** (gain_db / 20.0)
    if not np.all(np.isfinite(sensitivity_v_per_unit)) or np.any(sensitivity_v_per_unit <= 0.0):
        raise ValueError(f"invalid sensitivity values for {channel.value}")
    return np.asarray(full_scale_voltage_v / (gain * sensitivity_v_per_unit), dtype=np.float64)


def _reference_unit(channel: SensorChannelType) -> str:
    """Return the physical reference unit used by calibrated PSD values."""
    if channel is _PRESSURE_CHANNEL:
        return "dB re 1 uPa^2/Hz"
    if channel in _ACCELERATION_CHANNELS:
        return "dB re 1 (m/s^2)^2/Hz"
    if channel in _VELOCITY_CHANNELS:
        return "dB re 1 (m/s)^2/Hz"
    raise ValueError(f"unsupported sensor channel type: {channel}")


def _subtype_bit_depth(subtype: str) -> int:
    """Map libsndfile subtype labels to their stored sample bit depth."""
    suffix = subtype.rsplit("_", maxsplit=1)[-1]
    if suffix.isdigit():
        return int(suffix)
    if subtype == "FLOAT":
        return 32
    if subtype == "DOUBLE":
        return 64
    raise ValueError(f"unsupported audio subtype: {subtype}")


def _sha256_file(path: Path) -> str:
    """Hash a source file in bounded blocks."""
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def _sha256_directory(path: Path) -> str:
    """Hash a Zarr directory deterministically from relative paths and bytes."""
    checksum = hashlib.sha256()
    files = sorted(file for file in path.rglob("*") if file.is_file())
    for file in files:
        relative_path = file.relative_to(path).as_posix().encode("utf-8")
        checksum.update(len(relative_path).to_bytes(4, byteorder="big"))
        checksum.update(relative_path)
        with file.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                checksum.update(block)
    return checksum.hexdigest()


def _make_stac_item(
    identifier: str,
    asset: RecordingAsset,
    zarr_uri: str,
    checksum: str,
) -> pystac.Item:
    """Create and validate a STAC Item for the recording and Zarr asset."""
    deployment = asset.deployment
    properties: dict[str, object] = {
        "datetime": None,
        "start_datetime": _iso_utc(deployment.deployment_start),
        "end_datetime": _iso_utc(deployment.deployment_end),
        "platform": deployment.platform_type.value,
        "instruments": [asset.hardware.model],
        "mariphony:sensor_id": asset.hardware.sensor_id,
        "mariphony:channels": [channel.value for channel in asset.channels],
        "mariphony:privacy_status": asset.privacy_status.value,
        "mariphony:checksum_sha256": checksum,
    }
    item = pystac.Item(
        id=identifier,
        geometry={
            "type": "Point",
            "coordinates": [deployment.longitude_deg, deployment.latitude_deg],
        },
        bbox=list(asset.stac_bbox),
        datetime=None,
        properties=properties,
    )
    item.add_asset(
        "zarr",
        pystac.Asset(
            href=zarr_uri,
            media_type="application/vnd+zarr",
            roles=["data"],
            title="Chunked calibrated acoustic recording",
        ),
    )
    return item


def _iso_utc(value: datetime) -> str:
    """Serialize a timezone-aware timestamp as UTC ISO-8601."""
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _create_array(
    group: zarr.Group,
    name: str,
    *,
    shape: tuple[int, ...],
    dtype: np.dtype[Any] | type[np.float32] | type[np.float64],
    chunks: tuple[int, ...],
) -> zarr.Array[Any]:
    """Create a numeric Zarr array with a v2/v3-compatible API."""
    create_array = getattr(group, "create_array", None)
    if create_array is not None:
        return cast(
            zarr.Array[Any],
            create_array(
                name,
                shape=shape,
                dtype=dtype,
                chunks=chunks,
                overwrite=True,
            ),
        )
    group_any: Any = group
    return cast(
        zarr.Array[Any],
        group_any.create_dataset(
            name,
            shape=shape,
            dtype=dtype,
            chunks=chunks,
            overwrite=True,
        ),
    )


def _open_group_for_write(path: Path) -> zarr.Group:
    """Create interoperable Zarr v2 stores across installed Zarr generations."""
    parameters = inspect.signature(zarr.open_group).parameters
    open_group: Any = zarr.open_group
    if "zarr_format" in parameters:
        return cast(zarr.Group, open_group(str(path), mode="w", zarr_format=2))
    if "zarr_version" in parameters:
        return cast(zarr.Group, open_group(str(path), mode="w", zarr_version=2))
    return cast(zarr.Group, open_group(str(path), mode="w"))


def _zarr_group(parent: zarr.Group, name: str) -> zarr.Group:
    """Fetch a child group and reject malformed store structure."""
    child = parent[name]
    if not isinstance(child, zarr.Group):
        raise ValueError(f"Zarr path {name!r} is not a group")
    return child


def _zarr_array(parent: zarr.Group, name: str) -> zarr.Array[Any]:
    """Fetch a child array and reject malformed store structure."""
    child = parent[name]
    if not isinstance(child, zarr.Array):
        raise ValueError(f"Zarr path {name!r} is not an array")
    return child


def _string_attribute(group: zarr.Group, name: str) -> list[str]:
    """Read an array-valued string attribute from a Zarr group."""
    value = group.attrs[name]
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"Zarr attribute {name!r} must be a list of strings")
    return value


def _sidecar_path(zarr_path: Path, suffix: str) -> Path:
    """Return a neighboring sidecar path without replacing the Zarr suffix."""
    return zarr_path.with_name(f"{zarr_path.name}.{suffix}")


def _write_json(path: Path, value: object) -> None:
    """Write deterministic UTF-8 JSON with an atomic temporary file."""
    temporary = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
