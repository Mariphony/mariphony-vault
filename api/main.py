"""FastAPI service for ingest, calibrated spectrograms, and acoustic review."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import zarr
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from mariphony_spec.schemas.hmd import HybridMillidecadeSpectrum
from mariphony_spec.schemas.recording import RecordingAsset
from mariphony_spec.schemas.sensors import CalibrationCurve
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import URL
from sqlalchemy.exc import IntegrityError

from mariphony_vault.atlas.mystery_db import (
    ExpertReview,
    MysteryAnnotationCreate,
    MysteryAnnotationRecord,
    MysteryAnnotationUpdate,
    MysteryDatabase,
    RecordingCatalogEntry,
)
from mariphony_vault.hmd.converter import compute_hmd_from_zarr
from mariphony_vault.ingest.pipeline import (
    IngestedRecording,
    SpectrogramTile,
    _zarr_array,
    _zarr_group,
    ingest_recording,
    read_spectrogram_tile,
)
from mariphony_vault.sanitizer.acoustic_scrubber import (
    AcousticScrubConfig,
    apply_notch_filter,
    notch_filter_sections,
    sanitized_recording_asset,
    scrub_audio,
)

_RECORDING_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_UPLOAD_BLOCK_BYTES = 1024 * 1024
_MAX_PREVIEW_VALUES = 4_000_000
_MAX_FILTER_VALUES = 1_000_000


class HealthResponse(BaseModel):
    """Basic service status."""

    status: str


class RecordingUploadResponse(BaseModel):
    """Registered recording metadata and STAC Item."""

    recording_id: str
    recording_asset: RecordingAsset
    stac_item: dict[str, object]
    zarr_uri: str
    stac_item_uri: str


class SpectrogramTileResponse(BaseModel):
    """Bounded, calibrated PSD tile for the browser viewport."""

    recording_id: str
    level: int
    frequency_hz: list[float]
    time_s: list[float]
    channel_types: list[str]
    units_by_channel: list[str]
    psd_db: list[list[list[float]]]


class SanitizerRequest(BaseModel):
    """Preview or persist a sanitized recording derivative."""

    model_config = ConfigDict(extra="forbid")

    config: AcousticScrubConfig = Field(default_factory=AcousticScrubConfig)
    preview_start_s: float = Field(default=0.0, ge=0.0)
    preview_duration_s: float = Field(default=2.0, gt=0.0, le=30.0)
    apply: bool = False


class SanitizerResponse(BaseModel):
    """Before/after preview and optional persisted sanitized derivative."""

    recording_id: str
    privacy_status: str
    notched_frequencies_hz: list[float]
    preview_time_s: list[float]
    before_samples: list[list[float]]
    after_samples: list[list[float]]
    sanitized_deployment: dict[str, object]
    derivative_recording_id: str | None = None
    recording_asset: RecordingAsset | None = None


class MysteryListResponse(BaseModel):
    """Paginated annotations in a stable response wrapper."""

    items: list[MysteryAnnotationRecord]


def create_app(
    *,
    data_dir: str | Path | None = None,
    database_url: str | URL | None = None,
    max_upload_bytes: int | None = None,
) -> FastAPI:
    """Create an isolated Vault service and its persistent catalog."""
    root = (
        Path(data_dir or os.environ.get("MARIPHONY_VAULT_DATA_DIR", "data")).expanduser().resolve()
    )
    root.mkdir(parents=True, exist_ok=True)
    recordings_dir = root / "recordings"
    recordings_dir.mkdir(parents=True, exist_ok=True)
    resolved_database_url = (
        database_url
        or os.environ.get("MARIPHONY_DATABASE_URL")
        or URL.create("sqlite+pysqlite", database=str(root / "atlas.sqlite3"))
    )
    catalog = MysteryDatabase(resolved_database_url)
    upload_limit = (
        max_upload_bytes
        if max_upload_bytes is not None
        else int(os.environ.get("MARIPHONY_MAX_UPLOAD_BYTES", "2147483648"))
    )
    if upload_limit < 1:
        raise ValueError("max_upload_bytes must be greater than zero")

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            catalog.close()

    application = FastAPI(
        title="Mariphony Vault API",
        description=(
            "Ingest calibrated ocean acoustic recordings, serve bounded Zarr "
            "spectrogram tiles, and curate mystery-sound evidence."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    cors_origins = [
        origin.strip()
        for origin in os.environ.get(
            "MARIPHONY_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173",
        ).split(",")
        if origin.strip()
    ]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Content-Type"],
    )

    @application.get("/health", response_model=HealthResponse, tags=["service"])
    def health() -> HealthResponse:
        """Report that the vault API process is responsive."""
        return HealthResponse(status="ok")

    @application.post(
        "/v1/recordings",
        response_model=RecordingUploadResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["recordings"],
    )
    def upload_recording(
        file: UploadFile = File(...),  # noqa: B008
        recording_asset_json: str = Form(...),
        calibration_curves_json: str = Form(...),
        recording_id: str | None = Form(default=None),
        chunk_duration_s: float = Form(default=10.0, gt=0.0, le=300.0),
        nfft_levels_json: str = Form(default="[1024, 4096, 16384]"),
    ) -> RecordingUploadResponse:
        """Stream-upload a WAV/FLAC, ingest it, and register its catalog entry."""
        if file.filename is None:
            raise HTTPException(status_code=422, detail="audio upload must include a filename")
        suffix = Path(file.filename).suffix.lower()
        if suffix not in {".wav", ".flac"}:
            raise HTTPException(status_code=415, detail="only WAV and FLAC uploads are supported")
        if recording_id is not None and (
            not _RECORDING_ID_PATTERN.fullmatch(recording_id) or recording_id in {".", ".."}
        ):
            raise HTTPException(status_code=422, detail="recording_id is not path-safe")
        try:
            recording_asset = RecordingAsset.model_validate_json(recording_asset_json)
            curve_payload = json.loads(calibration_curves_json)
            if not isinstance(curve_payload, list):
                raise ValueError("calibration_curves_json must encode a JSON list")
            curves = [CalibrationCurve.model_validate(value) for value in curve_payload]
            fft_payload = json.loads(nfft_levels_json)
            if (
                not isinstance(fft_payload, list)
                or not fft_payload
                or any(
                    not isinstance(value, int) or isinstance(value, bool) for value in fft_payload
                )
            ):
                raise ValueError("nfft_levels_json must encode a non-empty integer list")
            nfft_levels = tuple(fft_payload)
        except (json.JSONDecodeError, ValidationError, ValueError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

        identifier = recording_id or str(uuid.uuid4())
        if catalog.get_recording(identifier) is not None:
            raise HTTPException(status_code=409, detail="recording_id is already registered")
        with tempfile.TemporaryDirectory(prefix=".upload-", dir=root) as temporary_directory:
            source_path = Path(temporary_directory) / f"source{suffix}"
            byte_count = 0
            with source_path.open("wb") as target:
                while True:
                    block = file.file.read(_UPLOAD_BLOCK_BYTES)
                    if not block:
                        break
                    byte_count += len(block)
                    if byte_count > upload_limit:
                        raise HTTPException(
                            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            detail=f"audio upload exceeds {upload_limit} bytes",
                        )
                    target.write(block)
            zarr_path = recordings_dir / f"{identifier}.zarr"
            result: IngestedRecording | None = None
            try:
                result = ingest_recording(
                    source_path,
                    zarr_path,
                    recording_asset,
                    curves,
                    chunk_duration_s=chunk_duration_s,
                    nfft_levels=nfft_levels,
                    recording_id=identifier,
                )
                entry = _catalog_entry(result, curves)
                catalog.register_recording(entry)
            except FileExistsError as error:
                raise HTTPException(status_code=409, detail=str(error)) from error
            except IntegrityError as error:
                if result is not None:
                    _remove_ingested_recording(zarr_path)
                raise HTTPException(
                    status_code=409,
                    detail="recording_id is already registered",
                ) from error
            except (OSError, ValueError, ValidationError) as error:
                if result is not None:
                    _remove_ingested_recording(zarr_path)
                raise HTTPException(status_code=422, detail=str(error)) from error
            return _upload_response(result)

    @application.get(
        "/v1/recordings",
        response_model=list[RecordingCatalogEntry],
        tags=["recordings"],
    )
    def list_recordings(
        limit: int = Query(default=100, ge=1, le=500),
    ) -> list[RecordingCatalogEntry]:
        """List recently registered recordings."""
        return catalog.list_recordings(limit=limit)

    @application.get(
        "/v1/recordings/{recording_id}",
        response_model=RecordingCatalogEntry,
        tags=["recordings"],
    )
    def get_recording(recording_id: str) -> RecordingCatalogEntry:
        """Fetch recording metadata and storage locators."""
        entry = catalog.get_recording(recording_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="recording was not found")
        return entry

    @application.get(
        "/v1/recordings/{recording_id}/spectrogram",
        response_model=SpectrogramTileResponse,
        tags=["spectrograms"],
    )
    def spectrogram_tile(
        recording_id: str,
        t0: float = Query(ge=0.0),
        t1: float = Query(gt=0.0),
        fmin: float = Query(ge=0.0),
        fmax: float = Query(gt=0.0),
        level: int | None = Query(default=None, ge=0),
    ) -> SpectrogramTileResponse:
        """Return a downsampled frequency/time viewport from the PSD pyramid."""
        entry = _require_recording(catalog, recording_id)
        zarr_path = _catalog_path(entry.zarr_path, recordings_dir)
        try:
            tile = read_spectrogram_tile(
                zarr_path,
                t0=t0,
                t1=t1,
                fmin=fmin,
                fmax=fmax,
                level=level,
            )
        except (OSError, ValueError, KeyError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        return _tile_response(recording_id, tile)

    @application.get(
        "/v1/recordings/{recording_id}/hmd",
        response_model=HybridMillidecadeSpectrum,
        tags=["spectrograms"],
    )
    def recording_hmd(
        recording_id: str,
        channel_index: int = Query(default=0, ge=0),
        averaging_window_s: float = Query(default=60.0, gt=0.0, le=3600.0),
        f_min_hz: float = Query(default=1.0, ge=1.0),
        f_max_hz: float | None = Query(default=None, gt=1.0),
    ) -> HybridMillidecadeSpectrum:
        """Compute Hybrid Millidecade Spectra (HMD) for an ingested recording."""
        entry = _require_recording(catalog, recording_id)
        if channel_index >= len(entry.recording_asset.channels):
            raise HTTPException(status_code=422, detail="channel_index out of range")
        zarr_path = _catalog_path(entry.zarr_path, recordings_dir)
        try:
            return compute_hmd_from_zarr(
                zarr_path,
                recording_id=recording_id,
                start_time_utc=entry.recording_asset.deployment.deployment_start,
                sample_rate_hz=float(entry.sample_rate_hz),
                channel_index=channel_index,
                averaging_window_s=averaging_window_s,
                f_min_hz=f_min_hz,
                f_max_hz=f_max_hz,
            )
        except (OSError, ValueError, KeyError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @application.post(
        "/v1/recordings/{recording_id}/sanitize",
        response_model=SanitizerResponse,
        tags=["sanitization"],
    )
    def sanitize_recording(
        recording_id: str,
        body: SanitizerRequest,
    ) -> SanitizerResponse:
        """Preview notch filtering or persist a separate sanitized derivative."""
        entry = _require_recording(catalog, recording_id)
        zarr_path = _catalog_path(entry.zarr_path, recordings_dir)
        source_group = zarr.open_group(str(zarr_path), mode="r")
        source_samples = _zarr_array(_zarr_group(source_group, "audio"), "samples")
        sample_rate = float(entry.sample_rate_hz)
        sample_count = entry.sample_count
        preview_start = round(body.preview_start_s * sample_rate)
        preview_end = min(
            sample_count,
            preview_start + max(1, round(body.preview_duration_s * sample_rate)),
        )
        if preview_start >= sample_count or preview_end <= preview_start:
            raise HTTPException(status_code=422, detail="preview window is outside the recording")
        preview_values = (preview_end - preview_start) * len(entry.recording_asset.channels)
        if preview_values > _MAX_PREVIEW_VALUES:
            raise HTTPException(
                status_code=413,
                detail="preview window is too large; request a shorter duration",
            )
        preview = np.asarray(source_samples[preview_start:preview_end, :], dtype=np.float64)
        detection_limit = max(
            1,
            _MAX_PREVIEW_VALUES // len(entry.recording_asset.channels),
        )
        detection_count = min(
            sample_count,
            max(preview.shape[0], min(round(sample_rate * 60.0), detection_limit)),
        )
        detection = np.asarray(source_samples[:detection_count, :], dtype=np.float64)
        scrub = scrub_audio(detection, sample_rate, entry.recording_asset, body.config)
        sections = notch_filter_sections(
            scrub.notched_frequencies_hz,
            body.config.notch_quality_factor,
            sample_rate,
        )
        after = apply_notch_filter(preview, sections) if sections is not None else preview.copy()
        preview_stride = max(1, math.ceil(preview.shape[0] / 1024))
        preview_times = (
            np.arange(preview_start, preview_end, preview_stride, dtype=np.float64) / sample_rate
        )
        before_preview = preview[::preview_stride, :]
        after_preview = after[::preview_stride, :]
        derivative_id: str | None = None
        sanitized_asset: RecordingAsset | None = None
        if body.apply:
            derivative_id = str(uuid.uuid4())
            derivative_path = recordings_dir / f"{derivative_id}.zarr"
            with tempfile.TemporaryDirectory(prefix=".sanitize-", dir=root) as temporary_directory:
                audio_output = Path(temporary_directory) / "sanitized.wav"
                _write_sanitized_wav(
                    source_samples,
                    audio_output,
                    sample_rate,
                    scrub.notched_frequencies_hz,
                    body.config.notch_quality_factor,
                    chunk_seconds=30.0,
                )
                input_asset = sanitized_recording_asset(
                    entry.recording_asset,
                    body.config,
                    output_file_uri=audio_output.resolve().as_uri(),
                    output_checksum_sha256=_sha256_file(audio_output),
                    bit_depth=32,
                )
                registered = False
                try:
                    result = ingest_recording(
                        audio_output,
                        derivative_path,
                        input_asset,
                        entry.calibration_curves,
                        recording_id=derivative_id,
                    )
                    catalog.register_recording(_catalog_entry(result, entry.calibration_curves))
                    registered = True
                finally:
                    if not registered:
                        _remove_ingested_recording(derivative_path)
                sanitized_asset = result.recording_asset

        return SanitizerResponse(
            recording_id=recording_id,
            privacy_status=(
                sanitized_asset.privacy_status.value
                if sanitized_asset is not None
                else "preview_only"
            ),
            notched_frequencies_hz=list(scrub.notched_frequencies_hz),
            preview_time_s=[float(value) for value in preview_times],
            before_samples=_to_channel_lists(before_preview),
            after_samples=_to_channel_lists(after_preview),
            sanitized_deployment=scrub.sanitized_deployment.model_dump(mode="json"),
            derivative_recording_id=derivative_id,
            recording_asset=sanitized_asset,
        )

    @application.post(
        "/v1/mystery-annotations",
        response_model=MysteryAnnotationRecord,
        status_code=status.HTTP_201_CREATED,
        tags=["mystery annotations"],
    )
    def create_mystery_annotation(payload: MysteryAnnotationCreate) -> MysteryAnnotationRecord:
        """Create a provisional biological annotation with multimodal evidence."""
        if catalog.get_recording(payload.recording_id) is None:
            raise HTTPException(status_code=404, detail="recording was not found")
        try:
            return catalog.create(payload)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @application.get(
        "/v1/mystery-annotations",
        response_model=MysteryListResponse,
        tags=["mystery annotations"],
    )
    def list_mystery_annotations(
        recording_id: str | None = None,
        limit: int = Query(default=100, ge=1, le=500),
    ) -> MysteryListResponse:
        """List mystery annotations, optionally filtered by recording."""
        return MysteryListResponse(items=catalog.list(recording_id=recording_id, limit=limit))

    @application.get(
        "/v1/mystery-annotations/{annotation_id}",
        response_model=MysteryAnnotationRecord,
        tags=["mystery annotations"],
    )
    def get_mystery_annotation(annotation_id: str) -> MysteryAnnotationRecord:
        """Fetch one mystery annotation and its review history."""
        record = catalog.get(annotation_id)
        if record is None:
            raise HTTPException(status_code=404, detail="annotation was not found")
        return record

    @application.put(
        "/v1/mystery-annotations/{annotation_id}",
        response_model=MysteryAnnotationRecord,
        tags=["mystery annotations"],
    )
    def update_mystery_annotation(
        annotation_id: str,
        payload: MysteryAnnotationUpdate,
    ) -> MysteryAnnotationRecord:
        """Update evidence and annotation details for an existing mystery."""
        try:
            record = catalog.update(annotation_id, payload)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        if record is None:
            raise HTTPException(status_code=404, detail="annotation was not found")
        return record

    @application.post(
        "/v1/mystery-annotations/{annotation_id}/reviews",
        response_model=MysteryAnnotationRecord,
        tags=["mystery annotations"],
    )
    def add_expert_review(
        annotation_id: str,
        review: ExpertReview,
    ) -> MysteryAnnotationRecord:
        """Record an expert's proposed code and refresh the consensus state."""
        record = catalog.add_review(annotation_id, review)
        if record is None:
            raise HTTPException(status_code=404, detail="annotation was not found")
        return record

    @application.delete(
        "/v1/mystery-annotations/{annotation_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        tags=["mystery annotations"],
    )
    def delete_mystery_annotation(annotation_id: str) -> None:
        """Delete a mystery annotation and its evidence/review record."""
        if not catalog.delete(annotation_id):
            raise HTTPException(status_code=404, detail="annotation was not found")

    return application


def _catalog_entry(
    result: IngestedRecording,
    calibration_curves: list[CalibrationCurve],
) -> RecordingCatalogEntry:
    """Construct persistent catalog metadata from a completed ingestion."""
    root = zarr.open_group(str(result.zarr_path), mode="r")
    return RecordingCatalogEntry(
        recording_id=result.recording_id,
        zarr_path=str(result.zarr_path),
        item_path=str(result.item_path),
        metadata_path=str(result.metadata_path),
        recording_asset=result.recording_asset,
        calibration_curves=calibration_curves,
        sample_rate_hz=_numeric_attribute(root, "sample_rate_hz"),
        sample_count=_integer_attribute(root, "sample_count"),
    )


def _upload_response(result: IngestedRecording) -> RecordingUploadResponse:
    """Format the ingestion result for a JSON API response."""
    return RecordingUploadResponse(
        recording_id=result.recording_id,
        recording_asset=result.recording_asset,
        stac_item=result.stac_item.to_dict(),
        zarr_uri=result.zarr_path.as_uri(),
        stac_item_uri=result.item_path.as_uri(),
    )


def _tile_response(recording_id: str, tile: SpectrogramTile) -> SpectrogramTileResponse:
    """Wrap a numerical tile with the requested recording ID."""
    return SpectrogramTileResponse(
        recording_id=recording_id,
        level=tile.level,
        frequency_hz=tile.frequency_hz,
        time_s=tile.time_s,
        channel_types=tile.channel_types,
        units_by_channel=tile.units_by_channel,
        psd_db=tile.psd_db,
    )


def _require_recording(catalog: MysteryDatabase, recording_id: str) -> RecordingCatalogEntry:
    """Get a registered recording or return a typed 404."""
    entry = catalog.get_recording(recording_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="recording was not found")
    return entry


def _catalog_path(path: str, root: Path) -> Path:
    """Resolve a database path and refuse locations outside the configured vault."""
    resolved = Path(path).resolve(strict=True)
    try:
        resolved.relative_to(root.resolve())
    except ValueError as error:
        raise HTTPException(status_code=400, detail="catalog path is outside the vault") from error
    return resolved


def _numeric_attribute(group: zarr.Group, name: str) -> float:
    """Read a finite numeric value from Zarr metadata."""
    value = group.attrs[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Zarr attribute {name!r} must be numeric")
    if not math.isfinite(value):
        raise ValueError(f"Zarr attribute {name!r} must be finite")
    return float(value)


def _integer_attribute(group: zarr.Group, name: str) -> int:
    """Read an integer value from Zarr metadata without truncation."""
    value = group.attrs[name]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Zarr attribute {name!r} must be an integer")
    return value


def _write_sanitized_wav(
    source_samples: zarr.Array[Any],
    output_path: Path,
    sample_rate_hz: float,
    frequencies_hz: list[float] | tuple[float, ...],
    quality_factor: float,
    *,
    chunk_seconds: float,
) -> None:
    """Write a zero-phase filtered float WAV using overlapped Zarr reads."""
    sample_count, channel_count = source_samples.shape
    rate = round(sample_rate_hz)
    sections = notch_filter_sections(frequencies_hz, quality_factor, sample_rate_hz)
    if sections is None:
        guard_samples = 0
    else:
        lowest_frequency = min(frequencies_hz)
        guard_seconds = max(0.25, 8.0 * quality_factor / (math.pi * lowest_frequency))
        guard_samples = math.ceil(guard_seconds * sample_rate_hz)
    chunk_samples = max(
        1,
        min(
            round(chunk_seconds * sample_rate_hz),
            _MAX_FILTER_VALUES // channel_count,
        ),
    )
    with sf.SoundFile(
        str(output_path),
        mode="w",
        samplerate=rate,
        channels=channel_count,
        format="WAV",
        subtype="FLOAT",
    ) as output:
        for start in range(0, sample_count, chunk_samples):
            end = min(start + chunk_samples, sample_count)
            read_start = max(0, start - guard_samples)
            read_end = min(sample_count, end + guard_samples)
            block = np.asarray(source_samples[read_start:read_end, :], dtype=np.float64)
            filtered = apply_notch_filter(block, sections) if sections is not None else block
            left = start - read_start
            right = left + end - start
            output.write(np.asarray(filtered[left:right, :], dtype=np.float32))


def _to_channel_lists(samples: np.ndarray) -> list[list[float]]:
    """Transpose a time-major sample preview into channel-major JSON."""
    return [
        [float(value) for value in samples[:, channel_index]]
        for channel_index in range(samples.shape[1])
    ]


def _sha256_file(path: Path) -> str:
    """Hash a temporary audio file in bounded blocks."""
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(_UPLOAD_BLOCK_BYTES), b""):
            checksum.update(block)
    return checksum.hexdigest()


def _remove_ingested_recording(zarr_path: Path) -> None:
    """Remove only a derivative created by this request after catalog failure."""
    if zarr_path.is_dir():
        import shutil

        shutil.rmtree(zarr_path)
    for suffix in ("item.json", "asset.json"):
        sidecar = zarr_path.with_name(f"{zarr_path.name}.{suffix}")
        if sidecar.exists():
            sidecar.unlink()


app = create_app()
