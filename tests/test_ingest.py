"""Tests for Zarr ingestion and calibrated spectrogram output."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import zarr
from pytest import raises

from conftest import RecordingFactory
from mariphony_vault.ingest.pipeline import ingest_recording, read_spectrogram_tile


def test_ingestion_writes_chunked_audio_calibrated_tiles_and_valid_stac(
    tmp_path: Path,
    make_recording: RecordingFactory,
) -> None:
    """A synthetic synchronized recording becomes a valid, tiled STAC asset."""
    audio_path, asset, curves, _ = make_recording()
    result = ingest_recording(
        audio_path,
        tmp_path / "ingested.zarr",
        asset,
        curves,
        chunk_duration_s=1.0,
        nfft_levels=(256, 512),
        frame_batch_size=16,
    )

    root = zarr.open_group(str(result.zarr_path), mode="r")
    audio_group = cast(zarr.Group, root["audio"])
    samples = cast(zarr.Array[Any], audio_group["samples"])
    assert samples.shape == (16_384, 3)
    assert samples.chunks[0] == 4096
    result.stac_item.validate()
    assert result.stac_item.id == result.recording_id
    assert str(result.recording_asset.file_uri) == result.zarr_path.as_uri()

    tile = read_spectrogram_tile(
        result.zarr_path,
        t0=0.0,
        t1=4.0,
        fmin=300.0,
        fmax=800.0,
    )
    assert tile.level in {0, 1}
    assert len(tile.psd_db) == 3
    assert tile.channel_types[0] == "hydrophone_pressure"
    assert tile.units_by_channel[0] == "dB re 1 uPa^2/Hz"
    assert tile.frequency_hz
    assert tile.time_s
    assert all(value == value for channel in tile.psd_db for row in channel for value in row)

    with raises(ValueError, match="does not overlap"):
        read_spectrogram_tile(
            result.zarr_path,
            t0=50.0,
            t1=60.0,
            fmin=300.0,
            fmax=800.0,
        )
