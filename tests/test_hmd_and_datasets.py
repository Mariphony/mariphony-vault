"""Deterministic unit & API tests for HMD conversion and public dataset connectors."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np
import pytest
import zarr
from api.main import create_app
from fastapi.testclient import TestClient
from sqlalchemy import URL

from conftest import RecordingFactory
from mariphony_vault.cli import main as cli_main
from mariphony_vault.datasets import (
    DATASET_CATALOG,
    DatasetId,
    download_dataset_asset,
    list_datasets,
    resolve_asset_url,
)
from mariphony_vault.hmd import (
    compute_hmd_spectrum,
    export_hmd_csv,
    export_hmd_zarr,
)


def test_hmd_converter_and_zarr_csv_export(tmp_path: Path) -> None:
    fs = 4000.0
    t = np.arange(int(fs * 4.0)) / fs
    # 100 Hz whale tone (1 Pa RMS -> 120 dB re 1 uPa) + 1200 Hz broadband component
    sig = np.sqrt(2.0) * np.sin(2.0 * np.pi * 100.0 * t) + 0.1 * np.sin(2.0 * np.pi * 1200.0 * t)
    hmd = compute_hmd_spectrum(
        sig,
        sample_rate_hz=fs,
        recording_id="rec-001",
        product_id="hmd-001",
        start_time_utc=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
        averaging_window_s=2.0,
        f_min_hz=1.0,
        f_max_hz=2000.0,
    )
    assert len(hmd.psd_db) == 2
    assert hmd.frequency_hz[0] == 1.0
    assert hmd.frequency_hz[434] == 435.0
    assert hmd.frequency_hz[435] > 435.0
    # 100 Hz bin should show a strong spectral peak near 120 dB re 1 uPa^2/Hz
    idx_100 = hmd.frequency_hz.index(100.0)
    assert hmd.psd_db[0][idx_100] > 115.0

    z_out = export_hmd_zarr(hmd, tmp_path / "out.hmd.zarr")
    g = zarr.open_group(str(z_out), mode="r")
    assert g.attrs["Conventions"] == "CF-1.8, ACDD-1.3"
    assert g.attrs["iso18405_quantity"] == "sound_pressure_level"

    c_out = export_hmd_csv(hmd, tmp_path / "out.hmd.csv")
    assert c_out.is_file()
    lines = c_out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3  # header + 2 time bins


def test_dataset_connectors_mocked_download_resume_and_sha256(tmp_path: Path) -> None:
    assert len(list_datasets()) == 5
    assert DATASET_CATALOG[DatasetId.NOAA_SOUNDCOOP].doi == "10.25921/PF0H-SQ72"
    assert DATASET_CATALOG[DatasetId.REEFSET].doi == "10.1098/rstb.2024.0280"
    assert DATASET_CATALOG[DatasetId.WATKINS].doi == "10.1121/2.0000358"
    assert DATASET_CATALOG[DatasetId.SHIPSEAR].doi == "10.1016/j.apacoust.2016.06.008"

    url = resolve_asset_url(DatasetId.NOAA_SOUNDCOOP, "sanctsound/sb01/sample.nc")
    assert (
        url == "https://storage.googleapis.com/noaa-passive-bioacoustic/sanctsound/sb01/sample.nc"
    )

    payload = b"MARIPHONY-MOCK-OCEAN-HMD-PAYLOAD-0123456789"
    expected_sha = hashlib.sha256(payload).hexdigest()

    def handler(request: httpx.Request) -> httpx.Response:
        rng_hdr = request.headers.get("Range")
        if rng_hdr and rng_hdr.startswith("bytes="):
            start = int(rng_hdr.removeprefix("bytes=").rstrip("-"))
            return httpx.Response(206, content=payload[start:])
        return httpx.Response(200, content=payload)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        # 1. Partial file triggers HTTP 206 resume
        part = tmp_path / "noaa-soundcoop" / "sanctsound" / "sb01" / "sample.nc.part"
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(payload[:10])

        res = download_dataset_asset(
            DatasetId.NOAA_SOUNDCOOP,
            "sanctsound/sb01/sample.nc",
            tmp_path,
            expected_sha256=expected_sha,
            client=client,
        )
        assert res.resumed is True
        assert res.from_cache is False
        assert res.sha256 == expected_sha
        assert res.local_path.read_bytes() == payload

        # 2. Second call hits cache with zero network transfer
        cached = download_dataset_asset(
            DatasetId.NOAA_SOUNDCOOP,
            "sanctsound/sb01/sample.nc",
            tmp_path,
            expected_sha256=expected_sha,
            client=client,
        )
        assert cached.from_cache is True

        # 3. Bad SHA-256 raises ValueError
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            download_dataset_asset(
                DatasetId.MBARI_PACIFIC_SOUND,
                "2026/01/test.wav",
                tmp_path,
                expected_sha256="0" * 64,
                client=client,
            )


def test_cli_datasets_and_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["datasets"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert len(listed) == 5

    assert cli_main(["fetch", "mbari-pacific-sound", "2026/01/mars.wav"]) == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["mode"] == "dry-run"
    assert "pacific-sound-16khz.s3.amazonaws.com" in dry["url"]


def test_hmd_api_endpoint_on_ingested_recording(
    tmp_path: Path,
    make_recording: RecordingFactory,
) -> None:
    audio_path, asset, curves, _ = make_recording()
    app = create_app(
        data_dir=tmp_path / "vault",
        database_url=URL.create("sqlite+pysqlite", database=str(tmp_path / "catalog.sqlite3")),
    )
    with TestClient(app) as client:
        up = client.post(
            "/v1/recordings",
            files={"file": (audio_path.name, audio_path.read_bytes(), "audio/wav")},
            data={
                "recording_id": "rec-hmd-api",
                "recording_asset_json": asset.model_dump_json(),
                "calibration_curves_json": json.dumps([c.model_dump(mode="json") for c in curves]),
                "chunk_duration_s": "1",
                "nfft_levels_json": "[256, 512]",
            },
        )
        assert up.status_code == 201, up.text

        resp = client.get(
            "/v1/recordings/rec-hmd-api/hmd",
            params={"averaging_window_s": 1.0, "f_min_hz": 1.0, "f_max_hz": 1000.0},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["recording_id"] == "rec-hmd-api"
        assert body["unit"] == "dB re 1 uPa^2/Hz"
        assert body["frequency_hz"][0] == 1.0
        assert len(body["psd_db"]) >= 1
