"""HTTP integration tests for recording and mystery-evidence endpoints."""

from __future__ import annotations

import json
from pathlib import Path

from api.main import create_app
from fastapi.testclient import TestClient
from sqlalchemy import URL

from conftest import RecordingFactory


def test_upload_tiles_sanitization_and_mystery_workflow(
    tmp_path: Path,
    make_recording: RecordingFactory,
) -> None:
    """Exercise upload, bounded tiles, sanitized derivative, and expert consensus."""
    audio_path, asset, curves, _ = make_recording()
    application = create_app(
        data_dir=tmp_path / "vault",
        database_url=URL.create(
            "sqlite+pysqlite",
            database=str(tmp_path / "catalog.sqlite3"),
        ),
    )
    with TestClient(application) as client:
        uploaded = client.post(
            "/v1/recordings",
            files={
                "file": (
                    audio_path.name,
                    audio_path.read_bytes(),
                    "audio/wav",
                )
            },
            data={
                "recording_asset_json": asset.model_dump_json(),
                "calibration_curves_json": json.dumps(
                    [curve.model_dump(mode="json") for curve in curves]
                ),
                "recording_id": "reef-array-001",
                "chunk_duration_s": "1",
                "nfft_levels_json": "[256, 512]",
            },
        )
        assert uploaded.status_code == 201, uploaded.text
        recording = uploaded.json()
        assert recording["recording_id"] == "reef-array-001"
        assert recording["stac_item"]["id"] == "reef-array-001"
        assert recording["recording_asset"]["privacy_status"] == "raw"

        tile_response = client.get(
            "/v1/recordings/reef-array-001/spectrogram",
            params={"t0": 0, "t1": 4, "fmin": 300, "fmax": 800},
        )
        assert tile_response.status_code == 200, tile_response.text
        tile = tile_response.json()
        assert tile["recording_id"] == "reef-array-001"
        assert len(tile["psd_db"]) == 3
        assert tile["units_by_channel"][0] == "dB re 1 uPa^2/Hz"
        assert tile["frequency_hz"]
        assert tile["time_s"]

        preview = client.post(
            "/v1/recordings/reef-array-001/sanitize",
            json={
                "config": {
                    "tonal_frequencies_hz": [440.0],
                    "auto_detect_tonals": False,
                    "coordinate_grid_deg": 0.1,
                    "timestamp_grid_s": 86_400.0,
                },
                "preview_start_s": 0.5,
                "preview_duration_s": 1.0,
                "apply": True,
            },
        )
        assert preview.status_code == 200, preview.text
        sanitized = preview.json()
        assert sanitized["notched_frequencies_hz"] == [440.0]
        assert sanitized["privacy_status"] == "defense_sanitized"
        assert len(sanitized["before_samples"]) == 3
        assert len(sanitized["after_samples"]) == 3
        assert (
            len(sanitized["before_samples"][0])
            == len(sanitized["after_samples"][0])
            == len(sanitized["preview_time_s"])
        )
        assert sanitized["recording_asset"]["privacy_status"] == "defense_sanitized"
        derivative_id = sanitized["derivative_recording_id"]
        assert derivative_id
        assert client.get(f"/v1/recordings/{derivative_id}").status_code == 200

        annotation_payload = {
            "recording_id": "reef-array-001",
            "annotation": {
                "start_time_s": 1.0,
                "end_time_s": 1.4,
                "min_frequency_hz": 850.0,
                "max_frequency_hz": 950.0,
                "sound_code": "BIO.MYSTERY.COASTAL.FISH_LIKE",
                "sound_type": "unknown pulsed call",
                "behavioral_context": "unresolved",
                "confidence_score": 0.65,
                "annotator_type": "human_expert",
                "evidence_links": ["https://example.test/evidence/frame-001.jpg"],
            },
            "visual_camera_frame_uris": ["https://example.test/evidence/frame-001.jpg"],
            "edna_voucher_ids": ["voucher-2024-001"],
        }
        created = client.post("/v1/mystery-annotations", json=annotation_payload)
        assert created.status_code == 201, created.text
        record = created.json()
        annotation_id = record["annotation_id"]
        assert record["consensus_status"] == "pending"
        assert record["edna_voucher_ids"] == ["voucher-2024-001"]

        for reviewer_id in ("expert-a", "expert-b"):
            reviewed = client.post(
                f"/v1/mystery-annotations/{annotation_id}/reviews",
                json={
                    "reviewer_id": reviewer_id,
                    "proposed_code": "BIO.MYSTERY.COASTAL.FISH_LIKE",
                    "confidence_score": 0.9,
                    "rationale": "Evidence is consistent with the provisional fish-like call.",
                },
            )
            assert reviewed.status_code == 200, reviewed.text
        assert reviewed.json()["consensus_status"] == "consensus_reached"
        assert client.get(f"/v1/mystery-annotations/{annotation_id}").status_code == 200
        assert client.delete(f"/v1/mystery-annotations/{annotation_id}").status_code == 204
        assert client.get(f"/v1/mystery-annotations/{annotation_id}").status_code == 404


def test_api_health_and_openapi_are_available(tmp_path: Path) -> None:
    """The service exposes health and generated OpenAPI metadata."""
    application = create_app(
        data_dir=tmp_path / "vault",
        database_url=URL.create(
            "sqlite+pysqlite",
            database=str(tmp_path / "catalog.sqlite3"),
        ),
    )
    with TestClient(application) as client:
        assert client.get("/health").json() == {"status": "ok"}
        schema = client.get("/openapi.json")
        assert schema.status_code == 200
        assert "/v1/recordings/{recording_id}/spectrogram" in schema.json()["paths"]
