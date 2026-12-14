# mariphony-vault

Cloud-native storage and privacy-aware catalog services for Mariphony ocean
acoustic recordings. Requires Python 3.11 or newer and depends on the sibling
[`mariphony-spec`](../mariphony-spec) and
[`mariphony-physics`](../mariphony-physics) projects.

## Development

From this repository, install the package and test tools:

```powershell
uv sync --extra dev
```

Run the API from the repository root:

```powershell
uv run uvicorn api.main:app --reload
```

The service listens at `http://127.0.0.1:8000`; OpenAPI documentation is at
`http://127.0.0.1:8000/docs`. Set `MARIPHONY_VAULT_DATA_DIR` to choose the
directory for Zarr recordings and the SQLite atlas database. Set
`MARIPHONY_DATABASE_URL` to use a PostgreSQL SQLAlchemy URL; install the
`postgres` extra to use psycopg.

The API accepts WAV/FLAC uploads at `POST /v1/recordings` as multipart fields:
`file`, `recording_asset_json`, and `calibration_curves_json` (a JSON array of
per-channel calibration curves). Spectrograms are served from
`GET /v1/recordings/{id}/spectrogram`; `POST /v1/recordings/{id}/sanitize`
returns a bounded preview and can persist a separate sanitized derivative.
Mystery annotations and expert reviews are managed under
`/v1/mystery-annotations`.

```powershell
uv run pytest
uv run mypy
uv run ruff check .
```

## Storage and privacy notes

Ingestion streams source samples into chunked Zarr arrays and computes
calibration-aware PSD spectrogram levels. Each recording retains its
`RecordingAsset`, calibration curves, and STAC Item. Spectrogram responses are
bounded tiles, not raw audio downloads.

The scrubber removes configured or persistent narrowband tones and coarsens
deployment coordinates and timestamps. Sanitization creates a separate
derivative; original recordings are not overwritten. The notch frequencies
and privacy grid sizes are recorded with the derivative. This workflow is a
technical privacy control, not a substitute for authorization, classification
review, or human validation before release.