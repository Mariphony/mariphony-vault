"""Anonymous HTTPS public dataset connectors with resume & SHA-256 checks.

Provides standardized, credential-free access descriptors and resumable local
caching for five flagship open marine bioacoustics archives:

- NOAA NCEI SoundCoop / Passive Bioacoustic GCP (DOI: 10.25921/PF0H-SQ72)
- MBARI Pacific Sound Open AWS S3 (`pacific-sound-16khz` / `256khz`)
- ReefSet (Williams et al., 2025, DOI: 10.1098/rstb.2024.0280)
- Watkins Marine Mammal Sound Database (Sayigh et al., 2016, DOI: 10.1121/2.0000358)
- ShipsEar (Santos-Dominguez et al., 2016, DOI: 10.1016/j.apacoust.2016.06.008)
"""

from __future__ import annotations

import hashlib
from enum import StrEnum
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict, Field


class DatasetId(StrEnum):
    """Canonical identifiers for supported public ocean sound archives."""

    NOAA_SOUNDCOOP = "noaa-soundcoop"
    MBARI_PACIFIC_SOUND = "mbari-pacific-sound"
    REEFSET = "reefset"
    WATKINS = "watkins"
    SHIPSEAR = "shipsear"


class DatasetDescriptor(BaseModel):
    """Immutable metadata and anonymous HTTPS root for a public archive."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_id: DatasetId
    title: str
    doi: str | None = None
    citation: str
    base_url: str
    alternate_urls: tuple[str, ...] = ()
    format_summary: str
    license_summary: str


class DownloadResult(BaseModel):
    """Result metadata for a cached or freshly streamed dataset asset."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: DatasetId
    url: str
    local_path: Path
    bytes_written: int = Field(ge=0)
    sha256: str
    resumed: bool
    from_cache: bool


DATASET_CATALOG: dict[DatasetId, DatasetDescriptor] = {
    DatasetId.NOAA_SOUNDCOOP: DatasetDescriptor(
        dataset_id=DatasetId.NOAA_SOUNDCOOP,
        title="NOAA NCEI SoundCoop / Passive Bioacoustic Archive (GCP)",
        doi="10.25921/PF0H-SQ72",
        citation="NOAA NCEI Passive Acoustic Data Archive (DOI: 10.25921/PF0H-SQ72)",
        base_url="https://storage.googleapis.com/noaa-passive-bioacoustic",
        format_summary="Hybrid Millidecade Spectra (NetCDF) & calibrated WAV/FLAC",
        license_summary="Public Domain (U.S. Government Work)",
    ),
    DatasetId.MBARI_PACIFIC_SOUND: DatasetDescriptor(
        dataset_id=DatasetId.MBARI_PACIFIC_SOUND,
        title="MBARI Pacific Sound Open Archive (AWS Open Data)",
        doi=None,
        citation="Monterey Bay Aquarium Research Institute (MBARI) Pacific Sound Archive",
        base_url="https://pacific-sound-16khz.s3.amazonaws.com",
        alternate_urls=("https://pacific-sound-256khz.s3.amazonaws.com",),
        format_summary="16 kHz / 256 kHz MARS cabled hydrophone WAV & HMD NetCDF",
        license_summary="CC-BY-4.0 / MBARI Open Data",
    ),
    DatasetId.REEFSET: DatasetDescriptor(
        dataset_id=DatasetId.REEFSET,
        title="ReefSet Global Coral Reef Bioacoustics Benchmark",
        doi="10.1098/rstb.2024.0280",
        citation="Williams et al. (2025), Phil. Trans. R. Soc. B (DOI: 10.1098/rstb.2024.0280)",
        base_url="https://zenodo.org/records",
        format_summary="Annotated tropical coral reef biophony & restoration WAV clips",
        license_summary="CC-BY-4.0",
    ),
    DatasetId.WATKINS: DatasetDescriptor(
        dataset_id=DatasetId.WATKINS,
        title="Watkins Marine Mammal Sound Database (WHOI)",
        doi="10.1121/2.0000358",
        citation="Sayigh et al. (2016), Proc. Mtgs. Acoust. (DOI: 10.1121/2.0000358)",
        base_url="https://cis.whoi.edu/science/B/whalesounds",
        format_summary="Curated multi-species marine mammal vocalization recordings",
        license_summary="Research / Educational Open Access (WHOI)",
    ),
    DatasetId.SHIPSEAR: DatasetDescriptor(
        dataset_id=DatasetId.SHIPSEAR,
        title="ShipsEar Underwater Vessel Radiated Noise Database",
        doi="10.1016/j.apacoust.2016.06.008",
        citation=(
            "Santos-Dominguez et al. (2016), Applied Acoustics "
            "(DOI: 10.1016/j.apacoust.2016.06.008)"
        ),
        base_url="https://atlanttic.uvigo.es/underwaternoise",
        format_summary="Labeled vessel classes & coastal ambient noise WAV recordings",
        license_summary="Open Research Dataset (University of Vigo)",
    ),
}


def list_datasets() -> list[DatasetDescriptor]:
    """Return all registered public marine bioacoustics dataset descriptors."""
    return list(DATASET_CATALOG.values())


def get_dataset_descriptor(dataset_id: DatasetId) -> DatasetDescriptor:
    """Return the descriptor for a registered public dataset."""
    return DATASET_CATALOG[dataset_id]


def resolve_asset_url(dataset_id: DatasetId, asset_path: str) -> str:
    """Build a normalized anonymous HTTPS URL for an asset inside a dataset."""
    clean = asset_path.lstrip("/")
    if not clean or ".." in Path(clean).parts:
        raise ValueError("asset_path must be a non-empty relative path without '..'")
    base = DATASET_CATALOG[dataset_id].base_url.rstrip("/")
    return f"{base}/{clean}"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset_asset(
    dataset_id: DatasetId,
    asset_path: str,
    cache_dir: Path,
    *,
    expected_sha256: str | None = None,
    client: httpx.Client | None = None,
    timeout_s: float = 30.0,
) -> DownloadResult:
    """Stream-download a public dataset asset with HTTP Range resume & SHA-256 check.

    Parameters
    ----------
    dataset_id : DatasetId
        Target public dataset identifier.
    asset_path : str
        Relative path of the object inside the dataset root.
    cache_dir : Path
        Local directory for cached downloads.
    expected_sha256 : str, optional
        Expected lowercase hex SHA-256 digest. Raises ``ValueError`` on mismatch.
    client : httpx.Client, optional
        Optional pre-configured ``httpx.Client`` (used for deterministic testing
        with ``httpx.MockTransport`` or connection pooling).
    timeout_s : float, optional
        Network timeout in seconds when creating an internal client.

    Returns
    -------
    DownloadResult
        Local path, byte count, verified SHA-256 digest, and cache/resume flags.
    """
    url = resolve_asset_url(dataset_id, asset_path)
    target = cache_dir / dataset_id.value / Path(asset_path.lstrip("/"))
    target.parent.mkdir(parents=True, exist_ok=True)
    part_path = target.with_suffix(target.suffix + ".part")

    if target.is_file():
        digest = _sha256_file(target)
        if expected_sha256 is None or digest == expected_sha256.lower():
            return DownloadResult(
                dataset_id=dataset_id,
                url=url,
                local_path=target,
                bytes_written=target.stat().st_size,
                sha256=digest,
                resumed=False,
                from_cache=True,
            )

    existing_bytes = part_path.stat().st_size if part_path.is_file() else 0
    headers: dict[str, str] = {}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"

    owns_client = client is None
    http = client if client is not None else httpx.Client(timeout=timeout_s, follow_redirects=True)
    resumed = False
    try:
        with http.stream("GET", url, headers=headers) as response:
            response.raise_for_status()
            if response.status_code == 206 and existing_bytes > 0:
                mode = "ab"
                resumed = True
            else:
                mode = "wb"
            with part_path.open(mode) as out_handle:
                for chunk in response.iter_bytes(chunk_size=65536):
                    out_handle.write(chunk)
    finally:
        if owns_client:
            http.close()

    digest = _sha256_file(part_path)
    if expected_sha256 is not None and digest != expected_sha256.lower():
        part_path.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 mismatch for {url}: expected {expected_sha256.lower()}, got {digest}"
        )

    part_path.replace(target)
    return DownloadResult(
        dataset_id=dataset_id,
        url=url,
        local_path=target,
        bytes_written=target.stat().st_size,
        sha256=digest,
        resumed=resumed,
        from_cache=False,
    )
