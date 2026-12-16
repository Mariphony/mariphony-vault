# mariphony-vault

**Cloud-native Zarr/STAC ocean sound archive, defense/privacy acoustic sanitizer, and mystery-sound atlas API.**

Petabytes of coastal and deep-ocean hydrophone data remain locked offline due to unstandardized storage, slow monolithic WAV files, and naval/defense sensitivity around narrowband machinery tonals and exact sensor coordinates. `mariphony-vault` ingests calibrated multi-channel audio into chunked Zarr v2/v3 stores with multi-resolution spectrogram pyramids and STAC catalogs, scrubs sensitive narrowband tonals + coordinates into `DEFENSE_SANITIZED` assets, and serves a FastAPI (`:8001`) atlas for collaborative `BIO.MYSTERY.*` tagging linked to eDNA and optical observations.

---

## Visual Overview

### Live Sound Vault Spectrogram & Atlas Workspace
![Sound Vault 60fps tiled spectrogram workspace with ice colormap and BIO.MYSTERY tagger](docs/assets/vault-spectrogram-atlas.png)
*Live `mariphony-studio` Sound Vault connected to `mariphony-vault :8001`: 60fps tiled spectrogram with calibrated dB colorbar, linear/log frequency axis, gain offset, and box-selection `BIO.MYSTERY.*` annotation capture.*

### Defense Acoustic Scrubber (`DEFENSE_SANITIZED`)
![Before vs after DEFENSE_SANITIZED PSD showing >25 dB narrowband machinery notch](docs/assets/sanitizer_notch_comparison.png)
*Zero-phase IIR notch filtering suppresses persistent narrowband machinery harmonics (`180 / 360 / 540 Hz`) by >25 dB while preserving biological vocalizations (`85 Hz` and `620 Hz`) for open science release.*

---

## Architecture

```mermaid
flowchart LR
    WAV["Calibrated WAV / FLAC<br/>+ mariphony-spec Metadata"] --> ING["ingest/pipeline.py<br/>Zarr Store + PSD Pyramids + STAC"]
    ING --> SCRUB["sanitizer/acoustic_scrubber.py<br/>Tonal Notch + Spatial/Depth Fuzzing"]
    ING & SCRUB --> DB["atlas/mystery_db.py<br/>SQLAlchemy Mystery-Sound & eDNA Links"]
    ING & SCRUB & DB --> API["FastAPI :8001<br/>/v1/recordings · /v1/tiles · /v1/sanitize · /v1/annotations"]
```

---

## Quickstart & API

```bash
uv sync --extra dev
uv run pytest -q

# Start Sound Vault FastAPI server on port 8001
uv run uvicorn api.main:app --host 127.0.0.1 --port 8001
```

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/health` | `GET` | Service readiness probe |
| `/v1/recordings` | `GET` / `POST` | List or ingest calibrated recordings into chunked Zarr + STAC |
| `/v1/recordings/{id}/tile` | `GET` | Serve multi-resolution spectrogram tiles (`level`, `t_start`, `t_end`) |
| `/v1/sanitize/preview` | `POST` | Apply narrowband tonal notching and spatial/depth coarsening (`DEFENSE_SANITIZED`) |
| `/v1/annotations` | `GET` / `POST` | Query and persist `BIO.MYSTERY.*` annotations with eDNA/video links |

---

## Scientific References

| Implemented Capability | Reference |
| :--- | :--- |
| Global biological sound library & `BIO.MYSTERY.*` cataloging | Parsons, M. J. G., Lin, T.-H., Mooney, T. A., Erbe, C., Juanes, F., Lammers, M., Li, S., Linke, S., Looby, A., Nedelec, S. L., Van Opzeeland, I., Radford, C., Rice, A. N., Sayigh, L., Stanley, J., Urban, E., & Di Iorio, L. (2022). Sounding the Call for a Global Library of Underwater Biological Sounds. *Frontiers in Ecology and Evolution*, 10, 810156. https://doi.org/10.3389/fevo.2022.810156 |
| Ocean Sound EOV archive & provenance interoperability | Tyack, P., Akamatsu, T., Boebel, O., Chapuis, L., Debusschere, E., de Jong, C., Erbe, C., Evans, K., Gedamke, J., Gridley, T., Haralabus, G., Jenkins, R., Miksis-Olds, J., Sagen, H., Thomsen, F., Thomisch, K., & Urban, E. (2023). *Ocean Sound Essential Ocean Variable Implementation Plan*. IQOE / SCOR / POGO, Zenodo. https://doi.org/10.5281/zenodo.10067187 |
| Global Anthropocene ocean soundscape framing | Duarte, C. M., et al. (2021). The soundscape of the Anthropocene ocean. *Science*, 371(6529), eaba4658. https://doi.org/10.1126/science.aba4658 |

---

## Mariphony Ecosystem

Part of the 8-repository [**Mariphony**](https://github.com/Mariphony) ecosystem:
[`mariphony-spec`](https://github.com/Mariphony/mariphony-spec) ·
[`mariphony-physics`](https://github.com/Mariphony/mariphony-physics) ·
[**`mariphony-vault`**](https://github.com/Mariphony/mariphony-vault) ·
[`mariphony-ai`](https://github.com/Mariphony/mariphony-ai) ·
[`mariphony-twin`](https://github.com/Mariphony/mariphony-twin) ·
[`mariphony-policy`](https://github.com/Mariphony/mariphony-policy) ·
[`mariphony-hw`](https://github.com/Mariphony/mariphony-hw) ·
[`mariphony-studio`](https://github.com/Mariphony/mariphony-studio)

## License

Licensed under the [Apache License 2.0](LICENSE).
