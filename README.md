# mariphony-vault

<p>
  <img src="https://img.shields.io/badge/release-v0.2.0--dev-0F0F12?style=flat-square&labelColor=09090B&color=38BDF8" alt="v0.2.0-dev" /> [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25317149.svg)](https://doi.org/10.5281/zenodo.25317149)
  <img src="https://img.shields.io/badge/service-FastAPI%20%3A8001-0F0F12?style=flat-square&labelColor=09090B&color=38BDF8" alt="FastAPI :8001" />
  <img src="https://img.shields.io/badge/storage-Zarr%20%2F%20STAC%20%2F%20HMD-0F0F12?style=flat-square&labelColor=09090B&color=F59E0B" alt="Zarr / STAC / HMD" />
  <img src="https://img.shields.io/badge/standard-ISO%2018405%20%2F%20SoundCoop-0F0F12?style=flat-square&labelColor=09090B&color=38BDF8" alt="ISO 18405 / SoundCoop" />
  <img src="https://img.shields.io/badge/license-Apache--2.0-0F0F12?style=flat-square&labelColor=09090B&color=A1A1AA" alt="Apache-2.0" />
</p>

**Cloud-native Zarr/STAC ocean sound archive, Hybrid Millidecade Spectra (HMD) converter, open public dataset connectors, defense/privacy acoustic sanitizer (`DEFENSE_SANITIZED`), and mystery-sound atlas API.**

![Live Sound Vault Spectrogram, Defense Sanitizer & AI Workbench Demo](docs/assets/demo-vault-ai.gif)

Petabytes of ocean hydrophone data remain locked offline due to monolithic WAV storage, incompatible spectral formats, and defense sensitivity around narrowband machinery tonals and exact sensor coordinates. `mariphony-vault` builds chunked Zarr spectrogram pyramids with STAC catalogs, computes NOAA SoundCoop / MBARI ADEON **Hybrid Millidecade Spectra (HMD)** in ISO 18405 units (`dB re 1 µPa²/Hz`), streams open public ocean soundscape archives with SHA-256 verification and HTTP `Range` resume, scrubs sensitive narrowband harmonics + coordinates into `DEFENSE_SANITIZED` releases, and powers collaborative `BIO.MYSTERY.*` tagging linked to eDNA and video.

---

## Scientific Figures & Live Atlas

![Hybrid Millidecade Soundscape Spectrum (HMD) in ISO 18405 units](docs/assets/hmd_soundscape_spectrum.png)
*Hybrid Millidecade Spectrum (1 Hz resolution ≤ 435 Hz transitioning to millidecade bands above) computed directly by `mariphony_vault.hmd.converter` in ISO 18405 `dB re 1 µPa²/Hz`.*

![Before vs after DEFENSE_SANITIZED PSD showing >25 dB narrowband machinery notch](docs/assets/sanitizer_notch_comparison.png)
*Zero-phase IIR notch filtering attenuates narrowband machinery harmonics (`180 / 360 / 540 Hz`) by >25 dB while preserving biological vocalizations (`85 Hz` and `620 Hz`).*

![Sound Vault 60fps tiled spectrogram workspace](docs/assets/vault-spectrogram-atlas.png)

---

## Quickstart, CLI & API

```bash
uv sync --extra dev
uv run pytest -q
uv run uvicorn api.main:app --host 127.0.0.1 --port 8001

# Inspect public ocean soundscape dataset connectors
uv run mariphony-vault datasets

# Dry-run or live resumable fetch with local cache + SHA-256 check
uv run mariphony-vault fetch noaa-soundcoop "data/soundcoop/README.txt"
uv run mariphony-vault fetch mbari-pacific-sound "MARS/README.txt" --live
```

### Public Open Ocean Soundscape Connectors

| Dataset ID | Source | Access | Reference DOI |
| :--- | :--- | :--- | :--- |
| `noaa-soundcoop` | NOAA NCEI SoundCoop / Passive Bioacoustic GCP | Anonymous HTTPS (`storage.googleapis.com/noaa-passive-bioacoustic`) | [10.25921/PF0H-SQ72](https://doi.org/10.25921/PF0H-SQ72) |
| `mbari-pacific-sound` | MBARI Pacific Sound (16 kHz & 256 kHz AWS Open Data) | Anonymous HTTPS (`pacific-sound-16khz.s3.amazonaws.com` / `256khz`) | — |
| `reefset` | ReefSet Coral Reef Bioacoustics Benchmark | Public HTTPS | [10.1098/rstb.2024.0280](https://doi.org/10.1098/rstb.2024.0280) |
| `watkins` | Watkins Marine Mammal Sound Database (WHOI) | Public HTTPS | [10.1121/2.0000358](https://doi.org/10.1121/2.0000358) |
| `shipsear` | ShipsEar Underwater Vessel Noise Database | Public HTTPS | [10.1016/j.apacoust.2016.06.008](https://doi.org/10.1016/j.apacoust.2016.06.008) |

<details>
<summary><strong>REST API Endpoints (<code>:8001</code>)</strong></summary>

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/health` | `GET` | Service readiness probe |
| `/v1/recordings` | `GET` / `POST` | List or ingest calibrated recordings into chunked Zarr + STAC |
| `/v1/recordings/{id}/tile` | `GET` | Serve multi-resolution spectrogram tiles (`level`, `t_start`, `t_end`) |
| `/v1/recordings/{id}/hmd` | `GET` | Compute calibrated Hybrid Millidecade Spectrum (`HybridMillidecadeSpectrum`, ISO 18405) |
| `/v1/sanitize/preview` | `POST` | Apply narrowband tonal notching and spatial/depth coarsening (`DEFENSE_SANITIZED`) |
| `/v1/annotations` | `GET` / `POST` | Query and persist `BIO.MYSTERY.*` annotations with eDNA/video links |

</details>

---

## Scientific References & Citation

See [`CITATION.cff`](CITATION.cff) for machine-readable citation metadata (CFF 1.2.0).

| Implemented Capability | Reference |
| :--- | :--- |
| Hybrid Millidecade Spectra (HMD) & SoundCoop conventions | Martin, S. B., Gaudet, B. J., Klinck, H., Dugan, P. J., Miksis-Olds, J. L., Mellinger, D. K., Mann, D. A., Boebel, O., Wilson, C. C., Ponirakis, D. W., & Moors-Murphy, H. (2021). Hybrid millidecade spectra: A practical format for exchange of long-term ambient sound data. *JASA Express Letters*, 1(1), 011203. https://doi.org/10.1121/10.0003324 |
| NOAA NCEI Passive Acoustic Data Archive | NOAA National Centers for Environmental Information (2017). *Passive Acoustic Data Collection*. NOAA NCEI. https://doi.org/10.25921/PF0H-SQ72 |
| ReefSet coral reef bioacoustic dataset | Williams, B., Lamont, T. A. C., Chapuis, L., Harding, H. R., May, E. B., Prasetya, M. E., Seraphim, M. J., Jompa, J., Smith, D. J., Janetski, N., Radford, A. N., & Simpson, S. D. (2025). ReefSet: A curated dataset for coral reef bioacoustics. *Philosophical Transactions of the Royal Society B*, 380, 20240280. https://doi.org/10.1098/rstb.2024.0280 |
| Watkins Marine Mammal Sound Database | Sayigh, L., Daher, M. A., Allen, J., Gordon, H., Joyce, K., Stuhlmann, C., & Tyack, P. (2016). The Watkins Marine Mammal Sound Database: An online, freely accessible resource. *Proceedings of Meetings on Acoustics*, 27(1), 040013. https://doi.org/10.1121/2.0000358 |
| ShipsEar vessel radiated noise archive | Santos-Domínguez, D., Torres-Guijarro, S., Cardenal-López, A., & Pena-Gimenez, A. (2016). ShipsEar: An underwater vessel noise database. *Applied Acoustics*, 113, 64–69. https://doi.org/10.1016/j.apacoust.2016.06.008 |
| Global biological sound library & `BIO.MYSTERY.*` cataloging | Parsons, M. J. G., Lin, T.-H., Mooney, T. A., Erbe, C., Juanes, F., Lammers, M., Li, S., Linke, S., Looby, A., Nedelec, S. L., Van Opzeeland, I., Radford, C., Rice, A. N., Sayigh, L., Stanley, J., Urban, E., & Di Iorio, L. (2022). Sounding the Call for a Global Library of Underwater Biological Sounds. *Frontiers in Ecology and Evolution*, 10, 810156. https://doi.org/10.3389/fevo.2022.810156 |
| Ocean Sound EOV archive & provenance interoperability | Tyack, P., Akamatsu, T., Boebel, O., Chapuis, L., Debusschere, E., de Jong, C., Erbe, C., Evans, K., Gedamke, J., Gridley, T., Haralabus, G., Jenkins, R., Miksis-Olds, J., Sagen, H., Thomsen, F., Thomisch, K., & Urban, E. (2023). *Ocean Sound Essential Ocean Variable Implementation Plan*. IQOE / SCOR / POGO, Zenodo. https://doi.org/10.5281/zenodo.10067187 |
| Global Anthropocene ocean soundscape framing | Duarte, C. M., et al. (2021). The soundscape of the Anthropocene ocean. *Science*, 371(6529), eaba4658. https://doi.org/10.1126/science.aba4658 |

---

**Mariphony Ecosystem:** [`mariphony-spec`](https://github.com/Mariphony/mariphony-spec) · [`mariphony-physics`](https://github.com/Mariphony/mariphony-physics) · [**`mariphony-vault`**](https://github.com/Mariphony/mariphony-vault) · [`mariphony-ai`](https://github.com/Mariphony/mariphony-ai) · [`mariphony-twin`](https://github.com/Mariphony/mariphony-twin) · [`mariphony-policy`](https://github.com/Mariphony/mariphony-policy) · [`mariphony-hw`](https://github.com/Mariphony/mariphony-hw) · [`mariphony-studio`](https://github.com/Mariphony/mariphony-studio) · [Apache-2.0](LICENSE)
