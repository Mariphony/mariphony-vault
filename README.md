# mariphony-vault

<p>
  <img src="https://img.shields.io/badge/release-v0.1.1-0F0F12?style=flat-square&labelColor=09090B&color=38BDF8" alt="v0.1.1" />
  <img src="https://img.shields.io/badge/service-FastAPI%20%3A8001-0F0F12?style=flat-square&labelColor=09090B&color=38BDF8" alt="FastAPI :8001" />
  <img src="https://img.shields.io/badge/storage-Zarr%20%2F%20STAC-0F0F12?style=flat-square&labelColor=09090B&color=F59E0B" alt="Zarr / STAC" />
  <img src="https://img.shields.io/badge/license-Apache--2.0-0F0F12?style=flat-square&labelColor=09090B&color=A1A1AA" alt="Apache-2.0" />
</p>

**Cloud-native Zarr/STAC ocean sound archive, defense/privacy acoustic sanitizer (`DEFENSE_SANITIZED`), and mystery-sound atlas API.**

![Live Sound Vault Spectrogram, Defense Sanitizer & AI Workbench Demo](docs/assets/demo-vault-ai.gif)

Petabytes of ocean hydrophone data remain locked offline due to monolithic WAV storage and defense sensitivity around narrowband machinery tonals and exact sensor coordinates. `mariphony-vault` builds chunked Zarr spectrogram pyramids with STAC catalogs, scrubs sensitive narrowband harmonics + coordinates into `DEFENSE_SANITIZED` releases, and powers collaborative `BIO.MYSTERY.*` tagging linked to eDNA and video.

---

## Scientific Figures & Live Atlas

![Before vs after DEFENSE_SANITIZED PSD showing >25 dB narrowband machinery notch](docs/assets/sanitizer_notch_comparison.png)
*Zero-phase IIR notch filtering attenuates narrowband machinery harmonics (`180 / 360 / 540 Hz`) by >25 dB while preserving biological vocalizations (`85 Hz` and `620 Hz`).*

![Sound Vault 60fps tiled spectrogram workspace](docs/assets/vault-spectrogram-atlas.png)

---

## Quickstart & API

```bash
uv sync --extra dev
uv run pytest -q
uv run uvicorn api.main:app --host 127.0.0.1 --port 8001
```

<details>
<summary><strong>REST API Endpoints (<code>:8001</code>)</strong></summary>

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/health` | `GET` | Service readiness probe |
| `/v1/recordings` | `GET` / `POST` | List or ingest calibrated recordings into chunked Zarr + STAC |
| `/v1/recordings/{id}/tile` | `GET` | Serve multi-resolution spectrogram tiles (`level`, `t_start`, `t_end`) |
| `/v1/sanitize/preview` | `POST` | Apply narrowband tonal notching and spatial/depth coarsening (`DEFENSE_SANITIZED`) |
| `/v1/annotations` | `GET` / `POST` | Query and persist `BIO.MYSTERY.*` annotations with eDNA/video links |

</details>

---

## Scientific References

| Implemented Capability | Reference |
| :--- | :--- |
| Global biological sound library & `BIO.MYSTERY.*` cataloging | Parsons, M. J. G., Lin, T.-H., Mooney, T. A., Erbe, C., Juanes, F., Lammers, M., Li, S., Linke, S., Looby, A., Nedelec, S. L., Van Opzeeland, I., Radford, C., Rice, A. N., Sayigh, L., Stanley, J., Urban, E., & Di Iorio, L. (2022). Sounding the Call for a Global Library of Underwater Biological Sounds. *Frontiers in Ecology and Evolution*, 10, 810156. https://doi.org/10.3389/fevo.2022.810156 |
| Ocean Sound EOV archive & provenance interoperability | Tyack, P., Akamatsu, T., Boebel, O., Chapuis, L., Debusschere, E., de Jong, C., Erbe, C., Evans, K., Gedamke, J., Gridley, T., Haralabus, G., Jenkins, R., Miksis-Olds, J., Sagen, H., Thomsen, F., Thomisch, K., & Urban, E. (2023). *Ocean Sound Essential Ocean Variable Implementation Plan*. IQOE / SCOR / POGO, Zenodo. https://doi.org/10.5281/zenodo.10067187 |
| Global Anthropocene ocean soundscape framing | Duarte, C. M., et al. (2021). The soundscape of the Anthropocene ocean. *Science*, 371(6529), eaba4658. https://doi.org/10.1126/science.aba4658 |

---

**Mariphony Ecosystem:** [`mariphony-spec`](https://github.com/Mariphony/mariphony-spec) · [`mariphony-physics`](https://github.com/Mariphony/mariphony-physics) · [**`mariphony-vault`**](https://github.com/Mariphony/mariphony-vault) · [`mariphony-ai`](https://github.com/Mariphony/mariphony-ai) · [`mariphony-twin`](https://github.com/Mariphony/mariphony-twin) · [`mariphony-policy`](https://github.com/Mariphony/mariphony-policy) · [`mariphony-hw`](https://github.com/Mariphony/mariphony-hw) · [`mariphony-studio`](https://github.com/Mariphony/mariphony-studio) · [Apache-2.0](LICENSE)
