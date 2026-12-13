# License log

Phase 0 decision, 2026-12-12: EPIO only for this public run. EpSO is not downloaded. Its license is Creative Commons non-commercial share-alike, and the instruction set should not be bound to that term until a later explicit decision.

Deferred gates: no institutional text without IRB or a data-use approval. No claim of clinical competence without an epileptologist. Layer B of the bench stays empty.

Model family, decided 2026-12-12: Qwen3, thinking off, Apache 2.0. Weights are under `models/Qwen3-0.6B`, `models/Qwen3-1.7B`, `models/Qwen3-4B`, and `models/Qwen3-8B`. This machine has no GPU. Phases 3–5 wait for a GPU. Training uses the v2 mix in `SESLM_public_plan.md`, not these weights alone.

| Path | URL | Version | License | Training allowed | Redistribution allowed | Date checked |
|---|---|---|---|---|---|---|
| data/epio/epio.owl | https://www.ebi.ac.uk/ols4/ontologies/epio | local cache, 1916 classes parsed | CC BY 4.0 | yes, with attribution | yes, with attribution | 2026-12-12 |
| data/swansea/Gold1-200_corrected_spelling.zip | https://doi.org/10.5281/zenodo.8381080 | version 1, 2023-09-26, 200 synthetic letters plus .ann files | CC BY 4.0 | yes, with attribution | yes, with attribution | 2026-12-12 |
