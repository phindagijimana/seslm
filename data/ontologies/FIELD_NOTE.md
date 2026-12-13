# Ontology field note

Collected 2026-12-12 with `curl -L` from OBO Library PURLs. No login and no signed agreement. EpSO was not downloaded. ClinVar was not downloaded.

`http://purl.obolibrary.org/obo/uberon/basic.obo` returned HTTP 200 and the body starts with `format-version: 1.2`, so the smaller Uberon basic file was kept. `http://purl.obolibrary.org/obo/uberon.obo` was not downloaded.

Class counts are `grep -c '^\[Term\]'`.

| file | bytes | OBO header | class count | release in header |
|---|---|---|---|---|
| hp.obo | 10958642 | yes (`format-version: 1.2`) | 20606 | `data-version: hp/releases/2026-12-09` |
| mondo.obo | 53435198 | yes (`format-version: 1.2`) | 63425 | `data-version: releases/2026-12-01` |
| uberon-basic.obo | 12161460 | yes (`format-version: 1.2`) | 16143 | `data-version: uberon/releases/2026-11-05/uberon-basic.owl` |

## Failures

None. All three requested downloads completed, and each file size matches the HTTP `Content-Length` from the release redirect.
