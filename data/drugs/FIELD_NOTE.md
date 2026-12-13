# OpenFDA drug-label sample

Retrieved 2026-12-12 from https://api.fda.gov/drug/label.json. One label per name (`limit=1`). The API returned HTTP 200 for every name. This is not a DailyMed, RxNorm, or DrugBank dump.

Each request used `search=openfda.generic_name:"<name>"`. The `total` column is the number of matching labels in OpenFDA, not the number saved.

| File | Bytes | Matching labels in the index | Saved `set_id` | `openfda.generic_name` | `effective_time` |
|---|---:|---:|---|---|---|
| `data/drugs/levetiracetam.json` | 166,161 | 173 | `01aef7f7-6092-4e39-8451-dc02d8db9254` | LEVETIRACETAM | 20251121 |
| `data/drugs/lamotrigine.json` | 340,485 | 112 | `003663e5-c0c7-4fc1-a64d-313f2a5b10d2` | LAMOTRIGINE | 20260422 |
| `data/drugs/carbamazepine.json` | 84,648 | 90 | `047bc284-060a-4db9-bf37-75d10f95a0a6` | CARBAMAZEPINE | 20250218 |
| `data/drugs/valproate.json` | 156,253 | 5 | `3dfb6da1-f66a-4618-9f74-d2d6c16c0b58` | VALPROATE SODIUM | 20241215 |
| `data/drugs/lacosamide.json` | 131,162 | 74 | `00203a7b-e774-45f7-ac6b-48db6d32a48a` | LACOSAMIDE | 20241016 |
| `data/drugs/topiramate.json` | 314,390 | 164 | `021005ab-6a00-40d8-9aee-20c91613b4d5` | TOPIRAMATE | 20260608 |

Request URLs:

- https://api.fda.gov/drug/label.json?search=openfda.generic_name%3A%22levetiracetam%22&limit=1
- https://api.fda.gov/drug/label.json?search=openfda.generic_name%3A%22lamotrigine%22&limit=1
- https://api.fda.gov/drug/label.json?search=openfda.generic_name%3A%22carbamazepine%22&limit=1
- https://api.fda.gov/drug/label.json?search=openfda.generic_name%3A%22valproate%22&limit=1
- https://api.fda.gov/drug/label.json?search=openfda.generic_name%3A%22lacosamide%22&limit=1
- https://api.fda.gov/drug/label.json?search=openfda.generic_name%3A%22topiramate%22&limit=1

## License

https://open.fda.gov/license/ states that, unless otherwise noted, openFDA content, data, documentation, code, and related materials are public domain under Creative Commons CC0 1.0 Universal. The same page says GMDN device terms may not be extracted for AI training without a separate GMDN license. These six files are drug labels, not GMDN extracts. Training allowed: yes.
