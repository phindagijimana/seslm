# Swansea 200 synthetic epilepsy clinic letters

Downloaded 2026-12-12.

- Zip: `data/swansea/Gold1-200_corrected_spelling.zip` (345,031 bytes)
- MD5: `f7d432a49c00ff1e1af8dbcb79ac1255` (matches the Zenodo record)
- Record: https://doi.org/10.5281/zenodo.8381080
- Unzipped: `data/swansea/Gold1-200_corrected_spelling/`
- License row: `data/licenses/LOG.md`. CC BY 4.0. Training allowed with attribution.

## Files

200 letters, `EA0001.txt` through `EA0200.txt`, each paired with an `.ann` file of the same stem. `annotation.conf` names the Markup schema. No letter is missing its annotation, and no annotation is missing its letter.

The letters are synthetic clinic letters. The record describes them as based on outpatient consultations and double-annotated to a gold set.

## Entity counts

2,092 text-bound entities:

| Type | Count |
|---|---:|
| PatientHistory | 656 |
| Diagnosis | 572 |
| Prescription | 294 |
| SeizureFrequency | 263 |
| Investigations | 183 |
| BirthHistory | 47 |
| EpilepsyCause | 36 |
| Onset | 24 |
| WhenDiagnosed | 17 |

Attributes on those entities, from `annotation.conf`, include diagnosis category (Epilepsy, SingleSeizure, MultipleSeizures), certainty, and negation. v2 conversion has not been run. Whole letters still have to be held out before any train row is written.
