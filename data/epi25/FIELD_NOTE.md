# Epi25 summary statistics

Downloaded 2026-12-12 from the public downloads page https://epi25.broadinstitute.org/downloads. That page is a JavaScript app. The file links below are the ones the page builds for the Epi25 dataset (`https://storage.googleapis.com/exome-results-browsers-public/downloads/2022-12-01/Epi25/`).

These are summary-level gene and variant result tables. Individual genomes were not requested. AnVIL and dbGaP were not used. The variant VCF linked on the same page (`Epi25_variant_results.vcf.bgz`) was not downloaded.

The downloads page labels both files as TSV. The files themselves are block-gzipped TSV (`.tsv.bgz`).

## Gene-level file

- URL: https://storage.googleapis.com/exome-results-browsers-public/downloads/2022-12-01/Epi25/Epi25_gene_results.tsv.bgz
- Path: `data/epi25/Epi25_gene_results.tsv.bgz`
- Bytes: 2,057,066
- Rows: 70,188 data rows, plus 1 header
- Header: `gene_id`, `group`, `n_cases`, `n_controls`, `damaging_missense_case_count`, `damaging_missense_control_count`, `damaging_missense_pval`, `damaging_missense_OR`, `ptv_case_count`, `ptv_control_count`, `ptv_pval`, `ptv_OR`
- `group` counts: DEE 17,547; EPI 17,547; GGE 17,547; NAFE 17,547

## Variant file

Size was checked with a HEAD request before download. Content-Length was 271,726,790 bytes (259 MiB), under the 500 MB cutoff, so the file was downloaded.

- URL: https://storage.googleapis.com/exome-results-browsers-public/downloads/2022-12-01/Epi25/Epi25_variant_results.tsv.bgz
- Path: `data/epi25/Epi25_variant_results.tsv.bgz`
- Bytes: 271,726,790
- Rows: 17,649,608 data rows, plus 1 header
- Header: `locus`, `alleles`, `gene_id`, `consequence`, `hgvsc`, `hgvsp`, `mpc`, `polyphen`, `group`, `variant_id`, `ac_case`, `an_case`, `ac_ctrl`, `an_ctrl`, `estimate`, `chi_sq_stat`, `p_value`, `in_analysis`

## License

No SPDX license is stated on the downloads page. The public browser terms say the site provides summary-level results from the Epi25 whole-exome study; the data may not be replicated on another website without written consent; users agree not to attempt to re-identify participants; Epi25 asks to be contacted before analyses and to cite the primary manuscript (https://rdcu.be/dVS4z). The about text says analysis data were last updated January 23, 2023.

Training allowed: unknown.
