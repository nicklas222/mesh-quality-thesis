# Tabular exports and provenance

The available tables are CSV files, which can be imported into Excel. They are retained in their original format and are not represented as native Excel workbooks. Use a CSV import that preserves numeric precision and identifies the correct delimiter and decimal format.

- `raw/drq_batches/` contains the available Dr.Q/RESS and STEP geometry feature batch tables, progress exports, manifests and audit files. Some tables are merged, filtered or diagnostic snapshots rather than direct exports from a single software run.
- `processed/` contains historical cohort, quality and descriptor tables. These are not automatically identical to the corrected current study data.
- `source_results/` contains historical model input and output tables. These predate the corrected run and should not be mixed with its evaluation.
- `corrected_data_for_review/` contains the corrected 4,500-row raw and normalised matrices and the ordered model inputs used in the current corrected analysis. Its README documents the versions and hashes. The corrected raw matrix is not an untouched software export.

The original STEP cohort and complete original export are not available in this package. The provenance and corrections described in the corrected run should be consulted before reproducing results. Confirm permission to publish software exports and derived data.
