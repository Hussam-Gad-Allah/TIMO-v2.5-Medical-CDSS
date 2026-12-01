# hospital_ingestion/
Single-file hospital laboratory and genomic parser:
- **`hospital_ngs_adapter.py`:** Auto-detects any single uploaded file (`.maf`, `.vcf`, `.csv`/`.tsv` Blood Lab or RNA-seq TPM, or HL7 FHIR `.json`), extracts mutations/biomarkers into Boolean pins (`0/1`), and encodes patient-specific `3-CNF`.
- **`clinical_lab_parser.py`:** LOINC-aligned parser for Sysmex, Roche Cobas, Beckman Coulter, Abbott, and Mindray hematology/cytokine exports.
- **`sample_patient_nsclc_ngs.maf` & `sample_patient_blood_test.csv`:** Built-in sample clinical exports for verification.
