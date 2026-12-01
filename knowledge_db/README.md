# knowledge_db/
Local portable SQLite drug & literature synchronization module:
- **`drug_kb_sync.py`:** Creates and updates `../timo_drugs_kb.sqlite` inside the portable app root using **DGIdb GraphQL (`dgidb.org`)** for drug-gene interactions and approval status, plus **NCBI PubMed E-utilities** for peer-reviewed gene-target DOIs/PMIDs.
- Intentionally omits fixed drug dosages so the treating oncologist determines exact dosing.
- Explicitly flags target genes that have no clinically approved inhibitor in the database (`Novel / Undrugged Preclinical Target`).
