# Foundation09 — quarantine exclusion gate

Research only. Foundation08 baseline: a6134d4ca56911b4b58b3257a84e3b0528132310.

This gate consumes the JSONL produced by the verified Foundation07 importer. Do not use it on arbitrary self-described JSONL as a substitute for the pinned importer. From a complete local clone, reconstruct the Foundation08 chunks and run the Foundation07 importer first, then run:

```
python quarantine_gate.py imported.jsonl filtered-quarantine.jsonl
python -m unittest discover -s . -v
```

The gate requires all 14,863 records, verifies per-record text bytes, identity and exact duplicate checks, confirms the pinned 33-word overlap and excludes train upstream index 569570, retaining test upstream index 7908. It preserves quarantine, rejects pre-admitted rows and refuses to overwrite existing output. The filtered output remains ineligible for training pending rights, all-book, historical corpus and near-duplicate checks and original-tokenizer counts.

Execution in this batch: all six stored provenance chunks read via GitHub with matching reported blob identifiers; 14,863 provenance records, zero duplicate upstream IDs or recorded normalized-text hashes. Actual text slices from four stored chunks reproduced the 33-word overlap. Seven fixture tests passed locally, and both remote Python blob IDs matched local tested bytes. Full 22-chunk reconstruction and real end-to-end gate execution were not completed in this runtime. The full reconstruction attempt exceeded connector call limits. Foundation02 and Foundation08 archives were located by Library metadata but raw materialization was denied; direct GitHub clone failed DNS. No checkpoint or optimizer migration, corpus admission, training, new weights or model qualification in this batch. No production changes or paid compute.
