# Reproducibility assets

The code repository excludes research artifacts. The EviSpec Zenodo reproducibility-artifact record, version 1.0.0, contains the 15 required files: two benchmark JSON files, two Bridging OCR candidate JSON files, ten fixed VLM-answer JSON files, and one controlled-rewrite JSONL file.

1. Download the Zenodo record and extract `artifacts/` to `data/artifacts/`.
2. Verify every file against this manifest:

   ```bash
   python tools/verify_assets.py --asset-root data/artifacts
   ```

3. Run the versioned archive bundle with its explicit in-memory ID adapter:

   ```bash
   python -m hyperteg.experiments.specification_conditioned_v1.run \
     --asset_root data/artifacts \
     --sample_id_adapter test_to_test_noise \
     --output_dir results/runs/evispec
   ```

`test_to_test_noise` only maps the documented benchmark/OCR sample-ID prefix before matching the saved answer proposals. It does not reorder records or modify questions, answers, OCR nodes, or annotations. See `hyperteg/experiments/specification_conditioned_v1/asset_adapters.py`.

Total-Text and CTW1500 source datasets are not included. Obtain them from their official providers and follow their terms.
