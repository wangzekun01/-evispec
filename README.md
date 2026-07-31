# EviSpec

Reference implementation for **Evidence Verification with Query Specifications for Fixed VLM Answers about Scene Text**.

EviSpec accepts a question, a fixed VLM answer proposal, and OCR candidates. It derives a query specification from the question, selects localized evidence from a typed OCR index, and returns a structured verification score and deployment state. It never generates, corrects, or rewrites the VLM answer.

## What is included

- The complete EviSpec implementation required by the current protocol (`hyperteg/`), including the typed OCR-index, scoring, evaluation, and query-specification modules.
- The frozen `specification_conditioned_v1` experiment entry points, main-table verifier, controlled-rewrite evaluator, component analysis, and image-clustered bootstrap.
- Public, aggregated frozen main-table results at `results/frozen/test_summary.json`.
- A dependency-light smoke fixture and a SHA-256 asset manifest.

The repository deliberately excludes raw benchmark images and annotations, OCR candidate pools, saved VLM answer proposals, model checkpoints, historical experiment outputs, and all server-specific files.

## Quick checks

Requires Python 3.10 or later.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m hyperteg.experiments.specification_conditioned_v1.verify_main_table --summary results/frozen/test_summary.json
```

The verifier must report that all ten dataset--VLM settings match at four decimal places.

## Full protocol

Obtain the benchmark-ready records, Bridging OCR candidates, fixed VLM answer proposals, and controlled rewrites described in `data/README.md`. Place them under `data/artifacts/` according to `data/manifest.tsv`, then verify their checksums:

```bash
python tools/verify_assets.py --asset-root data/artifacts
python -m hyperteg.experiments.specification_conditioned_v1.run \
  --project_root . \
  --asset_root data/artifacts \
  --output_dir results/runs/evispec
```

The protocol uses saved OCR candidates and fixed VLM answers; it does not rerun VLM or OCR inference. New runs must use an empty output directory.

## Reproducibility assets

TotalText and CTW1500 must be obtained from their original providers and used under their respective terms. The benchmark-ready JSON records, OCR candidates, five fixed answer sources, and controlled rewrites are derived artifacts. Their expected paths and SHA-256 values are listed in `data/manifest.tsv` and will be distributed through an archival data record before publication. Until its DOI is added here, request access from the corresponding author at `gkyang@sjtu.edu.cn`.

## Citation

If you use this code, please cite the accompanying EviSpec manuscript and the repository metadata in `CITATION.cff`.

## License

This code is released under the MIT License. Third-party datasets and derived artifacts remain subject to their original licenses and access conditions.
