# EviSpec: Evidence Verification with Query Specifications

Reference implementation for **Evidence Verification with Query Specifications for Fixed VLM Answers about Scene Text**.

EviSpec receives an image question, a fixed answer proposal from an external VLM, and an OCR candidate pool. It derives a query specification from the question, selects localized evidence from a typed OCR index, and produces a structured verification score and deployment state. EviSpec does **not** generate, correct, or rewrite the VLM answer.

## Installation

**Canonical evaluation environment: Python 3.9.13 + PyYAML 6.0.**

The reported EviSpec evaluations used Python 3.9.13 with PyYAML 6.0; these exact versions are pinned in both `requirements.txt` and `environment.yml`. The EviSpec verification protocol is CPU-only: it consumes frozen OCR candidates and saved VLM answers, so it does not require PyTorch, CUDA, a GPU, model checkpoints, or VLM/OCR inference. The dependency-light smoke test is also compatible with newer PyYAML patch releases, but reproduction of the reported protocol should use the pinned environment.

```bash
git clone https://github.com/wangzekun01/-evispec.git
cd -- -evispec

conda env create -f environment.yml
conda activate evispec

# Equivalent pip installation in an existing Python 3.9.13 environment:
python -m pip install --requirement requirements.txt

python -c "import sys, yaml; print(sys.version); print('PyYAML', yaml.__version__)"
```

The final command should report Python `3.9.13` and PyYAML `6.0` for the canonical evaluation environment.

## Repository contents

| Path | Contents |
| --- | --- |
| `hyperteg/` | EviSpec implementation: typed OCR-index construction, query specification, evidence selection, scoring, and evaluation. |
| `hyperteg/experiments/specification_conditioned_v1/` | Main protocol, controlled-rewrite evaluation, component analysis, bootstrap, and main-table verifier. |
| `configs/` | Frozen thresholds and structural settings for TotalText and CTW1500. |
| `results/frozen/test_summary.json` | Public aggregated summary for the ten frozen main-table cells. |
| `tests/` | Dependency-light query-specification smoke fixture. |
| `data/manifest.tsv` | Required external asset paths and SHA-256 values for the 15-file archive bundle. |
| `tools/verify_assets.py` | Verifies downloaded external assets against the frozen manifest. |

The repository intentionally excludes raw images and annotations, OCR candidate pools, fixed VLM answers, model checkpoints, historical outputs, caches, credentials, and server-specific paths.

## Quick verification without external assets

The following commands work immediately after installation and do not download data or run VLM/OCR inference.

```bash
python -m unittest discover -s tests -v

python -m hyperteg.experiments.specification_conditioned_v1.verify_main_table \
  --summary results/frozen/test_summary.json
```

Expected verifier output:

```text
Final EviSpec aggregates verified: 10 dataset--VLM settings match at four decimals.
```

## Datasets and frozen external assets

### Source datasets

| Dataset | Source | Redistribution in this repository |
| --- | --- | --- |
| TotalText | [Official Total-Text Dataset repository](https://github.com/cs-chan/Total-Text-Dataset) | Not redistributed; obtain and use under its original terms. |
| CTW1500 | [Official Curve-Text-Detector repository](https://github.com/Yuliang-Liu/Curve-Text-Detector) | Not redistributed; obtain and use under its original terms. |

### EviSpec artifacts

The full protocol additionally requires benchmark-ready records, Bridging OCR candidate pools, saved answer proposals from InternVL3-9B, Qwen2.5-VL-7B, Qwen2.5-VL-72B, Molmo-7B-O-0924, and MiniCPM-V-4.6, plus the controlled rewrites. These are frozen derived research artifacts, not model weights.

Their exact relative paths and SHA-256 hashes are listed in `data/manifest.tsv`. Download the EviSpec Zenodo reproducibility-artifact record, extract its `artifacts/` directory to `data/artifacts/`, and verify the bundle before running the protocol.

After obtaining the artifact bundle, place it at `data/artifacts/` and verify it:

```text
data/artifacts/
├── benchmarks/
│   ├── totaltext/benchmark.json
│   └── ctw1500/benchmark.json
├── ocr/bridging/
│   ├── totaltext.json
│   └── ctw1500.json
└── answers/
    ├── InternVL3-9B/
    ├── Qwen2.5-VL-7B/
    ├── Qwen2.5-VL-72B/
    ├── Molmo-7B-O-0924/
    └── MiniCPM-V-4.6/
```

```bash
python tools/verify_assets.py --asset-root data/artifacts
```

See [data/README.md](data/README.md) for the asset-access policy.

## Reproduce the main protocol

Run from the repository root after verifying the external artifact bundle:

```bash
python -m hyperteg.experiments.specification_conditioned_v1.run \
  --project_root . \
  --asset_root data/artifacts \
  --sample_id_adapter test_to_test_noise \
  --output_dir results/runs/evispec
```

The command deterministically rebuilds the image-disjoint 20/80 validation/test split with seed `20260721`, evaluates all five fixed answer sources, selects the support threshold on validation images only, and writes predictions, summaries, the split audit, threshold report, deployment-state distribution, and manifest. The archive bundle uses the explicit `test_to_test_noise` ID adapter; it operates in memory and only maps the documented sample-ID prefix before answer matching. `--output_dir` must be empty; the implementation rejects accidental reuse of a non-empty directory.

Then verify the rebuilt main table and compute image-clustered intervals:

```bash
python -m hyperteg.experiments.specification_conditioned_v1.bootstrap \
  --input results/runs/evispec/predictions/test_rows.jsonl \
  --output results/runs/evispec/metrics/image_clustered_bootstrap.json \
  --iterations 1000
```

## Controlled rewrites and component analysis

The repository includes the corresponding evaluators. They require the controlled-rewrite artifact specified in the archival bundle; no language-model generation occurs during these commands.

```bash
python -m hyperteg.experiments.specification_conditioned_v1.evaluate_naturalized_evidence \
  --project_root . \
  --asset_root data/artifacts \
  --sample_id_adapter test_to_test_noise \
  --paraphrase_source data/artifacts/controlled_rewrites/parser_rows.jsonl \
  --output_dir results/runs/controlled_rewrites

python -m hyperteg.experiments.specification_conditioned_v1.evaluate_graph_refinement \
  --project_root . \
  --asset_root data/artifacts \
  --sample_id_adapter test_to_test_noise \
  --paraphrase_source data/artifacts/controlled_rewrites/parser_rows.jsonl \
  --output_dir results/runs/graph_refinement
```

## Citation and license

Please cite the accompanying EviSpec manuscript and the metadata in [CITATION.cff](CITATION.cff). Code is released under the [MIT License](LICENSE); source datasets and derived artifacts remain subject to their own licenses and access conditions.
