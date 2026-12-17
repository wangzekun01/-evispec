# EviSpec

Evidence Specifications for Verifying Fixed VLM Answers in Scene-Text VQA

## Environment

Python 3.9 and NumPy 1.24.4 on CPU. The verifier uses precomputed OCR regions and fixed answers.

```bash
conda env create -f environment.yml
conda activate evispec
python -m unittest discover -s tests
```

## Reproduction

Download the [Zenodo data bundle](https://doi.org/10.5281/zenodo.21717082) and place its `artifacts/` folder under `data/`. Run from the repository root.

```bash
python tools/verify_assets.py --asset-root data/artifacts
python -m evispec.evaluate
```

`evispec/verifier.py` implements verification. `evispec/evaluate.py` evaluates TotalText and CTW1500 and writes `results/runs/summary.json`. Use `--split test`, `--split validation` or `--split rewrites` to run one split.
