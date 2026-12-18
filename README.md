# EviSpec

Evidence Specifications for Verifying Fixed VLM Answers in Scene-Text VQA

## Environment

Python 3.9 and NumPy 1.24.4 on CPU. Run from the repository root.

```bash
conda env create -f environment.yml
conda activate evispec
python -m unittest discover -s tests
```

## Reproduction

The [original inputs](https://doi.org/10.5281/zenodo.21717082) support the main evaluation. Place their `artifacts/` directory under `data/` and run `python -m evispec.evaluate`.

For the extended evaluation, keep all 16 v2 ZIPs in one directory. Packages 02–15 retain their original numbering. Install and verify the data with Python, then run the desired commands.

```bash
python tools/restore.py --archives /path/to/zips
python -m evispec.evaluate
python tools/evaluate_controls.py
python tools/evaluate_decisions.py
python tools/evaluate_additions.py
python tools/evaluate_availability.py
python tools/evaluate_curves.py
python tools/benchmark_cpu.py
```

These commands write metrics to `results/` for the main evaluation, validation controls, spatial and counting ablations, human sufficiency and DeepSolo, OCR availability, selective verification and local CPU latency. Use `python tools/restore.py --check` to recheck the installed inputs. Timing depends on hardware and implementation.

The optional external comparison requires separate model predictions. Run `python tools/evaluate_external.py --selections selections.csv.gz` with the five columns documented in the script. It scores supplied selections without calling external models.
