# Reproducibility assets

This repository does not redistribute dataset images, original annotations, OCR models, model checkpoints, or generated VLM answers.

1. Obtain TotalText from the official [Total-Text Dataset repository](https://github.com/cs-chan/Total-Text-Dataset) and CTW1500 from the official [Curve-Text-Detector repository](https://github.com/Yuliang-Liu/Curve-Text-Detector). Follow their licenses and terms.
2. Obtain the benchmark-ready EviSpec records and derived artifacts from the archival record linked from the project release. The DOI is pending at the time of this initial code release; until then, contact `gkyang@sjtu.edu.cn`.
3. Place every derived file at the relative path in `manifest.tsv` and run `python tools/verify_assets.py --asset-root data/artifacts` before executing an experiment.

The checksums identify the exact frozen assets used for the manuscript. They do not authorize redistribution of source datasets or of derived assets covered by third-party terms.
