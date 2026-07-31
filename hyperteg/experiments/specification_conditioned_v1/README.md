# EviSpec reproducibility protocol

This directory is the current, self-contained EviSpec evaluation entry point.
Question text supplies the verification specification, and the stored benchmark
task type supplies the offline reporting stratum.

The protocol reads fixed OCR candidate pools and saved answers from five VLM
sources and performs the complete deterministic analysis on a CPU.

## Full reproduction

Run from the project root, choosing a new empty output directory:

```bash
python -m hyperteg.experiments.specification_conditioned_v1.run \
  --output_dir outputs/evispec_structured_constraints_<new_run>
```

The command deterministically rebuilds the image-disjoint 20/80 splits with
seed `20260721`, evaluates all five fixed sources, writes selection rows and
summaries, and records the split audit. `--sources` selects source shards for
parallel evaluation or smoke tests while retaining the frozen inference policy.

For independent source shards, merge the five completed shard directories:

```bash
python -m hyperteg.experiments.specification_conditioned_v1.merge_source_shards \
  --shards <internvl3_dir> <qwen7_dir> <qwen72_dir> <molmo_dir> <minicpm_dir> \
  --output outputs/evispec_structured_constraints_<merged_run>
```

Then verify the ten central fixed-test cells and regenerate image-clustered
confidence intervals:

```bash
python -m hyperteg.experiments.specification_conditioned_v1.verify_main_table \
  --summary outputs/evispec_structured_constraints_<merged_run>/metrics/test_summary.json

python -m hyperteg.experiments.specification_conditioned_v1.bootstrap \
  --input outputs/evispec_structured_constraints_<merged_run>/predictions/test_rows.jsonl \
  --output outputs/evispec_structured_constraints_<merged_run>/metrics/image_clustered_bootstrap.json \
  --iterations 1000
```

The verifier checks the ten frozen final Evidence F1 and ZERR cells at four
decimal places. The bootstrap uses fixed image clusters and 1,000 iterations.
The full run also writes the validation-selected support threshold, risk and
coverage records, and the distribution of deployment states to:

- `protocol/validation_threshold.json`
- `metrics/risk_coverage.json`
- `metrics/deployment_summary.json`

The deployed selector activates the constraints present in the specification
derived from the question: unary attribute constraints, pairwise relation
constraints, group constraints from quoted text, and set edges activated by a
predicate. Every run manifest records the frozen relation policy and policy
version `evispec-structured-constraints-v1.0`.

## Held-out controlled rewrites

The human-validated rewrite resource contains 140 held-out rewrites from 70
base questions. The evaluation keeps the original reference evidence, OCR
candidates, and saved VLM answers, and replaces only the question passed to
inference. Run:

```bash
python -m hyperteg.experiments.specification_conditioned_v1.evaluate_naturalized_evidence \
  --output_dir outputs/evispec_structured_constraints_rewrites_<new_run>

python -m hyperteg.experiments.specification_conditioned_v1.bootstrap \
  --input outputs/evispec_structured_constraints_rewrites_<new_run>/predictions/held_out_rewrite_rows.jsonl \
  --output outputs/evispec_structured_constraints_rewrites_<new_run>/metrics/image_clustered_bootstrap.json \
  --iterations 1000
```

The evaluator verifies that every rewrite belongs to the fixed main-test split.
It derives each specification from the rewritten question and records the
benchmark task type as an offline reporting stratum.

## Validation and component removal

The retained ablation study treats group selection from quoted text,
confidence-ranked sets with a fixed upper bound, the original relation pair
selector, and answer similarity for direct selection as the fixed
`minimal_specification` reference. It selects attribute edges, set edges
activated by a predicate, and relation feature weights on the image-disjoint
validation split, then freezes them for the five-source test and held-out
rewrites:

```bash
python -m hyperteg.experiments.specification_conditioned_v1.evaluate_graph_refinement \
  --output_dir outputs/specification_conditioned_v1/graph_refinement_<new_run>

python -m hyperteg.experiments.specification_conditioned_v1.analyze_graph_refinement \
  --input_dir outputs/specification_conditioned_v1/graph_refinement_<new_run> \
  --iterations 1000
```

This analysis entry point isolates the contribution of the attribute, relation,
and predicate set constraints. The deployed method is implemented by
`specification.py` and executed by `run.py`. It reuses saved OCR pools and fixed
VLM answers under a deterministic policy selected on validation data; stored
task labels stratify the final report. The frozen policy and its validation
audit are written to `protocol/validation_policy.json`.

## OCR backend sensitivity

The same entry point accepts candidate overrides for a second OCR backend:

```bash
python -m hyperteg.experiments.specification_conditioned_v1.run \
  --candidate_totaltext <totaltext_candidates.jsonl> \
  --candidate_ctw1500 <ctw1500_candidates.jsonl> \
  --output_dir outputs/evispec_structured_constraints_<ocr_backend>
```

The manifest records both candidate files, and each backend selects its support
threshold from its image-disjoint validation rows.
