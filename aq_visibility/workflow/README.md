# Matched AQ study — MSP60K

This is the executable path for the 2026-11-19 C0/C1/C2/C2-Aug/C3/C4-L1/C4b-KL plan.
It reuses the original base model and AQ model, with explicit imports and shared
initial weights. It does not introduce EOPAR observability/ranking objectives.

## Inputs and provenance

Run from repository root using the environment with VMamba, Mamba, CUDA, Torch,
Torchvision, Pillow, numpy and easydict. The model factory uses offline strict
pretrained loaders, recording the actual files and checking a supplied hash lock.
The locked backbone structures and tokenizer are unchanged. Trainable projections
remain trainable; frozen backbone stochastic layers stay in eval mode.

`M3=C3`, `M3MS=C3_MS`, `M4=C4-L1`. `C2-Aug` and `C1` use the same ordinary region
augmentation, probability .5 before image padding. Other runs use clean-only
classification. All images use the same padding, flip and brightness policy;
paired images share sampled transforms. There is no random crop or extra erasing.

The historical `train/train.py` and `train/train_c0_c1.py` are legacy entrypoints;
use this workflow for the matched study. Historical metric values are not silently
reinterpreted: current `accuracy` means instance IoU, current `f1` means mean
instance F1. Prior element accuracy/harmonic F1 have explicit `legacy_*` names.
Undefined metrics are JSON `null` (N/A), not zero. Decision threshold is strictly
`p > .5`. For empty instance denominators, the corresponding ratio is zero.

## 1. Audit and decontaminate before any training

```bash
python -m aq_visibility.workflow.data audit --pkl MSP60k/SUBMIT/dataset_random.pkl \
  --images MSP60k/SUBMIT/images --output reports/audit.json
```

This hashes decoded RGB pixels, detects IDs/pixels crossing train/val/test, and
checks labels. If duplicates exist, preserve the original and create a new split:

```bash
python -m aq_visibility.workflow.data repair --pkl MSP60k/SUBMIT/dataset_random.pkl \
  --images MSP60k/SUBMIT/images --audit reports/audit.json --output data/dataset_random_dedup_v1.pkl
python -m aq_visibility.workflow.data audit --pkl data/dataset_random_dedup_v1.pkl \
  --images MSP60k/SUBMIT/images --output reports/audit_dedup.json
```

Repair removes duplicate groups from lower-priority partitions (test > val >
train); it never moves test samples into train. It writes removal provenance.
This is a new benchmark: rerun all baselines, do not compare its scores directly
with historical split scores. Pixel hashing cannot establish person-identity
separation or detect all near duplicates; the audit only claims exact matches.

## 2. Human evidence and natural visibility annotation

```bash
python -m aq_visibility.workflow.data templates --pkl data/dataset_random_dedup_v1.pkl \
  --images MSP60k/SUBMIT/images --output annotation
```

Two separate annotator sheets and an adjudication sheet are emitted per val/test
split. These are **candidate sheets**, not natural-occlusion ground truth.
Review and replace candidates within the same split to obtain 100 natural images
per split, 25 assigned to each target region, distributed across mild/medium/heavy
occlusion. Annotators A and B work independently; a reviewer adjudicates conflicts.
Record reviewer, severity, and `natural_occlusion_confirmed=yes`.

Visibility states are `visible`, `partial`, `occluded`, `uncertain`. Visibility
means evidence can be inspected, including evidence for attribute absence. A
person without glasses can have visible evidence for the glasses decision. Do
not infer visibility from a positive/negative attribute label or model confidence.
Optional `visible_fraction` is in [0,1]; uncertain entries are not targets.

`review_template.json` is a SEPARATE supervision input for synthetic pair creation.
It includes source hashes for 100 source images per partition, with all decisions
initially uncertain. Extend its records as needed; 100 candidates are not a claim
of adequate training coverage. For each reviewed source:

* Enter pixel box `[x0,y0,x1,y1]` within the original unpadded image for each region.
* Set `geometry=valid` only if that box represents the evidence region correctly.
* Mark each mapped attribute's evidence `visible` only when fully observable;
  partial/occluded/uncertain sources do not get absolute synthetic targets.
* Set source `state=reviewed` and a real reviewer identifier.

Pose/band estimates can be suggestions but never auto-approve these fields.
Geometry validity and attribute observability are separate judgments. Do not use
bags, gloves or clothing spanning multiple regions without reviewing the mapping
and box for that attribute. Review the supplied historical map before signing it.
The main classifier still predicts all 57 attributes; unreviewed ones have zero
auxiliary mask. No manual natural test labels enter training or checkpoint choice.

```bash
python -m aq_visibility.workflow.data build --pkl data/dataset_random_dedup_v1.pkl \
  --images MSP60k/SUBMIT/images --region-map data/occlusion/body_region_map.json \
  --reviews annotation/review_template.json --output data/occlusion_reviewed_v1
```

One deterministic pair per reviewed source is sampled with light/medium/heavy
25/50/75% coverage of the chosen region. Its PNG mask and original-resolution PNG
image are stored. Soft target = remaining evidence-box area only for explicitly
visible source evidence. Consistency requires zero occluder overlap, not merely
another region name. Original images are never assumed visible. Coverage is saved;
no valid labels means the supervised runner refuses to train. Old heuristic pair
files may be inspected with the historical loader, but their auxiliary masks are
zeroed and the new runner rejects their schema.

## 3. Real GPU diagnostic, then data pilot

```bash
python -m unittest discover -s aq_visibility/tests -p 'test_*.py'
python -m aq_visibility.workflow.smoke --variant C3 \
  --pkl data/dataset_random_dedup_v1.pkl --vision-weights /absolute/vmamba_small_pretrained.pth \
  --pretrained-lock /absolute/pretrained_lock.json --output reports/gpu_C3.json
```

Repeat diagnostic for C0, C2, C4-L1, C4b-KL and C3_MS; use `--batch-size 8` to check the planned microbatch. It uses explicitly artificial
tensors to check the real graph and AMP, never to establish scientific supervision.
The data smoke uses `workflow.run --mode smoke` with actual reviewed pairs, at most
4 train and 2 validation batches. Use a separate output directory; diagnostic
checkpoints cannot be resumed as a scientific run. Pilot is five full epochs of
the fixed 30-epoch schedule; full training resumes that checkpoint.

Shared `inputs.json` contains absolute paths, exactly these keys:

```json
{
  "pkl": "/absolute/dataset_random_dedup_v1.pkl",
  "images": "/absolute/images",
  "pairs": "/absolute/occlusion_reviewed_v1",
  "audit": "/absolute/audit_dedup.json",
  "vision_weights": "/absolute/vmamba_small_pretrained.pth",
  "pretrained_lock": "/absolute/pretrained_lock.json",
  "region_map": "/absolute/occlusion_reviewed_v1/body_region_map.json"
}
```

```bash
python -m aq_visibility.workflow.matrix --inputs inputs.json --output runs --stage pilot
python -m aq_visibility.workflow.matrix --inputs inputs.json --output runs --stage pilot --execute
python -m aq_visibility.workflow.matrix --inputs inputs.json --output runs --stage train --execute
python -m aq_visibility.workflow.matrix --inputs inputs.json --output runs --stage eval --execute
```

Without `--execute` this writes the 21 resolved run definitions and argv commands.
With it, runs execute sequentially on the selected `CUDA_VISIBLE_DEVICES`. Logs
are in each run directory. Train requires the completed pilot, test evaluation
requires completed full training. Default microbatch 8 × accumulation 8; change
`--microbatch` for the ENTIRE matrix before starting, never per variant.

The runner stores model/optimizer/scheduler/scaler, RNG, loader RNG, configs,
source/input/pretrained hashes and environment. Resume is at epoch boundaries;
source/config mismatch is rejected. `STOP_AFTER_EPOCH` in a run directory requests
a stop after a durable checkpoint; `STOP_QUEUE` in the matrix directory prevents
the next job. These files do not kill other people's processes. Clean validation
mA selects checkpoints with strict improvement, preserving the earlier tie.

## 4. Metrics, conditional extensions and interpretation

Each evaluation saves JSON and NPZ (names, attribute order, labels, probabilities,
clean/occluded visibility and masks). Occluded metrics exclude unpaired images.
Region/severity support and valid-mask counts accompany metrics. CPU tests cover
threshold ties, the official F1/IoU distinction, empty masks, unknown targets,
shared transforms, partition leakage, accumulation tails and checkpoint replay.

```bash
python -m aq_visibility.workflow.report aggregate runs/*/test_metrics.json --output reports/summary.json
python -m aq_visibility.workflow.report natural --predictions runs/C3_s42/test_metrics.npz \
  --labels annotation/annotator_adjudicated_test.csv --split test --output reports/natural_test.json
python -m aq_visibility.workflow.report small-gate --report runs/C3_s42/val_metrics.json \
  --visual-review-complete --output reports/ms_eligibility.json
```

Evaluate validation explicitly with `workflow.run --mode eval --split val` and
`--checkpoint .../best.pth` to produce `val_metrics`. Use natural validation only
to assess the proxy; natural test remains locked until the final evaluation.
Binary visibility AUC/accuracy exclude partial and uncertain labels. Soft MAE
uses only explicit numerical targets. An unavailable class yields N/A AUC.

The small-attribute decision requires visual review AND validation mA below overall
mA by .05 for a named small attribute. C3_MS reuses stage 1, projection and 16×8
pooling (128 extra tokens), appended to the 32 main tokens. Supply its validation
decision via `--ablation-evidence`. Run the same three seeds. Only extend the
consistency model with MS when the mean small-attribute validation mA improves and
overall clean validation mA drops by no more than .005. `report compare-ms --base
<3 C3 validation JSONs> --multiscale <3 C3_MS validation JSONs> --output <decision>`
checks all three matched seeds and emits that decision. Both `C4b_MS` and
`C4-L1_MS` accept it. Report VRAM and runtime.

Background is an explicit `--background-weights` ablation with validation decision
and a locked pretrained checkpoint; compare against the chosen same model without
background. The existing branch consumes the whole image as context (it is not a
segmented background-only input). Do not attribute its effect to visibility.

C0→C2 isolates architecture under clean classification; C1→C2-Aug matches ordinary
augmentation; C2→C3 measures visibility supervision; C3→C4 variants measure
consistency. Lower consistency gap alone is not improved attribute recognition.


Before interpreting the natural pilot, run the independent-label audit for each split:

```bash
python -m aq_visibility.workflow.report annotation-audit \
  --first annotation/annotator_a_val.csv --second annotation/annotator_b_val.csv \
  --adjudicated annotation/annotator_adjudicated_val.csv --split val \
  --output reports/annotation_val.json
```

It reports agreement, disagreements, region/severity counts and the 100-image,
25-per-region pilot coverage requirement. It rejects incomplete or unconfirmed
natural samples and identical annotator IDs. A tool cannot verify that the people
actually annotated independently; that remains the study team's responsibility.
