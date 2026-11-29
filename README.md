# CBCT → segmentation masks → slice selection → LLM dental assessment

Full pipeline, in order:

```
 (A) train / get a segmentation model        umamba2_toothfairy3_task1_train.ipynb   (or use an existing nnU-Net model)
 (B) CBCT volumes → tooth/canal/sinus masks   predict_masks.py  (+ mask_export.py)   (or app.py Gradio Space)
 (C) pick informative slices per scan         make_slice_index.py
 (D) MedGemma report generation               generate_predictions_multimodal.py
```

Put the scripts in **one folder** (`predict_masks.py` and `app.py` import `mask_export.py`; the others are standalone).

---

## 0. Data layout

Your raw data (MMDental style):

```
MMDental/
  1/1.nii
  10/10.nii
  100/100.nii
  ...
```

**Case id = file name without `.nii` / `.nii.gz`** (`"1"`, `"10"`, `"100"`, ...). The same id must be used everywhere:
mask file names, `rag.json` keys, `slice_index*.json` keys. A mismatch does not crash — the report script silently runs without
facts/images for that case and adds *"mask file not found"* to the report. Do not keep an nnU-Net `_0000` suffix in case ids.

Working layout produced by the steps below:

```
project/
  MMDental/                      raw volumes (nested)
  volumes_flat/                  <case_id>.nii symlinks            (step B, --flat_volumes_dir)
  masks/                         <case_id>.nii.gz + label_map.json (step B)
  slice_index.json               axial-only                        (step C)
  slice_index_views.json         axial+coronal+sagittal            (step C)
  slice_index_meta.json          ranges used / notes               (step C)
  previews/                      QC contact sheets                 (step C, optional)
  rag.json                       your RAG output                   (input to step D)
  predictions.json, reports.json, generation_status.csv, submission.zip, facts_cache/, qc_overlays/   (step D)
```

---

## A. Segmentation model

### A1. Train U-Mamba2 on ToothFairy3 Task 1 — `umamba2_toothfairy3_task1_train.ipynb`

1. Open the notebook on a CUDA GPU machine (the official recipe: 32 GB VRAM, patch 160x288x288, 1500 epochs, ~days).
2. Edit the **config cell**: `RAW_TF3_DIR` (folder with `imagesTr/` and `labelsTr/`), `WORK_DIR`, `EXPORT_DIR`;
   `PATCH` (`"128x256x256"` for less VRAM) and optionally `NUM_EPOCHS` (an int creates a shortened, *non-official* trainer; `None` = official 1500 epochs).
3. Run all cells. It installs the repo + `mamba-ssm`, downloads the pretrained weights, converts the dataset with the repo's own
   `mapping_DS119_singlepulp` (loaded from the repo script, not hand-typed), fingerprints/plans/preprocesses, trains fold `all`, and exports.
   Re-running the training cell resumes from `checkpoint_latest.pth`.

Outputs in `EXPORT_DIR` (also zipped):

| File | Meaning |
|---|---|
| `<trainer>__<plans>__<config>/` | model folder: `plans.json`, `dataset.json`, `fold_all/checkpoint_final.pth` |
| `label_remap.json` | model label id → original ToothFairy3 id (teeth, canals, sinuses only) |
| `label_map.json` | for the report script (`--label_map`) |
| `mapping_DS119_singlepulp.json`, `remapped_dataset.json` | the official mapping used |

Trained on all cases → no validation score is produced.

### A2. Or use an existing nnU-Net model
Any nnU-Net v2 ToothFairy model folder works (`plans.json`, `dataset.json`, `fold_0/checkpoint_best.pth`). The `app.py` Space uses one
(`model/`, fold 0, `checkpoint_best.pth`).

> **Git LFS:** if loading fails with `UnpicklingError: invalid load key, 'v'`, the checkpoint is an LFS pointer file. Run `git lfs pull`
> (or download the real file). `predict_masks.py` detects this and stops with a clear message.

---

## B. Make masks — `predict_masks.py`

Needs: `mask_export.py` in the same folder; `nnunetv2`, `torch`, `nibabel`; a CUDA GPU (CPU works but is slow).
For a model trained with the notebook (U-Mamba2) the **U-Mamba2 fork of nnunetv2 and `mamba-ssm` must be installed** in this
environment (stock nnunetv2 cannot build `UMambaBot2`).

**Model from the notebook (U-Mamba2, remapped labels):**
```bash
python predict_masks.py \
  --input_dir MMDental --output_dir masks --flat_volumes_dir volumes_flat \
  --model_dir /path/to/EXPORT_DIR/<trainer>__<plans>__<config> \
  --folds all --checkpoint checkpoint_final.pth \
  --label_remap /path/to/EXPORT_DIR/label_remap.json
```
**Existing ToothFairy2-style model (fold 0, best checkpoint):**
```bash
python predict_masks.py --input_dir MMDental --output_dir masks --flat_volumes_dir volumes_flat --model_dir model
```

> **Label remap — important.** `--label_remap auto` (default) guesses: max label > 42 → ids are already original; otherwise it applies the
> standard ToothFairy2 contiguous remap. That guess is **wrong for the notebook model** (its ids go up to 46), so always pass
> `--label_remap .../label_remap.json` for it. If you know your scheme, force `identity` or `contiguous`. Check the log line
> `[mask_export] LABEL_REMAP=...` on the first scan. A wrong remap gives wrong tooth numbers *without any error*.

Other options: `--tile_step_size 0.7` (lower = slower/more accurate), `--tta` (mirroring TTA; off by default because left/right flips swap
tooth sides), `--device cpu`, `--keep_jaws`, `--overwrite`. Existing masks are skipped on re-run.

**Outputs**

| Path | Format |
|---|---|
| `masks/<case_id>.nii.gz` | `uint8`, same shape/affine as the input scan. Teeth = FDI number (11–18, 21–28, 31–38, 41–48); 3 = left inferior alveolar canal, 4 = right; 5 = left maxillary sinus, 6 = right; everything else 0 |
| `masks/label_map.json` | `{"structures": {"canal_left":3,"canal_right":4,"sinus_left":5,"sinus_right":6}, "teeth": {"11":11, ...}}` → `--label_map` |
| `volumes_flat/<case_id>.nii` | symlinks, so `--volume_dir` is a flat folder (the report script cannot read nested folders) |
| `masks/FAILED.txt` | only if some cases failed (exit code 1) |

Harmless log noise: `Detected old nnU-Net plans format`, `torch.jit.interface is deprecated`, and
`memory allocation failed with OOM ... ` (nnU-Net falls back to CPU for the resampling step; output is still correct).
If a run actually dies from OOM, set `perform_everything_on_device=False` in `predict_masks.py`.

*Alternative:* `app.py` is a Gradio Space doing the same (single scan → `<case_id>.nii.gz` + `label_map.json`; Batch tab → `masks.zip`).
Env vars: `LABEL_REMAP`, `KEEP_JAWS=1`. Case id = uploaded file name stem.

---

## C. Select slices — `make_slice_index.py`

```bash
python make_slice_index.py --volume_dir volumes_flat --mask_dir masks --preview_dir previews
```
Options: `--n_axial 4 --n_coronal 2 --n_sagittal 2` (0 disables a view), `--slice_axis 2` (**must equal** the report script's),
`--workers N` (~2–3 GB RAM each), `--limit N`.

**Method (per case, per view):** dental range from the tooth mask (99% of tooth voxels, +3% padding; your fixed
`AXIAL/CORONAL/SAGITTAL_RANGE` if no mask) → score = 0.6·mask (tooth area, distinct teeth cut, canal/sinus area) + 0.4·image
(mean of std, occupancy >200 HU, entropy on intensities windowed to [-1000, 2500]) → low-information slices dropped →
range split into n bins, best valid slice per bin (informative **and** spread: height / anterior-posterior / left-right).
A bin with no valid slice yields none, so you may get fewer than n.

**Outputs**

| File | Format |
|---|---|
| `slice_index.json` | `{"1": [64, 72, 80, 90], ...}` axial only |
| `slice_index_views.json` | `{"1": {"axial": [...], "coronal": [...], "sagittal": [...]}, ...}` |
| `slice_index_meta.json` | per case: ranges used (`[lo, hi, "mask"/"fallback"]`), shape, axis codes, notes |
| `previews/<case_id>.png` | rows = axial / coronal / sagittal chosen slices — **open a few before the full run** |

Indices are absolute, with `--slice_axis` moved last: axial `vol[:,:,k]`, coronal `vol[:,k,:]`, sagittal `vol[k,:,:]`.
(This is for the report model's images; it is independent of the BiomedCLIP retrieval slices behind your RAG.)

---

## D. Generate assessments — `generate_predictions_multimodal.py`

Needs `torch`, `transformers`, `peft`, `nibabel`, `scipy`, `Pillow`, and access to `google/medgemma-1.5-4b-it`.

```bash
python generate_predictions_multimodal.py \
  --rag_json rag.json --mode facts_images \
  --volume_dir volumes_flat --mask_dir masks \
  --label_map masks/label_map.json \
  --slice_index_json slice_index_views.json \
  --lora_adapter /path/to/lora_adapter \
  --facts_dir facts_cache --save_images_dir qc_overlays \
  --limit 3          # first run: test 3 cases, then remove
```

| `--mode` | Uses | Needs |
|---|---|---|
| `text` | age/sex/main appeal + retrieved records | `rag.json` |
| `facts` | + tooth facts file from the mask | + `--mask_dir`, `--label_map` |
| `facts_images` | + overview slices (axial/coronal/sagittal) + tooth-centred crops | + `--volume_dir`, `--slice_index_json` |

Useful options: `--max_axial_overview 4`, `--slice_axis 2`, `--overview_size 896`, `--crop_half 80`, `--max_exemplars 5`,
`--max_new_tokens 700`, `--copy_threshold 0.5`, `--fallback unable|top_case`, `--min_component_voxels 100`.

**`rag.json` input** — dict keyed by case id (or a list of objects with `case_id`). Per case the script reads
`patient_context` (`age`, `age_group`, `sex`) or `query_text` ("Age: … Sex: … Main appeal: …"), the main appeal
(`main_appeal` / `Main appeal` / `chief_complaint` / in `patient_context`), and `retrieved_exemplars`: a list of
`{"rank", "similarity" (or cosine/reranker_score), "record": {"Case ID", "Age group", "Sex", "Main appeal", "Oral Check", "Diagnosis", "Diagnosis categories", "Treatment plan"}}`.

**Outputs**

| File | Content |
|---|---|
| `predictions.json` | `{case_id: {"Oral Check": "...", "Diagnosis": "...", "Treatment plan": "..."}}` — source tags stripped; used for scoring |
| `reports.json` | per case: `status` (`model` / `model_after_retry` / `fallback`), tagged fields, validation `flags`, `mismatch_teeth`, `n_images`, 7-section draft report |
| `generation_status.csv` | `Case ID, generation_status, n_flags, mismatch, n_images` |
| `submission.zip` | contains `predictions.json` |
| `facts_cache/<case_id>.txt` | the facts text given to the model (cache; reused if newer than the mask) |
| `qc_overlays/<case_id>/NN.png` | exactly the images the model saw (red outline = segmented structures, yellow = complaint tooth) |

Images per case with defaults: 4 axial + 2 coronal + 2 sagittal overview + up to 3 axial crops of teeth named in the complaint
(≤ 11). Coronal/sagittal are oriented from the NIfTI affine (superior at top; coronal: patient-right on image left; sagittal:
anterior on image left) and letterboxed; axial is rendered as before.

The old axial-only `slice_index.json` is still accepted (a longer list is reduced to `--max_axial_overview` evenly spaced slices).

---

## Pre-flight checklist

1. `masks/` has one file per case; the first scan's log showed the intended `LABEL_REMAP`.
2. Open a few `previews/*.png` and `qc_overlays/*/*.png`: teeth/outlines align, orientation looks standard.
3. Case ids are identical in `volumes_flat/`, `masks/`, `rag.json`, `slice_index*.json` (otherwise silent fallbacks — check `reports.json` notes / `n_images`).
4. `--slice_axis` is the same in `make_slice_index.py` and `generate_predictions_multimodal.py` (default 2).
5. Run `--limit 3` before the full run.

## Known caveats

- Not run end-to-end on your data: the scripts were unit-tested on synthetic volumes; the notebook was not executed (needs GPU + dataset).
- LoRA adapter trained on the old prompts (4 axial images, old system-prompt text) sees a distribution shift with the new views/prompt.
  Compare against `--slice_index_json slice_index.json`, or retrain with the current `build_messages`.
- Slice thresholds/weights in `make_slice_index.py` (top of file) assume HU-like intensities and were not tuned on real scans.
- Automatic masks can be wrong; "Not detected" ≠ "missing" (the prompt and report say so). Output is a draft for clinician review.
