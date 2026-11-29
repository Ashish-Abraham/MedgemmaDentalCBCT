#!/usr/bin/env python
"""
predict_masks.py - segment every CBCT in a directory and write masks in the format expected by
generate_predictions_multimodal.py.

  python predict_masks.py --input_dir MMDental --output_dir masks --model_dir model

Input layout (searched recursively), e.g. MMDental/1/1.nii, MMDental/10/10.nii, ...
Case id = file name without .nii / .nii.gz (so "1", "10", "100", ...); masks are written FLAT.
Add --flat_volumes_dir volumes_flat to also create <case_id>.nii symlinks there, because
generate_predictions_multimodal.py expects --volume_dir to be a flat folder of <case_id>.nii[.gz].

Output (in --output_dir):
  <case_id>.nii.gz   uint8 mask on the scan's own grid; teeth = FDI number, canals 3/4, sinuses 5/6
  label_map.json     pass to the other script as --label_map

Needs mask_export.py in the same folder. Case id = input file name without .nii.gz / .nii.
Optional: --label_remap auto | identity | contiguous | /path/remap.json   (see mask_export.py)
"""
import os
import sys
import json
import time
import shutil
import argparse
import tempfile
import traceback
from pathlib import Path

# nnU-Net wants these set before import; values are irrelevant for inference.
for _k in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
    os.environ.setdefault(_k, os.path.join(tempfile.gettempdir(), _k))
    os.makedirs(os.environ[_k], exist_ok=True)

import torch
import nibabel as nib
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mask_export import export_mask, case_id_from_path, LABEL_MAP


def check_model_dir(model_dir, folds, checkpoint):
    model_dir = Path(model_dir)
    needed = [model_dir / "plans.json", model_dir / "dataset.json"] + \
             [model_dir / f"fold_{f}" / checkpoint for f in folds]
    for p in needed:
        if not p.exists():
            sys.exit(f"Missing model file: {p}")
        with open(p, "rb") as fh:
            head = fh.read(64)
        if head.startswith(b"version https://git-lfs"):
            sys.exit(f"{p} is a Git LFS pointer, not the real file. Run `git lfs pull` "
                     f"(or download the file directly) and retry.")
    ck = model_dir / f"fold_{folds[0]}" / checkpoint
    if ck.stat().st_size < 1_000_000:
        sys.exit(f"{ck} is only {ck.stat().st_size} bytes - not a valid checkpoint.")


def list_volumes(input_dir):
    """Recursively find CBCT volumes, e.g. MMDental/<id>/<id>.nii. Returns {case_id: path}."""
    root = Path(input_dir)
    vols = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or any(part.startswith(".") for part in p.relative_to(root).parts):
            continue
        if not (p.name.endswith(".nii.gz") or p.name.endswith(".nii")):
            continue
        cid = case_id_from_path(p.name)
        if cid in vols:
            sys.exit(f"Duplicate case id '{cid}':\n  {vols[cid]}\n  {p}\n"
                     f"Each case must have a unique file name (the case id is the file name without extension).")
        if p.parent != root and p.parent.name != cid:
            print(f"WARNING: file {p} is in folder '{p.parent.name}' but its case id is '{cid}'")
        vols[cid] = p
    return vols


def link_flat_volumes(vols, flat_dir):
    """Symlink every volume as <flat_dir>/<case_id><ext> so --volume_dir can point at a flat folder."""
    flat = Path(flat_dir)
    flat.mkdir(parents=True, exist_ok=True)
    for cid, p in vols.items():
        ext = ".nii.gz" if p.name.endswith(".nii.gz") else ".nii"
        dst = flat / f"{cid}{ext}"
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(os.path.abspath(p), dst)
    print(f"Linked {len(vols)} volumes into {flat}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True, help="root folder searched recursively for .nii/.nii.gz (e.g. MMDental/<id>/<id>.nii)")
    ap.add_argument("--output_dir", required=True, help="where <case_id>.nii.gz masks are written")
    ap.add_argument("--flat_volumes_dir", default=None,
                    help="also create <case_id>.nii symlinks here (use as --volume_dir for the report script)")
    ap.add_argument("--model_dir", default=str(Path(__file__).resolve().parent / "model"))
    ap.add_argument("--folds", nargs="+", default=["0"], help="e.g. 0  or  all (model from the training notebook)")
    ap.add_argument("--checkpoint", default="checkpoint_best.pth")
    ap.add_argument("--tile_step_size", type=float, default=0.7, help="lower = slower, slightly more accurate")
    ap.add_argument("--tta", action="store_true", help="enable mirroring TTA (off by default)")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    ap.add_argument("--label_remap", default=os.environ.get("LABEL_REMAP", "auto"))
    ap.add_argument("--keep_jaws", action="store_true", help="also keep labels 1 and 2 (default: only teeth/canals/sinuses)")
    ap.add_argument("--overwrite", action="store_true", help="re-do cases whose mask already exists")
    args = ap.parse_args()
    args.folds = [int(f) if f.isdigit() else f for f in args.folds]

    vols = list_volumes(args.input_dir)
    if not vols:
        sys.exit(f"No .nii/.nii.gz files in {args.input_dir}")
    print("first cases:", ", ".join(f"{c} <- {p}" for c, p in list(vols.items())[:3]))
    if args.flat_volumes_dir:
        link_flat_volumes(vols, args.flat_volumes_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    check_model_dir(args.model_dir, args.folds, args.checkpoint)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"{len(vols)} volumes | model {args.model_dir} | device {device}")
    predictor = nnUNetPredictor(
        tile_step_size=args.tile_step_size, use_gaussian=True, use_mirroring=args.tta,
        perform_everything_on_device=(device.type == "cuda"), device=device,
        verbose=False, allow_tqdm=True)
    predictor.initialize_from_trained_model_folder(
        args.model_dir, use_folds=tuple(args.folds), checkpoint_name=args.checkpoint)

    with open(out_dir / "label_map.json", "w") as f:
        json.dump(LABEL_MAP, f, indent=2)

    done, skipped, failed = 0, 0, []
    for n, (cid, vp) in enumerate(vols.items(), 1):
        out_path = out_dir / f"{cid}.nii.gz"
        if out_path.exists() and not args.overwrite:
            skipped += 1
            print(f"[{n}/{len(vols)}] {cid}: exists, skipping")
            continue
        work = Path(tempfile.mkdtemp(prefix="cbct_"))
        t0 = time.time()
        try:
            in_path = vp
            if vp.name.endswith(".nii"):          # nnU-Net model expects .nii.gz
                in_path = work / f"{cid}.nii.gz"
                nib.save(nib.load(str(vp)), str(in_path))
            seg_trunc = str(work / "seg")          # nnU-Net appends .nii.gz
            predictor.predict_from_files_sequential(
                [[str(in_path)]], [seg_trunc], save_probabilities=False, overwrite=True,
                folder_with_segs_from_prev_stage=None)
            seg_path = seg_trunc + ".nii.gz"
            if not os.path.exists(seg_path):
                raise RuntimeError("nnU-Net produced no output")
            present = export_mask(seg_path, out_path, ref_volume=vp,
                                  remap_spec=args.label_remap, keep_jaws=args.keep_jaws)
            done += 1
            print(f"[{n}/{len(vols)}] {cid}: {len(present)} labels, {time.time() - t0:.0f}s")
        except Exception as e:
            traceback.print_exc()
            failed.append(f"{cid}: {e}")
            if out_path.exists():
                out_path.unlink()
        finally:
            shutil.rmtree(work, ignore_errors=True)

    print(f"\nDone: {done} written, {skipped} skipped, {len(failed)} failed -> {out_dir}")
    if failed:
        (out_dir / "FAILED.txt").write_text("\n".join(failed))
        print("Failures:\n  " + "\n  ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
