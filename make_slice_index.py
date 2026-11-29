#!/usr/bin/env python
"""
make_slice_index.py - choose the most informative slices per CBCT, in three views, for the report script.

Method (per case, per view):
  1. Dental range: from the tooth mask (FDI labels 11-48): the span holding 99% of tooth voxels along the view
     axis (+3% padding). Without a mask: your fixed ranges (AXIAL/CORONAL/SAGITTAL_RANGE), clipped to the volume.
  2. Image score inside that range, on intensities windowed to [-1000, 2500]:
        mean of min-max normalised  intensity std, dense-tissue occupancy (>200 HU), histogram entropy.
  3. Mask score (if mask): tooth area, number of distinct teeth cut (>= MIN_PX px), canal/sinus area.
     score = 0.6 * mask + 0.4 * image   (image only if no mask), smoothed over 5 slices.
  4. Low-information slices are dropped (low std / occupancy / entropy, or almost no tooth area).
  5. Stratified pick: the range is cut into n equal bins and the best valid slice of each bin is kept, so the
     slices are informative AND spread out (height for axial; anterior/posterior for coronal; left/right for sagittal).
     A bin with no valid slice yields nothing, so you can get fewer than n slices.

Writes
  slice_index.json         {case_id: [axial indices]}                      works with the current report script
  slice_index_views.json   {case_id: {"axial": [...], "coronal": [...], "sagittal": [...]}}   needs report_script_patch.py
  slice_index_meta.json    ranges used, whether the mask was used, notes
Indices are absolute, in the array where --slice_axis has been moved last (same as the report script):
axial = vol[:, :, k], coronal = vol[:, k, :], sagittal = vol[k, :, :].
"""
import os
import sys
import json
import argparse
import traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import nibabel as nib

WIN_LO, WIN_HI = -1000.0, 2500.0
DENSE_HU = 200.0                       # "foreground occupancy" threshold (bone / dense tissue vs air / soft tissue)
FALLBACK_RANGE = {"axial": (86, 396), "sagittal": (122, 535), "coronal": (52, 471)}   # your fixed ranges
VIEW_AXIS = {"axial": 2, "coronal": 1, "sagittal": 0}   # axis of the array whose index is the slice number
W_MASK, W_IMG = 0.6, 0.4
SMOOTH = 5
OCC_MIN, STD_MIN, ENT_MIN = 0.02, 3.0, 1.0              # low-information thresholds (std on 0-255 scale)
MIN_TOOTH_FRAC = 0.10                                   # keep slices with >=10% of the view's max tooth area
MIN_PX = 4                                              # px (stride-2 grid) for a tooth to count as "cut"
MIN_TOOTH_VOXELS = 500


def case_id_of(name):
    for e in (".nii.gz", ".nii"):
        if name.endswith(e):
            return name[:-len(e)]
    return name


def load_arr(path, slice_axis, is_mask=False):
    img = nib.load(str(path))
    order = [a for a in range(3) if a != slice_axis] + [slice_axis]
    codes = nib.aff2axcodes(img.affine)
    codes = tuple(codes[a] for a in order)
    if is_mask:
        a = np.rint(np.asarray(img.dataobj)).astype(np.int32)
        a = np.where((a >= 0) & (a <= 255), a, 0).astype(np.uint8)
    else:
        a = img.get_fdata(dtype=np.float32)
    if a.ndim > 3:
        a = a[..., 0]
    return np.transpose(a, order), codes


def window_u8(v):
    np.clip(v, WIN_LO, WIN_HI, out=v)
    v -= WIN_LO
    v *= 255.0 / (WIN_HI - WIN_LO)
    return v.astype(np.uint8)


def mm(x):
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x, dtype=np.float64)


def smooth(x, k=SMOOTH):
    if len(x) < k:
        return x
    p = np.pad(x, (k // 2, k // 2), mode="edge")
    return np.convolve(p, np.ones(k) / k, mode="valid")


def dental_range(tooth, axis, view, n_axis):
    if tooth is not None:
        other = tuple(a for a in range(3) if a != axis)
        area = tooth.sum(axis=other)
        total = int(area.sum())
        if total >= MIN_TOOTH_VOXELS:
            c = np.cumsum(area)
            lo = int(np.searchsorted(c, 0.005 * total))
            hi = int(np.searchsorted(c, 0.995 * total))
            pad = max(2, int(0.03 * (hi - lo + 1)))
            return max(0, lo - pad), min(n_axis - 1, hi + pad), "mask"
    lo, hi = FALLBACK_RANGE[view]
    lo, hi = max(0, lo), min(n_axis - 1, hi - 1)
    if hi <= lo:
        lo, hi = 0, n_axis - 1
    return lo, hi, "fallback"


def view_scores(u8, mask, axis, lo, hi, stride=2):
    v = np.moveaxis(u8, axis, 0)[lo:hi + 1, ::stride, ::stride]
    n = v.shape[0]
    dense = int((DENSE_HU - WIN_LO) / (WIN_HI - WIN_LO) * 255)
    std, occ, ent = np.empty(n), np.empty(n), np.empty(n)
    for i in range(n):
        s = v[i]
        std[i] = s.std()
        occ[i] = (s >= dense).mean()
        p = np.bincount((s >> 2).ravel(), minlength=64).astype(np.float64)
        p = p[p > 0] / p.sum()
        ent[i] = -(p * np.log2(p)).sum()
    img = (mm(std) + mm(occ) + mm(ent)) / 3.0
    valid = (occ >= OCC_MIN) & (std >= STD_MIN) & (ent >= ENT_MIN)
    if mask is None:
        return smooth(img), valid
    mv = np.moveaxis(mask, axis, 0)[lo:hi + 1, ::stride, ::stride]
    area, ndist, struct = np.empty(n), np.empty(n), np.empty(n)
    for i in range(n):
        c = np.bincount(mv[i].ravel(), minlength=49)
        t = c[11:49]
        area[i], ndist[i], struct[i] = t.sum(), (t >= MIN_PX).sum(), c[3:7].sum()
    msc = 0.5 * mm(area) + 0.4 * mm(ndist) + 0.1 * mm(struct)
    valid &= area >= MIN_TOOTH_FRAC * max(area.max(), 1)
    return smooth(W_MASK * msc + W_IMG * img), valid


def pick(score, valid, lo, n):
    L = len(score)
    edges = np.linspace(0, L, n + 1)
    out = []
    for b in range(n):
        a, z = int(round(edges[b])), int(round(edges[b + 1]))
        z = max(z, a + 1)
        seg = np.where(valid[a:z], score[a:z], -np.inf)
        if np.isfinite(seg).any():
            out.append(lo + a + int(seg.argmax()))
    return sorted(set(out))


def orient_plane(a, view, codes):
    if view == "axial":
        return a
    a = a.T
    if codes[2] == "S":
        a = a[::-1]
    if view == "coronal" and codes[0] == "R":
        a = a[:, ::-1]
    if view == "sagittal" and codes[1] == "A":
        a = a[:, ::-1]
    return np.ascontiguousarray(a)


def save_preview(path, u8, sel, codes, tile=224):
    from PIL import Image
    rows = []
    for view in ("axial", "coronal", "sagittal"):
        tiles = []
        for k in sel.get(view, []):
            pl = u8[:, :, k] if view == "axial" else (u8[:, k, :] if view == "coronal" else u8[k, :, :])
            pl = orient_plane(pl, view, codes)
            s = max(pl.shape)
            sq = np.zeros((s, s), np.uint8)
            sq[(s - pl.shape[0]) // 2:(s - pl.shape[0]) // 2 + pl.shape[0],
               (s - pl.shape[1]) // 2:(s - pl.shape[1]) // 2 + pl.shape[1]] = pl
            tiles.append(np.array(Image.fromarray(sq).resize((tile, tile))))
        if tiles:
            rows.append(np.concatenate(tiles, 1))
    if rows:
        w = max(r.shape[1] for r in rows)
        rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]))) for r in rows]
        Image.fromarray(np.concatenate(rows, 0)).save(path)


def process_case(job):
    cid, vol_path, mask_path, o = job
    notes = []
    try:
        vol, codes = load_arr(vol_path, o["slice_axis"])
        u8 = window_u8(vol)
        del vol
        mask = tooth = None
        if mask_path is not None:
            mask, _ = load_arr(mask_path, o["slice_axis"], is_mask=True)
            if mask.shape != u8.shape:
                notes.append(f"mask shape {mask.shape} != volume {u8.shape}; mask ignored")
                mask = None
            else:
                tooth = (mask >= 11) & (mask <= 48)
        else:
            notes.append("no mask; image-only scoring and fixed ranges")
        sel, rng = {}, {}
        for view in ("axial", "coronal", "sagittal"):
            n = o["n"][view]
            if n <= 0:
                sel[view] = []
                continue
            axis = VIEW_AXIS[view]
            lo, hi, src = dental_range(tooth, axis, view, u8.shape[axis])
            score, valid = view_scores(u8, mask, axis, lo, hi)
            idx = pick(score, valid, lo, n)
            if not idx:
                idx = sorted(set(np.linspace(lo, hi, n).round().astype(int).tolist()))
                notes.append(f"{view}: no valid slice, uniform fallback")
            sel[view] = [int(i) for i in idx]
            rng[view] = [lo, hi, src]
        if o["preview_dir"]:
            save_preview(Path(o["preview_dir"]) / f"{cid}.png", u8, sel, codes)
        return cid, sel, {"ranges": rng, "mask_used": mask is not None, "shape": list(u8.shape),
                          "axcodes": list(codes), "notes": notes}, None
    except Exception:
        return cid, None, None, traceback.format_exc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume_dir", required=True, help="searched recursively for .nii/.nii.gz; case id = file name stem")
    ap.add_argument("--mask_dir", default=None, help="<case_id>.nii.gz tooth masks from predict_masks.py (strongly recommended)")
    ap.add_argument("--output", default="slice_index.json", help="axial-only {case: [idx]} for the current report script")
    ap.add_argument("--output_views", default="slice_index_views.json")
    ap.add_argument("--output_meta", default="slice_index_meta.json")
    ap.add_argument("--n_axial", type=int, default=4)
    ap.add_argument("--n_coronal", type=int, default=2)
    ap.add_argument("--n_sagittal", type=int, default=2)
    ap.add_argument("--slice_axis", type=int, default=2, help="must match --slice_axis of the report script")
    ap.add_argument("--workers", type=int, default=1, help="each worker needs ~2-3 GB RAM")
    ap.add_argument("--preview_dir", default=None, help="save a contact sheet of the chosen slices per case")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    vols = {}
    for p in sorted(Path(args.volume_dir).rglob("*")):
        if p.is_file() and (p.name.endswith(".nii.gz") or p.name.endswith(".nii")) \
                and not any(x.startswith(".") for x in p.relative_to(args.volume_dir).parts):
            cid = case_id_of(p.name)
            if cid in vols:
                sys.exit(f"duplicate case id {cid}: {vols[cid]} / {p}")
            vols[cid] = p
    if not vols:
        sys.exit("no volumes found")
    if args.limit:
        vols = dict(list(vols.items())[: args.limit])
    if args.preview_dir:
        Path(args.preview_dir).mkdir(parents=True, exist_ok=True)
    opts = {"slice_axis": args.slice_axis, "preview_dir": args.preview_dir,
            "n": {"axial": args.n_axial, "coronal": args.n_coronal, "sagittal": args.n_sagittal}}
    jobs = []
    for cid, vp in vols.items():
        mp = None
        if args.mask_dir:
            for e in (".nii.gz", ".nii"):
                c = Path(args.mask_dir) / f"{cid}{e}"
                if c.exists():
                    mp = c
                    break
        jobs.append((cid, vp, mp, opts))

    views, flat, meta, failed = {}, {}, {}, {}
    it = map(process_case, jobs) if args.workers <= 1 else ProcessPoolExecutor(args.workers).map(process_case, jobs)
    for n, (cid, sel, info, err) in enumerate(it, 1):
        if err:
            failed[cid] = err
            print(f"[{n}/{len(jobs)}] {cid}: FAILED\n{err}")
            continue
        views[cid], flat[cid], meta[cid] = sel, sel["axial"], info
        print(f"[{n}/{len(jobs)}] {cid}: " + " | ".join(f"{v} {sel[v]}" for v in sel)
              + ("" if info["mask_used"] else "  (no mask)"))
    json.dump(flat, open(args.output, "w"), indent=1)
    json.dump(views, open(args.output_views, "w"), indent=1)
    json.dump(meta, open(args.output_meta, "w"), indent=1)
    print(f"\n{len(views)} cases -> {args.output}, {args.output_views}, {args.output_meta}; {len(failed)} failed")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
