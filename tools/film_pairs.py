#!/usr/bin/env python3
"""Film training pairs for tools/train_sr.py, from raw luma dumps made on the tablet.

    film-test degrade film.mp4 /data/local/tmp/film-540 750000,1500000 300 /data/local/tmp/hr.y
    film-test frames /data/local/tmp/film-540-750k.mp4 /data/local/tmp/lr750.y --every 300
    film-test frames /data/local/tmp/film-540-1500k.mp4 /data/local/tmp/lr1500.y --every 300
    python tools/film_pairs.py --hr hr.y --lr lr750.y lr1500.y --out build/film

HR is the film's own luma (e.g. 1920x1080); LR is the same frame 2x2-averaged and H.264-compressed at
half size, so the network learns 540p -> 1080p on real film content with real codec artifacts and then
runs 1080p -> 4K. Luma stays as decoded (limited range, 16-235), exactly what the NPU sees on the device.
Whole 10-minute blocks are held out for validation, so no validation frame has a near-twin in training.

Writes hr.npy [N,H,W] and lr.npy [N,K,H/2,W/2] (uint8) and meta.npz (frame index, validation flag).
"""
import argparse
import os

import numpy as np


def read_dump(path):
    with open(path + ".txt") as f:
        W, H = map(int, f.readline().split())
        rows = [tuple(map(int, line.split())) for line in f if line.strip()]
    data = np.fromfile(path, np.uint8)
    if data.size != len(rows) * W * H:
        raise SystemExit("%s: %d bytes for %d frames of %dx%d" % (path, data.size, len(rows), W, H))
    return data.reshape(len(rows), H, W), np.array([r[0] for r in rows], np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hr", required=True, help="full-size luma dump")
    ap.add_argument("--lr", nargs="+", required=True, help="half-size luma dumps of the same frames")
    ap.add_argument("--out", default="build/film")
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--block", type=float, default=600.0, help="seconds per hold-out block")
    ap.add_argument("--val-every", type=int, default=6, help="every n-th block is validation")
    ap.add_argument("--min-std", type=float, default=4.0, help="skip nearly flat frames (black, fades)")
    args = ap.parse_args()

    hr, hidx = read_dump(args.hr)
    lrs = [read_dump(p) for p in args.lr]
    common = set(hidx.tolist())
    for _, idx in lrs:
        common &= set(idx.tolist())
    order = [i for i in sorted(common)]
    hpos = {v: k for k, v in enumerate(hidx.tolist())}
    lpos = [{v: k for k, v in enumerate(idx.tolist())} for _, idx in lrs]
    H, W = hr.shape[1:]
    if any(l.shape[1] * 2 != H or l.shape[2] * 2 != W for l, _ in lrs):
        raise SystemExit("the low-res dumps are not half the size of %dx%d" % (W, H))

    keep = [i for i in order if hr[hpos[i]].std() >= args.min_std]
    os.makedirs(args.out, exist_ok=True)
    hr_out = np.lib.format.open_memmap(os.path.join(args.out, "hr.npy"), mode="w+", dtype=np.uint8, shape=(len(keep), H, W))
    lr_out = np.lib.format.open_memmap(os.path.join(args.out, "lr.npy"), mode="w+", dtype=np.uint8, shape=(len(keep), len(lrs), H // 2, W // 2))
    for n, i in enumerate(keep):
        hr_out[n] = hr[hpos[i]]
        for k, (l, _) in enumerate(lrs):
            lr_out[n, k] = l[lpos[k][i]]
    hr_out.flush()
    lr_out.flush()
    index = np.array(keep, np.int64)
    block = (index / args.fps // args.block).astype(np.int64)
    val = block % args.val_every == args.val_every - 1
    np.savez(os.path.join(args.out, "meta.npz"), index=index, val=val, lr=np.array([os.path.basename(p) for p in args.lr]))
    print("%d frames of %d (%d nearly flat left out): %d training, %d validation; HR %dx%d, %d low-res versions" % (
        len(keep), len(order), len(order) - len(keep), int((~val).sum()), int(val.sum()), W, H, len(lrs)))


if __name__ == "__main__":
    main()
