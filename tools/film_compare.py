#!/usr/bin/env python3
"""How much closer to the real frame each upscaler gets, on held-out film frames.

The ground truth is the film's own 1080p frame; the input is the same frame 2x2-averaged and H.264-
compressed on the tablet (tools/film_pairs.py). Every network runs as a bit-exact simulation of the int8
NPU graph plus the device's integer compose (native/film.h), so the numbers are those of the tablet's
output before HEVC encoding. Luma only, limited range as decoded.

    python tools/film_compare.py --pairs build/film --models sr16 build/sr/film6.npz build/sr/film8.npz
                                 [--sequence hr-seq.y lr-seq.y ...]

--sequence takes luma dumps of consecutive frames (film-test frames) for the flicker measure: how much
the frame-to-frame change of the result differs from that of the real frames (lower is steadier).
"""
import argparse
import os
import re
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_sr as T  # noqa: E402
from film_pairs import read_dump  # noqa: E402

HEADER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "native", "sr_model.h")


def header_model(name, path=HEADER):
    """A model from a generated header (sr_model.h) as a train_sr.Net with its int8 scales."""
    text = open(path, encoding="utf-8").read()
    rows = re.search(r"static const Layer %s_layers\[\d+\] = \{(.*?)\};" % name, text, re.S)
    if not rows:
        raise SystemExit("no model %s in %s" % (name, path))
    layers = re.findall(r"\{(\d+), (\d+), (true|false), \w+, \w+, \w+, \w+, \w+, ([0-9.eE+-]+)f, (\d+)\}", rows.group(1))

    def array(n):
        body = re.search(r"static const \w+ %s\[\d+\] = \{(.*?)\};" % n, text, re.S).group(1)
        return np.array([float(v) for v in body.replace("\n", " ").split(",") if v.strip()], np.float32)

    chans = [int(layers[0][0])] + [int(l[1]) for l in layers]
    net = T.Net(chans, 0)
    for i, (cin, cout, _, _, _) in enumerate(layers):
        cin, cout = int(cin), int(cout)
        w = array("%s_%d_w" % (name, i)).reshape(cout, 3, 3, cin)          # OHWI
        net.W[i] = np.ascontiguousarray(w.transpose(1, 2, 3, 0).reshape(9 * cin, cout))
        net.b[i] = array("%s_%d_b" % (name, i))
    net.act = [float(l[3]) for l in layers[:-1]]
    return net


def base16(lr):
    """16 x the half-pixel bilinear x2 of uint8 luma, exact integers (what the device composes)."""
    a = lr.astype(np.int32)
    p = np.concatenate([a[:1], a, a[-1:]], 0)
    top, bot = 3 * a + p[:-2], 3 * a + p[2:]
    rows = np.empty((2 * a.shape[0], a.shape[1]), np.int32)
    rows[0::2], rows[1::2] = top, bot
    q = np.concatenate([rows[:, :1], rows, rows[:, -1:]], 1)
    out = np.empty((rows.shape[0], 2 * rows.shape[1]), np.int32)
    out[:, 0::2], out[:, 1::2] = 3 * rows + q[:, :-2], 3 * rows + q[:, 2:]
    return out


def network_detail(net, lr):
    """The NPU's four detail values per low-res pixel (byte - 128) from the int8 simulation: [h, w, 4]."""
    ph = net.forward_int8(lr[None, :, :, None].astype(np.float32) / 255.0)[0]
    return np.round(ph * 255.0).astype(np.int32)


def steady(q, lr, prev):
    """Optional flicker reduction (film.h, Options::steady): where the low-res luma did not change by more
    than 3 since the previous frame, the detail is averaged with the previous frame's (rounding up)."""
    if prev is None:
        return q
    pq, plr = prev
    still = (np.abs(lr.astype(np.int32) - plr.astype(np.int32)) <= 3)[..., None]
    return np.where(still, (q + pq + 1) >> 1, q)


def compose(lr, q):
    detail = T.from_phases(q[None].astype(np.float32))[0].astype(np.int32)
    return np.clip((base16(lr) + 16 * detail + 8) >> 4, 0, 255).astype(np.uint8)


def upscale(method, lr):
    """uint8 luma x2 by one method; networks: int8 simulation and the device's integer compose."""
    if method == "bilinear":
        return np.clip((base16(lr) + 8) >> 4, 0, 255).astype(np.uint8)
    if method in ("bicubic", "lanczos"):
        return cv2.resize(lr, (lr.shape[1] * 2, lr.shape[0] * 2), interpolation=cv2.INTER_CUBIC if method == "bicubic" else cv2.INTER_LANCZOS4)
    return compose(lr, network_detail(method, lr))


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b) ** 2)
    return 10 * np.log10(255.0 ** 2 / max(mse, 1e-9))


def ssim(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)  # noqa: E731
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float(np.mean(((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--models", nargs="*", default=["sr16"], help="sr16/sr8 (from native/sr_model.h) or checkpoint .npz files")
    ap.add_argument("--frames", type=int, default=16, help="validation frames to use (spread over the held-out blocks)")
    ap.add_argument("--crop", type=int, default=960, help="full-size crop width (height 9/16 of it), centred; 0: whole frame")
    ap.add_argument("--sequence", nargs="*", default=[], help="pairs of luma dumps: full-size, half-size (consecutive frames)")
    args = ap.parse_args()

    methods = [("bilinear", "bilinear"), ("bicubic", "bicubic"), ("lanczos", "lanczos")]
    for m in args.models:
        methods.append((os.path.splitext(os.path.basename(m))[0], T.load_weights(m) if m.endswith(".npz") else header_model(m)))

    pairs = T.Pairs(args.pairs)
    pick = pairs.val[np.linspace(0, len(pairs.val) - 1, min(args.frames, len(pairs.val))).astype(int)]
    H, W = pairs.hr.shape[1:]
    cw = args.crop or W
    ch = (cw * 9 // 16) // 2 * 2 if args.crop else H
    y0, x0 = (H - ch) // 4 * 2, (W - cw) // 4 * 2
    scores = {name: [] for name, _ in methods}
    for i in pick:
        hr = pairs.hr[i, y0:y0 + ch, x0:x0 + cw]
        for k in range(pairs.lr.shape[1]):
            lr = np.ascontiguousarray(pairs.lr[i, k, y0 // 2:(y0 + ch) // 2, x0 // 2:(x0 + cw) // 2])
            for name, m in methods:
                out = upscale(m, lr)
                scores[name].append((psnr(out, hr), ssim(out, hr)))
        print("frame %d done" % i, file=sys.stderr, flush=True)

    # Sequences: the flicker measure, and the networks once more with the optional flicker reduction.
    seq_methods = list(methods) + [(name + "+steady", m) for name, m in methods if not isinstance(m, str)]
    flicker = {name: [] for name, _ in seq_methods}
    seq_psnr = {name: [] for name, _ in seq_methods}
    for s in range(0, len(args.sequence) - 1, 2):
        hr_seq, _ = read_dump(args.sequence[s])
        lr_seq, _ = read_dump(args.sequence[s + 1])
        n = min(len(hr_seq), len(lr_seq))
        for name, m in seq_methods:
            prev_o = prev_h = state = None
            for t in range(n):
                h = hr_seq[t, y0:y0 + ch, x0:x0 + cw]
                lr = np.ascontiguousarray(lr_seq[t, y0 // 2:(y0 + ch) // 2, x0 // 2:(x0 + cw) // 2])
                if name.endswith("+steady"):
                    q = steady(network_detail(m, lr), lr, state)
                    state = (q, lr)
                    o = compose(lr, q)
                else:
                    o = upscale(m, lr)
                seq_psnr[name].append(psnr(o, h))
                o, h = o.astype(np.float32), h.astype(np.float32)
                if prev_o is not None:
                    flicker[name].append(float(np.mean(np.abs((o - prev_o) - (h - prev_h)))))
                prev_o, prev_h = o, h

    base = np.mean([p for p, _ in scores["lanczos"]])
    print("\n%d held-out frames x %d versions, %dx%d crop%s" % (len(pick), pairs.lr.shape[1], cw, ch, ", flicker over %d frame steps" % len(flicker["bilinear"]) if flicker["bilinear"] else ""))
    print("%-16s %8s %10s %8s %9s %12s" % ("method", "PSNR dB", "vs Lanczos", "SSIM", "flicker", "seq PSNR dB"))
    for name, _ in seq_methods:
        if name in scores:
            p = np.mean([v for v, _ in scores[name]])
            s = np.mean([v for _, v in scores[name]])
            head = "%-16s %8.2f %+10.2f %8.4f" % (name, p, p - base, s)
        else:
            head = "%-16s %8s %10s %8s" % (name, "", "", "")
        fl = "%9.3f" % np.mean(flicker[name]) if flicker[name] else "%9s" % "-"
        sp = "%12.2f" % np.mean(seq_psnr[name]) if seq_psnr[name] else "%12s" % "-"
        print("%s %s %s" % (head, fl, sp))


if __name__ == "__main__":
    main()
