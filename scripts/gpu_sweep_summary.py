#!/usr/bin/env python3
"""A9 pre-study: summarise a GPU_SWEEP CSV. Standard library only.

usage: python3 scripts/gpu_sweep_summary.py <csv> [--default-s 2] [--default-block 32x8]
                                            [--threshold 1.05] [--load-s 4]
Prints markdown tables. Per configuration, statistics are over the repeats: upper median
(same as the C++ code), min and max. Reporting rule (fixed before measuring): A is faster
than B only if A's max < B's min (non-overlapping ranges); a parameter is SENSITIVE in a
cell if, in addition, B/A >= threshold.
Works with the 26-column (pre-study) and 30-column (clahe/all re-run) CSV layouts.
"""
import argparse
import csv
from collections import defaultdict

MODE_ORDER = {"blur": 0, "blurgray": 1, "front": 2, "clahe": 3, "all": 4}
KERNEL_COLS = ("resize_med", "kern_med", "clahe_med", "sobel_med", "sharpen_med")


def med(values):
    s = sorted(values)
    return s[len(s) // 2]


def fnum(row, key):
    """Float value of a column; missing column (older CSV) or empty cell -> 0."""
    v = row.get(key)
    return float(v) if v not in (None, "") else 0.0


class Series:
    def __init__(self):
        self.v = []
    def m(self):  return med(self.v)
    def lo(self): return min(self.v)
    def hi(self): return max(self.v)


class Cell:
    """All repeats of one (streams, block) configuration in one (mode, resolution) group."""
    def __init__(self):
        self.mpf, self.kern, self.exact = Series(), Series(), True

    def add(self, row):
        self.mpf.v.append(float(row["ms_per_frame"]))
        # GPU kernel time per frame (CUDA events): resize + blur/gray + CLAHE + Sobel + sharpen
        # (columns a mode does not use are ~0; absent in older CSVs -> 0)
        self.kern.v.append(sum(fnum(row, k) for k in KERNEL_COLS))
        self.exact = self.exact and row["exact"] == "1"


def faster(a, b):
    """Series a is lower (faster) than b with non-overlapping ranges."""
    return a.hi() < b.lo()


def load(path):
    groups, blocks = {}, []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            key = (row["mode"], int(row["w"]), int(row["h"]))
            g = groups.setdefault(key, {"cells": defaultdict(Cell), "info": None, "skipped": []})
            blk = f'{row["block_x"]}x{row["block_y"]}'
            if blk not in blocks:
                blocks.append(blk)
            cfg = (int(row["streams"]), blk)
            if row["status"] != "ok":
                g["skipped"].append((cfg, row["status"]))
                continue
            g["cells"][cfg].add(row)
            if g["info"] is None:
                g["info"] = row
    order = sorted(groups, key=lambda k: (MODE_ORDER.get(k[0], 9), k[1] * k[2]))
    return [(k, groups[k]) for k in order], blocks


def cfg_str(cfg):
    return f"S={cfg[0]} {cfg[1]}"


def rng(s):
    return f"{s.m():.4f} ({s.lo():.4f}-{s.hi():.4f})"


def best_among(cells, cfgs):
    cfgs = [c for c in cfgs if c in cells]
    return min(cfgs, key=lambda c: cells[c].mpf.m()) if cfgs else None


def compare(cells, ref, cands, thr):
    """Best candidate vs reference config, by ms/frame."""
    b = best_among(cells, cands)
    if b is None or ref not in cells:
        return "n/a"
    r = cells[ref].mpf.m() / cells[b].mpf.m()
    sep = faster(cells[b].mpf, cells[ref].mpf)
    flag = "SENSITIVE" if sep and r >= thr else ("separable" if sep else "overlap")
    return f"{cfg_str(b)}: {r:.3f}x ({flag})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--default-s", type=int, default=2)
    ap.add_argument("--default-block", default="32x8")
    ap.add_argument("--threshold", type=float, default=1.05)
    ap.add_argument("--load-s", type=int, default=4, help="S for the block throughput table")
    a = ap.parse_args()
    groups, blocks = load(a.csv)
    dS, dB, thr = a.default_s, a.default_block, a.threshold
    all_s = sorted({c[0] for _, g in groups for c in g["cells"]} |
                   {c[0] for _, g in groups for c, _ in g["skipped"]})

    bad = [(k, c) for k, g in groups for c, cell in g["cells"].items() if not cell.exact]
    print(f"# GPU_SWEEP summary: {a.csv}\n")
    print("Exactness: " + ("all configurations exact" if not bad else
          "NOT EXACT: " + ", ".join(f"{k[0]} {k[1]}x{k[2]} {cfg_str(c)}" for k, c in bad)))
    reps = sorted({len(cell.mpf.v) for _, g in groups for cell in g["cells"].values()})
    print(f"Repeats per configuration: {reps}")
    for k, g in groups:
        for c, why in g["skipped"]:
            print(f"Skipped: {k[0]} {k[1]}x{k[2]} {cfg_str(c)} ({why})")

    print(f"\n## 1. Overall: default (S={dS} {dB}) vs best, ms/frame median (min-max)\n")
    print("| mode | res | default | best config | best | default/best | non-overlap |"
          " worst/best | sensitive |")
    print("|---|---|---|---|---|---|---|---|---|")
    for (mode, w, h), g in groups:
        cells = g["cells"]
        if not cells:
            continue
        bc = min(cells, key=lambda c: cells[c].mpf.m())
        wc = max(cells, key=lambda c: cells[c].mpf.m())
        best, worst, d = cells[bc].mpf, cells[wc].mpf, cells.get((dS, dB))
        wb = worst.m() / best.m()
        if d is None:
            print(f"| {mode} | {w}x{h} | n/a | {cfg_str(bc)} | {rng(best)} | - | - | {wb:.2f} | - |")
            continue
        r, sep = d.mpf.m() / best.m(), faster(best, d.mpf)
        print(f"| {mode} | {w}x{h} | {rng(d.mpf)} | {cfg_str(bc)} | {rng(best)} | {r:.3f} |"
              f" {'yes' if sep else 'no'} | {wb:.2f} | {'YES' if sep and r >= thr else 'no'} |")

    print(f"\n## 2. Per parameter (best candidate vs reference, ratio = ref/best ms/frame;"
          f" SENSITIVE = non-overlap and >= {thr})\n")
    print(f"| mode | res | S at {dB} (vs S={dS}) | block at S={dS} (vs {dB}) |"
          f" block at S=1 (vs {dB}) | block at best S (vs {dB}) |")
    print("|---|---|---|---|---|---|")
    for (mode, w, h), g in groups:
        cells = g["cells"]
        s_best = best_among(cells, [(s, dB) for s in all_s])
        bs = s_best[0] if s_best else dS
        print(f"| {mode} | {w}x{h} "
              f"| {compare(cells, (dS, dB), [(s, dB) for s in all_s], thr)} "
              f"| {compare(cells, (dS, dB), [(dS, b) for b in blocks], thr)} "
              f"| {compare(cells, (1, dB), [(1, b) for b in blocks], thr)} "
              f"| {compare(cells, (bs, dB), [(bs, b) for b in blocks], thr)} |")

    print(f"\n## 3. Stream scaling at {dB}: ms/frame median (speed-up vs S=1)\n")
    print("| mode | res | " + " | ".join(f"S={s}" for s in all_s) + " |")
    print("|---|---|" + "---|" * len(all_s))
    for (mode, w, h), g in groups:
        cells = g["cells"]
        base = cells[(1, dB)].mpf.m() if (1, dB) in cells else None
        cols = []
        for s in all_s:
            c = cells.get((s, dB))
            if c is None:
                cols.append("skip" if any(x == (s, dB) for x, _ in g["skipped"]) else "-")
            else:
                cols.append(f"{c.mpf.m():.4f} ({base / c.mpf.m():.2f}x)" if base else
                            f"{c.mpf.m():.4f}")
        print(f"| {mode} | {w}x{h} | " + " | ".join(cols) + " |")

    print(f"\n## 3b. S tied with the best S at {dB} (best not faster with non-overlapping ranges),"
          f" smallest tied S, and best ms/frame / S=1 kernel time (~1 = kernel-bound)\n")
    print("| mode | res | best S | tied S | smallest tied S | best / S=1 kernel ms |")
    print("|---|---|---|---|---|---|")
    for (mode, w, h), g in groups:
        cells = g["cells"]
        cand = [(s, dB) for s in all_s if (s, dB) in cells]
        if not cand:
            continue
        b = min(cand, key=lambda c: cells[c].mpf.m())
        tied = [c[0] for c in cand if not faster(cells[b].mpf, cells[c].mpf)]
        k1 = cells[(1, dB)].kern.m() if (1, dB) in cells else 0.0
        kr = f"{cells[b].mpf.m() / k1:.2f}" if k1 > 0 else "-"
        print(f"| {mode} | {w}x{h} | {b[0]} | {','.join(map(str, tied))} | {min(tied)} | {kr} |")

    def block_table(title, s, attr):
        print(f"\n## {title}\n")
        print("| mode | res | " + " | ".join(blocks) + " |")
        print("|---|---|" + "---|" * len(blocks))
        for (mode, w, h), g in groups:
            cells = g["cells"]
            ref = cells.get((s, dB))
            cols = []
            for b in blocks:
                c = cells.get((s, b))
                if c is None or ref is None:
                    cols.append("-")
                    continue
                x, rx = getattr(c, attr), getattr(ref, attr)
                mark = "*" if (faster(x, rx) or faster(rx, x)) else ""
                cols.append(f"{x.m():.3f} ({x.m() / rx.m():.2f}{mark})")
            print(f"| {mode} | {w}x{h} | " + " | ".join(cols) + " |")

    block_table(f"4a. Block shape, GPU kernel ms per frame at S=1 (ratio vs {dB};"
                f" * = non-overlapping)", 1, "kern")
    block_table(f"4b. Block shape, ms/frame at S={a.load_s} (ratio vs {dB};"
                f" * = non-overlapping)", a.load_s, "mpf")

    print("\n## 5. Memory and setup per slot (MB = 10^6 bytes; setup = all slots of the"
          " group's largest S, incl. pinned allocation)\n")
    print("| mode | res | src | VRAM calc | VRAM measured | pinned | PCIe MB/frame | setup ms |")
    print("|---|---|---|---|---|---|---|---|")
    for (mode, w, h), g in groups:
        i = g["info"]
        if i is None:
            continue
        print(f"| {mode} | {w}x{h} | {i['src_w']}x{i['src_h']} "
              f"| {int(i['vram_slot_calc']) / 1e6:.1f} | {int(i['vram_slot_meas']) / 1e6:.1f} "
              f"| {int(i['pinned_slot']) / 1e6:.1f} "
              f"| {(int(i['in_bytes']) + int(i['out_bytes'])) / 1e6:.2f} | {i['setup_ms']} |")


if __name__ == "__main__":
    main()