# GPU_SWEEP summary: results/gpu_sweep_20261201_003446_front_all.csv

Exactness: all configurations exact
Repeats per configuration: [5]

## 1. Overall: default (S=2 32x8) vs best, ms/frame median (min-max)

| mode | res | default | best config | best | default/best | non-overlap | worst/best | sensitive |
|---|---|---|---|---|---|---|---|---|
| front | 1280x720 | 0.2442 (0.2148-0.2489) | S=8 32x4 | 0.1582 (0.1573-0.1640) | 1.544 | yes | 2.46 | YES |
| front | 1920x1080 | 0.4800 (0.4501-0.6377) | S=8 32x4 | 0.3496 (0.3447-0.3536) | 1.373 | yes | 2.31 | YES |
| front | 3840x2160 | 1.6445 (1.6136-1.6918) | S=8 32x4 | 1.4231 (1.3687-1.4526) | 1.156 | yes | 2.40 | YES |

## 2. Per parameter (best candidate vs reference, ratio = ref/best ms/frame; SENSITIVE = non-overlap and >= 1.05)

| mode | res | S at 32x8 (vs S=2) | block at S=2 (vs 32x8) | block at S=1 (vs 32x8) | block at best S (vs 32x8) |
|---|---|---|---|---|---|
| front | 1280x720 | S=8 32x8: 1.526x (SENSITIVE) | S=2 128x1: 1.040x (overlap) | S=1 32x4: 1.010x (overlap) | S=8 32x4: 1.011x (overlap) |
| front | 1920x1080 | S=8 32x8: 1.361x (SENSITIVE) | S=2 128x1: 1.077x (overlap) | S=1 32x4: 1.011x (overlap) | S=8 32x4: 1.009x (overlap) |
| front | 3840x2160 | S=4 32x8: 1.151x (SENSITIVE) | S=2 32x8: 1.000x (overlap) | S=1 32x4: 1.009x (separable) | S=4 32x8: 1.000x (overlap) |

## 3. Stream scaling at 32x8: ms/frame median (speed-up vs S=1)

| mode | res | S=1 | S=2 | S=4 | S=8 | S=16 |
|---|---|---|---|---|---|---|
| front | 1280x720 | 0.3582 (1.00x) | 0.2442 (1.47x) | 0.1615 (2.22x) | 0.1600 (2.24x) | 0.1623 (2.21x) |
| front | 1920x1080 | 0.7575 (1.00x) | 0.4800 (1.58x) | 0.3639 (2.08x) | 0.3527 (2.15x) | 0.3594 (2.11x) |
| front | 3840x2160 | 2.8876 (1.00x) | 1.6445 (1.76x) | 1.4283 (2.02x) | 1.4295 (2.02x) | 1.4473 (2.00x) |

## 4a. Block shape, GPU kernel ms per frame at S=1 (ratio vs 32x8; * = non-overlapping)

| mode | res | 16x8 | 16x16 | 32x4 | 32x8 | 32x16 | 64x4 | 128x1 |
|---|---|---|---|---|---|---|---|---|
| front | 1280x720 | 0.165 (1.09*) | 0.163 (1.07*) | 0.151 (0.99) | 0.152 (1.00) | 0.162 (1.06*) | 0.153 (1.01) | 0.151 (0.99) |
| front | 1920x1080 | 0.344 (1.06*) | 0.348 (1.08*) | 0.315 (0.98*) | 0.323 (1.00) | 0.343 (1.06*) | 0.321 (1.00) | 0.319 (0.99) |
| front | 3840x2160 | 1.307 (1.06*) | 1.334 (1.08*) | 1.208 (0.98*) | 1.232 (1.00) | 1.317 (1.07*) | 1.234 (1.00) | 1.223 (0.99) |

## 4b. Block shape, ms/frame at S=4 (ratio vs 32x8; * = non-overlapping)

| mode | res | 16x8 | 16x16 | 32x4 | 32x8 | 32x16 | 64x4 | 128x1 |
|---|---|---|---|---|---|---|---|---|
| front | 1280x720 | 0.163 (1.01) | 0.173 (1.07*) | 0.160 (0.99) | 0.162 (1.00) | 0.168 (1.04*) | 0.161 (1.00) | 0.160 (0.99) |
| front | 1920x1080 | 0.378 (1.04) | 0.391 (1.08) | 0.357 (0.98) | 0.364 (1.00) | 0.383 (1.05) | 0.353 (0.97) | 0.356 (0.98) |
| front | 3840x2160 | 1.549 (1.08*) | 1.567 (1.10*) | 1.453 (1.02) | 1.428 (1.00) | 1.528 (1.07) | 1.465 (1.03) | 1.452 (1.02) |

## 5. Memory and setup per slot (MB = 10^6 bytes; setup = all slots of the group's largest S, incl. pinned allocation)

| mode | res | src | VRAM calc | VRAM measured | pinned | PCIe MB/frame | setup ms |
|---|---|---|---|---|---|---|---|
| front | 1280x720 | 768x432 | 10.2 | 12.7 | 1.9 | 1.92 | 10.0 |
| front | 1920x1080 | 1152x648 | 23.0 | 25.4 | 4.3 | 4.31 | 20.4 |
| front | 3840x2160 | 2304x1296 | 92.0 | 94.6 | 17.3 | 17.25 | 68.7 |
