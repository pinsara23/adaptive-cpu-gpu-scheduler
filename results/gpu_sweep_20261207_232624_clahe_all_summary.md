# GPU_SWEEP summary: results/gpu_sweep_20261207_232624_clahe_all_merged.csv

Exactness: all configurations exact
Repeats per configuration: [5]

## 1. Overall: default (S=2 32x8) vs best, ms/frame median (min-max)

| mode | res | default | best config | best | default/best | non-overlap | worst/best | sensitive |
|---|---|---|---|---|---|---|---|---|
| clahe | 1280x720 | 0.3345 (0.3062-0.3377) | S=8 32x8 | 0.2160 (0.2146-0.2177) | 1.549 | yes | 2.04 | YES |
| clahe | 1920x1080 | 0.7019 (0.6937-0.7414) | S=16 16x16 | 0.5040 (0.4774-0.5116) | 1.393 | yes | 1.93 | YES |
| clahe | 3840x2160 | 2.6305 (2.4695-2.6840) | S=8 32x8 | 1.7442 (1.7202-1.7507) | 1.508 | yes | 1.94 | YES |
| all | 1280x720 | 0.3896 (0.3670-0.4293) | S=4 32x8 | 0.2751 (0.2607-0.3151) | 1.416 | yes | 1.85 | YES |
| all | 1920x1080 | 0.8213 (0.7998-0.8711) | S=16 32x8 | 0.5853 (0.5747-0.6021) | 1.403 | yes | 1.79 | YES |
| all | 3840x2160 | 3.1075 (3.1024-3.1123) | S=16 32x8 | 2.2999 (2.2910-2.3182) | 1.351 | yes | 1.69 | YES |

## 2. Per parameter (best candidate vs reference, ratio = ref/best ms/frame; SENSITIVE = non-overlap and >= 1.05)

| mode | res | S at 32x8 (vs S=2) | block at S=2 (vs 32x8) | block at S=1 (vs 32x8) | block at best S (vs 32x8) |
|---|---|---|---|---|---|
| clahe | 1280x720 | S=8 32x8: 1.549x (SENSITIVE) | S=2 32x8: 1.000x (overlap) | S=1 32x8: 1.000x (overlap) | S=8 32x8: 1.000x (overlap) |
| clahe | 1920x1080 | S=8 32x8: 1.384x (SENSITIVE) | S=2 32x8: 1.000x (overlap) | S=1 32x8: 1.000x (overlap) | S=8 32x8: 1.000x (overlap) |
| clahe | 3840x2160 | S=8 32x8: 1.508x (SENSITIVE) | S=2 32x8: 1.000x (overlap) | S=1 32x8: 1.000x (overlap) | S=8 32x8: 1.000x (overlap) |
| all | 1280x720 | S=4 32x8: 1.416x (SENSITIVE) | S=2 32x8: 1.000x (overlap) | S=1 32x8: 1.000x (overlap) | S=4 32x8: 1.000x (overlap) |
| all | 1920x1080 | S=16 32x8: 1.403x (SENSITIVE) | S=2 32x8: 1.000x (overlap) | S=1 16x16: 1.042x (overlap) | S=16 32x8: 1.000x (overlap) |
| all | 3840x2160 | S=16 32x8: 1.351x (SENSITIVE) | S=2 32x8: 1.000x (overlap) | S=1 32x8: 1.000x (overlap) | S=16 32x8: 1.000x (overlap) |

## 3. Stream scaling at 32x8: ms/frame median (speed-up vs S=1)

| mode | res | S=1 | S=2 | S=4 | S=8 | S=16 |
|---|---|---|---|---|---|---|
| clahe | 1280x720 | 0.4372 (1.00x) | 0.3345 (1.31x) | 0.2356 (1.86x) | 0.2160 (2.02x) | 0.2190 (2.00x) |
| clahe | 1920x1080 | 0.9407 (1.00x) | 0.7019 (1.34x) | 0.5337 (1.76x) | 0.5072 (1.85x) | 0.5170 (1.82x) |
| clahe | 3840x2160 | 3.2731 (1.00x) | 2.6305 (1.24x) | 1.7949 (1.82x) | 1.7442 (1.88x) | 1.7530 (1.87x) |
| all | 1280x720 | 0.5082 (1.00x) | 0.3896 (1.30x) | 0.2751 (1.85x) | 0.2926 (1.74x) | 0.3111 (1.63x) |
| all | 1920x1080 | 1.0450 (1.00x) | 0.8213 (1.27x) | 0.6195 (1.69x) | 0.6011 (1.74x) | 0.5853 (1.79x) |
| all | 3840x2160 | 3.7819 (1.00x) | 3.1075 (1.22x) | 2.3029 (1.64x) | 2.3014 (1.64x) | 2.2999 (1.64x) |

## 3b. S tied with the best S at 32x8 (best not faster with non-overlapping ranges), smallest tied S, and best ms/frame / S=1 kernel time (~1 = kernel-bound)

| mode | res | best S | tied S | smallest tied S | best / S=1 kernel ms |
|---|---|---|---|---|---|
| clahe | 1280x720 | 8 | 8,16 | 8 | 1.09 |
| clahe | 1920x1080 | 8 | 4,8,16 | 4 | 1.22 |
| clahe | 3840x2160 | 8 | 4,8,16 | 4 | 1.10 |
| all | 1280x720 | 4 | 4,8,16 | 4 | 1.06 |
| all | 1920x1080 | 16 | 8,16 | 8 | 1.06 |
| all | 3840x2160 | 16 | 4,8,16 | 4 | 1.09 |

## 4a. Block shape, GPU kernel ms per frame at S=1 (ratio vs 32x8; * = non-overlapping)

| mode | res | 32x8 | 16x16 |
|---|---|---|---|
| clahe | 1280x720 | 0.198 (1.00) | 0.207 (1.04) |
| clahe | 1920x1080 | 0.416 (1.00) | 0.440 (1.06*) |
| clahe | 3840x2160 | 1.583 (1.00) | 1.685 (1.06*) |
| all | 1280x720 | 0.259 (1.00) | 0.270 (1.04*) |
| all | 1920x1080 | 0.553 (1.00) | 0.582 (1.05*) |
| all | 3840x2160 | 2.115 (1.00) | 2.225 (1.05*) |

## 4b. Block shape, ms/frame at S=4 (ratio vs 32x8; * = non-overlapping)

| mode | res | 32x8 | 16x16 |
|---|---|---|---|
| clahe | 1280x720 | 0.236 (1.00) | 0.242 (1.03) |
| clahe | 1920x1080 | 0.534 (1.00) | 0.563 (1.06) |
| clahe | 3840x2160 | 1.795 (1.00) | 1.904 (1.06*) |
| all | 1280x720 | 0.275 (1.00) | 0.299 (1.09) |
| all | 1920x1080 | 0.620 (1.00) | 0.653 (1.05) |
| all | 3840x2160 | 2.303 (1.00) | 2.445 (1.06*) |

## 5. Memory and setup per slot (MB = 10^6 bytes; setup = all slots of the group's largest S, incl. pinned allocation)

| mode | res | src | VRAM calc | VRAM measured | pinned | PCIe MB/frame | setup ms |
|---|---|---|---|---|---|---|---|
| clahe | 1280x720 | 768x432 | 11.2 | 13.8 | 1.9 | 1.92 | 12.1 |
| clahe | 1920x1080 | 1152x648 | 25.2 | 27.5 | 4.3 | 4.31 | 23.9 |
| clahe | 3840x2160 | 2304x1296 | 100.4 | 103.2 | 17.3 | 17.25 | 83.3 |
| all | 1280x720 | 768x432 | 13.1 | 15.7 | 1.9 | 1.92 | 11.4 |
| all | 1920x1080 | 1152x648 | 29.3 | 31.6 | 4.3 | 4.31 | 24.4 |
| all | 3840x2160 | 2304x1296 | 117.0 | 119.8 | 17.3 | 17.25 | 71.5 |
