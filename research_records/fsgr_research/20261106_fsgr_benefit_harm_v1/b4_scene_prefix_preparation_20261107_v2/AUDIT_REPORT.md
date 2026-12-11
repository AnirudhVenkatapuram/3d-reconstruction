# B4 dataset and loader audit — 7 November 2026

Status: PASS for the stated CPU loader, image-header, sampled image-decode, split and camera-dimension checks; **not a scientific or GPU training release**. Slurm 22650620 and 22650756 both completed 0:0. The first uncorrected attempt 22650495 failed for Mip360 dimensions and is preserved in v1.

| Scene | Training | Validation | Test | Loaded image size (W × H) | COLMAP points |
|---|---:|---:|---:|---:|---:|
| bicycle | 166 | 9 | 19 | 1237 × 822 | 54,275 |
| garden | 158 | 9 | 18 | 1297 × 840 | 138,766 |
| room | 265 | 15 | 31 | 779 × 519 | 112,627 |
| playroom | 192 | 11 | 22 | 1264 × 832 | 37,005 |
| train | 256 | 15 | 30 | 980 × 545 | 182,686 |
| truck | 214 | 12 | 25 | 979 × 546 | 136,029 |

The fixed prospective split IDs are disjoint and covered; the CPU loader checked every image header and decoded one sample in each split. It loaded the official COLMAP point cloud. Separate real CPU data-manager batch tests are underway. No source masks are configured in this candidate.

## Train and truck correction

Use the existing versioned, hash-pinned corrected camera files. For source dimensions W,H and stored image dimensions w,h, set sx=w/W and sy=h/H; multiply fx and cx by sx, fy and cy by sy, and set camera width,height to w,h. Images and original COLMAP files are untouched. This is a zero-origin proportional convention.

Train: 1959 × 1090 → 980 × 545; sx=0.5002552323, sy=0.5. Truck: 1957 × 1091 → 979 × 546; sx=0.5002554931, sy=0.5004582951. The corrected loaders match all registered image dimensions. The earlier source-to-corrected camera probe records the exact transforms and hashes.

The upstream image resize, crop, filter, and pixel-origin provenance is unknown. A half-pixel convention changes the principal point by about 0.25 pixel here; that comparison is not a complete bound on camera error. The convention resolves the declared dimension mismatch; it does not prove original reprojection accuracy.

## Mip-NeRF 360 images_4 adjustment

The first audit exposed a separate 1-pixel size mismatch: Nerfstudio floor-rounded some camera dimensions while the existing images_4 files were rounded differently. The v2 parser uses each stored image header and the original COLMAP camera dimensions to scale fx/cx by image_width/source_width and fy/cy by image_height/source_height. It does not alter source files. The independent intrinsics audit checked all training cameras against this proportional convention; worst difference was 5.61730755634926e-05 pixels. The same upstream pixel-origin qualification applies.

## Exposure and remaining work

The official SfM camera registrations and supplied point clouds are based on all-view reconstruction. Held-out RGB therefore contributes to calibration and may contribute to point-cloud initialization; this is target-assisted calibration, not train-only SfM. The metadata checks are not proof of geometric accuracy. Actual GPU prefix training, new-process state restoration, teacher context/exposure, full input byte locks, and B4 scientific release remain open.

The 12-row prefix array is staged for two seeds per scene, with native Splatfacto, frozen split IDs, COLMAP point initialization, a step-1000 checkpoint and sidecar. It deliberately refuses execution pending release. No B4 GPU job or prefix was launched.
