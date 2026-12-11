#!/usr/bin/env python3
"""Freeze WRIVA-calibrated undistorted RGB pixels before any calibration method.

Outputs lossless quarter-resolution PNGs, zero-distortion perspective intrinsics,
original poses, and a hashed preprocessing ledger. Never modifies input packs.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-pack', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--downscale', type=int, default=4)
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit(f'Refusing existing output: {args.output}')
    if args.downscale < 1:
        raise SystemExit('downscale must be positive')
    source_path = args.source_pack / 'transforms.json'
    source = json.loads(source_path.read_text())
    args.output.mkdir(parents=True)
    (args.output / 'images').mkdir()
    result = copy.deepcopy(source)
    for key in ['fl_x','fl_y','cx','cy','w','h','k1','k2','k3','k4','p1','p2','distortion_params','ply_file_path']:
        result.pop(key, None)
    result['camera_model'] = 'OPENCV'
    centers = np.array([f['transform_matrix'] for f in result['frames']], dtype=float)[:, :3, 3]
    center = centers.mean(axis=0)
    extent = float(np.max(np.abs(centers - center)))
    if extent <= 0:
        raise ValueError('Degenerate capture camera extent')
    normalization = dict(center=center.tolist(), scale=1.0/extent, orientation='original_WRIVA_axes',
                         reference='all master capture cameras, frozen before budgets')
    result['paper1_normalization'] = normalization
    for frame in result['frames']:
        pose = np.asarray(frame['transform_matrix'], dtype=float)
        pose[:3,3] = (pose[:3,3] - center) / extent
        frame['transform_matrix'] = pose.tolist()
    rows, remapping = [], {}
    for frame in result['frames']:
        original = dict(source, **frame)
        if original.get('camera_model', 'OPENCV') not in ['OPENCV', 'PINHOLE']:
            raise ValueError('Only perspective Brown camera models are supported')
        path = args.source_pack / original['file_path']
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        h, w = image.shape[:2]
        if (original['w'], original['h']) != (w, h):
            raise ValueError(f'Image/camera size mismatch: {path}')
        nw, nh = w // args.downscale, h // args.downscale
        sx, sy = nw / w, nh / h
        K = np.array([[original['fl_x'] * sx, 0, original['cx'] * sx],
                      [0, original['fl_y'] * sy, original['cy'] * sy], [0, 0, 1]], dtype=float)
        distortion = np.array([original.get(k, 0.) for k in ['k1','k2','p1','p2','k3']])
        if original.get('k4', 0.) != 0:
            raise ValueError('k4 Brown parameter requires explicit rational-model implementation')
        small = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
        newK, _ = cv2.getOptimalNewCameraMatrix(K, distortion, (nw, nh), 0, (nw, nh))
        canonical = cv2.undistort(small, K, distortion, None, newK)
        old_path = frame['file_path']
        relative = f'images/{Path(old_path).stem}.png'
        if relative in remapping.values():
            raise ValueError('Duplicate frame stem')
        target = args.output / relative
        if not cv2.imwrite(str(target), canonical, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
            raise OSError(target)
        remapping[old_path] = relative
        frame.update(file_path=relative, camera_model='OPENCV', w=nw, h=nh,
                     fl_x=float(newK[0,0]), fl_y=float(newK[1,1]),
                     cx=float(newK[0,2]), cy=float(newK[1,2]))
        for key in ['k1','k2','k3','k4','p1','p2']:
            frame[key] = 0.0
        frame.pop('distortion_params', None)
        rows.append(dict(image_stem=Path(relative).stem, source=str(path), source_sha256=sha(path),
                         image=relative, image_sha256=sha(target), width=nw, height=nh,
                         source_intrinsics=K.tolist(), canonical_intrinsics=newK.tolist(),
                         source_distortion=distortion.tolist()))
    for key in ['train_filenames', 'val_filenames', 'test_filenames']:
        if key in result:
            result[key] = [remapping[x] for x in result[key]]
    result['paper1_preprocessing'] = 'canonical_wriva_undistort_v2'
    (args.output / 'transforms.json').write_text(json.dumps(result, indent=2) + '\n')
    ledger = dict(schema_version=2, source=str(source_path), source_sha256=sha(source_path),
                  opencv_version=cv2.__version__, downscale=args.downscale, normalization=normalization,
                  processing='OpenCV INTER_AREA resize; WRIVA Brown undistortion; alpha=0 optimal K; full output grid; PNG',
                  transforms_sha256=sha(args.output / 'transforms.json'), images=rows)
    (args.output / 'canonical_manifest.json').write_text(json.dumps(ledger, indent=2) + '\n')
    print(json.dumps(dict(output=str(args.output), frames=len(rows), size=[nw, nh])))

if __name__ == '__main__':
    main()
