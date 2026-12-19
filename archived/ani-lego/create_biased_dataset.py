#!/usr/bin/env python3
"""
Script to create a biased spatial distribution dataset by selecting cameras
from only one side/angle of the scene.
"""

import json
import shutil
import numpy as np
from pathlib import Path

# Paths
source_dir = Path("data/nerf_synthetic/lego")
output_dir = Path("data/subsampled_lego/lego_biased")

# Load the full dataset
with open(source_dir / "transforms_train.json", 'r') as f:
    transforms = json.load(f)

# Extract camera positions
frames = transforms['frames']
camera_positions = []
for frame in frames:
    transform_matrix = np.array(frame['transform_matrix'])
    # Extract translation (last column, first 3 elements)
    cam_pos = transform_matrix[:3, 3]
    camera_positions.append(cam_pos)

camera_positions = np.array(camera_positions)

# Analyze camera positions
print(f"Total training images: {len(frames)}")
print(f"Camera position range:")
print(f"  X: [{camera_positions[:, 0].min():.2f}, {camera_positions[:, 0].max():.2f}]")
print(f"  Y: [{camera_positions[:, 1].min():.2f}, {camera_positions[:, 1].max():.2f}]")
print(f"  Z: [{camera_positions[:, 2].min():.2f}, {camera_positions[:, 2].max():.2f}]")

# Strategy: Select cameras from one side (e.g., only positive X values)
# This creates a biased view where one side of the object is well-covered
# and the other side has no views

# Option 1: Select cameras from one hemisphere (positive X)
x_threshold = camera_positions[:, 0].mean()  # Use mean as threshold
biased_indices = np.where(camera_positions[:, 0] >= x_threshold)[0]

print(f"\nSelected {len(biased_indices)} cameras from one side (X >= {x_threshold:.2f})")
print(f"This represents {len(biased_indices)/len(frames)*100:.1f}% of images")

# Create output directory
output_dir.mkdir(parents=True, exist_ok=True)
(output_dir / "train").mkdir(exist_ok=True)

# Create biased transforms
biased_frames = [frames[i] for i in biased_indices]
new_transforms = transforms.copy()
new_transforms['frames'] = biased_frames

# Save transforms
with open(output_dir / "transforms_train.json", 'w') as f:
    json.dump(new_transforms, f, indent=2)

# Copy test and val transforms (keep full set for fair evaluation)
for split in ['test', 'val']:
    src_transforms = source_dir / f"transforms_{split}.json"
    if src_transforms.exists():
        shutil.copy(src_transforms, output_dir / f"transforms_{split}.json")

# Copy corresponding images
for i, frame in enumerate(biased_frames):
    img_path = source_dir / "train" / frame['file_path'].split('/')[-1]
    if img_path.exists():
        shutil.copy(img_path, output_dir / "train" / img_path.name)
    else:
        # Try with .png extension
        img_path_png = source_dir / "train" / (frame['file_path'].split('/')[-1] + ".png")
        if img_path_png.exists():
            shutil.copy(img_path_png, output_dir / "train" / img_path_png.name)

# Copy val and test images (full set for evaluation)
for split in ['val', 'test']:
    split_dir = output_dir / split
    split_dir.mkdir(exist_ok=True)
    src_split_dir = source_dir / split
    if src_split_dir.exists():
        for img_file in src_split_dir.glob("*.png"):
            shutil.copy(img_file, split_dir / img_file.name)

print(f"\nCreated biased dataset at: {output_dir}")
print(f"  Training images: {len(biased_frames)} (one-sided viewpoints)")
print(f"  Test images: {len(json.load(open(source_dir / 'transforms_test.json'))['frames'])}")
print(f"  Val images: {len(json.load(open(source_dir / 'transforms_val.json'))['frames'])}")
print("\nThis dataset will test reconstruction quality when cameras are biased to one side.")
print("Expected failures: missing geometry on unseen side, artifacts, color bleeding")


