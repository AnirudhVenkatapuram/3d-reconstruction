#!/usr/bin/env python3
"""
Script to create subsampled datasets from the Lego dataset for testing
how image quantity affects reconstruction quality.
"""

import json
import shutil
from pathlib import Path

# Paths
source_dir = Path("data/nerf_synthetic/lego")
output_base = Path("data/subsampled_lego")

# Subsampling rates
subsampling_rates = [0.75, 0.50, 0.25]

# Load the full dataset
with open(source_dir / "transforms_train.json", 'r') as f:
    transforms = json.load(f)

total_images = len(transforms['frames'])
print(f"Total training images: {total_images}")

for rate in subsampling_rates:
    num_images = int(total_images * rate)
    print(f"\nSubsampling {rate*100}%: {num_images} images")
    
    # Create output directory
    output_dir = output_base / f"lego_{int(rate*100)}"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train").mkdir(exist_ok=True)
    
    # Subsample frames (take every Nth image)
    step = int(1 / rate) if rate != 1.0 else 1
    subsampled_frames = transforms['frames'][::step][:num_images]
    
    # Create subsampled transforms
    new_transforms = transforms.copy()
    new_transforms['frames'] = subsampled_frames
    
    # Save transforms
    with open(output_dir / "transforms_train.json", 'w') as f:
        json.dump(new_transforms, f, indent=2)
    
    # Copy test and val transforms
    for split in ['test', 'val']:
        src_transforms = source_dir / f"transforms_{split}.json"
        if src_transforms.exists():
            shutil.copy(src_transforms, output_dir / f"transforms_{split}.json")
    
    # Copy corresponding images
    for frame in subsampled_frames:
        # Get frame index from original frames
        frame_idx = transforms['frames'].index(frame)
        img_path = source_dir / "train" / frame['file_path'].split('/')[-1]
        
        if img_path.exists():
            shutil.copy(img_path, output_dir / "train" / img_path.name)
    
    print(f"Created dataset at: {output_dir}")
    print(f"  Training images: {len(subsampled_frames)}")

print("\nDone! Now you can train on these datasets with:")
print("ns-train nerfacto blender-data --data data/subsampled_lego/lego_75")
print("ns-train nerfacto blender-data --data data/subsampled_lego/lego_50")
print("ns-train nerfacto blender-data --data data/subsampled_lego/lego_25")






