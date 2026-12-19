#!/usr/bin/env bash
# Template: run official VGGT inference on a bundle from prepare_vggt_from_transforms.py.
# 1) Clone https://github.com/facebookresearch/vggt (or your fork) and follow its README.
# 2) Create conda env; pip install -r requirements.txt per upstream.
# 3) Export mesh/PLY from VGGT (exact CLI depends on upstream version).
#
# This repo only supplies WRIVA-aligned image lists + optional pose npz.
#
# Usage after preparing $BUNDLE:
#   export VGGT_REPO=~/code/vggt
#   export BUNDLE=/path/to/vggt_bundle
#   bash run_vggt_inference_template.sh
set -euo pipefail
: "${VGGT_REPO:?set VGGT_REPO to cloned VGGT root}"
: "${BUNDLE:?set BUNDLE to output of prepare_vggt_from_transforms.py}"

echo "Add your VGGT inference command below; image list:" >&2
head -5 "${BUNDLE}/image_list.txt" >&2

cat << 'NOTE'
Example (hypothetical — replace with upstream README):

  cd "$VGGT_REPO"
  python demo.py --image_list "$BUNDLE/image_list.txt" --output "$BUNDLE/vggt_out"

Then export a mesh (PLY/OBJ) and run:

  python scripts/vggt/render_mesh_line_mp4.py "$BUNDLE/vggt_out/mesh.ply" \\
    /path/to/camera_line_path.json -o "$BUNDLE/vggt_flythrough.mp4"
NOTE
