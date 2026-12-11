# Metric environment observation — CPU, no scoring

In the current login-process environment, the native ns2 Python's import
metadata finds Torch and Nerfstudio in the ns2 environment, gsplat in the
user-site `/home/qzf7nj/.local/lib/python3.11/site-packages`, and does not find
the standalone `dreamsim` or `lpips` packages. This does not mean LPIPS cannot
run: the existing evaluator uses TorchMetrics' Alex LPIPS implementation.

The existing separate DreamSim interpreter
`/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python` resolves
DreamSim 0.2.1 and OpenCLIP 2.32.0. In this shell it resolves Torch 2.6.0+cu124
from the ns2 site-packages, with both environments and user-site on `sys.path`.
The existing evaluator specifies DreamSim `open_clip_vitb32` and a model cache;
its actual weights, complete imports, device, preprocessing and package/source
hashes remain to be verified in the frozen Slurm environment. The presence of
the user-site gsplat and the cross-environment Torch path make a bare conda
environment name an insufficient dependency lock. Frozen batch modules and
runtime imports may differ from the login-process observations here.

This note is metadata only. No model, test image, metric or GPU was run. The
LPIPS transfer coefficient still needs the prescribed training-only gradient
calibration, exact weight hashes and real execution environment.
