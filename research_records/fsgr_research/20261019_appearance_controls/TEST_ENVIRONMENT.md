# Test environment

All 78 tests pass in tests_isolated.txt. Command: PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TORCHINDUCTOR_COMPILE_THREADS=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=<run>/test_driver:<repository>/fsgr ns2/bin/python -m pytest <repository>/fsgr/tests -q.

The test_driver directory exposes only the existing pure-Python pytest driver/dependencies. Numerical and runtime packages come from ns2, matching Slurm's PYTHONNOUSERSITE isolation. No environment packages were installed or changed.

Earlier login-node attempts encountered native import crashes and a CPU Inductor compiler-pool failure; tests.txt retains the failed attempt. The device-transfer unit test now uses the native eager view-matrix function while mocking CUDA rasterization, so this unit check does not spawn an unrelated CPU compiler. Real renderer compilation, device behavior and parity are still checked by GPU experiments.
