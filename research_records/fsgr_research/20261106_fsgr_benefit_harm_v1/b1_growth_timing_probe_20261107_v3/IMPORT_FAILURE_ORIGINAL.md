# Preserved unified provider import collision

The previous frozen unified provider imported local B2 `resource_guard` before
calling legacy `integrated_driver`. A CUDA-hidden CPU reproduction failed with:

`ImportError: cannot import name 'resource_scope' from 'resource_guard'`

The imported path was the unified B2 `resource_guard.py`; legacy
`integrated_driver.py:7` expects a different unqualified legacy module. Legacy
`verify_snapshot` would also reject already-loaded same-named B2 modules from
another directory. This is a concrete pre-setup failure, not a GPU result. The
new candidate isolates legacy config construction in a CPU subprocess and does
not edit the prior frozen source. It remains blocked from runtime release.
