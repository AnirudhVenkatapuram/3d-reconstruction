"""Held-out evaluator unavailable, including evaluator v3."""
EVALUATION_IMPLEMENTATION_READY = False

def preflight():
    if not EVALUATION_IMPLEMENTATION_READY: raise RuntimeError('BLOCKED: isolated fixed-validation scorer and metric provenance not validated')
    raise RuntimeError('BLOCKED: no released held-out evaluator')
