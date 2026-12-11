"""Full-state output unavailable pending parity and I/O audit."""
CHECKPOINT_IMPLEMENTATION_READY = False

def preflight():
    if not CHECKPOINT_IMPLEMENTATION_READY: raise RuntimeError('BLOCKED: full checkpoint and sidecar output/restoration/parity and I/O budget not validated')
    raise RuntimeError('BLOCKED: no released full-checkpoint implementation')
