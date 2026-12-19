"""Separate correctness release gate: deliberately incapable of release."""
from worker_skeleton import NotReleased

def authorize_correctness(*args, **kwargs):
    raise NotReleased('U1 decision, frozen spec and trusted written correctness release not wired')
