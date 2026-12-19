"""CPU-only, one-shot diagnostic attached inside the candidate route wrapper."""
from contextlib import contextmanager
from feature_probe import inspect_cpu, Refused

class Probe:
    def __init__(self, route):self.route=route;self.used=False;self.result=None
    def observe(self,raw,applied,rgb,teacher):
        if self.used:raise Refused('feature probe is one-shot')
        self.used=True
        self.result=inspect_cpu(raw,applied,rgb,teacher,route='S' if self.route=='S' else 'F')

@contextmanager
def scoped_feature_probe(adapter,arm):
    if arm not in ('F','R','S','FA') or not getattr(adapter,'installed',False):raise Refused('installed feature adapter required')
    if adapter.route != ('F' if arm=='FA' else arm) or adapter._u2_feature_probe is not None:
        raise Refused('feature arm or probe identity mismatch')
    probe=Probe(arm);adapter._u2_feature_probe=probe
    try:
        yield probe
        if not probe.used or probe.result is None:raise Refused('probe did not capture feature')
    finally:
        adapter._u2_feature_probe=None
