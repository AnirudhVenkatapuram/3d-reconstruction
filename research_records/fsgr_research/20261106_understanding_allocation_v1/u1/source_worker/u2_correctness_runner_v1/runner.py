"""U2 correctness control plane. This version deliberately has no probe executor."""
import argparse
import hashlib
import json
from pathlib import Path

MAX_PROBES = 8
MAX_GPU_SECONDS = 4 * 3600
KINDS = frozenset({'restore', 'gradient', 'teacher', 'map', 'resource', 'donor'})

class Rejected(ValueError):
    pass

class RuntimeUnavailable(RuntimeError):
    pass

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_pinned(path, expected):
    if not isinstance(expected, str) or len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
        raise Rejected('invalid SHA-256')
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise Rejected('pinned file hash mismatch')
    try:
        value = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as exc:
        raise Rejected('invalid JSON') from exc
    if not isinstance(value, dict):
        raise Rejected('expected JSON object')
    return value

def validate(spec_path, spec_hash, manifest_path, manifest_hash, release_path, release_hash, mode):
    if mode != 'correctness':
        raise Rejected('only correctness mode is accepted')
    spec = load_pinned(spec_path, spec_hash)
    manifest = load_pinned(manifest_path, manifest_hash)
    release = load_pinned(release_path, release_hash)
    if spec.get('phase') != 'U2' or spec.get('mode') != 'correctness' or spec.get('frozen') is not True:
        raise Rejected('spec is not frozen U2 correctness')
    if spec.get('manifest_sha256') != manifest_hash:
        raise Rejected('spec does not bind manifest')
    if (release.get('phase'), release.get('decision'), release.get('spec_sha256'), release.get('manifest_sha256')) != ('U2', 'CORRECTNESS_RELEASE', spec_hash, manifest_hash):
        raise Rejected('written release does not authorize these exact inputs')
    if not isinstance(release.get('issuer'), str) or not release['issuer'].strip():
        raise Rejected('written release lacks issuer')
    if manifest.get('phase') != 'U2' or manifest.get('mode') != 'correctness':
        raise Rejected('invalid manifest phase or mode')
    probes = manifest.get('probes')
    if not isinstance(probes, list) or not 1 <= len(probes) <= MAX_PROBES:
        raise Rejected('probe count outside fixed bound')
    ids = set()
    allowed_scenes = spec.get('scenes')
    allowed_seeds = spec.get('seeds')
    if not isinstance(allowed_scenes, list) or not isinstance(allowed_seeds, list) or not allowed_scenes or not allowed_seeds:
        raise Rejected('spec must bind scenes and seeds')
    for probe in probes:
        if not isinstance(probe, dict) or set(probe) != {'id', 'kind', 'scene', 'seed', 'max_gpu_seconds'}:
            raise Rejected('probe fields must be exact; step horizons and overrides are forbidden')
        ident = probe['id']
        if not isinstance(ident, str) or not ident or ident in ids:
            raise Rejected('missing or duplicate probe id')
        ids.add(ident)
        if probe['kind'] not in KINDS or probe['scene'] not in allowed_scenes or probe['seed'] not in allowed_seeds:
            raise Rejected('probe outside frozen scope')
        seconds = probe['max_gpu_seconds']
        if type(seconds) is not int or seconds <= 0:
            raise Rejected('invalid allocated probe bound')
    if sum(p['max_gpu_seconds'] for p in probes) > MAX_GPU_SECONDS:
        raise Rejected('probe allocations exceed 4 GPU hours; shared preparation must also be accounted')
    return spec, manifest, release

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('spec', 'spec-sha256', 'manifest', 'manifest-sha256', 'release', 'release-sha256'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--mode', required=True)
    args = parser.parse_args(argv)
    validate(args.spec, args.spec_sha256, args.manifest, args.manifest_sha256, args.release, args.release_sha256, args.mode)
    # No dynamic import, user callback, subprocess, trainer construction, or scheduling.
    raise RuntimeUnavailable('correctness probe execution is not implemented; all training remains stopped')

if __name__ == '__main__':
    main()
