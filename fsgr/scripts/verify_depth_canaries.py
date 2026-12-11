"""Require identical initialization and an exercised finite geometric-prior canary."""
from pathlib import Path
import json
import sys


def main(run):
    spec=json.loads((run/'spec.json').read_text());audits={}
    index=json.loads((Path(spec['geometry_cache_dir'])/'index.json').read_text())
    usable=sum(entry.get('usable',True) for entry in index['entries'].values())
    required_active=max(1,int(1000*usable/len(index['entries'])))
    for arm in spec['arms']:
        directory=run/('canary_'+arm)
        audit=json.loads((directory/'control_audit.json').read_text())
        if not audit['initial_parameters_identical_to_native'] or audit['initial_count']!=50000:
            raise RuntimeError('Canary initialization differs')
        if audit['iterations']!=2200 or audit['reporting_test_scored']:
            raise RuntimeError('Wrong canary scope')
        if arm!='stock_depth_output':
            stats=audit['depth_statistics']
            if stats['active_steps']<required_active or not stats['full_strength_seen'] or audit['teacher_targets_loaded']==0:
                raise RuntimeError('Canary did not exercise guidance and full strength')
        audits[arm]=audit
    (run/'CANARIES_PASSED.json').write_text(json.dumps(dict(passed=True,audits=audits,required_active_steps=required_active),indent=2)+'\n')
    print('CANARIES_PASSED',flush=True)


if __name__=='__main__':main(Path(sys.argv[1]))
