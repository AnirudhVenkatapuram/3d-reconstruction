"""Read-only R2 diagnostic/cost figures; never evaluates reconstruction quality."""
from pathlib import Path
import argparse, hashlib, json, subprocess
import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def trace(path):
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    assert [x['step'] for x in rows]==list(range(1001,5001))
    return rows


def main(base):
    result=read(base/'RESULTS.json')
    out=base/'diagnostics'
    out.mkdir(exist_ok=False)
    inputs={}
    def pin(path):
        inputs[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        return path
    pin(base/'RESULTS.json')
    cases=[];jobs=[]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,2,figsize=(12,12))
    for i,case in enumerate(result['cases']):
        stage=base/case['capture'];parent=stage/'full'/f"seed{case['seed']}"
        values={name:trace(pin(parent/name/'training_trace.jsonl')) for name in
                ['record','adaptive_repeat','replay','replay_repeat']}
        steps=np.array([x['step'] for x in values['record']])
        assert all([x['stem'] for x in t]==[x['stem'] for x in values['record']] for t in values.values())
        loss={};population={};tapes={}
        for name,rows in values.items():
            loss[name]=np.array([x['loss'] for x in rows]);assert np.isfinite(loss[name]).all()
            population[name]=np.array([x['count'] for x in rows])
            tapes[name]=read(pin(parent/name/'tape/manifest.json'))
            axes[i,1].plot(steps,population[name],label=name,lw=.8)
        summaries={}
        for a,b,label in [('record','adaptive_repeat','adaptive'),('replay','replay_repeat','replay')]:
            difference=loss[a]-loss[b];counts=population[a]-population[b]
            window=(steps>=2001)&(steps<=5000)
            rms=float(np.sqrt(np.mean(difference[window]**2)))
            assert np.isclose(rms,case['rms'][label],rtol=1e-12,atol=1e-14)
            differing=np.flatnonzero(counts)
            summaries[label]=dict(rms_loss_2001_5000=rms,
                first_population_difference=int(steps[differing[0]]) if len(differing) else None,
                population_disagreement_steps=int(np.count_nonzero(counts)),
                maximum_population_difference=int(np.abs(counts).max()),
                final_population_difference=int(counts[-1]))
            smoothed=np.convolve(difference**2,np.ones(100)/100,mode='valid')**.5
            axes[i,0].plot(steps[99:],smoothed,label=label,lw=.8)
        shadow={}
        for name,tape in tapes.items():
            operations=[op for phase in tape['phases'] for op in phase['operations']]
            differences=[op['native_shadow_mask_difference'] for op in operations
                         if op['native_shadow_mask_difference'] is not None]
            shadow[name]=dict(operations=len(operations),
                events_with_different_native_selection=sum(x>0 for x in differences),
                cumulative_mask_bit_disagreements=sum(differences),
                interpretation='Repeated bits across events are not unique Gaussians; native choices at taped no-op phases are not stored.')
        cases.append(dict(capture=case['capture'],seed=case['seed'],pairs=summaries,
                          prescribed_vs_current_native_selection=shadow))
        axes[i,0].set_title(f"{case['capture']} seed{case['seed']}: loss divergence")
        axes[i,1].set_title(f"{case['capture']} seed{case['seed']}: population")
        for ax in axes[i]:
            ax.set_xlabel('Training step');ax.grid(alpha=.2);ax.legend(fontsize=7)
        axes[i,0].set_ylabel('RMS loss difference (100-update window)')
        axes[i,1].set_ylabel('Gaussian count')
    fig.tight_layout();fig.savefig(out/'replay_diagnostics.png',dpi=160)
    fig.savefig(out/'replay_diagnostics.pdf');plt.close(fig)
    for capture in ['t02','t04']:
        execution=read(pin(base/capture/'execution.json'))
        for name,receipt in execution['jobs'].items():
            if name in ['records','replay_check','remaining']:jobs.append(receipt['job_id'])
    usage=subprocess.run(['sacct','-X','-j',','.join(jobs),'-n','-P',
                          '--format=JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES'],
                         text=True,capture_output=True,check=True).stdout
    (out/'sacct.txt').write_text(usage)
    (out/'AUDIT.json').write_text(json.dumps(dict(cases=cases,
        source_inputs_sha256=inputs,collector_primary_endpoint_verified=True,
        quality_scored=False,geometry_claim=False,
        limitation='Replay fixes oracle topology including split RNG stream, not a deployable allocation rule. Additional mask computation/serialization changes execution paths.'),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--base',type=Path,required=True)
    main(parser.parse_args().base)
