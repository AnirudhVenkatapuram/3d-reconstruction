#!/usr/bin/env python3
"""Audit common images and scoring coverage across calibration packs before training."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from paper1_v2_run import preflight


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pack',action='append',required=True,help='SOURCE=PATH; first is complete WRIVA reference')
    p.add_argument('--track',choices=['reconstruction','heldout'],required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    results={};splits={};pixels={}
    for item in args.pack:
        name,path=item.split('=',1)
        if name in results:
            raise ValueError(f'Duplicate calibration name: {name}')
        pack=Path(path).resolve();results[name]=preflight(pack,args.track)
        data=json.loads((pack/'transforms.json').read_text())
        splits[name]={key:set(data[key+'_filenames']) for key in ['train','val','test']}
        pixels[name]={x['file_path']:x['sha256'] for x in results[name]['images']}
    reference=next(iter(results));ref_normalization=results[reference]['normalization']
    for name,report in results.items():
        if report['normalization'] != ref_normalization:
            raise ValueError(f'{name}: normalization differs from master reference')
        for image,digest in pixels[name].items():
            if image not in pixels[reference] or pixels[reference][image] != digest:
                raise ValueError(f'{name}: image pixels differ from canonical reference: {image}')
        for key in ['train','val','test']:
            if not splits[name][key] <= splits[reference][key]:
                raise ValueError(f'{name}: {key} views differ from reference split')
    common={key:sorted(set.intersection(*(s[key] for s in splits.values()))) for key in ['train','val','test']}
    coverage={name:{key:dict(registered=len(s[key]),nominal=len(splits[reference][key]),
                                    missing=sorted(splits[reference][key]-s[key]))
                         for key in ['train','val','test']} for name,s in splits.items()}
    payload=dict(schema_version=2,track=args.track,reference=reference,coverage=coverage,
                 common_support=common,preflights=results)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(dict(output=str(args.output),coverage=coverage,common_counts={k:len(v) for k,v in common.items()})))

if __name__=='__main__':
    main()
