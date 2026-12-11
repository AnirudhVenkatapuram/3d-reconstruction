"""Provisional explicit fixed-ID COLMAP parser, not a phase release."""
import dataclasses
import torch
from nerfstudio.data.dataparsers.colmap_dataparser import ColmapDataParser
class FixedSplitParser(ColmapDataParser):
    candidate=None
    def _generate_dataparser_outputs(self,split='train',**kwargs):
        section={'train':'training','val':'validation','test':'test'}[split]
        out=super()._generate_dataparser_outputs(split='train',**kwargs)
        if self.candidate is None:raise RuntimeError('fixed split not installed')
        names=[p.name for p in out.image_filenames]; wanted=self.candidate[section]
        if len(names)!=len(set(names)) or len(wanted)!=len(set(wanted)) or not set(wanted)<=set(names):raise RuntimeError('split IDs mismatch')
        indices=[i for i,n in enumerate(names) if n in set(wanted)]
        masks=None if out.mask_filenames is None else [out.mask_filenames[i] for i in indices]
        return dataclasses.replace(out,image_filenames=[out.image_filenames[i] for i in indices],mask_filenames=masks,cameras=out.cameras[torch.tensor(indices,dtype=torch.long)])
