"""Provisional explicit fixed-ID COLMAP parser, not a phase release."""
import dataclasses
import torch
from pathlib import Path
from PIL import Image
from nerfstudio.data.utils.colmap_parsing_utils import read_cameras_binary,read_images_binary
from nerfstudio.data.dataparsers.colmap_dataparser import ColmapDataParser
class FixedSplitParser(ColmapDataParser):
    candidate=None
    def _generate_dataparser_outputs(self,split='train',**kwargs):
        section={'train':'training','val':'validation','test':'test'}[split]
        out=super()._generate_dataparser_outputs(split='train',**kwargs)
        if self.candidate is None:raise RuntimeError('fixed split not installed')
        # Existing Mip360 pre-downsampled images can round dimensions
        # differently from Nerfstudio's default floor convention. Match each
        # camera to the actual file via the declared zero-origin proportional
        # transform from the original COLMAP dimensions; no image is changed.
        d=self.config.downscale_factor or 1
        if d>1:
            model=Path(self.config.data)/self.config.colmap_path
            cams=read_cameras_binary(str(model/'cameras.bin'))
            ims=read_images_binary(str(model/'images.bin'))
            byname={Path(im.name).name:im for im in ims.values()}
            if len(byname)!=len(ims):raise RuntimeError('duplicate COLMAP basename')
            for i,path in enumerate(out.image_filenames):
                im=byname[path.name]; c=cams[im.camera_id]
                with Image.open(path) as f:w,h=f.size
                sx=d*w/c.width;sy=d*h/c.height
                out.cameras.fx[i]*=sx;out.cameras.cx[i]*=sx
                out.cameras.fy[i]*=sy;out.cameras.cy[i]*=sy
                out.cameras.width[i]=w;out.cameras.height[i]=h
        names=[p.name for p in out.image_filenames]; wanted=self.candidate[section]
        if len(names)!=len(set(names)) or len(wanted)!=len(set(wanted)) or not set(wanted)<=set(names):raise RuntimeError('split IDs mismatch')
        indices=[i for i,n in enumerate(names) if n in set(wanted)]
        masks=None if out.mask_filenames is None else [out.mask_filenames[i] for i in indices]
        return dataclasses.replace(out,image_filenames=[out.image_filenames[i] for i in indices],mask_filenames=masks,cameras=out.cameras[torch.tensor(indices,dtype=torch.long)])
