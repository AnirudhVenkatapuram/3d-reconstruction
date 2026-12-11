"""Image-coordinate diagnostics; these are not new scene reconstructions."""
import numpy as np


def tile_boxes(height,width,grid=4):
    if height<grid or width<grid or grid<1:raise ValueError('Invalid image/grid')
    yy=np.linspace(0,height,grid+1,dtype=int);xx=np.linspace(0,width,grid+1,dtype=int)
    return [(int(xx[x]),int(yy[y]),int(xx[x+1]),int(yy[y+1])) for y in range(grid) for x in range(grid)]


def replace_region(base,donor,box,outside=False):
    if base.shape!=donor.shape or base.ndim!=3 or base.shape[-1]!=3:raise ValueError('Matched RGB required')
    x0,y0,x1,y1=box
    if not (0<=x0<x1<=base.shape[1] and 0<=y0<y1<=base.shape[0]):raise ValueError('Invalid rectangle')
    result=(donor if outside else base).copy()
    result[y0:y1,x0:x1]=(base if outside else donor)[y0:y1,x0:x1]
    return result


def detail_proxy(rgb):
    """Native-resolution luminance finite-difference magnitude, not importance."""
    if rgb.ndim!=3 or rgb.shape[-1]!=3:raise ValueError('RGB required')
    lum=(rgb.astype(np.float32)/255)@np.array([.2126,.7152,.0722],np.float32)
    dy,dx=np.gradient(lum)
    return np.sqrt(dx*dx+dy*dy)
