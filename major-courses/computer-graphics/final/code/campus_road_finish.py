"""Synthesize the campus asphalt and staggered sidewalk textures.

The road repeats its 256 px tile at 8 m. The sidewalk uses a 512 px tile
at the same existing 2.4 m repeat, resolving joints at about 4.7 mm per texel.
Color references come from campus photos, and the pixels are procedural.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


SIZE = 256
SIDEWALK_SIZE = 512


def bands(rng, *ranges, size=SIZE):
    """Generate periodic, isotropic noise without matching edges by hand."""
    freqs = np.fft.fftfreq(size)*size
    radial = np.hypot(freqs[:, None], np.fft.rfftfreq(size)[None, :]*size)
    for low, high in ranges:
        spectrum = np.fft.rfft2(rng.normal(size=(size, size)))
        weight = np.exp(-.5*(radial/high)**2) - np.exp(-.5*(radial/low)**2)
        field = np.fft.irfft2(spectrum*weight, s=(size, size), axes=(0, 1))
        yield field/field.std()


def rgb(base, luma, tint):
    pixels = np.asarray(base)[None, None, :] + luma[:, :, None] + tint
    return Image.fromarray(np.rint(np.clip(pixels, 0, 255)).astype(np.uint8))


def asphalt_image():
    rng = np.random.default_rng(619532)
    weather, wear, chippings, fines, temperature = bands(
        rng, (1.1, 3.1), (3.8, 14), (22, 49), (58, 145), (8, 26))
    # A worn charcoal binder, irregular mineral clusters, and fine grit.
    # The largest variations remain weak, avoiding repeating repair spots.
    pits = np.maximum(0, -chippings-.77)
    aggregate = np.maximum(0, .7*chippings+.55*fines-.72)
    luma = 1.35*weather + 1.95*wear + 2.70*chippings + 3.05*fines
    luma += 7.80*aggregate - 3.28*pits
    tint = temperature[:, :, None]*np.array((.53, .23, -.45))
    return rgb((100, 103, 104), luma, tint)


def sidewalk_image():
    rng = np.random.default_rng(651812)
    size=SIDEWALK_SIZE
    y,x=np.mgrid[:size,:size]+.5
    age,cast,pores,fines = bands(rng, (1.5,5),(8,32),(40,109),(108,253),size=size)
    # Each repeat contains four pavers across and eight staggered rows:
    # 0.60 m by 0.30 m blocks with recessed, narrow sand joints.
    length,width=size//4,size//8
    row=(y//width).astype(int)
    local_x=x+(length/2)*(row%2)
    column=(local_x//length).astype(int)%4
    block_value=rng.normal(0,4.4,(8,4))[row,column]
    block_tint=rng.normal(0,1.6,(8,4))[row,column]
    # Round the paver corners and resolve about 8 mm of sand joint. The
    # joint and bevel stay at the same phase across the repeating image.
    radius=2.35
    dx=np.abs(local_x%length-length/2)-(length/2-.86-radius)
    dy=np.abs(y%width-width/2)-(width/2-.86-radius)
    signed=radius-np.hypot(np.maximum(dx,0),np.maximum(dy,0))-np.minimum(np.maximum(dx,dy),0)
    signed+=.17*cast
    face_mix=np.clip((signed+.18)/1.24,0,1)
    face_mix=face_mix*face_mix*(3.-2.*face_mix)
    chamfer=np.exp(-((signed-1.42)/.77)**2)
    seam_soil=np.exp(-np.maximum(signed,0)/2.1) * np.maximum(.23,.53+.30*cast+.22*age)
    grains=np.maximum(0,.45*pores+.65*fines-.65)
    pits=np.maximum(0,-.61*pores-.45*fines-.88)
    face=block_value+1.07*age+1.90*cast+2.6*pores+1.2*fines+3.6*grains-4.5*pits
    mortar=-31.+2.5*age+2.1*cast+2.2*fines
    luma=(1-face_mix)*mortar+face_mix*(face+2.9*chamfer-3.3*seam_soil)
    tint=(block_tint*face_mix+.23*cast+.44*seam_soil)[:,:,None]*np.array((.69,.24,-.51))
    return rgb((193, 190, 183), luma, tint)


def write_asphalt(directory):
    asphalt_image().save(Path(directory)/"campus-asphalt.ppm")


def write_sidewalk(directory):
    sidewalk_image().save(Path(directory)/"campus-sidewalk.ppm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    write_asphalt(args.output)
    write_sidewalk(args.output)


if __name__ == "__main__":
    main()
