"""
Convierte un tomograma (.mrc) en sus vistas: un corte XY por cada z.

Guarda las imágenes en una carpeta "vistas" junto al tomograma:

"""

import argparse
import json
from pathlib import Path

import numpy as np
import mrcfile
import tifffile


def tomograma_a_vistas(mrc_path, png=False, p_low=1, p_high=99):
    mrc_path = Path(mrc_path)
    out_dir = mrc_path.parent / "vistas"
    out_dir.mkdir(exist_ok=True)

    with mrcfile.open(mrc_path, permissive=True) as m:
        vol = m.data.astype(np.float32)                      # (z, y, x)
        voxel = [float(m.voxel_size.x), float(m.voxel_size.y), float(m.voxel_size.z)]
        origin = [float(m.header.origin.x), float(m.header.origin.y), float(m.header.origin.z)]

    nd = len(str(vol.shape[0] - 1))
    lo, hi = np.percentile(vol, [p_low, p_high])

    for z in range(vol.shape[0]):
        nombre = f"vista_{z:0{nd}d}"
        tifffile.imwrite(out_dir / f"{nombre}.tif", vol[z])  # float32, sin pérdida
        if png:
            from skimage import io as skio
            img8 = (np.clip((vol[z] - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)
            skio.imsave(out_dir / f"{nombre}.png", img8, check_contrast=False)

    meta = {
        "tomograma": mrc_path.name,
        "shape_zyx": list(vol.shape),
        "voxel_size_xyz": voxel,
        "origin_xyz": origin,
        "png_norm_low": float(lo), "png_norm_high": float(hi),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    print(f"{vol.shape[0]} vistas de {vol.shape[1]}x{vol.shape[2]} guardadas en {out_dir}")
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Tomograma .mrc -> vistas XY (una por z) en <carpeta>/vistas")
    ap.add_argument("mrc", help="ruta al tomograma .mrc")
    ap.add_argument("--png", action="store_true", help="guardar también PNG de 8 bits para visualizar")
    args = ap.parse_args()
    tomograma_a_vistas(args.mrc, png=args.png)