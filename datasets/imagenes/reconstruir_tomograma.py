import glob
import json
import re
import sys
from pathlib import Path

import mrcfile
import numpy as np
import tifffile


def vistas_a_tomograma(carpeta):
    carpeta = Path(carpeta)
    meta_path = carpeta / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"No hay meta.json en {carpeta}")
    meta = json.loads(meta_path.read_text())

    vistas = {}
    for p in carpeta.glob("vista_*.tif"):
        m = re.fullmatch(r"vista_(\d+)", p.stem)
        if m:
            vistas[int(m.group(1))] = p
    zs = sorted(vistas)
    if zs != list(range(meta["shape_zyx"][0])):
        faltan = sorted(set(range(meta["shape_zyx"][0])) - set(zs))
        raise ValueError(f"{carpeta.name}: faltan vistas {faltan[:10]}{'...' if len(faltan) > 10 else ''}")

    vol = np.stack([tifffile.imread(vistas[z]) for z in zs]).astype(np.float32)
    if list(vol.shape) != meta["shape_zyx"]:
        raise ValueError(f"Shape {vol.shape} distinto del original {meta['shape_zyx']}")

    sufijo = carpeta.name.split("__", 1)[1] if "__" in carpeta.name else "original"
    nombre = Path(meta.get("tomograma", "tomograma.mrc")).stem
    destino = carpeta.parent / "tomogramas_filtrados"
    destino.mkdir(exist_ok=True)
    salida = destino / f"{nombre}__{sufijo}.mrc"

    with mrcfile.new(salida, overwrite=True) as m:
        m.set_data(vol)
        m.voxel_size = tuple(meta["voxel_size_xyz"])
        m.header.origin.x, m.header.origin.y, m.header.origin.z = meta["origin_xyz"]
        etiqueta = f"filtro: {meta.get('filtro', 'ninguno')}"[:80]
        m.header.label[0] = etiqueta.encode("ascii", "replace").ljust(80)
        m.header.nlabl = 1
    print(f"{carpeta.name:<55} -> {salida}  {vol.shape}")
    return salida


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    carpetas = []
    for a in sys.argv[1:]:                    
        carpetas += sorted(glob.glob(a)) if any(c in a for c in "*?[") else [a]
    for c in carpetas:
        if Path(c).is_dir():
            vistas_a_tomograma(c)