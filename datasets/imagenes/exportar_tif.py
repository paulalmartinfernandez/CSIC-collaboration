r"""
exportar_tif.py
Pasa a .tif los tomogramas recortados y las etiquetas, para el notebook de V-JEPA
(TIF_FILE = tomograma, GT_CLASSES_FILE = clases).

  - Tomogramas: uint8, normalizado CADA UNO con sus percentiles 1-99 (0-255).
    Así el ".astype(np.uint8)" del notebook ya no estropea los valores.
  - Etiquetas: uint8 tal cual (0 fondo, 1 membrana, 2 microtúbulo, 3 actina, 255 ignorar).

Uso:
    python exportar_tif.py C:\...\datasets_publicos\10490

Busca dentro:
    tomogramas_recortados\*__zAAA-BBB.mrc
    annotations_*__zAAA-BBB\etiquetas.npy   (la de la misma ventana)
Y guarda en  C:\...\datasets_publicos\10490\tif_vjepa\ :
    sample_1_10490__z037-100.tif                       (TIF_FILE del original)
    sample_1_10490_GT__z037-100.tif                    (TIF_FILE del GT)
    sample_1_10490__1-difusion_..._z037-100.tif        (TIF_FILE de cada filtrado)
    etiquetas__z037-100.tif                            (GT_CLASSES_FILE, el mismo para todos)
"""

import re
import sys
from pathlib import Path

import mrcfile
import numpy as np
import tifffile


def a_uint8(vol):
    lo, hi = np.percentile(vol, [1, 99])
    return (np.clip((vol - lo) / (hi - lo + 1e-12), 0, 1) * 255).round().astype(np.uint8)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    base = Path(sys.argv[1])
    recortados = base / "tomogramas_recortados"
    salida = base / "tif_vjepa"
    salida.mkdir(exist_ok=True)

    tomos = [f for f in sorted(recortados.glob("*.mrc")) if re.search(r"__z\d+-\d+$", f.stem)]
    if not tomos:
        sys.exit(f"No hay tomogramas recortados en {recortados}")

    ventanas = set()
    print("Tomogramas:")
    for f in tomos:
        ventanas.add(re.search(r"__(z\d+-\d+)$", f.stem).group(1))
        destino = salida / f"{f.stem}.tif"
        if destino.exists():
            print(f"   [ya existe] {destino.name}")
            continue
        with mrcfile.open(f, permissive=True) as m:
            vol = np.asarray(m.data, dtype=np.float32)
        tifffile.imwrite(destino, a_uint8(vol))
        print(f"   {destino.name}  {vol.shape}")

    print("\nEtiquetas:")
    for v in sorted(ventanas):
        carpetas = sorted(base.glob(f"annotations_*__{v}"))
        if not carpetas:
            print(f"   AVISO: no hay carpeta annotations_*__{v}. Lanza antes reagrupar_anotaciones.py")
            continue
        etiq = np.load(carpetas[0] / "etiquetas.npy")
        destino = salida / f"etiquetas__{v}.tif"
        tifffile.imwrite(destino, etiq.astype(np.uint8))
        print(f"   {destino.name}  {etiq.shape}  clases {np.unique(etiq).tolist()}")

    print(f"\nListo: {salida}")


if __name__ == "__main__":
    main()