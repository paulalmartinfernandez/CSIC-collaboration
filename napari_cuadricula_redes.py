r"""
Abre en napari, en una cuadrícula 2D, el tomograma original, el GT (si lo hay)
y todas las salidas de las redes de una carpeta. Todas comparten el mismo z.
Sin submuestrear: volúmenes a resolución completa y el contraste calculado
con todos los vóxeles.

Uso (desde CSIC-collaboration, con el entorno de napari):

    .\.venv-napari\Scripts\python.exe .\napari_cuadricula_redes.py          (surfactante, datos\limpieza_01)
    .\.venv-napari\Scripts\python.exe .\napari_cuadricula_redes.py datasets_publicos\10490\sample_102
    ... --redes rnn_gru_k3 rnn_lstm_k3      (solo esas redes)
"""
import argparse
from pathlib import Path

import mrcfile
import napari
import numpy as np

CARPETA = Path("datos") / "limpieza_01"   # surfactante; el original está en datos


def cargar(ruta):
    with mrcfile.open(ruta, permissive=True) as m:
        return np.asarray(m.data, dtype=np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("carpeta", nargs="?", default=str(CARPETA))
    p.add_argument("--original", default=None,
                   help="ruta del original si no está en la carpeta (p. ej. surfactante)")
    p.add_argument("--redes", nargs="*", default=None, help="solo estas redes")
    p.add_argument("--columnas", type=int, default=None, help="columnas de la cuadrícula")
    args = p.parse_args()

    carpeta = Path(args.carpeta)
    redes = sorted(carpeta.glob("*__*.mrc"))
    if not redes:
        raise SystemExit(f"No hay archivos <nombre>__<red>.mrc en {carpeta}")
    base = redes[0].stem.split("__", 1)[0]          # p. ej. sample_102
    if args.redes:
        redes = [f for f in redes if f.stem.split("__", 1)[1] in args.redes]

    capas = []                                       # (nombre, ruta) en el orden de la cuadrícula
    if args.original:
        original = Path(args.original)
    else:
        # en la carpeta, o una más arriba (p. ej. datos\limpieza_01 -> datos)
        original = carpeta / f"{base}.mrc"
        if not original.exists():
            original = carpeta.parent / f"{base}.mrc"
    if original.exists():
        capas.append(("original", original))
    gt = carpeta / f"{base}_GT.mrc"
    if gt.exists():
        capas.append(("GT", gt))
    capas += [(f.stem.split("__", 1)[1], f) for f in redes]

    viewer = napari.Viewer(ndisplay=2, title=base)
    forma = None
    # napari pone la ÚLTIMA capa añadida arriba a la izquierda: se añaden al revés
    # para que el orden de lectura sea original, GT, redes...
    for nombre, ruta in reversed(capas):
        vol = cargar(ruta)
        print(f"{nombre:35s} {vol.shape}")
        if forma is None:
            forma = vol.shape
        elif vol.shape != forma:
            print(f"  OJO: forma distinta de {forma}, la cuadrícula no casará")
        lo, hi = np.percentile(vol, (1, 99))         # todos los vóxeles
        viewer.add_image(vol, name=nombre, colormap="gray",
                         contrast_limits=(float(lo), float(hi)))

    viewer.grid.enabled = True
    viewer.grid.stride = 1
    viewer.grid.spacing = 0.02
    n = len(capas)
    cols = args.columnas or int(np.ceil(np.sqrt(n)))
    viewer.grid.shape = (int(np.ceil(n / cols)), cols)
    viewer.dims.set_point(0, forma[0] // 2)          # empieza en el z central
    napari.run()


if __name__ == "__main__":
    main()