"""
aplicar_mejores_filtros.py
"""

import argparse
import csv
import json
from pathlib import Path

import mrcfile
import numpy as np
import tifffile

from filtros import nombre_archivo, parsear_cadena
from probar_filtros import fase_aplicar, listar_vistas


def reconstruir(carpeta_vistas, salida):
    """Apila las vistas de la carpeta en orden de z y guarda un .mrc con el vóxel/origen del original."""
    carpeta_vistas = Path(carpeta_vistas)
    meta = json.loads((carpeta_vistas / "meta.json").read_text())
    vs = listar_vistas(carpeta_vistas)
    vol = np.stack([tifffile.imread(p) for p in vs.values()]).astype(np.float32)
    if list(vol.shape) != meta["shape_zyx"]:
        raise ValueError(f"{carpeta_vistas.name}: shape {vol.shape} distinto del original {meta['shape_zyx']}")
    with mrcfile.new(salida, overwrite=True) as m:
        m.set_data(vol)
        m.voxel_size = tuple(meta["voxel_size_xyz"])
        m.header.origin.x, m.header.origin.y, m.header.origin.z = meta["origin_xyz"]
        etiqueta = f"filtro: {meta.get('filtro', 'ninguno')}"[:80]
        m.header.label[0] = etiqueta.encode("ascii", "replace").ljust(80)
        m.header.nlabl = 1
    print(f"   {Path(salida).name}  {vol.shape}")


def leer_top(ruta, n):
    """Devuelve las n primeras cadenas de un ranking (acepta ',' o ';', con o sin BOM)."""
    texto = Path(ruta).read_text(encoding="utf-8-sig")
    sep = ";" if texto.splitlines()[0].count(";") > texto.splitlines()[0].count(",") else ","
    filas = list(csv.DictReader(texto.splitlines(), delimiter=sep))

    def num(v):
        try:
            return float(str(v).replace(",", "."))
        except (TypeError, ValueError):
            return float("inf")
    if filas and "puntuacion" in filas[0]:
        filas.sort(key=lambda r: num(r["puntuacion"]))     # por si Excel lo reordenó
    cadenas = [r["cadena"] for r in filas if r.get("cadena") and r["cadena"] != "original"]
    return cadenas[:n]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vistas", required=True, help="carpeta con las vistas originales (vista_XXX.tif)")
    ap.add_argument("--n", type=int, default=3, help="cuántos mejores de cada ranking (def. 3)")
    ap.add_argument("--rankings", nargs="+", default=["ranking0.csv", "ranking.csv"],
                    help="archivos de ranking dentro de pruebas_filtros (def. ranking0.csv ranking.csv)")
    args = ap.parse_args()

    vistas = Path(args.vistas)
    pruebas = vistas.parent / "pruebas_filtros"
    n_vistas = len(listar_vistas(vistas))

    # 1) reunir las cadenas, sin repetir
    elegidas = []
    for nombre in args.rankings:
        ruta = pruebas / nombre
        if not ruta.exists():
            print(f"AVISO: no existe {ruta}, se salta.")
            continue
        top = leer_top(ruta, args.n)
        print(f"\n{nombre}: top {args.n}")
        for c in top:
            repetida = c in elegidas
            print(f"   {c}" + ("   (ya incluida)" if repetida else ""))
            if not repetida:
                elegidas.append(c)

    # 2) aplicar a todas las vistas
    print(f"\nSe aplican {len(elegidas)} filtros a las {n_vistas} vistas:\n")
    carpetas = []
    for c in elegidas:
        destino = vistas.parent / f"vistas__{nombre_archivo(parsear_cadena(c))}"
        hechas = len(list(destino.glob("vista_*.tif"))) if destino.exists() else 0
        if hechas == n_vistas and (destino / "meta.json").exists():
            print(f"[ya hecho] {c}")
        else:
            print(f"[aplicando] {c}")
            fase_aplicar(vistas, c)
        carpetas.append(destino)

    # 3) reconstruir los tomogramas junto al original
    meta = json.loads((vistas / "meta.json").read_text())
    base = Path(meta.get("tomograma", "tomograma.mrc")).stem       # p.ej. sample_1_10490
    print(f"\nReconstruyendo tomogramas en {vistas.parent}:")
    for carpeta in carpetas:
        sufijo = carpeta.name.split("__", 1)[1]
        reconstruir(carpeta, vistas.parent / f"{base}__{sufijo}_ref.mrc")
    print("\nListo.")


if __name__ == "__main__":
    main()