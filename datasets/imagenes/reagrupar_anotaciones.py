r"""
reagrupar_anotaciones.py
Reagrupa las ~100 anotaciones del 10490 en pocas clases y marca el resto como "ignorar".

  0   fondo
  1   membrana      (archivos "membrane-...")
  2   microtúbulo   (archivos "microtubule...")
  3   actina        (archivos "actin_filament...")
  4   partícula grande  (opcional, con --grandes: proteínas con tamaño medio >= umbral)
  255 ignorar       (el resto de proteínas: NO son fondo; la pérdida debe ignorarlas)

Si dos máscaras se solapan manda la de número menor (1 > 2 > 3 > 4 > ignorar).
Solo usa los .mrc de la carpeta de anotaciones (no los .zarr).

Uso:
    python reagrupar_anotaciones.py C:\...\10490\annotations
    python reagrupar_anotaciones.py C:\...\10490\annotations --grandes 3000
    python reagrupar_anotaciones.py C:\...\10490\annotations --tomograma C:\...\tomogramas_recortados\sample_1_10490__z037-100.mrc
    python reagrupar_anotaciones.py C:\...\10490\annotations --tomograma C:\...\10490\tomogramas_recortados

Con --tomograma la ventana z se lee del nombre ("__zAAA-BBB"), sea cual sea. Se le puede pasar
el .mrc recortado o la carpeta tomogramas_recortados (comprueba que todos usan la misma ventana).
Las etiquetas recortadas van a <carpeta del tomograma original>\annotations_<nombre del tomograma>\ :
    etiquetas.npy / .mrc, resumen_clases.csv

Salida en <carpeta del tomograma>\etiquetas_reagrupadas\ :
    resumen_clases.csv        una fila por anotación: vóxeles, nº partículas, tamaño medio, grupo asignado
    etiquetas.npy / .mrc      volumen (z, y, x) uint8 con los valores de arriba (.mrc para verlo en napari)
    y con --inicio: etiquetas__zAAA-BBB.npy / .mrc (misma ventana que recortar_z.py)
"""

import argparse
import csv
import re
from pathlib import Path

import mrcfile
import numpy as np

GRUPOS = [  # (valor, nombre, la clase (nombre del archivo antes de "-1.0") empieza por...)
    (1, "membrana", "membrane"),          # exacto: "membrane" (no proteínas de membrana)
    (2, "microtubulo", "microtubule"),
    (3, "actina", "actin_filament"),      # no "actin" (monómero) ni "alpha_actinin..."
]
GRANDE, IGNORAR = 4, 255
NOMBRES = {0: "fondo", 1: "membrana", 2: "microtubulo", 3: "actina", 4: "particula_grande", 255: "ignorar"}


def clase_de(nombre_archivo):
    """'actin_filament-1.0_segmentationmask' -> 'actin_filament'"""
    return re.split(r"-\d", nombre_archivo, maxsplit=1)[0]


def grupo_fijo(clase):
    c = clase.lower()
    for valor, _, prefijo in GRUPOS:
        if (c == prefijo) if prefijo == "membrane" else c.startswith(prefijo):
            return valor
    return None


def guardar_mrc(vol, ruta, voxel):
    with mrcfile.new(ruta, overwrite=True) as m:
        m.set_data(vol.astype(np.uint8))
        m.voxel_size = voxel


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("anotaciones", help="carpeta con las máscaras .mrc")
    ap.add_argument("--grandes", type=float, help="tamaño medio mínimo (vóxeles por partícula) para clase 4")
    ap.add_argument("--tomograma", help="tomograma recortado (o carpeta tomogramas_recortados): "
                                         "la ventana z se lee del nombre __zAAA-BBB")
    ap.add_argument("--inicio", type=int, help="recorte en z a mano: primer corte (si no se usa --tomograma)")
    ap.add_argument("--n", type=int, default=64, help="recorte en z: número de cortes (def. 64)")
    args = ap.parse_args()

    carpeta = Path(args.anotaciones)
    archivos = sorted(carpeta.glob("*.mrc"))
    if not archivos:
        raise FileNotFoundError(f"No hay .mrc en {carpeta}")

    forma_tomo = None
    if args.tomograma:
        t = Path(args.tomograma)
        candidatos = sorted(t.glob("*.mrc")) if t.is_dir() else [t]
        ventanas = {}
        for c in candidatos:
            m = re.search(r"__z(\d+)-(\d+)$", c.stem)
            if m:
                ventanas.setdefault((int(m.group(1)), int(m.group(2))), []).append(c)
        if not ventanas:
            raise ValueError(f"Ningún nombre con '__zAAA-BBB' en {t}")
        if len(ventanas) > 1:
            raise ValueError("Hay tomogramas con ventanas distintas: "
                             + ", ".join(f"{a}-{b}" for a, b in ventanas) + ". Pasa un .mrc concreto.")
        (a, b), lista = next(iter(ventanas.items()))
        args.inicio, args.n = a, b - a + 1
        # nombre: el tomograma sin filtro (sample_1_10490__z037-100) si está; si no, el primero
        base = next((c for c in lista if len(c.stem.split("__")) == 2 and not c.stem.split("__")[0].endswith("_GT")),
                    lista[0])
        with mrcfile.mmap(base, permissive=True) as mt:
            forma_tomo = mt.data.shape
        salida = carpeta.parent / f"annotations_{base.stem}"
        print(f"Ventana leída de {base.name}: z {a}-{b} ({args.n} cortes)")
    else:
        salida = carpeta.parent / "etiquetas_reagrupadas"
    salida.mkdir(exist_ok=True)

    # 1) recorrer anotaciones: estadísticas y grupo de cada una
    filas, forma, voxel = [], None, None
    print(f"Leyendo {len(archivos)} anotaciones...")
    for f in archivos:
        with mrcfile.mmap(f, permissive=True) as m:
            d = np.asarray(m.data)
            forma = forma or d.shape
            voxel = voxel or m.voxel_size
            if d.shape != forma:
                print(f"  AVISO {f.name}: shape {d.shape} distinto, se salta")
                continue
            ids = d[d > 0]
        vox = int(ids.size)
        instancia = "instance" in f.stem.lower()
        n_inst = int(np.count_nonzero(np.bincount(ids.astype(np.int64)))) if instancia and vox else None
        clase = clase_de(f.stem)
        filas.append({"clase": clase, "archivo": f.name, "tipo": "instancias" if instancia else "semantica",
                      "voxeles": vox, "fraccion_%": round(100 * vox / np.prod(forma), 4),
                      "n_particulas": n_inst if n_inst is not None else "",
                      "tamano_medio": round(vox / n_inst, 1) if n_inst else "",
                      "_ruta": f})

    for r in filas:
        g = grupo_fijo(r["clase"])
        if g is None:
            grande = args.grandes is not None and r["tamano_medio"] != "" and r["tamano_medio"] >= args.grandes
            g = GRANDE if grande else IGNORAR
        r["grupo"] = g
        r["grupo_nombre"] = NOMBRES[g]

    for valor, nombre, _ in GRUPOS:
        if not any(r["grupo"] == valor for r in filas):
            print(f"  AVISO: ninguna anotación encaja con '{nombre}'. Revisa los nombres en resumen_clases.csv")

    # 2) construir el volumen: primero ignorar, luego de menor a mayor prioridad
    etiq = np.zeros(forma, np.uint8)
    for valor in (IGNORAR, GRANDE, 3, 2, 1):
        for r in filas:
            if r["grupo"] == valor:
                with mrcfile.mmap(r["_ruta"], permissive=True) as m:
                    etiq[np.asarray(m.data) > 0] = valor

    # 3) guardar
    cols = ["clase", "archivo", "tipo", "voxeles", "fraccion_%", "n_particulas", "tamano_medio", "grupo", "grupo_nombre"]
    filas.sort(key=lambda r: (r["grupo"], -(r["tamano_medio"] or 0)))
    with open(salida / "resumen_clases.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore", delimiter=";")
        w.writeheader()
        for r in filas:
            w.writerow({k: (str(v).replace(".", ",") if isinstance(v, float) else v) for k, v in r.items()})

    if not args.tomograma:
        np.save(salida / "etiquetas.npy", etiq)
        guardar_mrc(etiq, salida / "etiquetas.mrc", voxel)

    print(f"\nComposición del volumen {forma}:")
    for v in (0, 1, 2, 3, 4, IGNORAR):
        frac = (etiq == v).mean() * 100
        if frac or v in (0, 1, 2, 3):
            print(f"  {v:>3} {NOMBRES[v]:<17} {frac:6.2f} % de vóxeles")

    if args.inicio is not None:
        a, b = args.inicio, args.inicio + args.n
        if b > forma[0]:
            raise ValueError(f"Ventana {a}-{b - 1} fuera de rango (z = {forma[0]})")
        if forma_tomo is not None and etiq[a:b].shape != tuple(forma_tomo):
            raise ValueError(f"Etiquetas recortadas {etiq[a:b].shape} != tomograma {forma_tomo}")
        suf = "" if args.tomograma else f"__z{a:03d}-{b - 1:03d}"
        np.save(salida / f"etiquetas{suf}.npy", etiq[a:b])
        guardar_mrc(etiq[a:b], salida / f"etiquetas{suf}.mrc", voxel)
        print(f"\nRecorte z {a}-{b - 1}: etiquetas{suf}.npy/.mrc  {etiq[a:b].shape}")

    print(f"\nGuardado en {salida}")
    print("Revisa resumen_clases.csv para ver qué anotación ha ido a cada grupo.")


if __name__ == "__main__":
    main()