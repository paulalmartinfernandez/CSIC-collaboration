r"""
recortar_z.py
Recorta un tomograma en z para quedarse con N cortes consecutivos (por defecto 64, lo que usa V-JEPA).

Dos formas de elegir la ventana:
  --modo centro     los N cortes centrales
  --modo contenido  la ventana de N cortes con más estructura (por defecto)

"Estructura" de cada corte = desviación típica del corte suavizado (gauss σ=3). El ruido fino
se cancela al suavizar; lo que queda es la variación a escala de partículas/membranas.
Los cortes de los bordes, sin muestra, dan valores bajos.

Uso:
    python recortar_z.py ruta\\sample_1_10490.mrc
    python recortar_z.py ruta\\sample_1_10490.mrc --modo centro
    python recortar_z.py ruta\\sample_1_10490.mrc --inicio 30          (ventana a mano: 30..93)
    python recortar_z.py "ruta\\sample_1_10490*.mrc" --inicio 34       (el mismo recorte a varios)

Salida, en <carpeta del tomograma>/tomogramas_recortados/ (se crea si no existe):
    sample_1_10490__z034-097.mrc           tomograma recortado (vóxel igual, origen z corregido)
    sample_1_10490__perfil_z.png           gráfica de estructura por corte y ventanas elegidas
Para comparar tomogramas filtrados, usa el MISMO --inicio en todos.

Etiquetas u otros volúmenes con el mismo eje z (.npy, .tif, .mrc), recortados con la misma ventana:
    python recortar_z.py "ruta\sample_1_10490*.mrc" --extra ruta\labels_10490.npy ruta\token_labels.npy
    -> tomogramas_recortados\labels_10490__z034-097.npy, token_labels__z034-097.npy (mismo formato)
"""

import argparse
import glob
from pathlib import Path

import mrcfile
import numpy as np
from scipy.ndimage import gaussian_filter


def perfil_estructura(vol):
    return np.array([gaussian_filter(vol[z].astype(np.float32), 3).std() for z in range(vol.shape[0])])


def mejor_ventana(perfil, n):
    sumas = np.convolve(perfil, np.ones(n), mode="valid")       # suma de cada ventana de n cortes
    return int(np.argmax(sumas))


def guardar_grafica(perfil, ini_centro, ini_cont, n, ruta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(perfil, color="#333", lw=1.5)
    ax.axvspan(ini_centro, ini_centro + n - 1, color="#4c78a8", alpha=0.15, label=f"centro ({ini_centro}-{ini_centro + n - 1})")
    ax.axvspan(ini_cont, ini_cont + n - 1, color="#e45756", alpha=0.15, label=f"más contenido ({ini_cont}-{ini_cont + n - 1})")
    ax.set_xlabel("corte z")
    ax.set_ylabel("estructura (std suavizada)")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def recortar(mrc_path, inicio, n):
    mrc_path = Path(mrc_path)
    with mrcfile.open(mrc_path, permissive=True) as m:
        vol = m.data
        vox = m.voxel_size
        ox, oy, oz = float(m.header.origin.x), float(m.header.origin.y), float(m.header.origin.z)
        if inicio + n > vol.shape[0]:
            raise ValueError(f"{mrc_path.name}: ventana {inicio}-{inicio + n - 1} fuera de rango (z={vol.shape[0]})")
        sub = np.array(vol[inicio:inicio + n], dtype=np.float32)
    nombre = mrc_path.stem.split("__z")[0]                       # por si ya estaba recortado
    resto = mrc_path.stem[len(nombre):]
    carpeta = mrc_path.parent / "tomogramas_recortados"
    carpeta.mkdir(exist_ok=True)
    salida = carpeta / f"{nombre}{resto}__z{inicio:03d}-{inicio + n - 1:03d}.mrc"
    with mrcfile.new(salida, overwrite=True) as m:
        m.set_data(sub)
        m.voxel_size = vox
        m.header.origin.x, m.header.origin.y = ox, oy
        m.header.origin.z = oz + inicio * float(vox.z)           # el recorte empieza más arriba
    print(f"   {salida.name}  {sub.shape}")
    return salida


def recortar_extra(ruta, inicio, n, carpeta):
    """Recorta en z (eje 0) un .npy/.tif/.mrc y lo guarda con el mismo formato."""
    import tifffile
    ruta = Path(ruta)
    salida = carpeta / f"{ruta.stem}__z{inicio:03d}-{inicio + n - 1:03d}{ruta.suffix}"
    if ruta.suffix == ".npy":
        v = np.load(ruta, mmap_mode="r")
        sub = np.array(v[inicio:inicio + n])
        np.save(salida, sub)
    elif ruta.suffix in (".tif", ".tiff"):
        v = tifffile.imread(ruta)
        sub = v[inicio:inicio + n]
        tifffile.imwrite(salida, sub)
    elif ruta.suffix == ".mrc":
        return recortar(ruta, inicio, n)
    else:
        raise ValueError(f"Formato no soportado: {ruta}")
    if v.shape[0] < inicio + n:
        raise ValueError(f"{ruta.name}: solo tiene {v.shape[0]} cortes en el eje 0")
    print(f"   {salida.name}  {sub.shape}  {sub.dtype}")
    return salida


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mrc", help="tomograma .mrc (admite comodines entre comillas)")
    ap.add_argument("--n", type=int, default=64, help="número de cortes (def. 64)")
    ap.add_argument("--modo", choices=["contenido", "centro"], default="contenido")
    ap.add_argument("--inicio", type=int, help="primer corte de la ventana (anula --modo)")
    ap.add_argument("--extra", nargs="+", default=[],
                    help="otros volúmenes a recortar igual (etiquetas .npy/.tif/.mrc, eje 0 = z)")
    args = ap.parse_args()

    rutas = sorted(glob.glob(args.mrc)) if any(c in args.mrc for c in "*?[") else [args.mrc]
    rutas = [r for r in rutas if "__z" not in Path(r).stem]      # no recortar recortes
    if not rutas:
        raise FileNotFoundError(args.mrc)

    inicio = args.inicio
    if inicio is None:                                           # decidir con el primer tomograma
        with mrcfile.open(rutas[0], permissive=True) as m:
            vol = np.asarray(m.data)
        nz = vol.shape[0]
        if args.n > nz:
            raise ValueError(f"El tomograma solo tiene {nz} cortes")
        perfil = perfil_estructura(vol)
        ini_centro = (nz - args.n) // 2
        ini_cont = mejor_ventana(perfil, args.n)
        frac = lambda i: perfil[i:i + args.n].sum() / perfil.sum() * 100
        print(f"{Path(rutas[0]).name}: {nz} cortes")
        print(f"  centro:         {ini_centro:3d}-{ini_centro + args.n - 1:3d}  ({frac(ini_centro):.1f} % de la estructura)")
        print(f"  más contenido:  {ini_cont:3d}-{ini_cont + args.n - 1:3d}  ({frac(ini_cont):.1f} % de la estructura)")
        (Path(rutas[0]).parent / "tomogramas_recortados").mkdir(exist_ok=True)
        graf = Path(rutas[0]).parent / "tomogramas_recortados" / f"{Path(rutas[0]).stem}__perfil_z.png"
        guardar_grafica(perfil, ini_centro, ini_cont, args.n, graf)
        print(f"  gráfica: {graf}")
        inicio = ini_cont if args.modo == "contenido" else ini_centro
        print(f"  -> se usa la ventana de '{args.modo}'")

    print(f"\nRecortando z {inicio}-{inicio + args.n - 1}:")
    for r in rutas:
        recortar(r, inicio, args.n)
    if args.extra:
        carpeta = Path(rutas[0]).parent / "tomogramas_recortados"
        print("\nVolúmenes extra (misma ventana):")
        for e in args.extra:
            recortar_extra(e, inicio, args.n, carpeta)


if __name__ == "__main__":
    main()
