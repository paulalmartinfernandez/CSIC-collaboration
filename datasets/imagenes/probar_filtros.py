"""
probar_filtros.py
Prueba automática de filtros sobre una vista de un tomograma (la central porque es la que teine más información) y comparación objetiva. 
"""

import argparse
import csv
import itertools
import json
import re
import time
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi

from filtros import (FILTROS, REJILLA_FINA, aplicar_cadena, estimar_sigma, nombre_archivo,
                     parsear_cadena, paso_a_texto)

# +1 = mayor es mejor, -1 = menor es mejor, 0 = informativa (no puntúa)
SENTIDO = {"err_vecino": -1, "estructura_residuo": -1, "cnr": 1, "borde": 1,
           "psnr": 1, "ssim_ref": 1, "corr_ref": 1, "ruido_residual": 0, "ssim_orig": 0}
METRICAS_DEF = "err_vecino"
COLUMNAS = ["cadena", "archivo", "n_pasos", "tipos", "corte"] + list(SENTIDO) + ["segundos"]


# ---------------------------------------------------------------- E/S
def listar_vistas(carpeta):
    vistas = {}
    for p in Path(carpeta).glob("vista_*.tif"):
        m = re.fullmatch(r"vista_(\d+)", p.stem)
        if m:
            vistas[int(m.group(1))] = p
    if not vistas:
        raise FileNotFoundError(f"No hay vista_*.tif en {carpeta}")
    return dict(sorted(vistas.items()))


def leer_corte(ruta, z):
    """Lee solo el corte z de un volumen .npy/.tif/.mrc."""
    ruta = Path(ruta)
    if ruta.suffix == ".npy":
        return np.asarray(np.load(ruta, mmap_mode="r")[z], dtype=np.float32)
    if ruta.suffix in (".tif", ".tiff"):
        return tifffile.imread(ruta, key=z).astype(np.float32)
    if ruta.suffix == ".mrc":
        import mrcfile
        with mrcfile.mmap(ruta, permissive=True) as m:
            return np.asarray(m.data[z], dtype=np.float32)
    raise ValueError(f"Formato no soportado: {ruta}")


def png_preview(img, lo, hi, ruta):
    from skimage import io as skio
    x = (np.clip((img - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)
    skio.imsave(ruta, x, check_contrast=False)


# ---------------------------------------------------------------- métricas
def calcular_metricas(img, original, vecinas, etiq=None, ref=None):
    from skimage.metrics import structural_similarity, peak_signal_noise_ratio
    m = {}
    rng = float(original.max() - original.min())

    m["err_vecino"] = float(np.mean([np.mean((img - v) ** 2) for v in vecinas]))
    resid = original - img
    if resid.std() < 1e-8 or img.std() < 1e-8:
        m["estructura_residuo"] = 0.0
    else:
        m["estructura_residuo"] = abs(float(np.corrcoef(resid.ravel(), img.ravel())[0, 1]))
    m["ruido_residual"] = estimar_sigma(img)
    m["ssim_orig"] = structural_similarity(original, img, data_range=rng)

    if etiq is not None:
        P = etiq > 0
        if 20 < P.sum() < P.size - 20:
            fondo = ~ndi.binary_dilation(P, iterations=4)
            borde = P ^ ndi.binary_erosion(P)
            if fondo.sum() > 20:
                m["cnr"] = abs(img[P].mean() - img[fondo].mean()) / (img[fondo].std() + 1e-12)
                G = np.hypot(ndi.sobel(img, 0), ndi.sobel(img, 1))
                m["borde"] = G[borde].mean() / (G[fondo].mean() + 1e-12)

    if ref is not None:
        # La referencia limpia no tiene CTF: escala, desplazamiento y hasta el signo pueden
        # diferir. Se ajusta img -> a*img + b (mínimos cuadrados) antes de comparar.
        x = img.ravel().astype(np.float64)
        A = np.stack([x, np.ones_like(x)], axis=1)
        (a, b), *_ = np.linalg.lstsq(A, ref.ravel().astype(np.float64), rcond=None)
        ajustada = (a * img + b).astype(np.float32)
        dr = float(ref.max() - ref.min())
        m["psnr"] = peak_signal_noise_ratio(ref, ajustada, data_range=dr)
        m["ssim_ref"] = structural_similarity(ref, ajustada, data_range=dr)
        m["corr_ref"] = abs(float(np.corrcoef(x, ref.ravel())[0, 1]))
    return m


# ---------------------------------------------------------------- núcleo
class Banco:
    def __init__(self, vistas, corte=None, vecino=2, etiquetas=None, referencia=None,
                 metricas=None, guardar_tif=True):
        self.vistas = listar_vistas(vistas)
        self.out = Path(vistas).parent / "pruebas_filtros"
        self.out.mkdir(exist_ok=True)
        self.csv = self.out / "resultados.csv"
        self.guardar_tif = guardar_tif

        # La 1ª ejecución guarda la configuración; las siguientes la reutilizan
        # para que todas las filas del CSV sean comparables.
        cfg_path = self.out / "config.json"
        zs = list(self.vistas)
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text())
            pedidos = {"corte": corte, "vecino": vecino if vecino != 2 else None,
                       "etiquetas": etiquetas, "referencia": referencia}
            if any(v is not None and v != cfg[k] for k, v in pedidos.items()):
                print("AVISO: argumentos distintos a los de config.json; se usan los guardados.\n"
                      "       Para empezar de cero, borra la carpeta pruebas_filtros.")
        else:
            cfg = {"corte": corte if corte is not None else zs[len(zs) // 2],
                   "vecino": vecino, "etiquetas": etiquetas, "referencia": referencia,
                   "metricas": metricas or METRICAS_DEF}
            cfg_path.write_text(json.dumps(cfg, indent=2))
        self.cfg = cfg
        z, d = cfg["corte"], cfg["vecino"]

        faltan = [k for k in (z - d, z, z + d) if k not in self.vistas]
        if faltan:
            raise ValueError(f"Faltan vistas {faltan}: elige otro --corte o un --vecino menor")
        self.z = z
        self.orig = tifffile.imread(self.vistas[z]).astype(np.float32)
        self.vecinas = [tifffile.imread(self.vistas[k]).astype(np.float32) for k in (z - d, z + d)]
        self.etiq = leer_corte(cfg["etiquetas"], z) if cfg["etiquetas"] else None
        self.ref = leer_corte(cfg["referencia"], z) if cfg["referencia"] else None
        self.contraste = np.percentile(self.orig, [1, 99])
        if self.ref is not None:
            if self.ref.shape != self.orig.shape:
                raise ValueError(f"La referencia {self.ref.shape} no tiene el tamaño de las vistas {self.orig.shape}")
            from scipy.ndimage import gaussian_filter as _g
            c = np.corrcoef(_g(self.orig, 2).ravel(), self.ref.ravel())[0, 1]
            print(f"Correlación vista suavizada / referencia limpia: {c:+.3f}"
                  + ("   <- muy baja: ¿está alineada la referencia?" if abs(c) < 0.05 else "   (ok)")
                  + ("  [signo invertido, se corrige solo]" if c < 0 else ""))
        print(f"Vista de prueba: vista_{z:03d} (vecinas {z - d} y {z + d})  |  salida: {self.out}")
        hp = lambda x: (x - ndi.gaussian_filter(x, 2)).ravel()
        c = np.mean([np.corrcoef(hp(self.orig), hp(v))[0, 1] for v in self.vecinas])
        print(f"Correlación del ruido con las vecinas: {c:.3f}"
              + ("   <- alta: prueba con un --vecino mayor" if c > 0.2 else "   (ok)"))

    def hechas(self):
        if not self.csv.exists():
            return set()
        with open(self.csv, newline="", encoding="utf-8") as f:
            return {r["cadena"] for r in csv.DictReader(f)}

    def probar(self, pasos):
        texto = "+".join(paso_a_texto(n, p) for n, p in pasos) if pasos else "original"
        if texto in self.hechas():
            return
        arch = nombre_archivo(pasos)
        t0 = time.perf_counter()
        img = aplicar_cadena(self.orig, pasos) if pasos else self.orig
        seg = time.perf_counter() - t0
        met = calcular_metricas(img, self.orig, self.vecinas, self.etiq, self.ref)

        base = str(self.out / f"vista_{self.z:03d}__{arch}")     # sin with_suffix: hay puntos en los parámetros
        if self.guardar_tif:
            tifffile.imwrite(base + ".tif", img.astype(np.float32))
        png_preview(img, *self.contraste, base + ".png")

        fila = {"cadena": texto, "archivo": arch, "n_pasos": len(pasos),
                "tipos": " > ".join(n for n, _ in pasos) or "original",
                "corte": self.z, "segundos": round(seg, 2)}
        fila.update({k: round(float(v), 5) for k, v in met.items()})
        nuevo = not self.csv.exists()
        campos = COLUMNAS
        if not nuevo:
            with open(self.csv, newline="", encoding="utf-8") as fh:
                campos = next(csv.reader(fh))
        with open(self.csv, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
            if nuevo:
                w.writeheader()
            w.writerow(fila)
        print(f"  {texto:<55} err_vecino={fila['err_vecino']:<9} "
              f"estructura={fila['estructura_residuo']:<7} ({seg:.1f} s)")


# ---------------------------------------------------------------- ranking
def leer_ranking(csv_path, metricas):
    with open(csv_path, newline="", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    pedidas = [m.strip() for m in metricas.split(",") if m.strip()]
    for m in pedidas:
        if m not in SENTIDO or SENTIDO[m] == 0:
            raise ValueError(f"Métrica no válida para puntuar: {m}. "
                             f"Opciones: {[k for k, s in SENTIDO.items() if s]}")
    usadas = [m for m in pedidas if all(r.get(m) for r in filas)]
    for m in set(pedidas) - set(usadas):
        print(f"AVISO: '{m}' no está calculada en todas las filas; no se usa.")

    for m in usadas:
        vals = np.array([float(r[m]) for r in filas]) * SENTIDO[m]
        puesto = (-vals).argsort().argsort() + 1                   # 1 = mejor
        for r, p in zip(filas, puesto):
            r[f"puesto_{m}"] = int(p)
    for r in filas:
        r["puntuacion"] = float(np.mean([r[f"puesto_{m}"] for m in usadas])) if usadas else 0.0
    return sorted(filas, key=lambda r: r["puntuacion"]), usadas


def mostrar_ranking(csv_path, metricas, n=25):
    filas, usadas = leer_ranking(csv_path, metricas)
    orig = next((r for r in filas if r["cadena"] == "original"), None)
    mostrar = usadas + [m for m in ("estructura_residuo", "ruido_residual") if m not in usadas]
    print(f"\nRanking por: {', '.join(usadas)}   (puntuación = puesto medio; menor = mejor)\n")
    cab = f"{'#':>3} {'punt':>5}  " + "  ".join(f"{m[:18]:>18}" for m in mostrar) + f"  {'seg':>5}  cadena"
    print(cab)
    for i, r in enumerate(filas[:n], 1):
        celdas = []
        for m in mostrar:
            v = r.get(m)
            txt = f"{float(v):.4g}" if v else "-"
            if v and orig and orig.get(m) and float(orig[m]) != 0 and m != "estructura_residuo":
                txt += f" ({float(v) / float(orig[m]):.2f}x)"
            celdas.append(f"{txt:>18}")
        print(f"{i:>3} {r['puntuacion']:>5.1f}  " + "  ".join(celdas) + f"  {r['segundos']:>5}  {r['cadena']}")
    print("\n(Nx) = valor respecto a la vista sin filtrar")
    ruta = Path(csv_path).with_name("ranking.csv")
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()), extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)

    # Versión para Excel en español: separador ';' y coma decimal (se abre con doble clic)
    def es(v):
        try:
            float(v)
            return str(v).replace(".", ",")
        except (TypeError, ValueError):
            return v
    ruta_xl = Path(csv_path).with_name("ranking_excel.csv")
    with open(ruta_xl, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()), extrasaction="ignore", delimiter=";")
        w.writeheader()
        w.writerows({k: es(v) for k, v in r.items()} for r in filas)
    print(f"Tabla completa: {ruta}\nPara Excel:     {ruta_xl}")


# ---------------------------------------------------------------- fases
def fase_sueltos(b, solo=None, sin_extras=False, rejilla="normal"):
    b.probar([])                                                 # referencia sin filtrar
    for nombre, info in FILTROS.items():
        if (solo and nombre not in solo) or (sin_extras and info.get("extra")):
            continue
        grid = info["grid"] if rejilla == "normal" else REJILLA_FINA.get(nombre)
        if not grid:
            continue
        print(f"\n[{nombre}]  {info['tipo']}  ({len(grid)} variantes)")
        for params in grid:
            b.probar([(nombre, params)])


def fase_combinaciones(b, metricas, top=4, max_len=3):
    filas, _ = leer_ranking(b.csv, metricas)
    mejores, vistos = [], set()                                  # el mejor de cada tipo de filtro
    for r in filas:
        if r["n_pasos"] == "1" and r["tipos"] not in vistos:
            vistos.add(r["tipos"])
            mejores.append(parsear_cadena(r["cadena"])[0])
        if len(mejores) == top:
            break
    print("Se combinan los mejores filtros sueltos:")
    for n, p in mejores:
        print("  ", paso_a_texto(n, p))
    combos = [list(c) for L in range(2, max_len + 1) for c in itertools.permutations(mejores, L)]
    print(f"{len(combos)} combinaciones (longitud 2..{max_len}, todos los órdenes)\n")
    for c in combos:
        b.probar(c)


def fase_aplicar(vistas, cadena):
    pasos = parsear_cadena(cadena)
    vs = listar_vistas(vistas)
    destino = Path(vistas).parent / f"vistas__{nombre_archivo(pasos)}"
    destino.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    for i, (z, p) in enumerate(vs.items(), 1):
        tifffile.imwrite(destino / p.name, aplicar_cadena(tifffile.imread(p).astype(np.float32), pasos))
        if i % 10 == 0 or i == len(vs):
            print(f"  {i}/{len(vs)}  ({time.perf_counter() - t0:.0f} s)")
    meta = Path(vistas) / "meta.json"
    if meta.exists():
        d = json.loads(meta.read_text())
        d["filtro"] = cadena
        (destino / "meta.json").write_text(json.dumps(d, indent=2))
    print(f"Vistas filtradas en {destino}")


def metricas_de_config(vistas, metricas):
    if metricas:
        return metricas
    cfg = Path(vistas).parent / "pruebas_filtros" / "config.json"
    return json.loads(cfg.read_text()).get("metricas", METRICAS_DEF) if cfg.exists() else METRICAS_DEF


# ---------------------------------------------------------------- CLI
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="fase", required=True)

    def comunes(p):
        p.add_argument("--vistas", required=True, help="carpeta con vista_XXX.tif")
        p.add_argument("--corte", type=int, help="índice z de la vista de prueba (def. la central)")
        p.add_argument("--vecino", type=int, default=2, help="distancia a las vistas vecinas (def. 2)")
        p.add_argument("--etiquetas", help="opcional: volumen de etiquetas (.npy/.tif/.mrc)")
        p.add_argument("--referencia", help="opcional: volumen sin ruido (.mrc/.npy)")
        p.add_argument("--metricas", help=f"métricas que puntúan, separadas por comas (def. {METRICAS_DEF})")
        p.add_argument("--sin-tif", action="store_true", help="guardar solo PNG")

    s = sub.add_parser("sueltos"); comunes(s)
    s.add_argument("--solo", help="solo estos filtros, separados por comas (p.ej. gauss,nlm)")
    s.add_argument("--sin-extras", action="store_true", help="solo los 9 principales")
    s.add_argument("--rejilla", choices=["normal", "fina"], default="normal",
                   help="normal = ronda 1; fina = REJILLA_FINA de filtros.py (ronda 2)")

    c = sub.add_parser("combinaciones"); comunes(c)
    c.add_argument("--top", type=int, default=4, help="cuántos filtros sueltos combinar (def. 4)")
    c.add_argument("--max-len", type=int, default=3, help="longitud máxima de la cadena (def. 3)")

    r = sub.add_parser("ranking"); r.add_argument("--vistas", required=True)
    r.add_argument("--metricas"); r.add_argument("-n", type=int, default=25)

    a = sub.add_parser("aplicar"); a.add_argument("--vistas", required=True)
    a.add_argument("--cadena", required=True, help='p.ej. "mediana:size=3+nlm:h=0.8"')

    args = ap.parse_args()
    if args.fase == "aplicar":
        fase_aplicar(args.vistas, args.cadena)
    else:
        met = metricas_de_config(args.vistas, args.metricas)
        if args.fase == "ranking":
            mostrar_ranking(Path(args.vistas).parent / "pruebas_filtros" / "resultados.csv", met, args.n)
        else:
            b = Banco(args.vistas, args.corte, args.vecino, args.etiquetas, args.referencia,
                      args.metricas, not args.sin_tif)
            if args.fase == "sueltos":
                fase_sueltos(b, args.solo.split(",") if args.solo else None, args.sin_extras, args.rejilla)
            else:
                fase_combinaciones(b, met, args.top, args.max_len)
            mostrar_ranking(b.csv, met)