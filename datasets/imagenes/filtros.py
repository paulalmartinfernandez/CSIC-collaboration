"""
filtros.py
Filtros clásicos de eliminación de ruido para vistas 2D  de tomogramas.

Cada filtro está registrado en FILTROS con:
  - "fn":   la función
  - "grid": lista de parámetros que se prueban en la fase de filtros sueltos
  - "tipo": rama del esquema de clasificación (para la memoria)
"""

import numpy as np
from scipy import ndimage as ndi


# ---------------------------------------------------------------- utilidades
def estimar_sigma(img):
    """Desviación del ruido estimada con la MAD del residuo de alta frecuencia."""
    f = img.astype(np.float32)
    r = f - ndi.gaussian_filter(f, 1)
    return float(1.4826 * np.median(np.abs(r - np.median(r))) * 1.25)


def _a01(img):
    """Lleva a [0,1] y devuelve la función para deshacerlo."""
    f = img.astype(np.float32)
    lo, hi = float(f.min()), float(f.max())
    rng = hi - lo if hi > lo else 1.0
    return (f - lo) / rng, (lambda x: x * rng + lo)


# -------------------------------------------------
def gauss(img, sigma=2.0):
    """Espacial lineal: suavizado gaussiano."""
    return ndi.gaussian_filter(img.astype(np.float32), sigma)


def mediana(img, size=3):
    """Espacial no lineal: mediana no adaptativa."""
    return ndi.median_filter(img.astype(np.float32), size=size)


def bilateral(img, sigma_spatial=2.0, color=1.0):
    """Lineal + no lineal combinado. color = sigma de intensidad en múltiplos del sigma de ruido."""
    from skimage.restoration import denoise_bilateral
    x, back = _a01(img)
    s = estimar_sigma(x)
    out = denoise_bilateral(x, sigma_color=color * s * 2, sigma_spatial=sigma_spatial,
                            win_size=int(2 * np.ceil(2 * sigma_spatial) + 1))
    return back(out).astype(np.float32)


def nlm(img, h=0.8, patch=5, dist=6):
    """Similitud no local (non-local means). h en múltiplos del sigma de ruido."""
    from skimage.restoration import denoise_nl_means
    f = img.astype(np.float32)
    s = estimar_sigma(f)
    return denoise_nl_means(f, h=h * s, sigma=s, patch_size=patch,
                            patch_distance=dist, fast_mode=True).astype(np.float32)


def tv(img, weight=0.1):
    """Basado en norma: variación total (Chambolle)."""
    from skimage.restoration import denoise_tv_chambolle
    x, back = _a01(img)
    return back(denoise_tv_chambolle(x, weight=weight)).astype(np.float32)


def bm3d_f(img, factor=1.0):
    """Similitud no local + transformada (BM3D). factor multiplica el sigma estimado."""
    import bm3d
    f = img.astype(np.float32)
    s = estimar_sigma(f)
    return np.asarray(bm3d.bm3d(f, sigma_psd=factor * s), dtype=np.float32)


def wavelet(img, metodo="BayesShrink", wavelet="db2", modo="soft"):
    """Dominio transformado: umbralizado wavelet."""
    from skimage.restoration import denoise_wavelet
    x, back = _a01(img)
    out = denoise_wavelet(x, method=metodo, mode=modo, wavelet=wavelet, rescale_sigma=True)
    return back(out).astype(np.float32)


def fourier(img, corte=0.25):
    """Dominio transformado: paso bajo en Fourier (gaussiano suave).
    corte = fracción de Nyquist. Resolución equivalente = 2*vóxel/corte (con 6,8 Å: 0,25 -> ~54 Å)."""
    f = img.astype(np.float32)
    ky = np.fft.fftfreq(f.shape[0])[:, None]
    kx = np.fft.rfftfreq(f.shape[1])[None, :]
    k = np.sqrt(kx ** 2 + ky ** 2) / 0.5                     # 1 = Nyquist
    H = np.exp(-0.5 * (k / corte) ** 2)
    return np.fft.irfft2(np.fft.rfft2(f) * H, s=f.shape).astype(np.float32)


def difusion(img, niter=20, kappa=1.0, gamma=0.2, funcion="exp"):
    """Métodos numéricos (EDP): difusión anisotrópica de Perona-Malik.
    kappa en múltiplos del sigma de ruido: gradientes mayores se tratan como borde y no se suavizan.
    gamma: tamaño de paso (<= 0.25 para que sea estable).
    funcion: "exp" (favorece bordes nítidos) o "racional" (favorece regiones grandes)."""
    u = img.astype(np.float32).copy()
    K = kappa * estimar_sigma(u) * 2
    if funcion == "exp":
        c = lambda d: np.exp(-(d / K) ** 2)
    else:
        c = lambda d: 1.0 / (1.0 + (d / K) ** 2)
    for _ in range(int(niter)):
        dN = np.roll(u, -1, 0) - u
        dS = np.roll(u, 1, 0) - u
        dE = np.roll(u, -1, 1) - u
        dW = np.roll(u, 1, 1) - u
        u = u + gamma * (c(dN) * dN + c(dS) * dS + c(dE) * dE + c(dW) * dW)
    return u


# -------------------------------------------------
def dct(img, umbral=3.0, bloque=8):
    """Dominio transformado: umbralizado duro de la DCT por bloques solapados (la base de BM3D)."""
    from scipy.fft import dctn, idctn
    f = img.astype(np.float32)
    s = estimar_sigma(f)
    H, W = f.shape
    paso = bloque // 2
    pad = bloque
    fp = np.pad(f, pad, mode="reflect")
    acc = np.zeros_like(fp)
    w = np.zeros_like(fp)
    for i in range(0, fp.shape[0] - bloque + 1, paso):
        for j in range(0, fp.shape[1] - bloque + 1, paso):
            c = dctn(fp[i:i + bloque, j:j + bloque], norm="ortho")
            dc = c[0, 0]
            c[np.abs(c) < umbral * s] = 0
            c[0, 0] = dc
            acc[i:i + bloque, j:j + bloque] += idctn(c, norm="ortho")
            w[i:i + bloque, j:j + bloque] += 1
    return (acc / np.maximum(w, 1))[pad:pad + H, pad:pad + W].astype(np.float32)


def morfologia(img, modo="apertura_cierre", size=3):
    """Morfológico en escala de grises: apertura, cierre o apertura seguida de cierre."""
    f = img.astype(np.float32)
    if modo in ("apertura", "apertura_cierre"):
        f = ndi.grey_opening(f, size=size)
    if modo in ("cierre", "apertura_cierre"):
        f = ndi.grey_closing(f, size=size)
    return f


def anscombe(img, base="gauss", conteos=20.0, sigma=1.5):
    """Anscombe -> filtro base -> inversa.
    El tomograma no está en conteos reales, así que se reescala para que la media sea `conteos`.
    Es una aproximación: el ruido tras reconstruir ya no es Poisson puro.
    sigma: suavizado del filtro base cuando base="gauss"."""
    f = img.astype(np.float32)
    lo = float(f.min())
    esc = conteos / max(float((f - lo).mean()), 1e-6)
    c = (f - lo) * esc
    a = 2.0 * np.sqrt(c + 3.0 / 8.0)                          # ruido ~ N(0,1)
    if base == "gauss":
        a = ndi.gaussian_filter(a, sigma)
    elif base == "nlm":
        from skimage.restoration import denoise_nl_means
        a = denoise_nl_means(a, h=0.8, sigma=1.0, patch_size=5, patch_distance=6, fast_mode=True)
    elif base == "bm3d":
        import bm3d
        a = np.asarray(bm3d.bm3d(a, sigma_psd=1.0))
    else:
        raise ValueError(base)
    c = np.maximum(a / 2.0, 0) ** 2 - 3.0 / 8.0               # inversa algebraica
    return (c / esc + lo).astype(np.float32)


# ------------------------------------------------- registro
FILTROS = {
    # 9 principales
    "gauss":      {"fn": gauss,     "tipo": "Espacial lineal",
                   "grid": [{"sigma": s} for s in (1, 2, 3)]},
    "mediana":    {"fn": mediana,   "tipo": "Espacial no lineal (mediana)",
                   "grid": [{"size": k} for k in (3, 5, 7)]},
    "bilateral":  {"fn": bilateral, "tipo": "Lineal + no lineal combinado",
                   "grid": [{"sigma_spatial": s, "color": c} for s in (2, 4) for c in (1.0, 2.0)]},
    "nlm":        {"fn": nlm,       "tipo": "Similitud no local",
                   "grid": [{"h": h} for h in (0.6, 0.8, 1.0)]},
    "tv":         {"fn": tv,        "tipo": "Norma (variación total)",
                   "grid": [{"weight": w} for w in (0.05, 0.1, 0.2)]},
    "bm3d":       {"fn": bm3d_f,    "tipo": "Similitud no local + transformada",
                   "grid": [{"factor": f} for f in (0.75, 1.0, 1.5)]},
    "wavelet":    {"fn": wavelet,   "tipo": "Transformada (wavelet)",
                   "grid": [{"metodo": m} for m in ("BayesShrink", "VisuShrink")]},
    "fourier":    {"fn": fourier,   "tipo": "Transformada (Fourier, paso bajo)",
                   "grid": [{"corte": c} for c in (0.15, 0.25, 0.4)]},
    "difusion":   {"fn": difusion,  "tipo": "Métodos numéricos (EDP)",
                   "grid": [{"niter": n, "kappa": k} for n in (10, 30) for k in (0.5, 1.0)]},
    # 3 extra
    "dct":        {"fn": dct,       "tipo": "Transformada (DCT)", "extra": True,
                   "grid": [{"umbral": u} for u in (2.0, 3.0)]},
    "morfologia": {"fn": morfologia, "tipo": "Morfológico", "extra": True,
                   "grid": [{"modo": m} for m in ("apertura", "cierre", "apertura_cierre")]},
    "anscombe":   {"fn": anscombe,  "tipo": "Estabilización de varianza + filtro", "extra": True,
                   "grid": [{"base": b} for b in ("gauss", "nlm", "bm3d")]},
}


# ------------------------------------------------- RONDA 2: rejilla fina
# Valores alrededor de los mejores de la ronda 1 (vista 66 del 10490) y, para los que
# mejoraban al subir el parámetro (bm3d, nlm, mediana, bilateral), valores más altos.
# Se usa con:  python probar_filtros.py sueltos --vistas ... --rejilla fina
def _rejilla(**listas):
    import itertools
    claves = list(listas)
    return [dict(zip(claves, v)) for v in itertools.product(*listas.values())]


REJILLA_FINA = {
    # ganadores ronda 1: afinar alrededor
    "difusion":  _rejilla(niter=[5, 8, 10, 12, 15, 20], kappa=[0.8, 1.0, 1.25, 1.5, 2.0],
                          funcion=["exp", "racional"]),                          # 1º: niter=10, kappa=1.0
    "gauss":     _rejilla(sigma=[1.5, 1.75, 2.25, 2.5]),                          # 2º: sigma=2 (3 peor)
    "fourier":   _rejilla(corte=[0.08, 0.1, 0.12, 0.13, 0.17, 0.2]),              # 3º: corte=0.15
    "tv":        _rejilla(weight=[0.07, 0.08, 0.09, 0.12, 0.15]),                 # 6º: weight=0.1
    "anscombe":  _rejilla(base=["gauss"], sigma=[1.0, 2.0, 2.5, 3.0],
                          conteos=[5.0, 20.0, 100.0]),                            # 8º: base=gauss
    # mejoraban al subir el parámetro: probar valores más altos
    "mediana":   _rejilla(size=[9, 11, 13, 15]),                                  # 7 > 5 > 3
    "bm3d":      _rejilla(factor=[2.0, 2.5, 3.0, 4.0, 5.0]),                      # 1.5 > 1.0 > 0.75
    "nlm":       _rejilla(h=[1.25, 1.5, 2.0, 3.0], patch=[5, 7]),                 # 1.0 > 0.8 > 0.6
    "bilateral": _rejilla(sigma_spatial=[4, 6], color=[3.0, 4.0, 6.0]),           # color 2 > 1
    "wavelet":   _rejilla(metodo=["VisuShrink"], wavelet=["db1", "sym4", "coif1"],
                          modo=["soft", "hard"]),                                  # Visu > Bayes
}


# ------------------------------------------------- cadenas
def paso_a_texto(nombre, params):
    """('nlm', {'h':0.8}) -> 'nlm:h=0.8'"""
    if not params:
        return nombre
    return nombre + ":" + ",".join(f"{k}={v}" for k, v in params.items())


def _valor(v):
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    return v


def parsear_cadena(texto):
    """'mediana:size=3+nlm:h=0.8' -> [('mediana', {'size':3}), ('nlm', {'h':0.8})]"""
    pasos = []
    for trozo in texto.split("+"):
        nombre, _, resto = trozo.partition(":")
        params = {}
        if resto:
            for kv in resto.split(","):
                k, v = kv.split("=")
                params[k] = _valor(v)
        if nombre not in FILTROS:
            raise ValueError(f"Filtro desconocido: {nombre}. Disponibles: {list(FILTROS)}")
        pasos.append((nombre, params))
    return pasos


def aplicar_cadena(img, pasos):
    out = img.astype(np.float32)
    for nombre, params in pasos:
        out = FILTROS[nombre]["fn"](out, **params)
    return out


def nombre_archivo(pasos):
    """Nombre seguro para Windows que refleja filtros, parámetros y orden:
    [('mediana',{'size':3}),('nlm',{'h':0.8})] -> '1-mediana_size3__2-nlm_h0.8'"""
    partes = []
    for i, (n, p) in enumerate(pasos, 1):
        ps = "_".join(f"{k}{v}" for k, v in p.items())
        partes.append(f"{i}-{n}" + (f"_{ps}" if ps else ""))
    return "__".join(partes) if partes else "0-original"