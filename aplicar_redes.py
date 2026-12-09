"""
Pasa las redes de denoising del proyecto de clase por TODAS las vistas de un tomograma
y guarda un tomograma limpio (.mrc) por red, listo para el notebook de V-JEPA.

    tomograma crudo -> normalización (igual que preparar_datos.py) -> red, vista a vista -> <tomograma>__<red>.mrc

Uso (desde la carpeta del proyecto, con el entorno activado):

    # todas las redes que encuentre en la carpeta de checkpoints
    python aplicar_redes.py datasets_publicos/10490/sample_1_10490.mrc --modelos "C:/Users/paula/Desktop/uni/MASTER/MLLB/DL project"

    # solo algunas, y medir contra el GT (PSNR/SSIM/corr en 8 vistas, como en clase)
    python aplicar_redes.py datasets_publicos/10490/sample_1_10490.mrc --modelos "..." ^
        --redes unet_supervisado rnn_lstm_k3 gru_atencion_k3 --gt datasets_publicos/10490/sample_1_10490_GT.mrc

Las clases de los modelos son copia EXACTA de los notebooks 01, 02 y 03 (si no, los pesos no cargan).
En la U-Net, el número de vistas de entrada (K_Z) y si tiene skips se leen de los propios pesos.
Requiere: numpy, scipy, torch, mrcfile, tifffile
"""
import argparse
import time
from pathlib import Path

import mrcfile
import numpy as np
import csv
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import uniform_filter

# ----------------------------------------------------------------------------- constantes de los notebooks 02/03
K = 3
L = 2 * K + 1
HIDDEN = 32
D_MODEL = 2 * HIDDEN
N_CABEZAS, N_CAPAS = 4, 2
MARGEN_Z = 8


# ============================================================================= modelos (copiados de los notebooks)
def bloque(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
    )


# ---- 01: U-Net pequeña (entrada: 2*K_Z+1 vistas como canales)
class UNetPequena(nn.Module):
    def __init__(self, c_in=1, c=32, skips=True):
        super().__init__()
        self.skips = skips
        s = 1 if skips else 0
        self.enc1 = bloque(c_in, c)
        self.enc2 = bloque(c, 2 * c)
        self.fondo = bloque(2 * c, 4 * c)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, stride=2)
        self.dec2 = bloque(2 * c + s * 2 * c, 2 * c)
        self.up1 = nn.ConvTranspose2d(2 * c, c, 2, stride=2)
        self.dec1 = bloque(c + s * c, c)
        self.salida = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        f = self.fondo(self.pool(e2))
        u2 = self.up2(f)
        d2 = self.dec2(torch.cat([u2, e2], dim=1) if self.skips else u2)
        u1 = self.up1(d2)
        d1 = self.dec1(torch.cat([u1, e1], dim=1) if self.skips else u1)
        return self.salida(d1)


# ---- 02: CNN + RNN a lo largo de z (entrada: (B, 7, 1, H, W))
class RedSecuenciaZ(nn.Module):
    def __init__(self, rnn='lstm', c=32, hidden=HIDDEN):
        super().__init__()
        self.tipo = rnn
        self.enc1, self.pool, self.enc2 = bloque(1, c), nn.MaxPool2d(2), bloque(c, 2 * c)
        if rnn == 'lstm':
            self.rnn = nn.LSTM(2 * c, hidden, batch_first=True, bidirectional=True)
        elif rnn == 'gru':
            self.rnn = nn.GRU(2 * c, hidden, batch_first=True, bidirectional=True)
        else:
            self.rnn = nn.Conv2d(2 * c, 2 * hidden, 1)
        self.up = nn.ConvTranspose2d(2 * hidden, c, 2, stride=2)
        self.dec = bloque(2 * c, c)
        self.salida = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        B, Ls, _, H, W = x.shape
        centro = Ls // 2
        e1 = self.enc1(x.reshape(B * Ls, 1, H, W))
        e2 = self.enc2(self.pool(e1))
        c2, h, w = e2.shape[1:]
        e1, e2 = e1.reshape(B, Ls, -1, H, W), e2.reshape(B, Ls, c2, h, w)
        if self.tipo == 'ninguna':
            r = self.rnn(e2[:, centro])
        else:
            s = e2.permute(0, 3, 4, 1, 2).reshape(B * h * w, Ls, c2)
            out, _ = self.rnn(s)
            r = out[:, centro].reshape(B, h, w, -1).permute(0, 3, 1, 2)
        return self.salida(self.dec(torch.cat([self.up(r), e1[:, centro]], dim=1)))


# ---- 03: atención / self-attention / Transformer a lo largo de z
class Attention(nn.Module):
    def __init__(self, hidden_size, attn_size=32):
        super().__init__()
        self.proj = nn.Linear(hidden_size, attn_size)
        self.score = nn.Linear(attn_size, 1, bias=False)

    def forward(self, h):
        alpha = torch.softmax(self.score(torch.tanh(self.proj(h))).squeeze(-1), dim=1)
        return (alpha.unsqueeze(-1) * h).sum(dim=1), alpha


def scaled_dot_product_attention(Q, K_, V):
    attn = torch.softmax(Q @ K_.transpose(-2, -1) / Q.size(-1) ** 0.5, dim=-1)
    return attn @ V, attn


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.h, self.dh = num_heads, d_model // num_heads
        self.W_Q, self.W_K, self.W_V, self.W_O = (nn.Linear(d_model, d_model, bias=False) for _ in range(4))

    def forward(self, x):
        N, T, _ = x.shape
        dividir = lambda t: t.view(N, T, self.h, self.dh).transpose(1, 2)
        out, attn = scaled_dot_product_attention(dividir(self.W_Q(x)), dividir(self.W_K(x)), dividir(self.W_V(x)))
        return self.W_O(out.transpose(1, 2).reshape(N, T, -1)), attn


class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.attn = MultiHeadSelfAttention(d_model, num_heads)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)

    def forward(self, x):
        a, attn = self.attn(self.ln1(x))
        x = x + a
        x = x + self.ffn(self.ln2(x))
        return x, attn


class RedAtencionZ(nn.Module):
    def __init__(self, modelo, posicional=True, c=32):
        super().__init__()
        self.modelo = modelo
        self.enc1, self.pool, self.enc2 = bloque(1, c), nn.MaxPool2d(2), bloque(c, 2 * c)
        if modelo == 'gru_atencion':
            self.gru = nn.GRU(2 * c, HIDDEN, batch_first=True, bidirectional=True)
            self.attn = Attention(D_MODEL)
        else:
            self.entrada = nn.Linear(2 * c, D_MODEL)
            self.pos = nn.Parameter(torch.zeros(1, L, D_MODEL)) if posicional else None
            if modelo == 'self_attention':
                self.capas = nn.ModuleList([MultiHeadSelfAttention(D_MODEL, 1)])
            else:
                self.capas = nn.ModuleList([TransformerBlock(D_MODEL, N_CABEZAS, 2 * D_MODEL) for _ in range(N_CAPAS)])
                self.ln_final = nn.LayerNorm(D_MODEL)
        self.up = nn.ConvTranspose2d(D_MODEL, c, 2, stride=2)
        self.dec = bloque(2 * c, c)
        self.salida = nn.Conv2d(c, 1, 1)

    def combinar(self, s):
        centro = s.shape[1] // 2
        if self.modelo == 'gru_atencion':
            out, _ = self.gru(s)
            return self.attn(out)
        x = self.entrada(s)
        if self.pos is not None:
            x = x + self.pos
        for capa in self.capas:
            if self.modelo == 'self_attention':
                a, attn = capa(x); x = x + a
            else:
                x, attn = capa(x)
        if self.modelo == 'transformer':
            x = self.ln_final(x)
        return x[:, centro], attn[:, :, centro].mean(dim=1)

    def forward(self, x, devolver_pesos=False):
        B, Ls, _, H, W = x.shape
        centro = Ls // 2
        e1 = self.enc1(x.reshape(B * Ls, 1, H, W))
        e2 = self.enc2(self.pool(e1))
        c2, h, w = e2.shape[1:]
        e1 = e1.reshape(B, Ls, -1, H, W)
        s = e2.reshape(B, Ls, c2, h, w).permute(0, 3, 4, 1, 2).reshape(B * h * w, Ls, c2)
        r, pesos = self.combinar(s)
        r = r.reshape(B, h, w, -1).permute(0, 3, 1, 2)
        out = self.salida(self.dec(torch.cat([self.up(r), e1[:, centro]], dim=1)))
        return (out, pesos.reshape(B, h, w, Ls)) if devolver_pesos else out


# ============================================================================= construir cada red a partir de su checkpoint
def construir(ruta_pt):
    """Devuelve (modelo, k, formato, recurrente) a partir del nombre y los pesos del .pt.
    formato: 'canales' (U-Net: (1, 2k+1, H, W)) o 'secuencia' (02/03: (1, 2k+1, 1, H, W))."""
    nombre = ruta_pt.stem
    sd = torch.load(ruta_pt, map_location='cpu', weights_only=True)

    if nombre.startswith('unet'):
        c_in = sd['enc1.0.weight'].shape[1]                       # 2*K_Z+1 vistas como canales
        c = sd['enc1.0.weight'].shape[0]
        skips = sd['dec1.0.weight'].shape[1] == 2 * c             # con skips, dec1 recibe c (subida) + c (skip)
        modelo, k, formato, rec = UNetPequena(c_in=c_in, c=c, skips=skips), (c_in - 1) // 2, 'canales', False
        detalle = f'U-Net, {c_in} vista(s) de entrada (K_Z={k}), skips={skips}'
    elif nombre.startswith('dense'):
        raise ValueError('la red densa no está incluida (no tiene sentido aplicarla a la vista entera)')
    elif nombre.startswith('rnn_'):
        tipo = nombre.split('_')[1]                               # ninguna / lstm / gru
        modelo, k, formato, rec = RedSecuenciaZ(tipo), K, 'secuencia', tipo != 'ninguna'
        detalle = f'CNN + {tipo.upper() if tipo != "ninguna" else "sin RNN (solo vista central)"}, {L} vistas'
    elif nombre.startswith(('gru_atencion', 'self_attention', 'transformer')):
        tipo = next(t for t in ('gru_atencion', 'self_attention', 'transformer') if nombre.startswith(t))
        posicional = 'sinpos' not in nombre
        modelo, k, formato, rec = RedAtencionZ(tipo, posicional), K, 'secuencia', tipo == 'gru_atencion'
        detalle = f'{tipo}{"" if posicional else " sin codificación posicional"}, {L} vistas'
    else:
        raise ValueError(f'no sé qué arquitectura es "{nombre}"')

    modelo.load_state_dict(sd)                                    # estricto: si no encaja, error claro
    modelo.eval()
    return modelo, k, formato, rec, detalle


# ============================================================================= datos
def leer(ruta):
    ruta = Path(ruta)
    if ruta.is_dir():   # carpeta de vistas de create_views.py: vista_000.tif, vista_001.tif... + meta.json
        ficheros = sorted(ruta.glob('vista_*.tif'))
        if not ficheros:
            raise SystemExit(f'No hay vista_*.tif en {ruta}')
        vol = np.stack([tifffile.imread(f) for f in ficheros]).astype(np.float32)
        voxel = None
        if (ruta / 'meta.json').exists():
            import json
            v = json.loads((ruta / 'meta.json').read_text(encoding='utf-8')).get('voxel_A_xyz')
            voxel = tuple(v) if v else None
        return vol, voxel
    if ruta.suffix.lower() in ('.mrc', '.rec', '.map'):
        with mrcfile.open(ruta, permissive=True) as m:
            return np.asarray(m.data, dtype=np.float32), m.voxel_size.copy()
    return tifffile.imread(ruta).astype(np.float32), None


def normalizar(vol):
    # Igual que preparar_datos.py: recorte p1-p99 (estimado con 1 de cada 4 vistas) + z-score, por tomograma
    p1, p99 = np.percentile(vol[::4], [1, 99])
    vol = np.clip(vol, p1, p99)
    return ((vol - vol.mean()) / vol.std()).astype(np.float32)


def ssim(img, ref, data_range, win=7):
    # Igual que skimage.metrics.structural_similarity con sus opciones por defecto
    # (ventana uniforme 7x7, covarianza muestral, K1=0.01, K2=0.03, se descarta el borde)
    img, ref = img.astype(np.float64), ref.astype(np.float64)
    np_ = win * win
    cov_norm = np_ / (np_ - 1)
    ux, uy = uniform_filter(img, win), uniform_filter(ref, win)
    vx = cov_norm * (uniform_filter(img * img, win) - ux * ux)
    vy = cov_norm * (uniform_filter(ref * ref, win) - uy * uy)
    vxy = cov_norm * (uniform_filter(img * ref, win) - ux * uy)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    s = ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux ** 2 + uy ** 2 + c1) * (vx + vy + c2))
    p = (win - 1) // 2
    return s[p:-p, p:-p].mean()


def ajustar(img, ref):
    A = np.stack([img.ravel(), np.ones(img.size)], axis=1)
    (a, b), *_ = np.linalg.lstsq(A, ref.ravel(), rcond=None)
    return a * img + b


def metricas(img, ref):
    img = ajustar(img, ref)
    rango = ref.max() - ref.min()
    return {'PSNR': 10 * np.log10(rango ** 2 / np.mean((img - ref) ** 2)),
            'SSIM': ssim(img, ref, rango),
            'corr': np.corrcoef(img.ravel(), ref.ravel())[0, 1]}


# ============================================================================= aplicar
@torch.no_grad()
def limpiar_tomograma(modelo, k, formato, vol, device):
    nz, H, W = vol.shape
    # vecinas fuera del tomograma: reflexión en z; y relleno en XY hasta múltiplo de 4 (dos MaxPool)
    vol_p = np.pad(vol, ((k, k), (0, 0), (0, 0)), mode='reflect') if k else vol
    ph, pw = (-H) % 4, (-W) % 4
    out = np.empty_like(vol)
    t0 = time.time()
    for z in range(nz):
        x = torch.from_numpy(np.ascontiguousarray(vol_p[z: z + 2 * k + 1])).to(device)    # (2k+1, H, W)
        x = F.pad(x[None], (0, pw, 0, ph), mode='reflect')[0] if (ph or pw) else x
        x = x[None] if formato == 'canales' else x[None, :, None]
        out[z] = modelo(x)[0, 0, :H, :W].cpu().numpy()
        if z == 0 or (z + 1) % 10 == 0 or z == nz - 1:
            seg = (time.time() - t0) / (z + 1)
            print(f'\r    vista {z + 1}/{nz}  ({seg:.1f} s/vista, quedan ~{seg * (nz - z - 1) / 60:.1f} min)   ', end='')
    print()
    return out


def elegir_device(pedido):
    if pedido != 'auto':
        return torch.device(pedido)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        return torch.device('xpu')
    return torch.device('cpu')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('tomograma', help='.mrc, .tif o carpeta de vistas (data/vistas/sample_X), sin normalizar')
    p.add_argument('--modelos', required=True, help='carpeta con los .pt (los cpc*.pt se ignoran)')
    p.add_argument('--redes', nargs='*', help='nombres de los .pt sin extensión; por defecto, todas')
    p.add_argument('--gt', help='GT limpio del mismo tomograma: calcula PSNR/SSIM/corr en 8 vistas')
    p.add_argument('--salida', help='carpeta de salida (por defecto, la del tomograma)')
    p.add_argument('--device', default='auto', help="auto, cpu, cuda o xpu")
    a = p.parse_args()

    tomo = Path(a.tomograma)
    salida = Path(a.salida) if a.salida else tomo.parent
    salida.mkdir(parents=True, exist_ok=True)
    carpeta = Path(a.modelos)
    pts = sorted(f for f in carpeta.glob('*.pt') if not f.stem.startswith('cpc'))
    if a.redes:
        faltan = [r for r in a.redes if not (carpeta / f'{r}.pt').exists()]
        if faltan:
            raise SystemExit(f'No encuentro {faltan} en {carpeta}. Hay: {[f.stem for f in pts]}')
        pts = [carpeta / f'{r}.pt' for r in a.redes]
    print(f'Redes: {[f.stem for f in pts]}')

    crudo, voxel = leer(tomo)
    vol = normalizar(crudo)
    print(f'Tomograma {tomo.name}: {vol.shape}, vóxel {voxel}')

    gt = normalizar(leer(a.gt)[0]) if a.gt else None
    if gt is not None:
        assert gt.shape == vol.shape, f'el GT {gt.shape} no tiene la forma del tomograma {vol.shape}'
        zs = np.linspace(MARGEN_Z, vol.shape[0] - MARGEN_Z - 1, 8).astype(int)
        filas = [{'red': 'ruidosa', **{k: np.mean([metricas(vol[z], gt[z])[k] for z in zs]) for k in ('PSNR', 'SSIM', 'corr')}}]

    device = elegir_device(a.device)
    for f in pts:
        try:
            modelo, k, formato, recurrente, detalle = construir(f)
        except (ValueError, RuntimeError) as e:
            print(f'\n[{f.stem}] se salta: {e}')
            continue
        dev = torch.device('cpu') if (recurrente and device.type == 'xpu') else device   # la XPU no ejecuta LSTM/GRU
        print(f'\n[{f.stem}] {detalle}  -> {dev}')
        limpio = limpiar_tomograma(modelo.to(dev), k, formato, vol, dev)

        destino = salida / f'{tomo.stem}__{f.stem}.mrc'
        with mrcfile.new(destino, overwrite=True) as m:
            m.set_data(limpio.astype(np.float32))
            if voxel is not None:
                m.voxel_size = voxel
        print(f'    guardado {destino}')

        if gt is not None:
            res = [metricas(limpio[z], gt[z]) for z in zs]
            filas.append({'red': f.stem, **{k: np.mean([r[k] for r in res]) for k in ('PSNR', 'SSIM', 'corr')}})
            print(f'    PSNR {filas[-1]["PSNR"]:.2f}  SSIM {filas[-1]["SSIM"]:.3f}  corr {filas[-1]["corr"]:.3f}')

    if gt is not None:
        filas.sort(key=lambda r: -r['PSNR'])
        ruta_csv = salida / f'{tomo.stem}__metricas_redes.csv'
        with open(ruta_csv, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=['red', 'PSNR', 'SSIM', 'corr'])
            w.writeheader()
            w.writerows({k: (round(float(v), 3) if k != 'red' else v) for k, v in r.items()} for r in filas)
        print(f"\n{'red':34s} {'PSNR':>7s} {'SSIM':>7s} {'corr':>7s}")
        for r in filas:
            print(f"{r['red']:34s} {r['PSNR']:7.2f} {r['SSIM']:7.3f} {r['corr']:7.3f}")
        print(f'\nTabla en {ruta_csv}')


if __name__ == '__main__':
    main()