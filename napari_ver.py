'''Script de visualización de los mejores resultados del filtrado 2D reconstruido en tomogramas'''

import napari, mrcfile
import numpy as np
from pathlib import Path

carpeta = Path(r"C:\Users\paula\Desktop\uni\MASTER\TFM\CSIC-collaboration\datos")
original = carpeta / "20161129_SURFACTANTE_TOMO_09_norm_3DS30_bin2.mrc"
carpeta_filtrados = carpeta / "limpieza_01"
filtrados = sorted(carpeta_filtrados.glob("20161129_SURFACTANTE_TOMO_09_norm_3DS30_bin2*.mrc"))

def cargar(p):
    with mrcfile.mmap(p, permissive=True) as m:
        return np.asarray(m.data, dtype=np.float32)

viewer = napari.Viewer(ndisplay=3)                     # arranca en 3D (botón abajo a la izq. para 2D)

tomo = cargar(original)
lo, hi = np.percentile(tomo[::4, ::4, ::4], (1, 99))
viewer.add_image(tomo, name="original", contrast_limits=(lo, hi),
                 colormap="gray", rendering="attenuated_mip")

for p in filtrados:
    v = cargar(p)
    lo, hi = np.percentile(v[::4, ::4, ::4], (1, 99))
    viewer.add_image(v, name=p.stem.split("__")[1], contrast_limits=(lo, hi),
                     colormap="gray", rendering="attenuated_mip", visible=False)
    print("cargado:", p.name)

napari.run()