# ver_vista.py
import sys
from pathlib import Path

import napari
import tifffile

# Carpeta de vistas: la que pases como argumento o, si no, la del 10490
carpeta = Path(r"..\..\datasets_publicos\10490\vistas")

primera = sorted(carpeta.glob("vista_*.tif"))[0]
img = tifffile.imread(primera)
print(f"{primera.name}: shape={img.shape}, dtype={img.dtype}, min={img.min():.3g}, max={img.max():.3g}")

viewer = napari.Viewer()
viewer.add_image(img, name=primera.stem)
napari.run()