import mrcfile, glob, numpy as np
d = "datasets_publicos/10490/"
with mrcfile.open(d + "sample_1_10490.mrc", permissive=True, header_only=True) as t:
    print("TOMO", t.header.nz, t.header.ny, t.header.nx, "voxel", t.voxel_size, "origin", t.header.origin, "nstart", t.header.nxstart, t.header.nystart, t.header.nzstart)

for f in sorted(glob.glob(d + "annotations/*segmentationmask.mrc"))[:4]:
    with mrcfile.open(f, permissive=True) as m:
        a = np.asarray(m.data)
        print(f.split("/")[-1], a.shape, a.dtype, "voxel", m.voxel_size,
              "origin", m.header.origin, "nstart", m.header.nxstart, m.header.nystart, m.header.nzstart,
              "valores", np.unique(a)[:5], "no-cero", f"{(a>0).mean():.3f}")