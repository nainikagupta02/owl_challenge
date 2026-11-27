# tile scores to a slide-aligned heatmap
import numpy as np
from scipy import ndimage


def tile_map(scores, coords, tile_size_level0, dimensions):
    w, h = dimensions
    grid = np.full((int(np.ceil(h / tile_size_level0)), int(np.ceil(w / tile_size_level0))),
                   np.nan, dtype=np.float32)
    grid[coords[:, 1] // tile_size_level0, coords[:, 0] // tile_size_level0] = scores
    return grid


def fill_skipped(grid, all_coords, tile_size_level0):
    known = np.isfinite(grid)
    if not known.any() or len(all_coords) == 0:
        return grid
    tissue = np.zeros(grid.shape, dtype=bool)
    tissue[all_coords[:, 1] // tile_size_level0, all_coords[:, 0] // tile_size_level0] = True
    gap = tissue & ~known
    if not gap.any():
        return grid
    _, (iy, ix) = ndimage.distance_transform_edt(~known, return_indices=True)
    out = grid.copy()
    out[gap] = grid[iy[gap], ix[gap]]
    return out


def encode_uint8(grid):
    out = np.zeros(grid.shape, dtype=np.uint8)
    tissue = np.isfinite(grid)
    if tissue.any():
        m = np.abs(grid[tissue]).max() or 1.0
        out[tissue] = np.clip(np.round(128 + 127 * grid[tissue] / m), 1, 255)
    return out


def mask_grid_map(grid_u8, tile_size_level0, slide_dims, mask_hw, mask=None):
    w, h = slide_dims
    mh, mw = mask_hw
    rows = np.minimum(((np.arange(mh) + 0.5) * (h / mh) // tile_size_level0).astype(np.int64), grid_u8.shape[0] - 1)
    cols = np.minimum(((np.arange(mw) + 0.5) * (w / mw) // tile_size_level0).astype(np.int64), grid_u8.shape[1] - 1)
    out = grid_u8[np.ix_(rows, cols)]
    if mask is not None:
        out[np.asarray(mask)[:mh, :mw] == 0] = 0
    return out


def write_pyramid_tiff(path, array, mpp, min_size=256):
    import tifffile

    levels = [array]
    while min(levels[-1].shape) // 2 >= min_size:
        levels.append(levels[-1][::2, ::2])
    px_per_cm = 1e4 / mpp
    try:
        import imagecodecs

        imagecodecs.lzw_encode(b"\x00")
        compression = "lzw"
    except Exception:
        compression = "zlib"

    def write(tif, data, r, **kw):
        tile = (512, 512) if min(data.shape) >= 512 else None
        try:
            tif.write(data, resolution=(r, r), resolutionunit="CENTIMETER", tile=tile, compression=compression,
                      photometric="minisblack", **kw)
        except TypeError:
            tif.write(data, resolution=(r, r, "CENTIMETER"), tile=tile, compression=compression,
                      photometric="minisblack", **kw)

    with tifffile.TiffWriter(path, bigtiff=array.size > 2**31) as tif:
        write(tif, levels[0], px_per_cm)
        for k, level in enumerate(levels[1:], start=1):
            write(tif, level, px_per_cm / 2**k, subfiletype=1)


def output_spacing_mm(tile_size_level0, wsi_mpp):
    return tile_size_level0 * wsi_mpp / 1000.0
