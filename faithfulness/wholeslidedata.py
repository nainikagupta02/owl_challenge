# stand-in for the wholeslidedata calls the faithfulness notebook makes
import numpy as np
import tifffile


class WholeSlideImage:
    def __init__(self, path, backend=None):
        self.path = str(path)
        with tifffile.TiffFile(self.path) as tif:
            levels = tif.series[0].levels
            self.shapes = [(int(lv.shape[1]), int(lv.shape[0])) for lv in levels]
            page = tif.pages[0]
            x_res = page.tags["XResolution"].value
            unit = page.tags["ResolutionUnit"].value if "ResolutionUnit" in page.tags else 2
            per = {2: 25400.0, 3: 10000.0}.get(int(unit), 10000.0)
            mpp0 = per / (x_res[0] / x_res[1])
        self.spacings = [mpp0 * self.shapes[0][0] / w for w, _ in self.shapes]

    def get_slide(self, spacing):
        level = int(np.argmin([abs(s - spacing) for s in self.spacings]))
        with tifffile.TiffFile(self.path) as tif:
            arr = tif.series[0].levels[level].asarray()
        return arr[..., None] if arr.ndim == 2 else arr
