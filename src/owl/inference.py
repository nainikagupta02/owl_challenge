# inference for one case: inputs to the four outputs
import json
import time
from pathlib import Path

import numpy as np
import torch

from owl import constants as C
from owl.data.wsi import WSI
from owl.eval.calibration import class_from_years, cohort_percentile, predict_years, survival, year_cutoffs
from owl.explain.attribution import attribute
from owl.explain.concepts import assign_with_purity, load_names, slide_breakdown
from owl.explain.heatmap import encode_uint8, fill_skipped, mask_grid_map, tile_map, write_pyramid_tiff
from owl.explain.report import build_report
from owl.features.encoders import load_encoder
from owl.features.budget import extract_within_deadline
from owl.models.mil import build_model


class Predictor:
    def __init__(self, model_dir, device=None, num_workers=0, budget_min=45.0, reserve_min=3.0):
        self.budget_s, self.reserve_s = budget_min * 60, reserve_min * 60
        model_dir = Path(model_dir)
        self.num_workers = num_workers
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with open(model_dir / "bundle.json") as f:
            self.bundle = json.load(f)
        enc_path = model_dir / "encoder.pt"
        self.encoder = load_encoder(self.bundle["encoder"], enc_path if enc_path.exists() else None,
                                    self.device)
        self.models, self.calibrations = [], []
        for k in self.bundle["folds"]:
            ckpt = torch.load(model_dir / f"fold{k}.pt", map_location="cpu", weights_only=False)
            m = build_model(ckpt["cfg"], ckpt["in_dim"])
            m.load_state_dict(ckpt["state_dict"])
            self.models.append(m.eval().to(self.device))
            with open(model_dir / f"fold{k}_calibration.json") as f:
                self.calibrations.append(json.load(f))
        self.centroids, self.names = None, {}
        if (model_dir / "centroids.npy").exists():
            self.centroids = np.load(model_dir / "centroids.npy")
            self.names = load_names(model_dir / "names.json")
        self.typicality, self.families = {}, {}
        if (model_dir / "typicality.json").exists():
            with open(model_dir / "typicality.json") as f:
                self.typicality = json.load(f)
        if (model_dir / "families.json").exists():
            with open(model_dir / "families.json") as f:
                self.families = json.load(f).get("families", {})
        self.consistency = {}
        if (model_dir / "pattern_consistency.json").exists():
            with open(model_dir / "pattern_consistency.json") as f:
                self.consistency = json.load(f)

    def predict_case(self, wsi_path, mask_path, output_dir):
        start = time.monotonic()
        output_dir = Path(output_dir)
        tiling = self.bundle["tiling"]
        wsi = WSI(wsi_path, tiling["fallback_mpp"], tiling.get("reader", "tiffslide"))
        res = extract_within_deadline(wsi, mask_path, self.encoder, self.bundle["encoder"], tiling,
                                      self.device, self.num_workers,
                                      deadline=start + self.budget_s - self.reserve_s)
        x = torch.from_numpy(res["features"]).float().to(self.device)
        n_all = len(x)

        k_ids = k2 = purity = None
        keep_idx = np.arange(n_all)
        if self.centroids is not None and n_all:
            k_ids, k2, purity = assign_with_purity(res["features"], self.centroids)
            art = [int(c) for c, v in self.names.items() if v.get("artefact")]
            kept = np.flatnonzero(~np.isin(k_ids, art))
            if len(kept):
                keep_idx = kept
        x = x[torch.from_numpy(keep_idx).to(self.device)] if len(keep_idx) < n_all else x

        method = self.bundle["explain"]["method"]
        risks, years, scores = [], [], []
        for m, cal in zip(self.models, self.calibrations):
            if len(x):
                with torch.no_grad():
                    r = m(x)[0].item()
                scores.append(attribute(m, x, method, centre=float(np.median(cal["train_risks"]))))
            else:
                r = float(np.mean(cal["risk_tertiles"]))
                scores.append(np.zeros(0, dtype=np.float32))
            risks.append(r)
            years.append(predict_years(r, cal))
        mean_years = float(np.mean(years))
        scores = np.mean(scores, axis=0)
        cutoffs = np.mean([year_cutoffs(cal) for cal in self.calibrations], axis=0)
        cls = class_from_years(mean_years, cutoffs)
        percentile = float(np.mean([cohort_percentile(r, cal) for r, cal in zip(risks, self.calibrations)]))
        cal0 = self.calibrations[0]
        t = np.linspace(0.0, 15.0, 61)
        curve = {"t": t,
                 "slide": np.mean([survival(r, cal, t) for r, cal in zip(risks, self.calibrations)], axis=0),
                 "cohort": np.percentile(survival(np.asarray(cal0["train_risks"]), cal0, t), [10, 50, 90], axis=0),
                 "rfs": {y: float(np.mean([survival(r, cal, [y])[0] for r, cal in zip(risks, self.calibrations)]))
                         for y in (5, 10)}}

        extras = {"fold_classes": [class_from_years(y, year_cutoffs(cal)) for y, cal in zip(years, self.calibrations)],
                  "fold_rfs5": [float(survival(r, cal, [5])[0]) for r, cal in zip(risks, self.calibrations)],
                  "fold_rfs10": [float(survival(r, cal, [10])[0]) for r, cal in zip(risks, self.calibrations)],
                  "year_cutoffs": [float(c) for c in cutoffs],
                  "run": self.bundle.get("run"), "packaged": self.bundle.get("packaged"),
                  "names_file": self.bundle.get("names_file"), "groups_file": self.bundle.get("groups_file")}
        if len(x) >= 20:
            n_drop = max(1, int(np.ceil(0.05 * len(x))))
            order = np.argsort(scores)
            for key, idx in (("rfs5_without_up", order[::-1][:n_drop]), ("rfs5_without_down", order[:n_drop])):
                idx = idx[scores[idx] > 0] if key.endswith("up") else idx[scores[idx] < 0]
                if not len(idx):
                    continue
                keep = torch.from_numpy(np.setdiff1d(np.arange(len(x)), idx)).to(self.device)
                with torch.no_grad():
                    r_wo = [m(x[keep])[0].item() for m in self.models]
                extras[key] = float(np.mean([survival(r, cal, [5])[0] for r, cal in zip(r_wo, self.calibrations)]))

        extras["n_scored"], extras["n_artefact"] = int(len(keep_idx)), int(n_all - len(keep_idx))
        extras["cv"] = self.consistency.get("cv")
        extras["pattern_consistency"] = self.consistency.get("clusters", {})
        full = np.zeros(n_all, dtype=np.float32)
        if len(scores):
            full[keep_idx] = scores
        scores = full

        concept = None
        if k_ids is not None:
            _, contrib = slide_breakdown(k_ids, scores, len(self.centroids))
            concept = {"assign": k_ids, "second": k2, "purity": purity, "contrib": contrib, "names": self.names,
                       "typicality": self.typicality, "families": self.families}

        attrs = res["attrs"]
        grid = tile_map(scores, res["coords"], attrs["tile_size_level0"], attrs["wsi_dimensions"])
        grid = fill_skipped(grid, res["all_coords"], attrs["tile_size_level0"])

        _write_json(output_dir / C.YEARS_JSON, mean_years)
        _write_json(output_dir / C.RISK_CLASS_JSON, cls)
        _write_heatmap(output_dir / C.HEATMAP_DIR, encode_uint8(grid), attrs, mask_path)
        thumb, _ = wsi.thumbnail(1024)
        build_report(output_dir / C.REPORT_PDF, wsi=wsi, thumb=thumb, grid=grid, scores=scores,
                     coords=res["coords"], section_ids=res["section_ids"], attrs=attrs,
                     years=mean_years, risk_cls=cls, percentile=percentile,
                     curve=curve, encoder_name=self.bundle["encoder"]["name"],
                     tau=cal0["tau"], concept=concept, centred=method == "contribution_centred", extras=extras, k=self.bundle["explain"]["top_k_tiles"] // 2)
        return {"years": mean_years, "risk_class": cls, "risks": risks,
                "n_tiles_encoded": attrs["n_tiles_encoded"], "n_tiles_total": attrs["n_tiles_total"]}


def resolve_inputs(input_dir):
    input_dir = Path(input_dir)
    with open(input_dir / "inputs.json") as f:
        sockets = json.load(f)
    paths = {}
    for s in sockets:
        folder = input_dir / s["socket"]["relative_path"]
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".tif", ".tiff", ".mha"))
        paths[s["socket"]["slug"]] = files[0] if files else None
    return paths


def run(predictor, input_dir=C.INPUT_PATH, output_dir=C.OUTPUT_PATH):
    paths = resolve_inputs(input_dir)
    return predictor.predict_case(paths[C.WSI_SLUG], paths.get(C.MASK_SLUG), output_dir)


def _write_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(content, f, indent=4)


def _write_heatmap(folder, grid_u8, attrs, mask_path):
    folder.mkdir(parents=True, exist_ok=True)
    w, h = attrs["wsi_dimensions"]
    mask = None
    if mask_path is not None and str(mask_path).lower().endswith((".tif", ".tiff")):
        import tifffile

        with tifffile.TiffFile(str(mask_path)) as tif:
            mask = tif.series[0].levels[0].asarray()
        mask = mask[..., 0] if mask.ndim == 3 else mask
        mask_hw = mask.shape[:2]
    else:
        mask_hw = (max(1, int(np.ceil(h / 16))), max(1, int(np.ceil(w / 16))))
    out = mask_grid_map(grid_u8, attrs["tile_size_level0"], (w, h), mask_hw, mask)
    write_pyramid_tiff(folder / "output.tif", out, attrs["wsi_mpp"] * w / mask_hw[1])
