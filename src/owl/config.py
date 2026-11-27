# loading of configs and paths
import json
import os
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def load_config(name):
    return load_yaml(CONFIG_DIR / f"{name}.yaml")


def load_paths(path=None):
    if path is None:
        path = Path(os.environ["OWL_PATHS"]) if os.environ.get("OWL_PATHS") else CONFIG_DIR / "paths.yaml"
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Copy configs/paths.example.yaml and edit it."
        )
    return {k: v if isinstance(v, bool) else Path(v) if v else None for k, v in load_yaml(path).items()}


def case_files(paths, case_id):
    wsi = paths["wsi_dir"] / f"{case_id}.tif"
    if not wsi.exists() and (paths["wsi_dir"] / f"{case_id}.svs").exists():
        wsi = paths["wsi_dir"] / f"{case_id}.svs"
    mask = paths["mask_dir"] / f"{case_id}_tissue.tif" if paths.get("mask_dir") else None
    if mask is not None and paths.get("mask_fallback") and not mask.exists():
        mask = None
    return wsi, mask


def slide_ids(paths):
    if paths.get("slide_list"):
        return [s.strip() for s in Path(paths["slide_list"]).read_text().splitlines() if s.strip()]
    from owl.data.labels import load_labels

    return load_labels(paths["labels_csv"]).index.tolist()


def load_tiling(name=None):
    return load_config(f"tiling_{name}" if name else "tiling")


def _suffix(tiling):
    return f"_{tiling}" if tiling else ""


def tiles_dir(paths, tiling=None):
    return paths["work_dir"] / f"tiles{_suffix(tiling)}"


def features_dir(paths, encoder, tiling=None):
    return paths["work_dir"] / "features" / f"{encoder}{_suffix(tiling)}"


def save_run_setup(run_dir, encoder, tiling):
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "setup.json", "w") as f:
        json.dump({"encoder": encoder, "tiling": tiling}, f, indent=2)


def run_setup(run_dir, encoder=None, tiling=None):
    f = run_dir / "setup.json"
    if not f.exists():
        return encoder or "virchow2", tiling
    with open(f) as fh:
        saved = json.load(fh)
    for key, given in (("encoder", encoder), ("tiling", tiling)):
        if given is not None and given != saved[key]:
            raise SystemExit(f"{run_dir.name} was trained with {key}={saved[key]!r}, not {given!r}")
    return saved["encoder"], saved["tiling"]
