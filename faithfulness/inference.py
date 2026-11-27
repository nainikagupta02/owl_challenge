# adapter so the organisers' faithfulness notebook can run our algorithm
import argparse
from pathlib import Path

_PREDICTOR = {}


def get_args_parser():
    p = argparse.ArgumentParser("owl faithfulness adapter")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--wsi-dir", required=True)
    p.add_argument("--mask-dir", required=True)
    p.add_argument("--output-json", required=True, help=".../overall-survival-years.json")
    p.add_argument("--num-workers", type=int, default=8, help="tile-reading processes (speed only)")
    return p


def _single(folder):
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".tif", ".tiff"))
    if len(files) != 1:
        raise RuntimeError(f"expected exactly one TIFF in {folder}, found {[f.name for f in files]}")
    return files[0]


def run(args):
    from owl.inference import Predictor

    key = (args.model_dir, args.num_workers)
    if key not in _PREDICTOR:
        _PREDICTOR.clear()
        _PREDICTOR[key] = Predictor(args.model_dir, num_workers=args.num_workers)
    out_dir = Path(args.output_json).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    result = _PREDICTOR[key].predict_case(_single(args.wsi_dir), _single(args.mask_dir), out_dir)
    print(result)
    return 0
