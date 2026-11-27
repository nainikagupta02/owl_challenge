# assembles the model directory uploaded to grand challenge
import argparse
import json
import shutil
from pathlib import Path

from owl.config import load_config, load_tiling, run_setup

p = argparse.ArgumentParser()
p.add_argument("--run")
p.add_argument("--encoder", default=None, help="default: the run's (setup.json), else virchow2")
p.add_argument("--tiling", default=None, help="tiling variant, e.g. 1.0 for configs/tiling_1.0.yaml (default: tiling.yaml, 0.5 um/px)")
p.add_argument("--out", type=Path, default=Path("submission/model"))
p.add_argument("--debug", action="store_true")
p.add_argument("--families", type=Path, default=None,
               help="tissue families of the clusters (e.g. configs/concepts/units_v2_tcga_seeds3.json), for the "
                    "report's pattern map and mixed-tissue labels")
p.add_argument("--names", type=Path, default=None,
               help="cluster names file to package instead of the run's concepts/names.json "
                    "(e.g. configs/concepts/names_v2_tcga_seeds3.json)")
p.add_argument("--untrained", action="store_true")
p.add_argument("--model", default="additive_cox", help="model config for --untrained")
args = p.parse_args()

if args.run:
    from owl.config import load_paths

    args.encoder, args.tiling = run_setup(load_paths()["work_dir"] / "runs" / args.run, args.encoder, args.tiling)
args.encoder = args.encoder or "virchow2"
args.out.mkdir(parents=True, exist_ok=True)
tiling, explain = load_tiling(args.tiling), load_config("explain")
print(f"packaging encoder {args.encoder}, tiling at {tiling['target_mpp']} um/px")

if args.debug:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    from helpers import write_debug_bundle

    write_debug_bundle(args.out)
elif args.untrained:
    import numpy as np
    import torch

    from owl.config import load_paths
    from owl.eval.calibration import fit_calibration, save_calibration
    from owl.models.mil import build_model

    paths = load_paths()
    enc_cfg, cfg = load_config(f"encoder/{args.encoder}"), load_config(f"model/{args.model}")
    folds = list(range(cfg["n_folds"]))
    rng = np.random.default_rng(0)
    for k in folds:
        torch.manual_seed(k)
        model = build_model(cfg, enc_cfg["dim"])
        torch.save({"state_dict": model.state_dict(), "cfg": cfg, "in_dim": enc_cfg["dim"]}, args.out / f"fold{k}.pt")
        save_calibration(fit_calibration(rng.normal(size=200), rng.uniform(0.1, 15, 200), rng.random(200) < 0.17),
                         args.out / f"fold{k}_calibration.json")
    shutil.copy(paths["weights_dir"] / f"{enc_cfg['name']}.pt", args.out / "encoder.pt")
    with open(args.out / "bundle.json", "w") as f:
        json.dump({"encoder": enc_cfg, "tiling": tiling, "explain": explain, "folds": folds}, f, indent=2)
    print("UNTRAINED: predictions are meaningless; use only to time inference")
else:
    from owl.config import load_paths

    paths = load_paths()
    run_dir = paths["work_dir"] / "runs" / args.run
    folds = sorted(int(p.stem[4:]) for p in run_dir.glob("fold?.pt"))
    for k in folds:
        shutil.copy(run_dir / f"fold{k}.pt", args.out)
        shutil.copy(run_dir / f"fold{k}_calibration.json", args.out)
    concepts = run_dir / "concepts"
    if (concepts / "centroids.npy").exists():
        shutil.copy(concepts / "centroids.npy", args.out)
        shutil.copy(args.names or concepts / "names.json", args.out / "names.json")
        print(f"cluster names from {args.names or concepts / 'names.json'}")
        if args.families:
            shutil.copy(args.families, args.out / "families.json")
            print(f"tissue families from {args.families}")
        if (concepts / "typicality.json").exists():
            shutil.copy(concepts / "typicality.json", args.out)
            print("typicality percentiles included")
        if (concepts / "pattern_consistency.json").exists():
            shutil.copy(concepts / "pattern_consistency.json", args.out)
            print("pattern consistency and cross-validated C-index included")
    else:
        print("no concepts/ in run; report will skip the concept pages' breakdown")
    enc_cfg = load_config(f"encoder/{args.encoder}")
    shutil.copy(paths["weights_dir"] / f"{enc_cfg['name']}.pt", args.out / "encoder.pt")
    with open(args.out / "bundle.json", "w") as f:
        json.dump({"encoder": enc_cfg, "tiling": tiling, "explain": explain, "folds": folds,
                   "run": args.run, "packaged": __import__("datetime").date.today().isoformat(),
                   "names_file": str(args.names.name) if args.names else "concepts/names.json",
                   "groups_file": str(args.families.name) if args.families else None}, f, indent=2)

print(f"model directory ready at {args.out}; run submission/do_test_run.sh next")
