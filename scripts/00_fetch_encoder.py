# downloads encoder weights for offline use
import argparse

from owl.config import load_config, load_paths
from owl.features.encoders import fetch_encoder, save_encoder

p = argparse.ArgumentParser()
p.add_argument("--encoder", default="virchow2")
args = p.parse_args()

cfg = load_config(f"encoder/{args.encoder}")
out = load_paths()["weights_dir"] / f"{cfg['name']}.pt"
save_encoder(fetch_encoder(cfg).eval(), out)
print(f"saved {out}")
