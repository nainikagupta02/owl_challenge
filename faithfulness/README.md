# Organisers' faithfulness test, run on our algorithm

`faithfulness_blackbox.ipynb` is the organisers' notebook (KhrystynaFaryna/owl-challenge, copied
2026-11-10). It removes the regions our heatmap marks as most important from the tissue mask,
reruns the whole algorithm, and compares the change in predicted years with removing random regions.

Run on a SLURM cluster: `sbatch slurm/faithfulness.sbatch` (after packaging a model, default
`$OWL/outputs/gc_model_v2`). `prepare.py` makes the notebook's inputs (our unperturbed outputs for
a few slides plus the cohort's predicted years) and a runnable copy, `run_faithfulness.py`, with
three swaps, because ASAP can't be installed without admin rights:

- `wholeslidedata.py` here stands in for the level reads (tifffile on the same TIFFs);
- perturbed masks are written with tifffile in the masks' own layout; the notebook's check still
  re-reads every level and compares it with the expected mask;
- notebook display calls are disabled (the monitor pictures are still saved)

`inference.py` gives the notebook the `get_args_parser()` / `run(args)` interface it calls, running
the same code as the Grand Challenge container.
