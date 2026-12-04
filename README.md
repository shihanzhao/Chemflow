# ChemFlow

Pocket-conditioned three-dimensional molecular generation with chemical priors
and **Building-block-based regeneration**.

## Repository structure

| Directory | Contents |
|---|---|
| `configs/` | Environment specifications, argument declarations and launch scripts |
| `dataset/` | Dataset loading, LMDB preparation, splits and leakage checks |
| `models/` | Pocket encoder, velocity field, flow matching, training and sampling |
| `building_blocks/` | Building-block retrieval, replacement and fixed-core regeneration |
| `evaluation/` | Docking, molecular properties and paired evaluation |
| `utils/` | Molecular processing and runtime utilities |
| `figures/` | Architecture and evaluation illustrations |

## Environment

Use `configs/model_environment.yml` and `configs/scoring_environment.yml` for
the model and scoring environments. `chemflow_env.yml` provides a minimal dependency
specification; select a PyTorch/CUDA combination compatible with the target machine.
RAscore uses the separate `configs/rascore_requirements.txt` environment.
Open Babel, Vina and Schrödinger are required by their respective scoring workflows.

## Entry points

```bash
python train_chemflow.py --help
python generate_from_pdb.py --help
python prepare_data.py --help
python regenerate.py double --help
python regenerate.py single --help
python evaluate_molecules.py --help
python ablate.py --help
```

The launchers forward arguments to the corresponding implementations. Use
`TASK --help` for task-specific options. Install the scientific dependencies
before invoking scripts that import them at startup.

### Training and generation

`train_chemflow.py` runs `optdiffusion.pl_train_flow_v2`.
`generate_from_pdb.py` runs `optdiffusion.run_benchmark`, including molecular
reconstruction and filtering. Provide the benchmark directory through
`--benchmark_root`, configure pocket/ligand filenames, and select `--n_atoms_mode`.
Modes using reference ligand information require the corresponding ligand files.

`configs/argument_inventory.json` lists source-defined command-line options.
Update the server-specific paths in launch scripts or pass explicit paths for
the target system.

### Building-block-based regeneration

Double-block regeneration provides `index`, `prepare`, `run` and `report` stages.
Single-block regeneration provides `prepare`, `run` and `report` stages and uses
a compatible double-block preparation manifest and stock index.
Specify checkpoint, input, output and GPU arguments explicitly, including
`--ckpt` and `--gpu` for single-block sampling.

### Evaluation

The root `evaluate_molecules.py` dispatches paired evaluation tasks including
`vina-single`, `vina-double`, `sa-paired`, `brsa-paired`, `rascore-paired` and
`druglikeness`. Paired workflows validate the identities and counts of their
specified datasets. Supply `--single-dir`, `--double-dir` and `--out-dir` as applicable.
For paired SA, set `--scorer-script` to the absolute path of
`evaluation/score_druglikeness.py`.

Standalone scoring:

```bash
python evaluation/evaluate_molecules.py --help
python evaluation/evaluate_molecules.py --model_dir /absolute/path/to/generated_molecules
python evaluation/score_druglikeness.py --help
```

Configure `SCHRODINGER`, `POCKETS_DIR`, `RECEPTORS_DIR` and `VINA_BIN` for the target
system. `se-native` and `relax-native` expose the individual strain-energy and
relaxation utilities. The paired standardized SE workflow and final Glide
aggregation workflow are separate from these utilities.

`structure-audit`, `region-audit` and `druglike-audit` analyze existing products
and require their corresponding inputs and scoring results.

## Model and data

- Model checkpoint: `checkpoints/final_step_00700000.pt` (step 700000, model and EMA).
  SHA-256: `e29a9f99119fb312342bed614b8fd24c0719367635fbf8c09e2928a03a7cb165`.
  Obtain the weights separately; they are excluded from ordinary Git tracking.
- CrossDocked split: `dataset/splits/clean_split_v2.pt`.
- SPINDR split: `dataset/splits/spindr_split.pt`.
- Provide the corresponding LMDBs, benchmark pocket/reference/receptor structures,
  inventory and regeneration inputs separately.

Split indices must match the LMDB record order. Replace stored server paths with
the corresponding local paths when preparing inputs.

## Execution layout

`configs/source_map.json` maps the classified files to their runtime paths and
SHA-256 hashes. The launchers verify these hashes and create an ignored `.runtime/`
directory for imports and subprocess execution. Use the root launchers for these
workflows; standalone scoring commands are listed above.

Source hashes are revision-specific. Historical experiment manifests require the
original source revision; comment edits also change byte-level hashes.
Third-party source, weights and license notices remain in `evaluation/vendor/`.
