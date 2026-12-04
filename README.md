# ChemFlow

Pocket-conditioned three-dimensional molecular generation with chemical priors
and **Building-block-based regeneration**.

The model and generation code are based on the supplied server-code download.
User-supplied checkpoints, split files and scoring scripts supplement that snapshot.
Scientific source files are copied byte-for-byte. The final checkpoint matches the
SHA-256 recorded in the historical double-block run plan; the 24 source hashes in
its preparation manifest also match the downloaded files. This is not a live-server audit.

## Repository structure

| Directory | Contents |
|---|---|
| `configs/` | Original requirements/launch records, extracted argument declarations, source mapping |
| `dataset/` | Dataset loading, LMDB preparation, data splitting and leakage checks |
| `models/` | Pocket encoder, velocity field, flow matching, training and main sampling |
| `building_blocks/` | Inventory retrieval, replacement, fixed-core sampling and single/double-block orchestration |
| `evaluation/` | Paired Vina, SA, BRSA, RAscore, molecular properties and structural audits |
| `utils/` | Molecular processing and compatibility launcher |
| `figures/` | Existing SVGs from the download; publication plotting code is not included in this download |

## Environment

`chemflow_env.yml` is a dependency draft, not a verified historical environment.
The downloaded `requirements.txt` is preserved at `configs/server_requirements.txt`.
It specifies broad lower bounds rather than a training-environment lock.
Install the appropriate PyTorch/CUDA combination for the target machine.
Use the dedicated `configs/rascore_requirements.txt` for the frozen RAscore scorer;
its adapter verifies exact package versions. Open Babel and Vina must be available
for the corresponding workflows. No packages or external programs are installed
automatically by the repository launchers.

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

Each launcher forwards arguments to the original implementation. For a selected
task, use `TASK --help` to inspect its exact flags and required inputs. Scientific
dependencies must be installed even for help in scripts that import them eagerly.

### Training and main generation

`train_chemflow.py` delegates to `optdiffusion.pl_train_flow_v2`.
`generate_from_pdb.py` delegates to `optdiffusion.run_benchmark`, including its
molecular reconstruction and quality/drug-likeness options. It expects the original
benchmark-directory interface, not a newly implemented single-PDB API. Consult
`--benchmark_root`, pocket/ligand naming flags and `--n_atoms_mode` in its help.
When the chosen mode uses reference ligand information, provide that information.
`pl_sample_flow_v2.py` is retained as a required dependency, not the main generator.

The source-defined argparse settings in `configs/argument_inventory.json` are
documentation, not executable configurations or proof of the paper's training
parameters. Original launch scripts in `configs/server_launchers/` contain historical
paths; consult them as records and explicitly supply paths on the target machine.

### Building-block-based regeneration

The double-block entry preserves `20261002_multianchor_full.py` with its
`index`, `prepare`, `run` and `report` stages. The single-block entry preserves
`20261030_singleblock.py` and its `prepare`, `run` and `report` stages.
Single-block preparation consumes a compatible completed double-block preparation
manifest and stock index, as required by the original script. Neither launcher
silently disables frozen-code, source, inventory or identity checks.

Supply explicit checkpoint, input, output and GPU arguments. In particular,
single-block `run` retains a historical default checkpoint path and GPU number;
override `--ckpt` and `--gpu` for the target machine. Later expanded-reaction and
coverage experiments are not mixed into these default paper-oriented workflows.

### Evaluation

The root `evaluate_molecules.py` is a dispatcher for paired analyses. The original
user-supplied energy scorer is `evaluation/evaluate_molecules.py`; these are different
entry points. Run the original scorer directly as documented below. Dispatcher tasks include `vina-single`, `vina-double`,
`sa-paired`, `brsa-paired`, `rascore-paired` and `druglikeness`.
The frozen paired scorers target the original full datasets and verify their
counts and identities; they are not general-purpose arbitrary-size SDF scorers.

For paired SA, explicitly pass `--scorer-script` pointing to the absolute path of
`evaluation/score_druglikeness.py`. For all paired scorers, specify the actual
`--single-dir`, `--double-dir` and `--out-dir` instead of relying on historical
server defaults. The BRSA and RAscore vendor source, weights and provenance checks
are preserved. Existing upstream license files are part of their frozen payloads;
no new root-level LICENSE, NOTICE or CITATION file is added.

`se-native` and `relax-native` expose the available native SE/relaxation utilities.
They have NOT been established as the complete standard-preprocessing SE workflow
used for the reported single/double-block comparison. The exact paired SE driver
and the final Glide comparison workflow must be supplied separately.

`structure-audit`, `region-audit` and `druglike-audit` are post-generation analyses,
not changes to online generation. They retain their original input requirements,
including existing scoring/search results where required. The final selected-set
and significance plotting scripts were not present in this download.

## Source integrity and execution layout

`configs/source_map.json` maps every copied source/resource to its original relative
path and SHA-256. `utils/runtime.py` verifies these hashes and builds a local,
ignored `.runtime/` copy with the original directory layout before running an
entry point. This preserves dynamic imports, subprocess paths and frozen hash keys
while allowing the visible repository to be grouped by function. The cache uses
ordinary files, not platform-specific symlinks. It does not contact a server.

Use the root launchers for the classified legacy pipeline files. The standalone
energy and drug-likeness scoring commands below are explicit exceptions.
Changing a copied source requires a reviewed update to the source map. Updating
the map does not make old experiment manifests compatible with changed code.

## Supplied checkpoint, splits and standalone scoring

- `checkpoints/final_step_00700000.pt`: step 700000 final model/EMA checkpoint.
  SHA-256: `e29a9f99119fb312342bed614b8fd24c0719367635fbf8c09e2928a03a7cb165`.
  Weights remain excluded from ordinary Git tracking and need a separate download.
- `dataset/splits/clean_split_v2.pt`: 157900 training, 1185 validation and 8372 test
  indices; pocket lists contain 2246, 30 and 93 entries respectively.
- `dataset/splits/spindr_split.pt`: 34569 training and 68 validation indices,
  with a system-ID-to-key mapping. Its stored LMDB path is a historical path.
- `evaluation/evaluate_molecules.py`: user-supplied original energy scorer.
- `evaluation/score_druglikeness.py`: user-supplied scorer, byte-identical to the
  earlier server download.

The two split files are explicitly included despite the general `*.pt` ignore rule.
File hashes and import provenance are recorded in `configs/supplied_assets.json`.
The splits contain indices, not molecular structures: they must correspond to the
actual LMDB records/order and associated preprocessing inputs.

```bash
python evaluation/evaluate_molecules.py --help
python evaluation/evaluate_molecules.py --model_dir /absolute/path/to/generated_molecules
python evaluation/score_druglikeness.py --help
```

`evaluation/strain_energy_eval.py` is already present beside the original energy
scorer, as required by its SE import. Set `SCHRODINGER`, `POCKETS_DIR` and
`RECEPTORS_DIR` for the target system. The original scorer retains its historical
`VINA_BIN` location; this still needs installation-specific configuration. Scientific
scripts have not been edited to change their protocols or defaults.

## Remaining materials and validation

- Molecular inputs corresponding to the supplied splits: CrossDocked/SPINDR LMDBs
  (or reproducible preprocessing inputs), name-to-index mapping and benchmark
  pocket/reference-ligand/receptor structures.
- Inventory inputs and frozen source molecules, preparation/index/job databases
  required to replay the historical single/double-block experiments.
- Exact training-environment evidence beyond the broad requirements file.
- The paired standardized SE driver, final Glide identity/aggregation scripts,
  final structural-selection/significance and publication plotting files have been
  found in the local research workspace. They are not missing downloads, but still
  need version/input review and integration into this release directory.

The included SVGs are downloaded-server illustrations and may predate the latest
manuscript. No training, generation, docking or scoring has been rerun during
packaging. Full runtime validation requires the scientific environments and inputs.
