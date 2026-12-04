<div align="center">
  <img src="./figures/fig1_architecture.svg" width="95%" alt="ChemFlow architecture" />
</div>

# ChemFlow

Pocket-conditioned 3D molecular generation with chemical priors and **Building-block-based regeneration**.

ChemFlow combines predicted ligand pharmacophores, learnable chemical compatibility and pocket geometry in a flow-matching model. Its regeneration branch replaces local structures with inventory building blocks and generates the remaining region around fixed cores.

## Environment

### Model environment

```bash
conda env create -f chemflow_env.yml
conda activate chemflow
```

The model environment export is provided in [`configs/model_environment.yml`](./configs/model_environment.yml), including Python 3.10.13 and PyTorch 2.5.1 with CUDA 12.1. The root YAML provides a minimal installation; use the exported versions and matching CUDA wheels when reproducing the original environment.

### Scoring environment

```bash
conda env create -n vina_env -f configs/scoring_environment.yml
conda activate vina_env
```

Docking requires Open Babel and AutoDock Vina. Glide SP requires a licensed Schrödinger installation. RAscore uses the separate dependencies in [`configs/rascore_requirements.txt`](./configs/rascore_requirements.txt).

The commands below use Bash syntax and are run from the repository root. Replace `/path/to/...` with your data locations.

## Data

Training uses CrossDocked and SPINDR protein–ligand data. The dataset splits are included:

- [`dataset/splits/clean_split_v2.pt`](./dataset/splits/clean_split_v2.pt): CrossDocked training, validation and test indices.
- [`dataset/splits/spindr_split.pt`](./dataset/splits/spindr_split.pt): SPINDR training and validation indices.

Provide the corresponding molecular data and processed LMDBs separately. Split indices must match the LMDB record order. For CrossDocked preprocessing, `--data_dir` points to the parent of `crossdocked_pocket10/`, which contains `index.pkl` and the indexed structures.

The generation benchmark uses the following layout. Pocket and reference-ligand filenames share the same identifier.

```text
benchmark/
├── pockets/
│   └── <pocket_id>_pocket.pdb
├── reference_ligands/
│   └── <pocket_id>_ligand.sdf
└── receptors/
    └── <pocket_id>_rec.pdb
```

The receptor directory is used by the energy-evaluation workflow. Data-preparation options are available through:

```bash
python prepare_data.py --help
python prepare_data.py spindr-lmdb --help
python prepare_data.py clean-split --help
```

## Generation

Place the pretrained checkpoint at `checkpoints/final_step_00700000.pt`. Model weights, molecular datasets and the Enamine inventory are not included in the Git repository.

### Pocket-conditioned generation

```bash
conda activate chemflow

python generate_from_pdb.py \
  --ckpt checkpoints/final_step_00700000.pt \
  --benchmark_root /path/to/benchmark \
  --output_dir outputs/generation \
  --device cuda:0 \
  --n_steps 50 \
  --solver heun \
  --pocket_cutoff_A 10.0 \
  --n_atoms_mode gt \
  --reconstruct_mode rdkit \
  --target_valid 100 \
  --druglike_gate \
  --dedup_sampling
```

This example uses reference-ligand atom counts (`--n_atoms_mode gt`) and enables drug-likeness filtering. It illustrates the generation interface; sampling limits and filter settings can be selected through `--help`. Generated structures and summary files are saved under `--output_dir`.

### Building-block-based regeneration

The regeneration workflow supports single-block and double-block replacement. Double-block regeneration has four stages: `index`, `prepare`, `run` and `report`.

Build the inventory index:

```bash
python regenerate.py double index \
  --enamine_sdf /path/to/Enamine_Building_Blocks.sdf \
  --index_dir outputs/building_block_index
```

Prepare the double-block jobs:

```bash
python regenerate.py double prepare \
  --source_run /path/to/source_generation \
  --benchmark_root /path/to/benchmark \
  --index_dir outputs/building_block_index \
  --criteria_from /path/to/replacement_spec.json \
  --work_dir outputs/double_block \
  --min_similarity 0.6
```

This preparation entry requires a compatible replacement specification containing `gate_plan` and `replacement.criteria`. Its source run must have both drug-likeness and quality filtering disabled; use a separate source-generation run from the filtered example above. Indexes and preparation manifests must match the current source revision.

Run regeneration and summarize the products:

```bash
python regenerate.py double run \
  --work_dir outputs/double_block \
  --ckpt checkpoints/final_step_00700000.pt \
  --gpus 0

python regenerate.py double report --work_dir outputs/double_block
```

Single-block regeneration reuses the source inputs and inventory index from a completed double-block preparation:

```bash
python regenerate.py single prepare \
  --baseline-work outputs/double_block \
  --work-dir outputs/single_block

python regenerate.py single run \
  --work-dir outputs/single_block \
  --ckpt checkpoints/final_step_00700000.pt \
  --gpu 0

python regenerate.py single report --work-dir outputs/single_block
```

## Evaluation

### Energy scores

Set the scoring paths before running the standalone energy evaluator:

```bash
conda activate vina_env

export SCHRODINGER=/path/to/schrodinger
export POCKETS_DIR=/path/to/benchmark/pockets
export RECEPTORS_DIR=/path/to/benchmark/receptors

python evaluation/evaluate_molecules.py \
  --model_dir /path/to/generated_molecules \
  --outdir outputs/energy_scores
```

Set `VINA_BIN` in `evaluation/evaluate_molecules.py` to the local Vina executable. The evaluator provides Vina, Glide SP and strain-energy calculations; use `--help` for available options. Paired standardized SE preprocessing is a separate workflow.

### Drug-likeness

```bash
python evaluation/score_druglikeness.py \
  --benchmark_dir /path/to/generated_molecules \
  --output_dir outputs/druglikeness
```

For paired source–product evaluation, the root dispatcher provides Vina, SA, BRSA and RAscore workflows:

```bash
python evaluate_molecules.py --help
python evaluate_molecules.py vina-single --help
python evaluate_molecules.py vina-double --help
python evaluate_molecules.py sa-paired --help
python evaluate_molecules.py brsa-paired --help
python evaluate_molecules.py rascore-paired --help
```

These paired workflows use the corresponding exported datasets and source–product identity mappings.

## Training

An example command for training with CrossDocked and SPINDR is:

```bash
conda activate chemflow

python train_chemflow.py \
  --data_dir /path/to/crossdocked_data \
  --save_path /path/to/processed_crossdocked \
  --clean_split dataset/splits/clean_split_v2.pt \
  --spindr_lmdb /path/to/spindr.lmdb \
  --spindr_split dataset/splits/spindr_split.pt \
  --output_dir outputs/training \
  --pocket_cutoff_A 10.0
```

`--save_path` specifies the CrossDocked LMDB and name-to-index cache directory. Additional model, optimization and sampling options are listed by `python train_chemflow.py --help` and in [`configs/argument_inventory.json`](./configs/argument_inventory.json).

## Code structure

```text
ChemFlow/
├── configs/          Environment specifications and launch scripts
├── dataset/          Data loading, preprocessing and splits
├── models/           Flow matching, training and sampling
├── building_blocks/  Building-block retrieval and regeneration
├── evaluation/       Docking and molecular evaluation
├── utils/            Molecular processing and runtime utilities
└── figures/          Architecture and evaluation figures
```

Use the root entry points for training, generation and regeneration. They construct the import layout in `.runtime/` from [`configs/source_map.json`](./configs/source_map.json). Standalone evaluation commands are shown above.
