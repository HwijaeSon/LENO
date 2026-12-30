# LENO

Minimal reproduction code for the main experiments in **A Lower-envelope
Eikonal Neural Operator**, by Hwijae Son, Sung Woong Cho, and Jooyoung Hahn.

Each experiment directory contains data generation, model, training, and
evaluation entrypoints. The common implementation is shared to keep the code
small and consistent.

```text
E1/                 Fixed smooth speed: original and normalized quartic
  generate_data.py  Three-point or sampled-curve sources
  model.py
  train.py
  evaluate.py
  configs/          Four training configurations
E2/                 Sample-dependent piecewise speed
  ...               Two configurations: points and curves
E3/                 OpenFWI CurveVel-A + Style-A, one surface point source
  ...               One configuration
common/             Dataset helpers, CNN/DeepONet/FNO model, Godunov loss, trainer
tests/              Small CPU checks of the numerical implementation
```

The repository covers the seven main accuracy settings. Auxiliary ablation,
runtime, error-distribution, resolution-transfer, and theorem-validation studies
are outside this package.

## Installation

Use Python 3.12 and a CUDA-compatible PyTorch installation for full training.
The main model has approximately 134 million real parameters. The recorded
numerical-library versions are in `requirements.txt`.

```bash
git clone https://github.com/HwijaeSon/LENO.git
cd LENO
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Run the commands below from the repository root. Datasets, checkpoints, and
generated figures are local outputs and are not included in Git.

## E1: fixed smooth speeds

The original field is `F = 2*x1**2 + 1`. The additional normalized quartic is
`F = 1 + (2*x1**2 + 4*x2**4)/6`, with values in `[1, 2]`.
Both use a `100 x 100` grid on `[-1,1]^2`.

```bash
python E1/generate_data.py --geometry points --field original --output data/E1_points.npz
python E1/generate_data.py --geometry curves --field original --output data/E1_curves.npz
python E1/generate_data.py --geometry points --field quartic --output data/E1_quartic_points.npz
python E1/generate_data.py --geometry curves --field quartic --output data/E1_quartic_curves.npz

python E1/train.py --config E1/configs/points.json --device cuda:0 --microbatch 4
python E1/train.py --config E1/configs/curves.json --device cuda:0 --microbatch 4
python E1/train.py --config E1/configs/quartic_points.json --device cuda:0 --microbatch 4
python E1/train.py --config E1/configs/quartic_curves.json --device cuda:0 --microbatch 4
```

## E2: piecewise speeds

The interface is `x2=0`. Each configuration independently draws the lower speed
from `[1,1.5]` and the upper speed from `[0.5,1]`. Point sources lie in `x2>0`.
Curve sources use the same geometry generator as E1.

```bash
python E2/generate_data.py --geometry points --output data/E2_points.npz
python E2/generate_data.py --geometry curves --output data/E2_curves.npz
python E2/train.py --config E2/configs/points.json --device cuda:0 --microbatch 4
python E2/train.py --config E2/configs/curves.json --device cuda:0 --microbatch 4
```

## E3: OpenFWI media

Obtain the **velocity-model arrays** for CurveVel-A and Style-A from the
[official OpenFWI dataset page](https://openfwi-lanl.github.io/docs/data.html).
The seismic waveform arrays are not needed. OpenFWI has its own data license;
the source arrays are not redistributed here.

Place the velocity `.npy` files directly in these directories, with at least
2,500 models from each family:

```text
/path/to/OpenFWI/
  CurveVel_A/*.npy
  Style_A/*.npy
```

Arrays must have shape `(N,1,70,70)` or `(N,70,70)`. The generator selects a
balanced mixture in each split, rescales each medium to `[0.5,2]`, and places
one point source on `x2=1`. The input array orientation is retained.

```bash
python E3/generate_data.py --raw-root /path/to/OpenFWI --output data/E3_surface.npz
python E3/train.py --config E3/configs/surface.json --device cuda:0 --microbatch 4
```

## Training protocol and outputs

The model uses a distance-stack CNN, an `(x1,x2,F,1/F)` trunk, two Fourier
operator blocks, and the minimum of positive source-anchored candidates.
The loss is Godunov squared residual plus smooth L1, with `beta=1` and the
`1e-12` square-root stabilizer. Missing outer neighbors contribute zero positive
upwind slope, equivalent to `+infinity` ghost values. The training loss includes
all grid nodes, including source nodes, as in the main experiments.

Every default dataset has 4,000 training and 1,000 held-out configurations.
FMM solutions are evaluation references only: neither training nor checkpoint
selection uses their errors. The held-out physics loss selects the checkpoint,
so the held-out error is a post-selection diagnostic, not an untouched test score.

| Configuration | Adam learning rate | Effective batch | Epoch cap |
| --- | ---: | ---: | ---: |
| E1 original points | 1e-5 | 250 | 20,000 |
| E1 original curves | 1e-3 | 200 | 20,000 |
| E1 quartic points | 1e-3 | 156 | 300 |
| E1 quartic curves | 1e-3 | 146 | 300 |
| E2 points | 1e-5 | 250 | 20,000 |
| E2 curves | 1e-3 | 250 | 20,000 |
| E3 surface | 1e-5 | 800 | 20,000 |

All use initialization seed 1729 and no learning-rate scheduler. The original
five settings stop after at least 500 epochs and 500 epochs without a relative
training-loss improvement of `1e-3`. Quartic runs use 100 epochs for both
thresholds. The JSON files preserve the recorded validation aggregation:
shuffled batch means for the original settings and sample means for quartic.
Final reported metrics always weight configurations equally.

`--microbatch` reduces memory use while retaining the effective optimizer batch
through weighted gradient accumulation. The JSONs retain the recorded physical
microbatches; these can require substantial GPU memory. The example commands
use smaller chunks. `--activation-checkpointing` can further reduce memory.
Floating-point reduction order and CUDA nondeterminism can affect the final run.

Outputs go to `runs/<dataset-name>/`:

- `model.pt`: model selected by minimum held-out physics loss.
- `last.pt`: model, optimizer, selected weights, and RNG states for resume,
  saved every 100 epochs and at completion.
- `config.json`, `history.csv`, `metrics.json`: resolved settings and losses,
  plus the selected model's mean physics loss and relative L2 error.

For example, resume the E1 point run with:

```bash
python E1/train.py --config E1/configs/points.json --microbatch 4 --resume runs/E1_points/last.pt
```

## Evaluation and representative figures

Use the matching experiment's `evaluate.py`. `--sample` is an index within the
chosen split; the default split is held out. The figure shows velocity, FMM,
prediction, and absolute error. References are second-order scikit-fmm fields;
curve references use the underlying continuous level set.

```bash
python E1/evaluate.py --checkpoint runs/E1_points/model.pt --data data/E1_points.npz --device cuda:0 --batch-size 4 --output outputs/E1_points.json --figure outputs/E1_points.pdf
```

## Small CPU smoke run

This checks the complete workflow with a reduced model; it is not a paper result.
The CNN requires at least 53 nodes per axis, so the example uses 70.

```bash
python E1/generate_data.py --geometry points --count 8 --train-count 6 --grid 70 --output data/smoke.npz
python E1/train.py --data data/smoke.npz --output runs/smoke --smoke-test --device cpu
python E1/evaluate.py --checkpoint runs/smoke/model.pt --data data/smoke.npz --device cpu --figure outputs/smoke.png
```

## Generated versus archived data

Generators record their seed, source conventions, reference construction, and
split in the NPZ metadata. The normalized quartic geometry/reference generator
uses the experiment's recorded seed, 20261214. The original E1/E2 and legacy E3
datasets have no recorded generation seed: new samples reproduce their setup,
but not their exact historical ordering or table values. E3 regeneration also
depends on which official raw files are supplied. Checkpoints and the historical
datasets are not bundled in this minimal code release.

If the original portable dataset is available locally, use `--source-data` to
import it without resampling or changing the FMM targets, for example:

```bash
python E1/generate_data.py --geometry points --field original --source-data /path/to/original/E1_points.npz --output data/E1_points.npz
```

This accepts canonical NPZ arrays and the experiment exports named
`speed`, `coords`/`coord`, `coord_mask`, and `solution`. Pickle files are not
loaded. Output data contain `velocity`, `sources`, `mask`, `target`, `grid`,
`train_count`, and JSON metadata. Coordinates are `(x1,x2)`, with rows in x2
and columns in x1.
