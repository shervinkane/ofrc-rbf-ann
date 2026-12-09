# RBF Neural Network Surrogate for Organic Flash Rankine Cycles

A Python reimplementation of the radial basis function (RBF) neural network from our paper:

> N. Hajialigol, A. Fattahi, N. Karimi, M. Jamali, **S. Keighobadi**. *Hybridized power-hydrogen generation using various configurations of Brayton-organic flash Rankine cycles fed by a sustainable fuel: Exergy and exergoeconomic analyses with ANN prediction.* **Energy** 290 (2024) 130166. [doi:10.1016/j.energy.2023.130166](https://doi.org/10.1016/j.energy.2023.130166)

The paper models a biomass-fired Brayton cycle whose waste heat drives an organic flash Rankine cycle (OFRC) and a PEM electrolyzer. Running the full thermodynamic and exergoeconomic model is slow, so an RBF network is trained as a **surrogate**: from two operating inputs it instantly predicts two performance outputs.

| Inputs | Outputs |
|---|---|
| Flashing temperature T3 (K) | Exergy efficiency (%) |
| Flashing pressure P3 (kPa) | Unit cost of produced power ($/GJ) |

This is done for three cycle layouts: simple (**SOFRC**), dual flash (**ODFRC**) and improved (**IOFRC**), with p-xylene as the working fluid.

> [!WARNING]
> **Data status.** The original 110-sample dataset (from the paper's EES thermodynamic model) is not in this repo yet. Until it is added, everything runs on **synthetic placeholder data** (`data/synthetic_demo.csv`) that only mimics the paper's trends. The results and figures below show that the pipeline works. They are **not** the paper's results.

## The model

The RBF network has three layers (Section 3 of the paper):

$$
h_i(\mathbf{x}) = \exp\left(-\frac{\lVert \mathbf{x}-\boldsymbol{\mu}_i \rVert^2}{2\sigma_i^2}\right),
\qquad
\hat{y} = \mathrm{sigmoid}\left(\sum_{i=1}^{k} w_i\,h_i(\mathbf{x}) + b\right)
$$

* **Input layer** passes the scaled inputs through unchanged.
* **Hidden layer** has *k* Gaussian neurons, each with a centre μᵢ and a width σᵢ.
* **Output layer** takes a weighted sum of the hidden values and applies a sigmoid.

Training has two stages, as in the paper:

1. **Self-organised learning** of the centres and widths. Here, k-means clustering places the centres, and each width is the mean distance to the nearest neighbouring centres.
2. **Error backpropagation** of the output weights. Here, full-batch gradient descent (Adam) on the mean squared error.

The network is written from scratch in NumPy ([`src/ofrc_ann/rbf.py`](src/ofrc_ann/rbf.py)). It follows the scikit-learn estimator API, so it works with `Pipeline`, `GridSearchCV` and `cross_val_score`.

### Paper vs this repo

| | Paper | This repo |
|---|---|---|
| Network | RBF, Gaussian hidden layer, sigmoid output | Same |
| Hidden neurons | 10, chosen by minimum MAE | 10 by default; `--tune` picks the count with the lowest validation error |
| Centres and widths | Self-organised learning | k-means centres, nearest-neighbour widths (or a global width) |
| Output weights | Error backpropagation | Backpropagation with the Adam optimiser |
| Models | Not stated whether one per cycle | One per cycle by default; `--mode combined` trains one model with the cycle one-hot encoded |
| Data split | Training, testing and validation (ratio not stated) | 70 / 15 / 15 |
| Scaling | Not stated | Inputs to [0, 1]; targets to [0.1, 0.9] for the sigmoid |
| Data | 110 samples, p-xylene, from an EES model | Synthetic placeholder for now |

## Quick start

```bash
git clone https://github.com/<your-username>/ofrc-rbf-ann.git
cd ofrc-rbf-ann
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# Train (one model per cycle) and choose the neuron count on the validation set
python -m ofrc_ann.train --data data/synthetic_demo.csv --tune --out results/demo

# Predict one operating point
python -m ofrc_ann.predict --run results/demo --cycle IOFRC --T3 500 --P3 565

# Run the tests
pytest
```

Useful training options:

| Option | What it does |
|---|---|
| `--tune` | Try 2 to 20 neurons and keep the best on the validation set |
| `--neurons 10` | Fixed neuron count (used when not tuning) |
| `--mode combined` | One model for all three cycles instead of one each |
| `--output-activation linear` | Classic RBF with a linear output solved by least squares (a baseline) |
| `--width-method global` | One shared width, d_max / √(2k), instead of per-neuron widths |
| `--compare-paper data/paper_table10.csv` | Compare predictions with the paper's Table 10 |

Each run writes `metrics.md`, `metrics.json`, `predictions.csv`, the trained models and figures to the output folder.

## Using the real data

Put the dataset in `data/` as a CSV with these columns (details in [`data/README.md`](data/README.md)):

```csv
cycle,T3_K,P3_kPa,exergy_efficiency_pct,unit_power_cost_usd_per_GJ
IOFRC,450,550,47.11,31.30
...
```

Then train and compare with the paper:

```bash
python -m ofrc_ann.train --data data/ofrc_pxylene.csv --tune --out results/paper \
    --compare-paper data/paper_table10.csv
```

`results/paper/paper_comparison.md` lists the calculated value, the paper's prediction and this repo's prediction at the nine operating points of Table 10. The paper reports mean errors of 2.0 % (exergy efficiency) and 1.43 % (unit power cost).

## Demo results (synthetic data)

Test-set scores from `results/demo` (one model per cycle, neuron count tuned):

| Model | Neurons | Output | MAE | R² | Mean error (%) |
|---|---|---|---|---|---|
| SOFRC | 14 | Exergy efficiency (%) | 0.53 | 0.84 | 1.34 |
| SOFRC | 14 | Unit power cost ($/GJ) | 0.31 | 0.81 | 1.02 |
| ODFRC | 12 | Exergy efficiency (%) | 0.24 | 0.93 | 0.57 |
| ODFRC | 12 | Unit power cost ($/GJ) | 0.16 | 0.99 | 0.38 |
| IOFRC | 13 | Exergy efficiency (%) | 0.23 | 0.95 | 0.50 |
| IOFRC | 13 | Unit power cost ($/GJ) | 0.12 | 0.98 | 0.38 |

**Predicted vs calculated.** Filled points are the test set.

![Parity plot](results/demo/figures/parity.png)

**Predicted exergy efficiency over the T3 to P3 plane.** The star marks the predicted optimum.

![Efficiency map](results/demo/figures/efficiency_map.png)

**Choosing the number of hidden neurons.**

![Neuron sweep](results/demo/figures/neuron_sweep.png)

## Project structure

```
ofrc-rbf-ann/
├── src/ofrc_ann/
│   ├── rbf.py          # RBF network from scratch (NumPy, scikit-learn API)
│   ├── model.py        # input and target scaling around the network
│   ├── data.py         # loading, checking and splitting the dataset
│   ├── metrics.py      # MAE, RMSE, R², percentage error
│   ├── train.py        # training, neuron tuning, evaluation (CLI)
│   ├── predict.py      # predictions from a trained run (CLI)
│   ├── plots.py        # figures
│   └── synthetic.py    # placeholder data generator
├── data/
│   ├── synthetic_demo.csv
│   ├── paper_table10.csv
│   └── README.md
├── results/demo/       # metrics and figures from the demo run
├── tests/              # pytest suite (runs on every push via GitHub Actions)
└── pyproject.toml
```

## Citation

If you use this code, please cite the paper:

```bibtex
@article{hajialigol2024hybridized,
  title   = {Hybridized power-hydrogen generation using various configurations of
             Brayton-organic flash Rankine cycles fed by a sustainable fuel:
             Exergy and exergoeconomic analyses with ANN prediction},
  author  = {Hajialigol, Najmeh and Fattahi, Abolfazl and Karimi, Nader and
             Jamali, Mostafa and Keighobadi, Shervin},
  journal = {Energy},
  volume  = {290},
  pages   = {130166},
  year    = {2024},
  doi     = {10.1016/j.energy.2023.130166}
}
```

## License

Code: MIT (see [LICENSE](LICENSE)). The paper itself is published by Elsevier and is not included here.
