# cto.new
Ai-service

## ZINB Simulation

This repository includes a Zero-Inflated Negative Binomial (ZINB) simulation script for modeling monthly incident counts with many zeros.

### Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Usage

Run the ZINB simulation:

```bash
python scripts/zinb_simulation.py
```

Optional parameters:

```bash
python scripts/zinb_simulation.py --runs 2000 --seed 123 --plot --months 24
```

- `--runs N`: Number of Monte Carlo simulations (default: 1000)
- `--seed N`: Random seed for reproducibility (default: 42)
- `--plot`: Generate plots if matplotlib is available
- `--months N`: Number of months to simulate (default: 24)

### Features

- Synthetic dataset generation with zero inflation
- ZINB model fitting with logit inflation model
- Forward simulation (deterministic + Monte Carlo)
- Intervention vs no-intervention scenario comparison
- Coefficient summary and in-sample expected counts
- Optional plot generation
