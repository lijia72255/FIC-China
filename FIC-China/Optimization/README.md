# Nature Food optimization core code

This package provides the province-level FIC allocation optimization and its input data.

## Files

- `optimize_farmland_allocation.py`: coupled prediction and allocation optimization.
- `prediction_input.xlsx`: province-level SSP input data.
- `requirements.txt`: Python dependencies.

## Model workflow

The objective minimizes normalized fertilizer use and agricultural water use while maximizing normalized grain production.

## Environment

Python 3.10 or later is recommended.

```text
numpy
pandas
openpyxl
```

## Run

```bash
python optimize_farmland_allocation.py
```

The default run evaluates 20,000 random allocations with seed 42. For a quick test:

```bash
python optimize_farmland_allocation.py --iterations 100 --seed 42
```

The script writes `optimization_iterations.xlsx` and `optimization_results.xlsx`. Command-line options can override all input and output paths.
