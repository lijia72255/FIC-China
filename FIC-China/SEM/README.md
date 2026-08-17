# National fixed structural equation model

This package estimates one national structural equation model for agricultural pathways in 31 province-level administrative units of China from 2011 to 2022.

## Analysis design

The input contains 372 province-year observations. Eleven variables are standardized across the complete national dataset. The model includes direct effects on grain yield, determinants of fertilizer use and irrigation, a FIC effect on land consolidation, and prespecified covariances.

## Statistical outputs

`national_sem_results.xlsx` contains:

- the complete parameter table;
- direct, indirect, and total effects;
- standard fit statistics calculated by `semopy`

The original script calculated its reported GFI, CFI, RMSEA, chi-square, degrees of freedom, and pseudo R-squared from parameter estimates and p-values. Those quantities are retained only to reproduce Sheet1 and are clearly labeled `legacy`. 

## Files

- `run_analysis.py`: complete fixed-model analysis and export workflow.
- `data/sem_input_data.xlsx`: English, long-format input data.
- `data/reference_results.xlsx`: structured English reference values from Sheet1 and the supplied parameter tables.

## Reproduction

Create a Python 3.11 environment and run:

```bash
python -m pip install -r requirements.txt
python run_analysis.py
```

The analysis uses `semopy` 2.3.11 with its MLW objective and SLSQP optimizer. Dependency versions are recorded in `requirements.txt`.
