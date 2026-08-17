# Nature Food core prediction code

This package contains five standalone Python scripts and the input workbook used by all scripts.

## Files

- `predict_irrigated_area.py`
- `predict_fertilizer_use.py`
- `predict_mechanized_area.py`
- `predict_grain_production.py`
- `predict_agricultural_water_use.py`
- `prediction_input.xlsx`

Each script contains one regional regression specification per agricultural region. Running a script produces one prediction for every province, SSP scenario, and projection year.

## Environment

The scripts require Python 3.10 or later and the following packages:

```text
numpy
pandas
openpyxl
```

## Usage

Run each command from this directory:

```bash
python predict_irrigated_area.py
python predict_fertilizer_use.py
python predict_mechanized_area.py
python predict_grain_production.py
python predict_agricultural_water_use.py
```

The default input is `prediction_input.xlsx`. Use `--input` and `--output` to override the default paths.

For 2050 projections, the FIC area is held at its 2035 value, matching the analysis specification. Irrigated and mechanized area projections are capped at projected cultivated land area.
