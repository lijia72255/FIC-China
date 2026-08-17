"""Project irrigated area for province-level SSP scenarios."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


YEARS = (2025, 2030, 2035, 2050)
SCENARIOS = ("SSP1", "SSP2", "SSP5")
EPSILON = 1e-10

PROVINCE_TO_REGION = {
    "Liaoning": "Northeast", "Jilin": "Northeast", "Heilongjiang": "Northeast",
    "Beijing": "Huang-Huai-Hai", "Tianjin": "Huang-Huai-Hai",
    "Hebei": "Huang-Huai-Hai", "Shandong": "Huang-Huai-Hai", "Henan": "Huang-Huai-Hai",
    "Shanghai": "Middle-Lower Yangtze", "Jiangsu": "Middle-Lower Yangtze",
    "Anhui": "Middle-Lower Yangtze", "Jiangxi": "Middle-Lower Yangtze",
    "Hubei": "Middle-Lower Yangtze", "Hunan": "Middle-Lower Yangtze",
    "Zhejiang": "Southeast", "Fujian": "Southeast", "Guangdong": "Southeast", "Hainan": "Southeast",
    "Guangxi": "Southwest", "Chongqing": "Southwest", "Sichuan": "Southwest",
    "Guizhou": "Southwest", "Yunnan": "Southwest",
    "Shanxi": "Northwest", "Shaanxi": "Northwest", "Inner Mongolia": "Northwest",
    "Gansu": "Northwest", "Ningxia": "Northwest", "Xinjiang": "Northwest",
    "Tibet": "Qinghai-Tibet", "Qinghai": "Qinghai-Tibet",
}

MODELS = {
    "Northeast": {"target_log": True, "coefficients": {
        "const": 11.789654, "high_standard_farmland_area": 0.000107,
        "temperature": -0.159125, "ln_precipitation": -0.497541}},
    "Huang-Huai-Hai": {"target_log": False, "coefficients": {
        "const": -7657.364463, "ln_high_standard_farmland_area": 1086.691382,
        "temperature": 100.337882, "ln_precipitation": 261.608365}},
    "Middle-Lower Yangtze": {"target_log": False, "coefficients": {
        "const": 29702.915564, "ln_high_standard_farmland_area": 542.943864,
        "ln_temperature": -10791.41188, "precipitation": -0.28288}},
    "Southeast": {"target_log": True, "coefficients": {
        "const": 17.765158, "high_standard_farmland_area": 0.000578,
        "ln_temperature": -5.138994, "ln_precipitation": 0.601184}},
    "Southwest": {"target_log": False, "coefficients": {
        "const": 1625.074047, "high_standard_farmland_area": 0.426238,
        "ln_temperature": -40.937121, "precipitation": -0.467654}},
    "Northwest": {"target_log": True, "coefficients": {
        "const": 8.706565, "ln_high_standard_farmland_area": 0.39647,
        "temperature": -0.085456, "ln_precipitation": -0.545545}},
    "Qinghai-Tibet": {"target_log": False, "coefficients": {
        "const": -24.278618, "high_standard_farmland_area": 0.028904,
        "temperature": 9.99598, "ln_precipitation": 28.859407}},
}


def evaluate(model: dict, values: dict[str, float]) -> float:
    linear_value = model["coefficients"]["const"]
    for term, coefficient in model["coefficients"].items():
        if term == "const":
            continue
        if term.startswith("ln_"):
            linear_value += coefficient * np.log(max(values[term[3:]], EPSILON))
        else:
            linear_value += coefficient * values[term]
    return float(np.exp(linear_value) if model["target_log"] else linear_value)


def run(input_path: Path, output_path: Path) -> pd.DataFrame:
    source = pd.read_excel(input_path)
    records = []
    for row in source.to_dict("records"):
        province = row["province"]
        region = PROVINCE_TO_REGION[province]
        for scenario in SCENARIOS:
            for year in YEARS:
                farmland_year = 2035 if year == 2050 else year
                cultivated_area = float(row[f"{scenario}_{year}_cultivated_land_area"])
                raw_prediction = evaluate(MODELS[region], {
                    "high_standard_farmland_area": float(row[f"high_standard_farmland_area_{farmland_year}"]),
                    "temperature": float(row[f"{scenario}_{year}_temperature"]),
                    "precipitation": float(row[f"{scenario}_{year}_precipitation"]),
                })
                prediction = min(raw_prediction, cultivated_area)
                records.append({
                    "province": province, "region": region, "scenario": scenario, "year": year,
                    "cultivated_land_area_thousand_ha": cultivated_area,
                    "irrigated_area_thousand_ha": prediction,
                    "cultivated_land_constraint_applied": raw_prediction > cultivated_area,
                })
    result = pd.DataFrame(records)
    result.to_excel(output_path, sheet_name="irrigated_area", index=False)
    return result


def main() -> None:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=base / "prediction_input.xlsx")
    parser.add_argument("--output", type=Path, default=base / "irrigated_area_predictions.xlsx")
    args = parser.parse_args()
    result = run(args.input, args.output)
    print(f"Wrote {len(result)} predictions to {args.output}")


if __name__ == "__main__":
    main()
