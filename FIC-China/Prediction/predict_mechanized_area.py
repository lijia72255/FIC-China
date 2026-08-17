"""Project mechanized cultivated area for province-level SSP scenarios."""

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
    "Beijing": "Huang-Huai-Hai", "Tianjin": "Huang-Huai-Hai", "Hebei": "Huang-Huai-Hai",
    "Shandong": "Huang-Huai-Hai", "Henan": "Huang-Huai-Hai",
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
    "Northeast": {"target_log": True, "coefficients": {"const": 19.1819,
        "high_standard_farmland_area": 0.0002, "ln_urbanization_rate": -2.5071,
        "per_capita_gdp": -0.0}},
    "Huang-Huai-Hai": {"target_log": True, "coefficients": {"const": 17.9437,
        "ln_high_standard_farmland_area": 0.8548, "ln_urbanization_rate": -3.1163,
        "ln_per_capita_gdp": -0.3327}},
    "Middle-Lower Yangtze": {"target_log": True, "coefficients": {"const": 7.392,
        "ln_high_standard_farmland_area": 0.6658, "ln_urbanization_rate": -0.8147,
        "per_capita_gdp": -0.0}},
    "Southeast": {"target_log": True, "coefficients": {"const": 0.155,
        "high_standard_farmland_area": 0.0003, "urbanization_rate": 0.1219,
        "per_capita_gdp": -0.0}},
    "Southwest": {"target_log": False, "coefficients": {"const": 2729.5909,
        "high_standard_farmland_area": 0.9742, "urbanization_rate": -3.704,
        "ln_per_capita_gdp": -64.2929}},
    "Northwest": {"target_log": True, "coefficients": {"const": 11.2514,
        "ln_high_standard_farmland_area": 0.6895, "ln_urbanization_rate": -1.2963,
        "ln_per_capita_gdp": -0.2586}},
    "Qinghai-Tibet": {"target_log": False, "coefficients": {"const": -72.0048,
        "ln_high_standard_farmland_area": -36.841, "urbanization_rate": 10.938,
        "per_capita_gdp": 0.0014}},
}


def evaluate(model: dict, values: dict[str, float]) -> float:
    linear_value = model["coefficients"]["const"]
    for term, coefficient in model["coefficients"].items():
        if term == "const":
            continue
        value = np.log(max(values[term[3:]], EPSILON)) if term.startswith("ln_") else values[term]
        linear_value += coefficient * value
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
                    "urbanization_rate": float(row[f"{scenario}_{year}_urbanization_rate"]),
                    "per_capita_gdp": float(row[f"{scenario}_{year}_per_capita_gdp"]),
                })
                prediction = min(raw_prediction, cultivated_area)
                records.append({
                    "province": province, "region": region, "scenario": scenario, "year": year,
                    "cultivated_land_area_thousand_ha": cultivated_area,
                    "mechanized_area_thousand_ha": prediction,
                    "cultivated_land_constraint_applied": raw_prediction > cultivated_area,
                })
    result = pd.DataFrame(records)
    result.to_excel(output_path, sheet_name="mechanized_area", index=False)
    return result


def main() -> None:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=base / "prediction_input.xlsx")
    parser.add_argument("--output", type=Path, default=base / "mechanized_area_predictions.xlsx")
    args = parser.parse_args()
    result = run(args.input, args.output)
    print(f"Wrote {len(result)} predictions to {args.output}")


if __name__ == "__main__":
    main()
