"""Project agricultural water use for province-level SSP scenarios."""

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
    "Northeast": {"target_log": False, "coefficients": {"const": 0.4741,
        "high_standard_farmland_ratio": -0.1315, "ln_irrigated_area_ratio": 0.1925,
        "ln_precipitation": -0.0117, "temperature": 0.0023}},
    "Huang-Huai-Hai": {"target_log": True, "coefficients": {"const": 2.099,
        "high_standard_farmland_ratio": -0.0048, "ln_irrigated_area_ratio": 0.6773,
        "ln_precipitation": -0.3199, "temperature": -0.1014}},
    "Middle-Lower Yangtze": {"target_log": False, "coefficients": {"const": -6.5272,
        "high_standard_farmland_ratio": -0.3124, "irrigated_area_ratio": 1.227,
        "precipitation": -0.0001, "ln_temperature": 2.2598}},
    "Southeast": {"target_log": False, "coefficients": {"const": -5.1247,
        "high_standard_farmland_ratio": -0.2804, "ln_precipitation": 0.179,
        "ln_temperature": 1.6086, "ln_irrigated_area_ratio": 0.885}},
    "Southwest": {"target_log": False, "coefficients": {"const": -0.2127,
        "high_standard_farmland_ratio": -0.171, "precipitation": 0.0,
        "temperature": 0.0464, "ln_irrigated_area_ratio": 0.341}},
    "Northwest": {"target_log": False, "coefficients": {"const": 2.1753,
        "ln_high_standard_farmland_ratio": -0.0451, "ln_precipitation": -0.3314,
        "temperature": 0.034, "ln_irrigated_area_ratio": 0.3453}},
    "Qinghai-Tibet": {"target_log": True, "coefficients": {"const": -1.1073,
        "high_standard_farmland_ratio": -0.2845, "ln_precipitation": -0.1364,
        "ln_temperature": 0.2693, "irrigated_area_ratio": 1.4461}},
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
                high_standard_area = float(row[f"high_standard_farmland_area_{farmland_year}"])
                ratio = evaluate(MODELS[region], {
                    "high_standard_farmland_ratio": high_standard_area / cultivated_area if cultivated_area > 0 else 0.0,
                    "irrigated_area_ratio": float(row[f"{scenario}_{year}_irrigated_area_ratio"]),
                    "precipitation": float(row[f"{scenario}_{year}_precipitation"]),
                    "temperature": float(row[f"{scenario}_{year}_temperature"]),
                })
                records.append({
                    "province": province, "region": region, "scenario": scenario, "year": year,
                    "cultivated_land_area_thousand_ha": cultivated_area,
                    "water_use_cubic_metres_per_ha": ratio,
                    "agricultural_water_use_ten_thousand_m3": ratio * cultivated_area / 10.0,
                })
    result = pd.DataFrame(records)
    result.to_excel(output_path, sheet_name="agricultural_water_use", index=False)
    return result


def main() -> None:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=base / "prediction_input.xlsx")
    parser.add_argument("--output", type=Path, default=base / "agricultural_water_use_predictions.xlsx")
    args = parser.parse_args()
    result = run(args.input, args.output)
    print(f"Wrote {len(result)} predictions to {args.output}")


if __name__ == "__main__":
    main()
