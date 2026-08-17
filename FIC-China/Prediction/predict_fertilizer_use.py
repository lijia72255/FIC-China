"""Project fertilizer use for province-level SSP scenarios."""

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
    "Northeast": {"target_log": True, "coefficients": {"const": -5.5942,
        "high_standard_farmland_ratio": -1.3122, "soil_erosion_control_ratio": -0.1715,
        "irrigated_area_ratio": -0.3318, "ln_precipitation": 0.3722, "ln_temperature": 0.9792}},
    "Huang-Huai-Hai": {"target_log": True, "coefficients": {"const": -8.6435,
        "high_standard_farmland_ratio": -0.2059, "soil_erosion_control_ratio": 0.057,
        "irrigated_area_ratio": 0.4448, "ln_precipitation": 0.2419, "ln_temperature": 2.2878}},
    "Middle-Lower Yangtze": {"target_log": False, "coefficients": {"const": 3.3382,
        "high_standard_farmland_ratio": -0.098, "soil_erosion_control_ratio": 0.0088,
        "irrigated_area_ratio": 0.2054, "ln_precipitation": -0.1639, "ln_temperature": -0.6037}},
    "Southeast": {"target_log": True, "coefficients": {"const": -16.3619,
        "high_standard_farmland_ratio": -0.2283, "soil_erosion_control_ratio": 0.3351,
        "irrigated_area_ratio": 0.5427, "ln_precipitation": 0.3964, "ln_temperature": 4.1037}},
    "Southwest": {"target_log": True, "coefficients": {"const": -8.7415,
        "ln_high_standard_farmland_ratio": -0.1104, "ln_soil_erosion_control_ratio": 0.1309,
        "ln_irrigated_area_ratio": 0.713, "ln_precipitation": 0.1529, "ln_temperature": 2.5231}},
    "Northwest": {"target_log": True, "coefficients": {"const": -6.0974,
        "high_standard_farmland_ratio": -0.5996, "soil_erosion_control_ratio": 0.1936,
        "irrigated_area_ratio": 2.1499, "ln_precipitation": 0.3408, "ln_temperature": 0.8029}},
    "Qinghai-Tibet": {"target_log": True, "coefficients": {"const": -0.9175,
        "high_standard_farmland_ratio": -0.648, "soil_erosion_control_ratio": 0.0844,
        "irrigated_area_ratio": 1.4109, "ln_precipitation": -0.0685, "ln_temperature": -0.6619}},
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
                    "soil_erosion_control_ratio": float(row[f"{scenario}_{year}_soil_erosion_control_ratio"]),
                    "irrigated_area_ratio": float(row[f"{scenario}_{year}_irrigated_area_ratio"]),
                    "precipitation": float(row[f"{scenario}_{year}_precipitation"]),
                    "temperature": float(row[f"{scenario}_{year}_temperature"]),
                })
                records.append({
                    "province": province, "region": region, "scenario": scenario, "year": year,
                    "cultivated_land_area_thousand_ha": cultivated_area,
                    "fertilizer_use_tonnes_per_ha": ratio,
                    "fertilizer_use_ten_thousand_tonnes": ratio * cultivated_area / 10.0,
                })
    result = pd.DataFrame(records)
    result.to_excel(output_path, sheet_name="fertilizer_use", index=False)
    return result


def main() -> None:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=base / "prediction_input.xlsx")
    parser.add_argument("--output", type=Path, default=base / "fertilizer_use_predictions.xlsx")
    args = parser.parse_args()
    result = run(args.input, args.output)
    print(f"Wrote {len(result)} predictions to {args.output}")


if __name__ == "__main__":
    main()
