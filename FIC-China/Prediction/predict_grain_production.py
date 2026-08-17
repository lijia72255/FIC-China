"""Project grain production for province-level SSP scenarios."""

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
    "Northeast": {"target_log": True, "coefficients": {"const": 1.577488,
        "high_standard_farmland_ratio": 0.868166, "per_capita_gdp": -1e-06,
        "urbanization_rate": -0.011297, "precipitation": 5.3e-05, "temperature": -0.022416,
        "fertilizer_use_ratio": 1.899309, "mechanized_area_ratio": -0.156116,
        "irrigated_area_ratio": 0.957458}},
    "Huang-Huai-Hai": {"target_log": True, "coefficients": {"const": -0.096233,
        "high_standard_farmland_ratio": 0.788887, "per_capita_gdp": -8e-06,
        "urbanization_rate": 0.005911, "ln_precipitation": 0.353746,
        "ln_temperature": -0.149883, "ln_fertilizer_use_ratio": 0.309386,
        "ln_mechanized_area_ratio": 0.203741, "irrigated_area_ratio": 0.09863}},
    "Middle-Lower Yangtze": {"target_log": False, "coefficients": {"const": -36.244353,
        "ln_high_standard_farmland_ratio": -0.450941, "ln_per_capita_gdp": 2.720541,
        "urbanization_rate": -0.155979, "precipitation": 0.000789,
        "ln_temperature": 6.473327, "fertilizer_use_ratio": 3.330719,
        "mechanized_area_ratio": 1.645031, "ln_irrigated_area_ratio": 4.799086}},
    "Southeast": {"target_log": True, "coefficients": {"const": 1.867352,
        "ln_high_standard_farmland_ratio": -0.0725, "ln_per_capita_gdp": 0.092473,
        "urbanization_rate": -0.00749, "ln_precipitation": 0.051392,
        "temperature": -0.059363, "ln_fertilizer_use_ratio": 0.326664,
        "ln_mechanized_area_ratio": 0.651681, "ln_irrigated_area_ratio": 0.193984}},
    "Southwest": {"target_log": True, "coefficients": {"const": -0.500459,
        "high_standard_farmland_ratio": -0.90689, "ln_per_capita_gdp": 0.318524,
        "ln_urbanization_rate": 0.310584, "ln_precipitation": -0.024914,
        "temperature": -0.127441, "ln_fertilizer_use_ratio": 0.71998,
        "ln_mechanized_area_ratio": 0.087854, "irrigated_area_ratio": 1.782794}},
    "Northwest": {"target_log": True, "coefficients": {"const": -0.326381,
        "ln_high_standard_farmland_ratio": -0.050693, "ln_per_capita_gdp": -0.113668,
        "urbanization_rate": 0.02085, "ln_precipitation": 0.313069,
        "temperature": -0.016565, "ln_fertilizer_use_ratio": 0.070232,
        "mechanized_area_ratio": 0.124898, "ln_irrigated_area_ratio": 0.349756}},
    "Qinghai-Tibet": {"target_log": True, "coefficients": {"const": -1.296661,
        "high_standard_farmland_ratio": -0.232037, "ln_per_capita_gdp": 0.174272,
        "urbanization_rate": -0.007347, "ln_precipitation": 0.045335,
        "temperature": 0.020969, "fertilizer_use_ratio": -0.320325,
        "ln_mechanized_area_ratio": 0.506223, "irrigated_area_ratio": 0.940833}},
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
                    "per_capita_gdp": float(row[f"{scenario}_{year}_per_capita_gdp"]),
                    "urbanization_rate": float(row[f"{scenario}_{year}_urbanization_rate"]),
                    "precipitation": float(row[f"{scenario}_{year}_precipitation"]),
                    "temperature": float(row[f"{scenario}_{year}_temperature"]),
                    "fertilizer_use_ratio": float(row[f"{scenario}_{year}_fertilizer_use_ratio"]),
                    "mechanized_area_ratio": float(row[f"{scenario}_{year}_mechanized_area_ratio"]),
                    "irrigated_area_ratio": float(row[f"{scenario}_{year}_irrigated_area_ratio"]),
                })
                records.append({
                    "province": province, "region": region, "scenario": scenario, "year": year,
                    "cultivated_land_area_thousand_ha": cultivated_area,
                    "grain_yield_tonnes_per_ha": ratio,
                    "grain_production_ten_thousand_tonnes": ratio * cultivated_area / 10.0,
                })
    result = pd.DataFrame(records)
    result.to_excel(output_path, sheet_name="grain_production", index=False)
    return result


def main() -> None:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=base / "prediction_input.xlsx")
    parser.add_argument("--output", type=Path, default=base / "grain_production_predictions.xlsx")
    args = parser.parse_args()
    result = run(args.input, args.output)
    print(f"Wrote {len(result)} predictions to {args.output}")


if __name__ == "__main__":
    main()
