"""Optimize province-level high-standard farmland allocation under SSP constraints."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


YEARS = (2025, 2030, 2035, 2050)
OPTIMIZATION_YEARS = (2035, 2050)
SCENARIOS = ("SSP1", "SSP2", "SSP5")
EPSILON = 1e-10
TOTAL_AREA_CONSTRAINT = 151573.0
WEIGHTS = {"fertilizer": 0.5, "water": 0.3, "grain": 0.2}

PROVINCE_TO_REGION = {'Liaoning': 'Northeast',
 'Jilin': 'Northeast',
 'Heilongjiang': 'Northeast',
 'Beijing': 'Huang-Huai-Hai',
 'Tianjin': 'Huang-Huai-Hai',
 'Hebei': 'Huang-Huai-Hai',
 'Shandong': 'Huang-Huai-Hai',
 'Henan': 'Huang-Huai-Hai',
 'Shanghai': 'Middle-Lower Yangtze',
 'Jiangsu': 'Middle-Lower Yangtze',
 'Anhui': 'Middle-Lower Yangtze',
 'Jiangxi': 'Middle-Lower Yangtze',
 'Hubei': 'Middle-Lower Yangtze',
 'Hunan': 'Middle-Lower Yangtze',
 'Zhejiang': 'Southeast',
 'Fujian': 'Southeast',
 'Guangdong': 'Southeast',
 'Hainan': 'Southeast',
 'Guangxi': 'Southwest',
 'Chongqing': 'Southwest',
 'Sichuan': 'Southwest',
 'Guizhou': 'Southwest',
 'Yunnan': 'Southwest',
 'Shanxi': 'Northwest',
 'Shaanxi': 'Northwest',
 'Inner Mongolia': 'Northwest',
 'Gansu': 'Northwest',
 'Ningxia': 'Northwest',
 'Xinjiang': 'Northwest',
 'Tibet': 'Qinghai-Tibet',
 'Qinghai': 'Qinghai-Tibet'}

GRAIN_MODELS = {'Northeast': {'target_log': True,
               'coefficients': {'const': 3.47666,
                                'high_standard_farmland_ratio': 0.773078,
                                'ln_per_capita_gdp': 0.006175,
                                'ln_urbanization_rate': -0.635491,
                                'precipitation': 4.1e-05,
                                'temperature': -0.024954,
                                'fertilizer_use_ratio': 1.820132,
                                'mechanized_area_ratio': -0.217421,
                                'irrigated_area_ratio': 0.982669}},
 'Huang-Huai-Hai': {'target_log': True,
                    'coefficients': {'const': -1.463716,
                                     'high_standard_farmland_ratio': 0.682565,
                                     'per_capita_gdp': -8e-06,
                                     'ln_urbanization_rate': 0.340492,
                                     'ln_precipitation': 0.350887,
                                     'temperature': 0.008023,
                                     'ln_fertilizer_use_ratio': 0.252295,
                                     'ln_mechanized_area_ratio': 0.182052,
                                     'ln_irrigated_area_ratio': 0.245368}},
 'Middle-Lower Yangtze': {'target_log': True,
                          'coefficients': {'const': -2.359937,
                                           'ln_high_standard_farmland_ratio': -0.077156,
                                           'ln_per_capita_gdp': 0.391444,
                                           'urbanization_rate': -0.023009,
                                           'precipitation': 0.000121,
                                           'temperature': 0.0577,
                                           'fertilizer_use_ratio': 0.443896,
                                           'ln_mechanized_area_ratio': 0.341427,
                                           'ln_irrigated_area_ratio': 0.768714}},
 'Southeast': {'target_log': True,
               'coefficients': {'const': 6.044115,
                                'ln_high_standard_farmland_ratio': -0.062118,
                                'ln_per_capita_gdp': 0.054335,
                                'ln_urbanization_rate': -0.243874,
                                'ln_precipitation': 0.031206,
                                'ln_temperature': -1.473484,
                                'ln_fertilizer_use_ratio': 0.405903,
                                'ln_mechanized_area_ratio': 0.634191,
                                'irrigated_area_ratio': 0.166247}},
 'Southwest': {'target_log': True,
               'coefficients': {'const': -1.530692,
                                'high_standard_farmland_ratio': -1.009496,
                                'ln_per_capita_gdp': 0.35577,
                                'ln_urbanization_rate': 0.369888,
                                'ln_precipitation': -0.003539,
                                'temperature': -0.121789,
                                'ln_fertilizer_use_ratio': 0.691502,
                                'mechanized_area_ratio': 0.06663,
                                'irrigated_area_ratio': 1.971133}},
 'Northwest': {'target_log': True,
               'coefficients': {'const': -1.444427,
                                'ln_high_standard_farmland_ratio': -0.051896,
                                'per_capita_gdp': 1e-06,
                                'urbanization_rate': 0.018165,
                                'ln_precipitation': 0.324166,
                                'temperature': -0.01402,
                                'ln_fertilizer_use_ratio': 0.04615,
                                'mechanized_area_ratio': 0.111156,
                                'ln_irrigated_area_ratio': 0.36642}},
 'Qinghai-Tibet': {'target_log': True,
                   'coefficients': {'const': -0.610827,
                                    'high_standard_farmland_ratio': -0.208166,
                                    'ln_per_capita_gdp': 0.154265,
                                    'ln_urbanization_rate': -0.18332,
                                    'precipitation': 1.1e-05,
                                    'temperature': 0.022556,
                                    'ln_fertilizer_use_ratio': -0.011294,
                                    'ln_mechanized_area_ratio': 0.404105,
                                    'irrigated_area_ratio': 0.979372}}}

FERTILIZER_MODELS = {'Northeast': {'target_log': True,
               'coefficients': {'const': -5.5942,
                                'high_standard_farmland_ratio': -1.3122,
                                'soil_erosion_control_ratio': -0.1715,
                                'irrigated_area_ratio': -0.3318,
                                'ln_precipitation': 0.3722,
                                'ln_temperature': 0.9792}},
 'Huang-Huai-Hai': {'target_log': True,
                    'coefficients': {'const': -8.6435,
                                     'high_standard_farmland_ratio': -0.2059,
                                     'soil_erosion_control_ratio': 0.057,
                                     'irrigated_area_ratio': 0.4448,
                                     'ln_precipitation': 0.2419,
                                     'ln_temperature': 2.2878}},
 'Middle-Lower Yangtze': {'target_log': False,
                          'coefficients': {'const': 3.3382,
                                           'high_standard_farmland_ratio': -0.098,
                                           'soil_erosion_control_ratio': 0.0088,
                                           'irrigated_area_ratio': 0.2054,
                                           'ln_precipitation': -0.1639,
                                           'ln_temperature': -0.6037}},
 'Southeast': {'target_log': True,
               'coefficients': {'const': -16.3619,
                                'high_standard_farmland_ratio': -0.2283,
                                'soil_erosion_control_ratio': 0.3351,
                                'irrigated_area_ratio': 0.5427,
                                'ln_precipitation': 0.3964,
                                'ln_temperature': 4.1037}},
 'Southwest': {'target_log': True,
               'coefficients': {'const': -8.7415,
                                'ln_high_standard_farmland_ratio': -0.1104,
                                'ln_soil_erosion_control_ratio': 0.1309,
                                'ln_irrigated_area_ratio': 0.713,
                                'ln_precipitation': 0.1529,
                                'ln_temperature': 2.5231}},
 'Northwest': {'target_log': True,
               'coefficients': {'const': -6.0974,
                                'high_standard_farmland_ratio': -0.5996,
                                'soil_erosion_control_ratio': 0.1936,
                                'irrigated_area_ratio': 2.1499,
                                'ln_precipitation': 0.3408,
                                'ln_temperature': 0.8029}},
 'Qinghai-Tibet': {'target_log': True,
                   'coefficients': {'const': -0.9175,
                                    'high_standard_farmland_ratio': -0.648,
                                    'soil_erosion_control_ratio': 0.0844,
                                    'irrigated_area_ratio': 1.4109,
                                    'ln_precipitation': -0.0685,
                                    'ln_temperature': -0.6619}}}

EROSION_MODELS = {'Northeast': {'target_log': False,
               'coefficients': {'const': -10752.9068,
                                'ln_high_standard_farmland_area': -1356.2453,
                                'urbanization_rate': 535.9296,
                                'per_capita_gdp': -0.0206,
                                'temperature': -736.9071,
                                'ln_precipitation': -441.5829}},
 'Huang-Huai-Hai': {'target_log': True,
                    'coefficients': {'const': 30.0383,
                                     'high_standard_farmland_area': 0.0003,
                                     'urbanization_rate': -0.1063,
                                     'per_capita_gdp': 0.0,
                                     'ln_temperature': -6.9459,
                                     'precipitation': 0.0006}},
 'Middle-Lower Yangtze': {'target_log': True,
                          'coefficients': {'const': 26.7912,
                                           'high_standard_farmland_area': 0.0003,
                                           'urbanization_rate': 0.0916,
                                           'ln_per_capita_gdp': -2.1716,
                                           'temperature': 0.1063,
                                           'ln_precipitation': -0.3324}},
 'Southeast': {'target_log': True,
               'coefficients': {'const': 23.059,
                                'ln_high_standard_farmland_area': 0.4902,
                                'ln_urbanization_rate': 4.4559,
                                'per_capita_gdp': -0.0,
                                'ln_temperature': -11.8174,
                                'precipitation': -0.0004}},
 'Southwest': {'target_log': True,
               'coefficients': {'const': 4.8746,
                                'ln_high_standard_farmland_area': 0.3949,
                                'urbanization_rate': -0.0381,
                                'ln_per_capita_gdp': 0.5808,
                                'temperature': -0.1368,
                                'precipitation': -0.0007}},
 'Northwest': {'target_log': True,
               'coefficients': {'const': 1.0579,
                                'high_standard_farmland_area': 0.0004,
                                'urbanization_rate': -0.0345,
                                'ln_per_capita_gdp': 0.422,
                                'ln_temperature': -2.445,
                                'ln_precipitation': 1.6885}},
 'Qinghai-Tibet': {'target_log': False,
                   'coefficients': {'const': -5120.455037,
                                    'high_standard_farmland_area': 1.150919,
                                    'ln_urbanization_rate': -844.355998,
                                    'ln_per_capita_gdp': 949.998164,
                                    'temperature': -175.219196,
                                    'ln_precipitation': 24.091151}}}

IRRIGATION_MODELS = {'Northeast': {'target_log': True,
               'coefficients': {'const': 11.789654,
                                'high_standard_farmland_area': 0.000107,
                                'temperature': -0.159125,
                                'ln_precipitation': -0.497541}},
 'Huang-Huai-Hai': {'target_log': False,
                    'coefficients': {'const': -7657.364463,
                                     'ln_high_standard_farmland_area': 1086.691382,
                                     'temperature': 100.337882,
                                     'ln_precipitation': 261.608365}},
 'Middle-Lower Yangtze': {'target_log': False,
                          'coefficients': {'const': 29702.915564,
                                           'ln_high_standard_farmland_area': 542.943864,
                                           'ln_temperature': -10791.41188,
                                           'precipitation': -0.28288}},
 'Southeast': {'target_log': True,
               'coefficients': {'const': 17.765158,
                                'high_standard_farmland_area': 0.000578,
                                'ln_temperature': -5.138994,
                                'ln_precipitation': 0.601184}},
 'Southwest': {'target_log': False,
               'coefficients': {'const': 1625.074047,
                                'high_standard_farmland_area': 0.426238,
                                'ln_temperature': -40.937121,
                                'precipitation': -0.467654}},
 'Northwest': {'target_log': True,
               'coefficients': {'const': 8.706565,
                                'ln_high_standard_farmland_area': 0.39647,
                                'temperature': -0.085456,
                                'ln_precipitation': -0.545545}},
 'Qinghai-Tibet': {'target_log': False,
                   'coefficients': {'const': -24.278618,
                                    'high_standard_farmland_area': 0.028904,
                                    'temperature': 9.99598,
                                    'ln_precipitation': 28.859407}}}

WATER_MODELS = {'Northeast': {'target_log': False,
               'coefficients': {'const': 0.4741,
                                'high_standard_farmland_ratio': -0.1315,
                                'ln_irrigated_area_ratio': 0.1925,
                                'ln_precipitation': -0.0117,
                                'temperature': 0.0023}},
 'Huang-Huai-Hai': {'target_log': True,
                    'coefficients': {'const': 2.099,
                                     'high_standard_farmland_ratio': -0.0048,
                                     'ln_irrigated_area_ratio': 0.6773,
                                     'ln_precipitation': -0.3199,
                                     'temperature': -0.1014}},
 'Middle-Lower Yangtze': {'target_log': False,
                          'coefficients': {'const': -6.5272,
                                           'high_standard_farmland_ratio': -0.3124,
                                           'irrigated_area_ratio': 1.227,
                                           'precipitation': -0.0001,
                                           'ln_temperature': 2.2598}},
 'Southeast': {'target_log': False,
               'coefficients': {'const': -5.1247,
                                'high_standard_farmland_ratio': -0.2804,
                                'ln_precipitation': 0.179,
                                'ln_temperature': 1.6086,
                                'ln_irrigated_area_ratio': 0.885}},
 'Southwest': {'target_log': False,
               'coefficients': {'const': -0.2127,
                                'high_standard_farmland_ratio': -0.171,
                                'precipitation': 0.0,
                                'temperature': 0.0464,
                                'ln_irrigated_area_ratio': 0.341}},
 'Northwest': {'target_log': False,
               'coefficients': {'const': 2.1753,
                                'ln_high_standard_farmland_ratio': -0.0451,
                                'ln_precipitation': -0.3314,
                                'temperature': 0.034,
                                'ln_irrigated_area_ratio': 0.3453}},
 'Qinghai-Tibet': {'target_log': True,
                   'coefficients': {'const': -1.1073,
                                    'high_standard_farmland_ratio': -0.2845,
                                    'ln_precipitation': -0.1364,
                                    'ln_temperature': 0.2693,
                                    'irrigated_area_ratio': 1.4461}}}

AREA_BOUNDS = {
    "Beijing": (84, 150), "Tianjin": (345.3, 493.9903334), "Hebei": (4462, 8624.667824),
    "Shanxi": (1622, 4996.600343), "Inner Mongolia": (4125, 13382.82),
    "Liaoning": (2645, 7468.43927), "Jilin": (3300, 10790.49931),
    "Heilongjiang": (8116.45, 26861.80603), "Shanghai": (172.45, 222.6482409),
    "Jiangsu": (4212.4, 6378.219032), "Zhejiang": (1790.79, 2399.45),
    "Anhui": (4950, 8451.48221), "Fujian": (1135, 1609.55),
    "Jiangxi": (2816.34, 3620.572222), "Shandong": (6154, 9765.97795),
    "Henan": (6830, 11556.76622), "Hubei": (3750, 7572.714671), "Hunan": (3342, 4812),
    "Guangdong": (2352, 3160.567753), "Guangxi": (2182, 5490.3), "Hainan": (409, 910.23),
    "Chongqing": (1315, 2664), "Sichuan": (4496, 7299.992695),
    "Guizhou": (1159, 3724.138707), "Yunnan": (2453, 5709), "Tibet": (225, 566),
    "Shaanxi": (1421, 4154.076747), "Gansu": (1700, 7174.319673),
    "Qinghai": (393, 737.11), "Ningxia": (780, 1625.96535),
    "Xinjiang": (3049.411606, 8278.231524),
}


def evaluate(model: dict, values: dict[str, float]) -> float:
    linear_value = model["coefficients"]["const"]
    for term, coefficient in model["coefficients"].items():
        if term == "const":
            continue
        if term.startswith("ln_"):
            value = np.log(max(values[term[3:]], EPSILON))
        else:
            value = values[term]
        linear_value += coefficient * value
    return float(np.exp(linear_value) if model["target_log"] else linear_value)


def predict(source: pd.DataFrame, farmland_2035: dict[str, float] | None = None,
            years: tuple[int, ...] = YEARS) -> pd.DataFrame:
    records = []
    for row in source.to_dict("records"):
        province = row["province"]
        region = PROVINCE_TO_REGION[province]
        for year in years:
            farmland_year = 2035 if year == 2050 else year
            if farmland_2035 is not None and farmland_year == 2035:
                high_standard_area = float(farmland_2035[province])
            else:
                high_standard_area = float(row[f"high_standard_farmland_area_{farmland_year}"])
            for scenario in SCENARIOS:
                cultivated_area = float(row[f"{scenario}_{year}_cultivated_land_area"])
                high_standard_ratio = high_standard_area / cultivated_area if cultivated_area > 0 else 0.0
                per_capita_gdp = float(row[f"{scenario}_{year}_per_capita_gdp"])
                urbanization_rate = float(row[f"{scenario}_{year}_urbanization_rate"])
                precipitation = float(row[f"{scenario}_{year}_precipitation"])
                temperature = float(row[f"{scenario}_{year}_temperature"])
                mechanized_ratio = float(row[f"{scenario}_{year}_mechanized_area_ratio"])

                erosion_area = evaluate(EROSION_MODELS[region], {
                    "high_standard_farmland_area": high_standard_area,
                    "urbanization_rate": urbanization_rate,
                    "per_capita_gdp": per_capita_gdp,
                    "temperature": temperature,
                    "precipitation": precipitation,
                })
                erosion_area = min(erosion_area, cultivated_area)
                erosion_ratio = erosion_area / cultivated_area if cultivated_area > 0 else 0.0

                irrigated_area = evaluate(IRRIGATION_MODELS[region], {
                    "high_standard_farmland_area": high_standard_area,
                    "temperature": temperature,
                    "precipitation": precipitation,
                })
                irrigated_area = min(irrigated_area, cultivated_area)
                irrigated_ratio = irrigated_area / cultivated_area if cultivated_area > 0 else 0.0

                fertilizer_ratio = evaluate(FERTILIZER_MODELS[region], {
                    "high_standard_farmland_ratio": high_standard_ratio,
                    "soil_erosion_control_ratio": erosion_ratio,
                    "irrigated_area_ratio": irrigated_ratio,
                    "precipitation": precipitation,
                    "temperature": temperature,
                })
                fertilizer_amount = fertilizer_ratio * cultivated_area / 10.0

                grain_yield = evaluate(GRAIN_MODELS[region], {
                    "high_standard_farmland_ratio": high_standard_ratio,
                    "per_capita_gdp": per_capita_gdp,
                    "urbanization_rate": urbanization_rate,
                    "precipitation": precipitation,
                    "temperature": temperature,
                    "fertilizer_use_ratio": fertilizer_ratio,
                    "mechanized_area_ratio": mechanized_ratio,
                    "irrigated_area_ratio": irrigated_ratio,
                })
                grain_amount = grain_yield * cultivated_area / 10.0

                water_ratio = evaluate(WATER_MODELS[region], {
                    "high_standard_farmland_ratio": high_standard_ratio,
                    "irrigated_area_ratio": irrigated_ratio,
                    "precipitation": precipitation,
                    "temperature": temperature,
                })
                water_amount = water_ratio * cultivated_area / 10.0

                records.append({
                    "province": province, "region": region, "scenario": scenario, "year": year,
                    "high_standard_farmland_area_thousand_ha": high_standard_area,
                    "cultivated_land_area_thousand_ha": cultivated_area,
                    "soil_erosion_control_area_thousand_ha": erosion_area,
                    "irrigated_area_thousand_ha": irrigated_area,
                    "fertilizer_use_tonnes_per_ha": fertilizer_ratio,
                    "fertilizer_use_ten_thousand_tonnes": fertilizer_amount,
                    "grain_yield_tonnes_per_ha": grain_yield,
                    "grain_production_ten_thousand_tonnes": grain_amount,
                    "water_use_cubic_metres_per_ha": water_ratio,
                    "agricultural_water_use_ten_thousand_m3": water_amount,
                })
    return pd.DataFrame(records)


def ssp1_2050_totals(results: pd.DataFrame) -> dict[str, float]:
    subset = results[(results["scenario"] == "SSP1") & (results["year"] == 2050)]
    return {
        "grain": float(subset["grain_production_ten_thousand_tonnes"].sum()),
        "fertilizer": float(subset["fertilizer_use_ten_thousand_tonnes"].sum()),
        "water": float(subset["agricultural_water_use_ten_thousand_m3"].sum()),
    }


def evaluate_candidate(source: pd.DataFrame, allocation: dict[str, float], baseline: dict[str, float],
                       iteration: int) -> tuple[dict, pd.DataFrame]:
    predictions = predict(source, allocation, OPTIMIZATION_YEARS)
    totals = ssp1_2050_totals(predictions)
    normalized = {
        key: totals[key] / baseline[key] if baseline[key] > 0 else 1.0
        for key in ("fertilizer", "water", "grain")
    }
    total_area = float(sum(allocation.values()))
    checks = {
        "area_constraint_satisfied": round(total_area) == round(TOTAL_AREA_CONSTRAINT),
        "fertilizer_constraint_satisfied": totals["fertilizer"] <= baseline["fertilizer"],
        "water_constraint_satisfied": totals["water"] <= baseline["water"],
        "grain_constraint_satisfied": totals["grain"] <= 80000.0,
    }
    objective = (WEIGHTS["fertilizer"] * normalized["fertilizer"]
                 + WEIGHTS["water"] * normalized["water"]
                 - WEIGHTS["grain"] * normalized["grain"])
    record = {
        "iteration": iteration,
        "ssp1_2050_grain_ten_thousand_tonnes": totals["grain"],
        "ssp1_2050_fertilizer_ten_thousand_tonnes": totals["fertilizer"],
        "ssp1_2050_agricultural_water_ten_thousand_m3": totals["water"],
        "normalized_fertilizer": normalized["fertilizer"],
        "normalized_water": normalized["water"],
        "normalized_grain": normalized["grain"],
        "weighted_objective": objective,
        "total_high_standard_farmland_area": total_area,
        **checks,
        "all_constraints_satisfied": all(checks.values()),
        "allocation": allocation.copy(),
    }
    return record, predictions


def generate_candidate(provinces: list[str], baseline_allocation: dict[str, float],
                       rng: np.random.Generator) -> dict[str, float] | None:
    sampled_provinces = rng.choice(provinces, size=15, replace=False).tolist()
    remaining = [province for province in provinces if province not in sampled_provinces]
    allocation = baseline_allocation.copy()
    total_change = 0.0
    for province in sampled_provinces:
        lower, upper = AREA_BOUNDS[province]
        new_value = float(rng.uniform(lower, upper))
        total_change += new_value - baseline_allocation[province]
        allocation[province] = new_value

    compensation = -total_change
    at_upper = [province for province in remaining
                if abs(baseline_allocation[province] - AREA_BOUNDS[province][1]) < 1e-6]
    adjustable = [province for province in remaining if province not in at_upper]
    provinces_to_adjust = adjustable if compensation > 0 else remaining
    denominator = sum(baseline_allocation[province] for province in provinces_to_adjust)
    if denominator == 0:
        return None

    for province in remaining:
        if compensation > 0 and province in at_upper:
            allocation[province] = baseline_allocation[province]

    for province in provinces_to_adjust:
        new_value = baseline_allocation[province] + compensation * baseline_allocation[province] / denominator
        lower, upper = AREA_BOUNDS[province]
        if province in at_upper:
            lower = max(lower, baseline_allocation[province] * 0.9)
            upper = baseline_allocation[province]
        if new_value < lower or new_value > upper:
            return None
        allocation[province] = new_value

    if round(sum(allocation.values())) != round(TOTAL_AREA_CONSTRAINT):
        return None
    return allocation


def wide_result(predictions: pd.DataFrame, value_column: str, provinces: list[str]) -> pd.DataFrame:
    data = {"province": provinces}
    for scenario in SCENARIOS:
        for year in OPTIMIZATION_YEARS:
            lookup = predictions[(predictions["scenario"] == scenario) & (predictions["year"] == year)]
            lookup = lookup.set_index("province")[value_column]
            data[f"{scenario}_{year}"] = [lookup.get(province, np.nan) for province in provinces]
    return pd.DataFrame(data)


def write_results(path: Path, allocation: dict[str, float], predictions: pd.DataFrame,
                  provinces: list[str], summary: dict) -> None:
    allocation_frame = pd.DataFrame({
        "province": provinces,
        "high_standard_farmland_area_2035_thousand_ha": [allocation[p] for p in provinces],
    })
    summary_frame = pd.DataFrame([summary])
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        summary_frame.to_excel(writer, sheet_name="summary", index=False)
        allocation_frame.to_excel(writer, sheet_name="farmland_allocation_2035", index=False)
        wide_result(predictions, "agricultural_water_use_ten_thousand_m3", provinces).to_excel(
            writer, sheet_name="agricultural_water_use", index=False)
        wide_result(predictions, "fertilizer_use_ten_thousand_tonnes", provinces).to_excel(
            writer, sheet_name="fertilizer_use", index=False)
        wide_result(predictions, "grain_production_ten_thousand_tonnes", provinces).to_excel(
            writer, sheet_name="grain_production", index=False)


def optimize(input_path: Path, iterations: int, seed: int, iterations_output: Path,
             results_output: Path) -> dict:
    source = pd.read_excel(input_path)
    provinces = source["province"].tolist()
    missing_bounds = sorted(set(provinces) - set(AREA_BOUNDS))
    if missing_bounds:
        raise ValueError(f"Missing allocation bounds for: {missing_bounds}")

    baseline_predictions = predict(source)
    baseline_totals = ssp1_2050_totals(baseline_predictions)
    baseline_allocation = dict(zip(provinces, source["high_standard_farmland_area_2035"].astype(float)))
    rng = np.random.default_rng(seed)
    evaluated = []
    prediction_cache = {}

    for iteration in range(1, iterations + 1):
        allocation = generate_candidate(provinces, baseline_allocation, rng)
        if allocation is None:
            continue
        record, predictions = evaluate_candidate(source, allocation, baseline_totals, iteration)
        evaluated.append(record)
        prediction_cache[iteration] = predictions

    if not evaluated:
        record, predictions = evaluate_candidate(source, baseline_allocation, baseline_totals, 0)
        evaluated.append(record)
        prediction_cache[0] = predictions

    feasible = [record for record in evaluated if record["all_constraints_satisfied"]]
    pool = feasible if feasible else evaluated
    best = min(pool, key=lambda record: record["weighted_objective"])
    best_predictions = prediction_cache[best["iteration"]]

    rows = []
    for record in evaluated:
        row = {key: value for key, value in record.items() if key != "allocation"}
        row.update({f"area_2035_{province.replace(' ', '_')}": record["allocation"][province]
                    for province in provinces})
        rows.append(row)
    pd.DataFrame(rows).to_excel(iterations_output, sheet_name="iterations", index=False)

    summary = {key: value for key, value in best.items() if key != "allocation"}
    summary.update({
        "requested_iterations": iterations,
        "evaluated_candidates": len(evaluated),
        "feasible_candidates": len(feasible),
        "random_seed": seed,
        "baseline_ssp1_2050_grain_ten_thousand_tonnes": baseline_totals["grain"],
        "baseline_ssp1_2050_fertilizer_ten_thousand_tonnes": baseline_totals["fertilizer"],
        "baseline_ssp1_2050_agricultural_water_ten_thousand_m3": baseline_totals["water"],
    })
    write_results(results_output, best["allocation"], best_predictions, provinces, summary)
    return summary


def main() -> None:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=base / "prediction_input.xlsx")
    parser.add_argument("--iterations", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iterations-output", type=Path, default=base / "optimization_iterations.xlsx")
    parser.add_argument("--results-output", type=Path, default=base / "optimization_results.xlsx")
    args = parser.parse_args()
    summary = optimize(args.input, args.iterations, args.seed, args.iterations_output, args.results_output)
    print(f"Evaluated candidates: {summary['evaluated_candidates']}")
    print(f"Feasible candidates: {summary['feasible_candidates']}")
    print(f"Best weighted objective: {summary['weighted_objective']:.6f}")
    print(f"Results written to: {args.results_output}")


if __name__ == "__main__":
    main()
