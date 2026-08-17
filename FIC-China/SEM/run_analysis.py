"""National fixed structural equation model for agricultural pathways."""

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2
from semopy import Model, calc_stats
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
INPUT_FILE = ROOT / "data" / "sem_input_data.xlsx"
REFERENCE_FILE = ROOT / "data" / "reference_results.xlsx"
OUTPUT_DIR = ROOT / "outputs"

logging.getLogger().setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

ANALYSIS_COLUMNS = [
    "high_standard_farmland_ratio", "soil_erosion_control_ratio",
    "land_consolidation_ratio", "chemical_fertilizer_per_cropland",
    "effective_irrigated_area_ratio", "temperature", "precipitation",
    "sunshine_duration", "gdp_per_capita", "urbanization_rate",
    "grain_yield_per_cropland",
]

SEM_COLUMNS = {
    "high_standard_farmland_ratio": "high_standard_farmland",
    "soil_erosion_control_ratio": "soil_erosion_control",
    "land_consolidation_ratio": "land_consolidation",
    "chemical_fertilizer_per_cropland": "chemical_fertilizer",
    "effective_irrigated_area_ratio": "irrigation",
    "temperature": "temperature", "precipitation": "precipitation",
    "sunshine_duration": "sunshine", "gdp_per_capita": "gdp_per_capita",
    "urbanization_rate": "urbanization",
    "grain_yield_per_cropland": "grain_yield",
}

MODEL_DESCRIPTION = """
high_standard_farmland_lat =~ high_standard_farmland
soil_erosion_control_lat =~ soil_erosion_control
chemical_fertilizer_lat =~ chemical_fertilizer
land_consolidation_lat =~ land_consolidation
irrigation_lat =~ irrigation
grain_yield_lat =~ grain_yield

grain_yield_lat ~ high_standard_farmland_lat + chemical_fertilizer_lat + land_consolidation_lat + irrigation_lat + temperature + precipitation + gdp_per_capita + urbanization
chemical_fertilizer_lat ~ high_standard_farmland_lat + temperature + precipitation + soil_erosion_control_lat + urbanization + gdp_per_capita + irrigation_lat
irrigation_lat ~ high_standard_farmland_lat + temperature + precipitation
land_consolidation_lat ~ high_standard_farmland_lat

high_standard_farmland_lat ~~ gdp_per_capita
high_standard_farmland_lat ~~ urbanization
soil_erosion_control_lat ~~ gdp_per_capita
soil_erosion_control_lat ~~ urbanization
irrigation_lat ~~ gdp_per_capita
irrigation_lat ~~ urbanization
soil_erosion_control_lat ~~ grain_yield_lat
land_consolidation_lat ~~ grain_yield_lat
land_consolidation_lat ~~ chemical_fertilizer_lat
land_consolidation_lat ~~ irrigation_lat
"""

PATHS = {
    "hsf_to_grain_yield": ("grain_yield_lat", "high_standard_farmland_lat"),
    "fertilizer_to_grain_yield": ("grain_yield_lat", "chemical_fertilizer_lat"),
    "land_consolidation_to_grain_yield": ("grain_yield_lat", "land_consolidation_lat"),
    "irrigation_to_grain_yield": ("grain_yield_lat", "irrigation_lat"),
    "temperature_to_grain_yield": ("grain_yield_lat", "temperature"),
    "precipitation_to_grain_yield": ("grain_yield_lat", "precipitation"),
    "gdp_to_grain_yield": ("grain_yield_lat", "gdp_per_capita"),
    "urbanization_to_grain_yield": ("grain_yield_lat", "urbanization"),
    "hsf_to_fertilizer": ("chemical_fertilizer_lat", "high_standard_farmland_lat"),
    "temperature_to_fertilizer": ("chemical_fertilizer_lat", "temperature"),
    "precipitation_to_fertilizer": ("chemical_fertilizer_lat", "precipitation"),
    "soil_erosion_to_fertilizer": ("chemical_fertilizer_lat", "soil_erosion_control_lat"),
    "urbanization_to_fertilizer": ("chemical_fertilizer_lat", "urbanization"),
    "gdp_to_fertilizer": ("chemical_fertilizer_lat", "gdp_per_capita"),
    "irrigation_to_fertilizer": ("chemical_fertilizer_lat", "irrigation_lat"),
    "hsf_to_irrigation": ("irrigation_lat", "high_standard_farmland_lat"),
    "temperature_to_irrigation": ("irrigation_lat", "temperature"),
    "precipitation_to_irrigation": ("irrigation_lat", "precipitation"),
    "hsf_to_land_consolidation": ("land_consolidation_lat", "high_standard_farmland_lat"),
}


def load_data():
    data = pd.read_excel(INPUT_FILE, sheet_name="data")
    required = ["province", "year", *ANALYSIS_COLUMNS]
    missing = sorted(set(required) - set(data.columns))
    if missing or data[required].isna().any().any():
        raise ValueError(f"Invalid analysis input; missing columns: {missing}")
    if data.duplicated(["province", "year"]).any():
        raise ValueError("Province-year identifiers must be unique.")
    return data


def extract_parameter(parameters, left, right):
    row = parameters[(parameters["lval"] == left) &
                     (parameters["op"] == "~") &
                     (parameters["rval"] == right)]
    if len(row) != 1:
        raise ValueError(f"Expected one parameter for {left} ~ {right}.")
    return float(row.iloc[0]["Estimate"]), float(row.iloc[0]["p-value"])


def calculate_effects(parameters):
    rows = []
    values = {}
    for name, (left, right) in PATHS.items():
        estimate, p_value = extract_parameter(parameters, left, right)
        values[name] = estimate
        rows.append({"effect": name, "estimate": estimate, "p_value": p_value})
    indirect = {
        "indirect_via_fertilizer": values["hsf_to_fertilizer"] * values["fertilizer_to_grain_yield"],
        "indirect_via_irrigation": values["hsf_to_irrigation"] * values["irrigation_to_grain_yield"],
        "indirect_via_land_consolidation": values["hsf_to_land_consolidation"] * values["land_consolidation_to_grain_yield"],
    }
    for name, estimate in indirect.items():
        rows.append({"effect": name, "estimate": estimate, "p_value": np.nan})
    total_indirect = sum(indirect.values())
    rows.extend([
        {"effect": "total_indirect_effect", "estimate": total_indirect, "p_value": np.nan},
        {"effect": "total_hsf_effect", "estimate": values["hsf_to_grain_yield"] + total_indirect, "p_value": np.nan},
    ])
    return pd.DataFrame(rows)


def legacy_statistics(parameters):
    numeric = parameters.copy()
    for column in ["Estimate", "Std. Err", "p-value"]:
        numeric[column] = pd.to_numeric(numeric[column], errors="coerce")
    numeric = numeric.dropna(subset=["Estimate", "Std. Err", "p-value"])
    legacy_chi2 = float((numeric["Estimate"] ** 2).sum())
    legacy_df = int((numeric["p-value"] < 0.05).sum())
    n_parameters = len(numeric)
    ratio = legacy_chi2 / (n_parameters * legacy_df)
    total_variance = float((numeric["Estimate"] ** 2).sum())
    explained = float((numeric.loc[numeric["p-value"] < 0.05, "Estimate"] ** 2).sum())
    return pd.DataFrame([
        ("legacy_gfi", 1 - ratio), ("legacy_cfi", 1 - ratio),
        ("legacy_rmsea", np.sqrt(max(legacy_chi2 - legacy_df, 0) / (legacy_df * (n_parameters - 1)))),
        ("legacy_pseudo_r_squared", explained / total_variance),
        ("legacy_chi_square", legacy_chi2), ("legacy_df", legacy_df),
        ("legacy_chi_square_p_value", 1 - chi2.cdf(legacy_chi2, legacy_df)),
    ], columns=["statistic", "value"])


def legacy_r_squared(model, scaled):
    factors = model.predict_factors(scaled)
    mappings = {
        "grain_yield": "grain_yield_lat", "chemical_fertilizer": "chemical_fertilizer_lat",
        "irrigation": "irrigation_lat", "land_consolidation": "land_consolidation_lat",
    }
    rows = [{"outcome": observed, "r_squared": r2_score(scaled[observed], factors[latent])}
            for observed, latent in mappings.items()]
    return pd.DataFrame(rows)


def compare_effects(effects):
    reference = pd.read_excel(REFERENCE_FILE, sheet_name="sheet1_effects")
    comparison = effects.merge(reference, on="effect", suffixes=("_current", "_reference"))
    comparison["estimate_difference"] = comparison["estimate_current"] - comparison["estimate_reference"]
    comparison["estimate_matches_4dp"] = comparison["estimate_current"].round(4) == comparison["estimate_reference"]
    comparison["p_value_matches_4dp"] = (
        comparison["p_value_reference"].isna() |
        (comparison["p_value_current"].round(4) == comparison["p_value_reference"])
    )
    return comparison


def compare_parameter_table(parameters, sheet, label):
    reference = pd.read_excel(REFERENCE_FILE, sheet_name=sheet)
    keys = ["lval", "op", "rval"]
    merged = parameters[keys + ["Estimate"]].merge(
        reference[keys + ["Estimate"]], on=keys, suffixes=("_current", "_reference")
    )
    difference = (merged["Estimate_current"] - merged["Estimate_reference"]).abs()
    return {"reference": label, "current_rows": len(parameters),
            "reference_rows": len(reference), "matched_rows": len(merged),
            "mean_absolute_difference": difference.mean(),
            "maximum_absolute_difference": difference.max()}


def main():
    data = load_data()
    scaled = pd.DataFrame(StandardScaler().fit_transform(data[ANALYSIS_COLUMNS]),
                          columns=ANALYSIS_COLUMNS).rename(columns=SEM_COLUMNS)
    model = Model(MODEL_DESCRIPTION)
    fit = model.fit(scaled)
    if not fit.success:
        raise RuntimeError(f"SEM optimization failed: {fit.message}")
    parameters = model.inspect()
    effects = calculate_effects(parameters)
    standard_fit = calc_stats(model).T.reset_index()
    standard_fit.columns = ["statistic", "value"]
    legacy_fit = legacy_statistics(parameters)
    r_squared = legacy_r_squared(model, scaled)
    effect_comparison = compare_effects(effects)
    legacy_fit_reference = pd.read_excel(REFERENCE_FILE, sheet_name="sheet1_legacy_fit")
    legacy_fit_comparison = legacy_fit.merge(
        legacy_fit_reference, on="statistic", suffixes=("_current", "_reference")
    )
    legacy_fit_comparison["difference"] = (
        legacy_fit_comparison["value_current"] - legacy_fit_comparison["value_reference"]
    )
    r_squared_reference = pd.read_excel(REFERENCE_FILE, sheet_name="sheet1_r_squared")
    r_squared_comparison = r_squared.merge(
        r_squared_reference, on="outcome", suffixes=("_current", "_reference")
    )
    r_squared_comparison["difference"] = (
        r_squared_comparison["r_squared_current"] - r_squared_comparison["r_squared_reference"]
    )
    comparison_summary = pd.DataFrame([
        {"reference": "sem_results.xlsx Sheet1", "current_rows": len(effects),
         "reference_rows": len(pd.read_excel(REFERENCE_FILE, sheet_name="sheet1_effects")),
         "matched_rows": len(effect_comparison),
         "mean_absolute_difference": effect_comparison["estimate_difference"].abs().mean(),
         "maximum_absolute_difference": effect_comparison["estimate_difference"].abs().max()},
        {"reference": "Sheet1 legacy fit statistics", "current_rows": len(legacy_fit),
         "reference_rows": len(legacy_fit_reference), "matched_rows": len(legacy_fit_comparison),
         "mean_absolute_difference": legacy_fit_comparison["difference"].abs().mean(),
         "maximum_absolute_difference": legacy_fit_comparison["difference"].abs().max()},
        {"reference": "Sheet1 factor-score R-squared", "current_rows": len(r_squared),
         "reference_rows": len(r_squared_reference), "matched_rows": len(r_squared_comparison),
         "mean_absolute_difference": r_squared_comparison["difference"].abs().mean(),
         "maximum_absolute_difference": r_squared_comparison["difference"].abs().max()},
        compare_parameter_table(parameters, "sem_parameters", "sem_parameters.xlsx"),
        compare_parameter_table(parameters, "sem_results_parameters", "sem_results.xlsx parameter table"),
    ])
    run_summary = pd.DataFrame([
        ("observations", len(data)), ("provinces", data["province"].nunique()),
        ("years", data["year"].nunique()), ("fit_success", bool(fit.success)),
        ("objective_value", float(fit.fun)), ("iterations", int(fit.n_it)),
        ("sheet1_effects_matching_4dp", int(effect_comparison["estimate_matches_4dp"].sum())),
    ], columns=["metric", "value"])

    OUTPUT_DIR.mkdir(exist_ok=True)
    with pd.ExcelWriter(OUTPUT_DIR / "national_sem_results.xlsx", engine="openpyxl") as writer:
        run_summary.to_excel(writer, sheet_name="run_summary", index=False)
        parameters.to_excel(writer, sheet_name="parameter_estimates", index=False)
        effects.to_excel(writer, sheet_name="effects", index=False)
        standard_fit.to_excel(writer, sheet_name="standard_fit_statistics", index=False)
        legacy_fit.to_excel(writer, sheet_name="legacy_report_statistics", index=False)
        r_squared.to_excel(writer, sheet_name="legacy_r_squared", index=False)
    with pd.ExcelWriter(OUTPUT_DIR / "reference_comparison.xlsx", engine="openpyxl") as writer:
        comparison_summary.to_excel(writer, sheet_name="comparison_summary", index=False)
        effect_comparison.to_excel(writer, sheet_name="sheet1_effect_comparison", index=False)
        legacy_fit_comparison.to_excel(writer, sheet_name="sheet1_legacy_fit", index=False)
        r_squared_comparison.to_excel(writer, sheet_name="sheet1_r_squared", index=False)
    print(run_summary.to_string(index=False))
    print("\nReference comparison")
    print(comparison_summary.to_string(index=False))
    print(f"\nResults written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
