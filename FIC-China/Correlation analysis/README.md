# Correlation and Mantel analysis

This package reproduces the correlation and Mantel network analysis for 31 province-level administrative units of China from 2011 to 2020.

## Analysis

The input contains 310 province-year observations, eight environmental variables, and three response variables. The workflow calculates:

1. A Pearson correlation matrix among the eight environmental variables.
2. Twenty-four ordinary Mantel tests between each response variable and each environmental variable.
3. An upper-triangular correlation heatmap connected to the Mantel results.

This is an ordinary Mantel analysis, not a partial Mantel analysis. Response dissimilarities use the Bray method and environmental dissimilarities use Euclidean distance. 

All Mantel results are plotted. Line width represents the Mantel correlation group, and line colour represents the P-value group. Statistical significance is not used to remove links.

## Files

- `run_analysis.R`: complete validation, analysis, export, and plotting workflow.
- `install_packages.R`: installs the required CRAN packages and `linkET` from GitHub.
- `data/correlation_input.csv`: English, long-format input data.
- `data/variable_metadata.csv`: variable descriptions.

## Reproduction

Run the following commands from any directory:

```bash
Rscript install_packages.R
Rscript run_analysis.R
```

The scripts resolve all paths relative to their own location.
