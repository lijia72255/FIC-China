#!/usr/bin/env Rscript

required_packages <- c("vegan", "dplyr", "linkET", "ggplot2", "RColorBrewer")
missing_packages <- required_packages[
  !vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)
]
if (length(missing_packages) > 0) {
  stop(
    "Missing R packages: ", paste(missing_packages, collapse = ", "),
    ". Run install_packages.R before this script."
  )
}

suppressPackageStartupMessages({
  library(vegan)
  library(dplyr)
  library(linkET)
  library(ggplot2)
  library(RColorBrewer)
})

command_arguments <- commandArgs(trailingOnly = FALSE)
file_argument <- grep("^--file=", command_arguments, value = TRUE)
script_directory <- if (length(file_argument) == 1) {
  dirname(normalizePath(sub("^--file=", "", file_argument)))
} else {
  getwd()
}

input_file <- file.path(script_directory, "data", "correlation_input.csv")
output_directory <- file.path(script_directory, "outputs")
dir.create(output_directory, recursive = TRUE, showWarnings = FALSE)

data <- read.csv(input_file, check.names = FALSE, stringsAsFactors = FALSE)

environment_columns <- c(
  "gdp_per_capita",
  "urbanization_rate",
  "temperature",
  "precipitation",
  "high_standard_farmland",
  "effective_irrigated_area",
  "mechanically_cultivated_area",
  "soil_erosion_control_area"
)
response_columns <- c(
  "agricultural_water_use",
  "chemical_fertilizer_use",
  "grain_production"
)
required_columns <- c("province", "year", environment_columns, response_columns)
missing_columns <- setdiff(required_columns, names(data))
if (length(missing_columns) > 0) {
  stop("Missing input columns: ", paste(missing_columns, collapse = ", "))
}
if (anyNA(data[required_columns])) {
  stop("The analysis input contains missing values.")
}
if (anyDuplicated(data[c("province", "year")])) {
  stop("Province-year identifiers must be unique.")
}

environment_data <- data[environment_columns]
response_data <- data[response_columns]

correlation_matrix <- cor(
  environment_data,
  use = "complete.obs",
  method = "pearson"
)
write.csv(
  correlation_matrix,
  file.path(output_directory, "environment_correlation_matrix.csv"),
  row.names = TRUE
)

set.seed(123)
response_selection <- as.list(seq_along(response_columns))
names(response_selection) <- response_columns
mantel_results <- mantel_test(
  response_data,
  environment_data,
  spec_select = response_selection,
  mantel_fun = "mantel",
  spec_dist = "bray",
  env_dist = "euclidean",
  permutations = 999
) %>%
  mutate(
    r_group = cut(
      r,
      breaks = c(-Inf, 0.2, 0.4, Inf),
      labels = c("< 0.2", "0.2 - 0.4", ">= 0.4")
    ),
    p_group = cut(
      p,
      breaks = c(-Inf, 0.01, 0.05, Inf),
      labels = c("< 0.01", "0.01 - 0.05", ">= 0.05")
    )
  )

write.csv(
  as.data.frame(mantel_results),
  file.path(output_directory, "mantel_results.csv"),
  row.names = FALSE
)

plot_object <- qcorrplot(
  correlate(environment_data, method = "pearson"),
  type = "upper",
  diag = FALSE
) +
  geom_square() +
  geom_couple(
    aes(colour = p_group, size = r_group),
    data = mantel_results,
    node.shape = 21,
    node.size = 2,
    node.colour = "grey50",
    node.fill = "white",
    curvature = -0.1
  ) +
  scale_fill_gradientn(colours = RColorBrewer::brewer.pal(5, "BrBG")) +
  scale_colour_manual(values = c("#0cbcc0", "#ffbc40", "grey90")) +
  scale_size_manual(values = c(0.5, 1, 2)) +
  theme(text = element_text(family = "sans"))

ggsave(
  file.path(output_directory, "correlation_mantel_heatmap.png"),
  plot = plot_object,
  width = 10,
  height = 8,
  units = "in",
  dpi = 600,
  bg = "white"
)
ggsave(
  file.path(output_directory, "correlation_mantel_heatmap.pdf"),
  plot = plot_object,
  width = 10,
  height = 8,
  units = "in",
  device = "pdf",
  bg = "white"
)

run_summary <- data.frame(
  metric = c(
    "observations", "provinces", "years", "environment_variables",
    "response_variables", "mantel_tests", "permutations", "random_seed"
  ),
  value = c(
    nrow(data), length(unique(data$province)), length(unique(data$year)),
    length(environment_columns), length(response_columns), nrow(mantel_results),
    999, 123
  )
)
write.csv(
  run_summary,
  file.path(output_directory, "run_summary.csv"),
  row.names = FALSE
)
writeLines(
  capture.output(sessionInfo()),
  file.path(output_directory, "session_info.txt")
)

print(run_summary, row.names = FALSE)
print(as.data.frame(mantel_results), row.names = FALSE)
