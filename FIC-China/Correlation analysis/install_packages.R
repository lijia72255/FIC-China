#!/usr/bin/env Rscript

cran_packages <- c(
  "vegan", "dplyr", "ggplot2", "RColorBrewer", "remotes", "languageserver"
)
for (package in cran_packages) {
  if (!requireNamespace(package, quietly = TRUE)) {
    install.packages(package, repos = "https://cloud.r-project.org")
  }
}

if (!requireNamespace("linkET", quietly = TRUE)) {
  remotes::install_github("Hy4m/linkET")
}
