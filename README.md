# MultiFRM
Multi-Study Factor Regression Model with Factor-Covariate Dependence

=========================================================================
<!-- badges: start -->

[![](https://www.r-pkg.org/badges/version-ago/MultiFRM)](https://cran.r-project.org/package=MultiFRM)
[![](https://cranlogs.r-pkg.org/badges/MultiFRM?color=orange)](https://cran.r-project.org/package=MultiFRM)
[![](https://cranlogs.r-pkg.org/badges/grand-total/MultiFRM?color=orange)](https://cran.r-project.org/package=MultiFRM)
<!-- badges: end -->

  Existing multi-study factor regression approaches often assume independence between latent factors and observed covariates, or focus on low-dimensional covariates, limiting their applicability in modern high-dimensional settings where covariates are associated with latent variations.

`MultiFRM` provides a comprehensive framework that accommodates factor-covariate dependence without specifying its functional form and incorporates a low-rank regression coefficient matrix. Our projection-based factor-adjusted procedure separates regression estimation from latent structure recovery, avoiding joint nonconvex optimization. The package implements spectral methods for recovering latent spaces and selecting structure dimensions, establishing asymptotic identifiability and convergence rates.

The framework further accommodates **distributed computation**, **robust estimation**, and **missing data** extensions.

Check out our [Package Website](https://feiyoung.github.io/MultiFRM/) for a more complete description of the methods, parameter selection, and detailed analyses.

# Installation

`MultiFRM` depends on the `Rcpp` and `RcppArmadillo` packages, which require appropriate setup of the computer. For users who have set up the system properly for compiling C++ files, the following installation command will work.

```r
## Method 1: Install the development version from GitHub
if (!require("remotes", quietly = TRUE))
  install.packages("remotes")
remotes::install_github("your-username/MultiFRM")

## Method 2: Install from CRAN
install.packages("MultiFRM")
```

## Usage

For usage examples and guided walkthroughs, check the `vignettes` directory of the repo or visit the online articles.

* [Introduction to MultiFRM](https://your-username.github.io/MultiFRM/articles/MultiFRM-intro.html)

### Core Estimators

The package provides four main fitting functions tailored for different data scenarios:

* `MultiFRM()`: The standard centralized estimator for multi-study data.
* `MultiFRM.Distributed()`: Communication-efficient estimator for federated/distributed data settings.
* `MultiFRM.Robust()`: Robust estimator using Huber M-estimation for heavy-tailed noise or outliers.
* `MultiFRM.Miss()`: Estimator using pairwise IPW for handling MCAR missing data.

### Structure Dimension Selection

* `SelectParam.MultiFRM()`: Automatically selects the number of shared factors (\(r\)), study-specific factors (\(r_s\)), and the rank of the coefficient matrix (\(d\)) using regularized eigenvalue-ratio rules.

### Data Generators

Simulated data can be easily generated for benchmarking:
* `generate_data()`: Complete multi-study data with linear/nonlinear confounders.
* `generate_robust_data()`: Data with heavy-tailed errors or outliers.
* `generate_data_miss()`: Data with entrywise missing values.

## Simulated Codes

For the full simulation codes used in the manuscript, check the `simu_code` directory of the repository.

## News

MultiFRM version 1.1.0 released! (2026-12-03)

