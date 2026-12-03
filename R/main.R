# generate man files
# devtools::document()
# R CMD check --as-cran COAP_1.1.tar.gz
## usethis::use_data(dat_r2_mac)
# pkgdown::build_site()
# pkgdown::build_home()
# pkgdown::build_reference()
# pkgdown::build_article("tutorial")


#' Multi-study Factor Regression Model (MultiFRM)
#'
#' Fits a multi-study factor regression model of the form
#' \deqn{X_s = Z_s \Beta^\top + F_s A^\top + H_s B_s^\top + E_s,}
#' where \eqn{A} is a shared loading matrix across studies, each \eqn{B_s}
#' is a study-specific loading matrix orthogonal to \eqn{A}, and \eqn{\Beta}
#' is a low-rank coefficient matrix estimated under the identifiability
#' geometry \eqn{\mathrm{col}(\Beta) \perp \mathrm{span}(A, B_1, \dots,
#' B_S)}. Two estimation strategies are available: an orthogonal-projection
#' intersection estimator and a covariance-aggregation estimator.
#'
#' @param X_list A list of length \eqn{S} of numeric response matrices. Each
#'   element has \eqn{n_s} rows and a common number of columns \eqn{p}.
#' @param Z_list A list of length \eqn{S} of numeric predictor matrices.
#'   Each element has \eqn{n_s} rows and a common number of columns \eqn{q}.
#'   Row counts must match the corresponding element of \code{X_list}.
#' @param method_use Character. Estimator to use. One of
#'   \code{"project_intersection"} (default) for the orthogonal-projection
#'   intersection estimator, or \code{"covariance_aggregate"} for the
#'   covariance-aggregation estimator.
#' @param r_shared Integer. Number of shared latent factors across all
#'   studies. Defaults to \code{3L}.
#' @param r_specific Integer vector of length \eqn{S}. Number of
#'   study-specific latent factors per study. Defaults to
#'   \code{rep(2, length(X_list))}.
#' @param rank_beta Integer. Rank used in the low-rank projection of the
#'   coefficient matrix. Only used when \code{high_dim = TRUE}. Defaults to
#'   \code{3L}.
#' @param high_dim Logical. If \code{TRUE}, the coefficient matrix is
#'   projected onto the rank-\code{rank_beta} set and the ridge penalty is
#'   kept even in low-dimensional regimes. If \code{FALSE} (default), the
#'   ridge penalty is dropped whenever \eqn{q < \min(100, N)}. The latter
#'   matches classical low-dimensional asymptotics; the former is the
#'   high-dimensional setting in the manuscript.
#' @param lambda_ridge Numeric. Ridge penalty for the pilot coefficient
#'   estimate. Defaults to \code{1e-6}. Ignored (set to zero) in the
#'   low-dimensional regime when \code{high_dim = FALSE}.
#' @param seed Integer. Random seed set before the call to the C++ backend.
#'   Defaults to \code{1}. The backend does not currently use random numbers,
#'   so the seed is only relevant if you later introduce randomized
#'   initialization.
#'
#' @return An object of class \code{"noncross_MultiFRM"}, a named list with
#'   at least the following components (exact set depends on
#'   \code{method_use}):
#' \describe{
#'   \item{Beta_hat}{Estimated coefficient matrix in \eqn{q \times p}
#'     convention (\eqn{X \approx Z \mathrm{Beta\_hat}}), with row names
#'     from \code{Z_list[[1]]} and column names from \code{X_list[[1]]}.}
#'   \item{Beta_fold1, Beta_fold2}{Estimates on the two cross-fitting folds,
#'     if returned by the backend.}
#'   \item{A_hat}{Estimated shared loading matrix (\eqn{p \times r_shared}),
#'     with column names \code{SharedFactor1}, \ldots.}
#'   \item{B_hat}{List of study-specific loading matrices
#'     (\eqn{p \times r_specific[s]}), with column names
#'     \code{SpecificFactor<s>_<k>}.}
#'   \item{F_hat}{List of shared factor score matrices
#'     (\eqn{n_s \times r_shared}).}
#'   \item{H_hat}{List of study-specific factor score matrices
#'     (\eqn{n_s \times r_specific[s]}).}
#'   \item{time.use}{Elapsed wall-clock time of the backend call, in
#'     seconds.}
#'   \item{call}{The matched function call.}
#'   \item{params}{Named list with the resolved tuning parameters
#'     \code{rank_beta}, \code{r_shared}, \code{r_specific},
#'     \code{high_dim}, \code{lambda_ridge}.}
#' }
#'
#' @details
#' **Two estimation strategies.**
#' \code{method_use = "project_intersection"} combines the study-specific
#' pairwise IPW moments through orthogonal projections onto the per-study
#' residual factor spaces. \code{method_use = "covariance_aggregate"}
#' aggregates the study-wise covariance estimates before projecting. In both
#' cases, the shared loading \eqn{A} is recovered from a weighted
#' eigendecomposition of the average residual projection.
#'
#' **Low vs high dimensional.** When \code{high_dim = FALSE} and
#' \eqn{q < \min(100, N)}, the ridge penalty is set to zero because the
#' coefficient matrix is over-determined and the classical generalized
#' least-squares estimate is well-conditioned. Setting \code{high_dim =
#' TRUE} forces the ridge penalty and applies the rank-\code{rank_beta}
#' projection in both regimes.
#'
#' **Row and column names.** The wrapper attaches names from the first
#' study's \code{X_list} and \code{Z_list} to \code{Beta_hat},
#' \code{A_hat}, \code{B_hat}, \code{F_hat}, and \code{H_hat}. Loadings
#' and scores also receive auto-generated names describing factor identity
#' and study index.
#'
#' @section Assumptions about the C++ backend:
#' The dispatcher calls \code{\link{noncross_multifrm_intersection_cpp}} or
#' \code{\link{noncross_multifrm_cpp}} and assumes the returned list
#' contains \code{Beta_hat}, \code{Beta_fold1}, \code{Beta_fold2},
#' \code{A_hat}, \code{B_hat}, \code{F_hat}, and \code{H_hat}. If your
#' backend exports different names (for example, the functions you have
#' exported as \code{missing_multifrm_intersection_cpp} and
#' \code{missing_x_multifrm_alternating_cpp}), either rename the backend
#' or update the two dispatch lines accordingly.
#'
#' @seealso \code{\link{generate_data}} and
#'   \code{\link{generate_data_miss}} for data generators;
#'   \code{\link{generate_robust_data}} for heavy-tailed and outlier
#'   noise.
#'
#' @examples
#' # Small fast example, suitable for CRAN checks.
#' # Use the built-in data generator to create a multi-study dataset.
#' dat <- generate_data(
#'   S = 2, n = 60, p = 20, q = 8,
#'   rank_beta = 2, r_shared = 2, r_specific = c(1, 1),
#'   seed = 1
#' )
#'
#' fit <- MultiFRM(
#'   X_list = dat$X_list,
#'   Z_list = dat$Z_list,
#'   r_shared = 2,
#'   r_specific = c(1, 1),
#'   rank_beta = 2
#' )
#'
#' names(fit)
#' str(fit, max.level = 1)
#' class(fit)
#'
#' @useDynLib MultiFRM, .registration = TRUE
#' @importFrom Rcpp sourceCpp evalCpp
#' @import irlba
#' @export
MultiFRM <- function(
    X_list,
    Z_list,
    method_use = c("project_intersection", "covariance_aggregate"),
    r_shared = 3L,
    r_specific = rep(2L, length(X_list)),
    rank_beta = 3L,
    high_dim = FALSE,
    lambda_ridge = 1e-6,
    seed = 1
) {
  # ---- Argument handling ---------------------------------------------------
  method_use <- match.arg(method_use)

  # ---- Validation ----------------------------------------------------------
  if (!is.list(X_list) || length(X_list) == 0L) {
    stop("`X_list` must be a non-empty list of numeric matrices.",
         call. = FALSE)
  }
  if (!is.list(Z_list) || length(Z_list) != length(X_list)) {
    stop("`Z_list` must be a list of the same length as `X_list`.",
         call. = FALSE)
  }

  S <- length(X_list)

  for (s in seq_len(S)) {
    if (!is.matrix(X_list[[s]]) || !is.numeric(X_list[[s]])) {
      stop(sprintf("`X_list[[%d]]` must be a numeric matrix.", s),
           call. = FALSE)
    }
    if (!is.matrix(Z_list[[s]]) || !is.numeric(Z_list[[s]])) {
      stop(sprintf("`Z_list[[%d]]` must be a numeric matrix.", s),
           call. = FALSE)
    }
    if (nrow(X_list[[s]]) != nrow(Z_list[[s]])) {
      stop(sprintf(
        "`X_list[[%d]]` and `Z_list[[%d]]` must have the same number of rows.",
        s, s
      ), call. = FALSE)
    }
    if (s > 1L) {
      if (ncol(X_list[[s]]) != ncol(X_list[[1L]])) {
        stop("All elements of `X_list` must have the same number of columns.",
             call. = FALSE)
      }
      if (ncol(Z_list[[s]]) != ncol(Z_list[[1L]])) {
        stop("All elements of `Z_list` must have the same number of columns.",
             call. = FALSE)
      }
    }
  }

  if (!is.numeric(r_shared) || length(r_shared) != 1L || r_shared < 0) {
    stop("`r_shared` must be a nonnegative integer.", call. = FALSE)
  }
  if (!is.numeric(r_specific) || length(r_specific) != S ||
      any(r_specific < 0)) {
    stop("`r_specific` must be a nonnegative integer vector of length S.",
         call. = FALSE)
  }
  if (!is.numeric(rank_beta) || length(rank_beta) != 1L || rank_beta < 0) {
    stop("`rank_beta` must be a nonnegative integer.", call. = FALSE)
  }
  if (!is.logical(high_dim) || length(high_dim) != 1L || is.na(high_dim)) {
    stop("`high_dim` must be a single logical value.", call. = FALSE)
  }
  if (!is.numeric(lambda_ridge) || length(lambda_ridge) != 1L ||
      lambda_ridge < 0) {
    stop("`lambda_ridge` must be a nonnegative numeric scalar.",
         call. = FALSE)
  }
  if (!is.numeric(seed) || length(seed) != 1L) {
    stop("`seed` must be an integer.", call. = FALSE)
  }

  p <- ncol(X_list[[1L]])
  q <- ncol(Z_list[[1L]])
  if (r_shared + max(r_specific) > p) {
    stop("`r_shared + max(r_specific)` cannot exceed `p`.", call. = FALSE)
  }

  # ---- Adaptive ridge in low-dimensional regime ----------------------------
  N <- sum(vapply(X_list, nrow, integer(1)))
  if (!high_dim && q < min(100, N)) {
    lambda_ridge <- 0
  }

  # ---- Save row/column names for later reattachment ------------------------
  X_colnames      <- colnames(X_list[[1L]])
  Z_colnames      <- colnames(Z_list[[1L]])
  X_rownames_list <- lapply(X_list, rownames)

  # ---- RNG state restoration (CRAN policy) ---------------------------------
  old_seed <- if (exists(".Random.seed", envir = globalenv(), inherits = FALSE)) {
    get(".Random.seed", envir = globalenv(), inherits = FALSE)
  } else {
    NULL
  }
  on.exit({
    if (is.null(old_seed)) {
      if (exists(".Random.seed", envir = globalenv(), inherits = FALSE)) {
        rm(".Random.seed", envir = globalenv())
      }
    } else {
      assign(".Random.seed", old_seed, envir = globalenv())
    }
  }, add = TRUE)

  # ---- Call backend --------------------------------------------------------
  set.seed(seed)

  tic <- proc.time()

  if (method_use == "project_intersection") {
    fit.res <- noncross_multifrm_intersection_cpp(
      X_list        = X_list,
      Z_list        = Z_list,
      rank_beta     = as.integer(rank_beta),
      r_shared      = as.integer(r_shared),
      r_specific    = as.integer(r_specific),
      high_dim      = high_dim,
      ridge         = as.numeric(lambda_ridge)
    )
  } else {
    fit.res <- noncross_multifrm_cpp(
      X_list        = X_list,
      Z_list        = Z_list,
      rank_beta     = as.integer(rank_beta),
      r_shared      = as.integer(r_shared),
      r_specific    = as.integer(r_specific),
      high_dim      = high_dim,
      ridge         = as.numeric(lambda_ridge)
    )
  }

  toc <- proc.time()
  fit.res$time.use <- unname(toc[3L] - tic[3L])

  # ---- Attach names --------------------------------------------------------
  beta_fields <- intersect(
    c("Beta_hat", "Beta_fold1", "Beta_fold2"),
    names(fit.res)
  )
  for (nm in beta_fields) {
    if (!is.null(Z_colnames) && !is.null(fit.res[[nm]])) {
      rownames(fit.res[[nm]]) <- Z_colnames
    }
    if (!is.null(X_colnames) && !is.null(fit.res[[nm]])) {
      colnames(fit.res[[nm]]) <- X_colnames
    }
  }

  if (!is.null(fit.res$A_hat)) {
    if (!is.null(X_colnames)) {
      rownames(fit.res$A_hat) <- X_colnames
    }
    colnames(fit.res$A_hat) <-
      paste0("SharedFactor", seq_len(ncol(fit.res$A_hat)))
  }

  if (!is.null(fit.res$B_hat)) {
    for (s in seq_len(S)) {
      if (!is.null(X_colnames)) {
        rownames(fit.res$B_hat[[s]]) <- X_colnames
      }
      colnames(fit.res$B_hat[[s]]) <-
        paste0("SpecificFactor", s, "_",
               seq_len(ncol(fit.res$B_hat[[s]])))
    }
  }

  if (!is.null(fit.res$F_hat)) {
    for (s in seq_len(S)) {
      if (!is.null(X_rownames_list[[s]])) {
        rownames(fit.res$F_hat[[s]]) <- X_rownames_list[[s]]
      }
      colnames(fit.res$F_hat[[s]]) <-
        paste0("SharedFactor", seq_len(ncol(fit.res$F_hat[[s]])))
    }
  }

  if (!is.null(fit.res$H_hat)) {
    for (s in seq_len(S)) {
      if (!is.null(X_rownames_list[[s]])) {
        rownames(fit.res$H_hat[[s]]) <- X_rownames_list[[s]]
      }
      colnames(fit.res$H_hat[[s]]) <-
        paste0("SpecificFactor", s, "_",
               seq_len(ncol(fit.res$H_hat[[s]])))
    }
  }

  # ---- Metadata ------------------------------------------------------------
  fit.res$call <- match.call()
  fit.res$params <- list(
    method_use   = method_use,
    rank_beta    = as.integer(rank_beta),
    r_shared     = as.integer(r_shared),
    r_specific   = as.integer(r_specific),
    high_dim     = high_dim,
    lambda_ridge = lambda_ridge
  )
  class(fit.res) <- "noncross_MultiFRM"

  fit.res
}



#' Robust Multi-study Factor Regression Model (IRLS + irlba)
#'
#' Fits a multi-study factor regression model
#' \deqn{X_s = Z_s \Beta^\top + F_s A^\top + H_s B_s^\top + E_s}
#' using an IRLS variant of the Huber M-estimator for the regression step and
#' a fast adaptive Huber covariance estimator for the residual covariances.
#' Both robust steps are vectorized and use truncated SVD / eigendecomposition
#' through \pkg{irlba}, which makes the function suitable for
#' high-dimensional settings (\eqn{p \gg n}).
#'
#' The estimator is robust to heavy-tailed errors and to a fraction of
#' outliers in the residual matrix. It is the robust counterpart of
#' \code{\link{MultiFRM}}.
#'
#' @param X_list A list of length \eqn{S} of numeric response matrices. Each
#'   element has \eqn{n_s} rows and a common number of columns \eqn{p}.
#' @param Z_list A list of length \eqn{S} of numeric predictor matrices. Each
#'   element has \eqn{n_s} rows and a common number of columns \eqn{q}.
#'   Row counts must match the corresponding element of \code{X_list}.
#' @param rank_beta Integer. Rank used in the truncated SVD projection of the
#'   coefficient estimate. Defaults to \code{3L}.
#' @param r_shared Integer. Number of shared latent factors across all
#'   studies. Defaults to \code{3L}.
#' @param r_specific Integer vector of length 1 or \eqn{S}. Number of
#'   study-specific latent factors per study. Length 1 is recycled. Defaults
#'   to \code{rep(2L, length(X_list))}.
#' @param study_weights Optional numeric vector of length \eqn{S} giving
#'   nonnegative study weights. Defaults to \code{NULL}, which gives equal
#'   weights. Common choice in simulation studies:
#'   \code{table(nrow) / sum(nrow)}.
#' @param tau_pilot Numeric. Huber threshold used in the pilot regression.
#'   Defaults to \code{1.345}, which corresponds to 95\% efficiency under
#'   Gaussian noise. Simulation studies often use
#'   \code{1.345 * 2 = 2.69} to be extra conservative against outliers.
#' @param tau_final Numeric. Huber threshold used in the final regression.
#'   Defaults to \code{1.345}.
#' @param tau_cov_multiplier Numeric. Multiplicative factor applied to the
#'   automatic Huber threshold in the covariance step. Defaults to
#'   \code{1.0}.
#' @param ridge_pilot Numeric. Ridge penalty in the pilot regression.
#'   Defaults to \code{1e-4}.
#' @param ridge_final Numeric. Ridge penalty in the final regression.
#'   Defaults to \code{1e-4}.
#' @param psd_floor Numeric. Eigenvalue floor for the positive-semidefinite
#'   projection of the robust covariance estimate. Defaults to \code{0}. A
#'   small positive value (e.g. \code{1e-8}) is safer in low-signal regimes
#'   because the downstream factor-space extraction uses the top
#'   eigenvectors, and a slightly inflated spectrum stabilizes them.
#' @param max_iter Integer. Maximum IRLS iterations per response column.
#'   Defaults to \code{50L}.
#' @param tol Numeric. Convergence threshold on the relative 2-norm change
#'   of the coefficient vector within one IRLS run. Defaults to
#'   \code{1e-6}.
#' @param refit_loading_spaces Logical. If \code{TRUE} (default), the loading
#'   spaces are recomputed from the residuals of the first-pass fit and the
#'   regression is repeated. This improves finite-sample accuracy at the cost
#'   of one extra robust covariance estimation per study.
#'
#' @return A named list with the following components:
#' \describe{
#'   \item{Beta_hat}{Robust low-rank coefficient estimate in \eqn{p \times q}
#'     convention. The robust covariance model assumes
#'     \eqn{X \approx Z \mathrm{Beta}^\top}.}
#'   \item{Beta_tilde}{The unprojected robust coefficient estimate used as
#'     input to the truncated SVD.}
#'   \item{A_hat}{Estimated shared loading matrix (\eqn{p \times r_shared}),
#'     scaled by \eqn{\sqrt{p}}.}
#'   \item{B_hat}{List of study-specific loading matrices
#'     (\eqn{p \times r_specific[s]}).}
#'   \item{F_hat}{List of shared factor scores
#'     (\eqn{n_s \times r_shared}).}
#'   \item{H_hat}{List of study-specific factor scores
#'     (\eqn{n_s \times r_specific[s]}).}
#'   \item{A_basis}{The orthonormal basis of the shared factor space, before
#'     \eqn{\sqrt{p}} scaling. Useful for diagnostics; \code{A_hat} is what
#'     most downstream analyses should use.}
#' }
#'
#' @details
#' **Robustness.** The estimator replaces the least-squares regression step
#' by a Huber M-estimator solved with iteratively reweighted least squares,
#' and replaces the sample covariance of the residuals with an adaptive Huber
#' covariance (truncated cross-products, with the truncation threshold set
#' by the per-column MAD). This combination is consistent under heavy-tailed
#' errors and tolerates a fraction of outliers of order
#' \eqn{O(1/\sqrt{\log p})}.
#'
#' **Low-rank structure.** The coefficient estimate is projected onto the
#' rank-\code{rank_beta} set via a truncated SVD. The \pkg{irlba} package is
#' used when the target rank is small relative to the matrix size; otherwise
#' the function falls back to a dense SVD / eigendecomposition.
#'
#' **Factor spaces.** Study-specific residual covariances are computed from
#' the robust residuals, and the shared factor space is obtained from a
#' study-weighted average of their projection matrices. Study-specific
#' loadings are the top eigenvectors of the shared-complement projection of
#' each study-specific residual covariance.
#'
#' @section Dependencies:
#' This function requires the \pkg{irlba} package at runtime. It must be
#' declared in your package's \code{DESCRIPTION} under \code{Imports:} and
#' imported in \code{NAMESPACE} (typically via
#' \code{@importFrom irlba irlba} in a package-level Roxygen block).
#'
#' @seealso \code{\link{MultiFRM}} for the non-robust estimator;
#'   \code{\link{generate_robust_data}} for a generator with heavy-tailed
#'   and outlier configurations.
#'
#' @examples
#' # Small fast example, suitable for CRAN checks.
#' # Generate data with heavy-tailed noise using the built-in generator.
#' dat <- generate_robust_data(
#'   S = 2, n = 80, p = 20, q = 8,
#'   rank_beta = 2, r_shared = 2, r_specific = c(1, 1),
#'   error_type = "heavy_tailed", t_df = 3,
#'   seed = 1
#' )
#'
#' fit <- MultiFRM.Robust(
#'   X_list = dat$X_list,
#'   Z_list = dat$Z_list,
#'   rank_beta = 2L,
#'   r_shared = 2L,
#'   r_specific = c(1L, 1L),
#'   max_iter = 10L
#' )
#' names(fit)
#'
#' \donttest{
#' # Heavier setting with outliers
#' dat_out <- generate_robust_data(
#'   S = 2, n = 150, p = 60, q = 20,
#'   rank_beta = 3, r_shared = 3, r_specific = c(2, 2),
#'   error_type = "outlier", outlier_prob = 0.05, outlier_scale = 10,
#'   seed = 2
#' )
#'
#' fit_out <- MultiFRM.Robust(
#'   X_list = dat_out$X_list,
#'   Z_list = dat_out$Z_list,
#'   rank_beta = 3L,
#'   r_shared = 3L,
#'   r_specific = c(2L, 2L),
#'   tau_pilot = 1.345 * 2,
#'   tau_final = 1.345 * 2
#' )
#' }
#' @export
MultiFRM.Robust <- function(
    X_list,
    Z_list,
    rank_beta = 3L,
    r_shared = 3L,
    r_specific = rep(2L, length(X_list)),
    study_weights = NULL,
    tau_pilot = 1.345,
    tau_final = 1.345,
    tau_cov_multiplier = 1.0,
    ridge_pilot = 1e-4,
    ridge_final = 1e-4,
    psd_floor = 0.0,
    max_iter = 50L,
    tol = 1e-6,
    refit_loading_spaces = TRUE
) {
  # ---- Input validation ----------------------------------------------------
  if (!is.list(X_list) || length(X_list) == 0L) {
    stop("`X_list` must be a non-empty list of numeric matrices.", call. = FALSE)
  }
  if (!is.list(Z_list) || length(Z_list) != length(X_list)) {
    stop("`Z_list` must be a list of the same length as `X_list`.", call. = FALSE)
  }
  S <- length(X_list)

  for (s in seq_len(S)) {
    if (!is.matrix(X_list[[s]]) || !is.numeric(X_list[[s]])) {
      stop(sprintf("`X_list[[%d]]` must be a numeric matrix.", s), call. = FALSE)
    }
    if (!is.matrix(Z_list[[s]]) || !is.numeric(Z_list[[s]])) {
      stop(sprintf("`Z_list[[%d]]` must be a numeric matrix.", s), call. = FALSE)
    }
    if (nrow(X_list[[s]]) != nrow(Z_list[[s]])) {
      stop(sprintf(
        "`X_list[[%d]]` and `Z_list[[%d]]` must have the same number of rows.",
        s, s
      ), call. = FALSE)
    }
    if (s > 1L) {
      if (ncol(X_list[[s]]) != ncol(X_list[[1L]])) {
        stop("All elements of `X_list` must have the same number of columns.",
             call. = FALSE)
      }
      if (ncol(Z_list[[s]]) != ncol(Z_list[[1L]])) {
        stop("All elements of `Z_list` must have the same number of columns.",
             call. = FALSE)
      }
    }
  }

  if (!is.numeric(rank_beta) || length(rank_beta) != 1L || rank_beta < 1) {
    stop("`rank_beta` must be a positive integer.", call. = FALSE)
  }
  if (!is.numeric(r_shared) || length(r_shared) != 1L || r_shared < 0) {
    stop("`r_shared` must be a nonnegative integer.", call. = FALSE)
  }
  if (!is.numeric(r_specific) || !length(r_specific) %in% c(1L, S) ||
      any(r_specific < 0)) {
    stop("`r_specific` must be a nonnegative integer vector of length 1 or S.",
         call. = FALSE)
  }
  r_specific <- rep_len(as.integer(r_specific), S)

  if (r_shared + max(r_specific) > ncol(X_list[[1L]])) {
    stop("`r_shared + max(r_specific)` cannot exceed `p`.", call. = FALSE)
  }

  for (nm in c("tau_pilot", "tau_final", "tau_cov_multiplier",
               "ridge_pilot", "ridge_final", "tol")) {
    val <- get(nm)
    if (!is.numeric(val) || length(val) != 1L || !is.finite(val) || val < 0) {
      stop(sprintf("`%s` must be a finite nonnegative scalar.", nm),
           call. = FALSE)
    }
  }
  if (!is.numeric(psd_floor) || length(psd_floor) != 1L ||
      !is.finite(psd_floor) || psd_floor < 0) {
    stop("`psd_floor` must be a finite nonnegative scalar.", call. = FALSE)
  }
  if (!is.numeric(max_iter) || length(max_iter) != 1L || max_iter < 1) {
    stop("`max_iter` must be a positive integer.", call. = FALSE)
  }
  if (!is.logical(refit_loading_spaces) || length(refit_loading_spaces) != 1L ||
      is.na(refit_loading_spaces)) {
    stop("`refit_loading_spaces` must be a single logical value.",
         call. = FALSE)
  }

  if (!is.null(study_weights)) {
    if (!is.numeric(study_weights) || length(study_weights) != S) {
      stop("`study_weights` must be a numeric vector of length S.",
           call. = FALSE)
    }
    if (any(!is.finite(study_weights)) || any(study_weights < 0)) {
      stop("`study_weights` must be finite and nonnegative.", call. = FALSE)
    }
    if (sum(study_weights) <= 0) {
      stop("At least one study weight must be positive.", call. = FALSE)
    }
    study_weights <- as.numeric(study_weights)
  }

  # ---- Dispatch to compiled backend ---------------------------------------
  tic <- proc.time()
  res <- .robust_multifrm_irlba_cpp(
    X_list               = X_list,
    Z_list               = Z_list,
    rank_beta            = as.integer(rank_beta),
    r_shared             = as.integer(r_shared),
    r_specific           = as.integer(r_specific),
    study_weights_in     = study_weights,
    tau_pilot            = as.numeric(tau_pilot),
    tau_final            = as.numeric(tau_final),
    tau_cov_multiplier   = as.numeric(tau_cov_multiplier),
    ridge_pilot          = as.numeric(ridge_pilot),
    ridge_final          = as.numeric(ridge_final),
    psd_floor            = as.numeric(psd_floor),
    max_iter             = as.integer(max_iter),
    tol                  = as.numeric(tol),
    refit_loading_spaces = refit_loading_spaces
  )
  toc <- proc.time()
  res$time.use <- toc[3] - tic[3]
  return(res)
}



#' Multi-study FRM Estimation with Missing Data (Intersection Method)
#'
#' Estimates a multi-study factor regression model when the response matrix
#' \eqn{X} and/or the predictor matrix \eqn{Z} contain missing entries under a
#' Missing Completely At Random (MCAR) mechanism. The method combines a
#' pairwise inverse-probability-weighted (IPW) moment estimator with
#' low-rank factor structure across studies.
#'
#' @param X_list A list of length \eqn{S} of numeric matrices. Each element is
#'   the response matrix for one study, with \eqn{n_s} rows and a common number
#'   of columns \eqn{p}. Missing entries should be coded as \code{NA} or
#'   \code{NaN}.
#' @param Z_list A list of length \eqn{S} of numeric matrices. Each element is
#'   the predictor matrix for one study, with \eqn{n_s} rows and a common
#'   number of columns \eqn{q}. Missing entries should be coded as \code{NA}
#'   or \code{NaN}. Must have the same number of rows as the corresponding
#'   element of \code{X_list}.
#' @param study_weights Optional numeric vector of length \eqn{S} giving
#'   nonnegative study weights. Defaults to \code{NULL}, in which case all
#'   studies receive equal weight. The weights are normalized internally.
#' @param rank_beta Integer. Rank used in the final low-rank projection of the
#'   regression coefficient matrix. Only used when \code{high_dim = TRUE}.
#'   Defaults to \code{3}.
#' @param r_shared Integer. Number of shared latent factors across all studies.
#'   Defaults to \code{3}.
#' @param r_specific Integer vector of length 1 or \eqn{S}. Number of
#'   study-specific latent factors. If length 1 and \eqn{S > 1}, the value is
#'   recycled across studies. Defaults to \code{c(2)}.
#' @param high_dim Logical. If \code{TRUE} (default), the final coefficient
#'   matrix is projected onto a rank-\code{rank_beta} matrix. If \code{FALSE},
#'   the unprojected estimate is returned.
#' @param ridge_pilot Numeric. Ridge penalty used in the pilot estimators.
#'   Defaults to \code{1e-3}.
#' @param ridge_final Numeric. Ridge penalty used in the final estimator.
#'   Defaults to \code{1e-6}.
#' @param factor_ridge Numeric. Ridge penalty used when estimating factor
#'   scores. Defaults to \code{1e-6}.
#' @param pilot_shrinkage Numeric in \eqn{[0, 1]}. Shrinkage of the
#'   study-specific pilot toward the pooled pilot. \code{0} uses the pooled
#'   pilot, \code{1} uses the study-specific pilot. Defaults to \code{1}.
#' @param covariance_eigen_floor Numeric. Eigenvalue floor applied when
#'   projecting pairwise covariance matrices onto the positive
#'   semi-definite cone. Defaults to \code{1e-8}.
#' @param min_pair_count Integer. Minimum number of jointly observed pairs
#'   required to compute an entry of the pairwise covariance. Defaults to
#'   \code{3}.
#'
#' @return A named list with the following components:
#' \describe{
#'   \item{Beta_hat}{The estimated coefficient matrix in \eqn{q \times p}
#'     convention, so that \eqn{X \approx Z \mathrm{Beta\_hat}}.}
#'   \item{Beta_hat_p_by_q}{The estimated coefficient matrix in \eqn{p \times q}
#'     convention.}
#'   \item{Beta_tilde_p_by_q}{The unprojected coefficient estimate in
#'     \eqn{p \times q} convention.}
#'   \item{A_hat}{The estimated shared loading matrix (\eqn{p \times r_shared}),
#'     scaled by \eqn{\sqrt{p}}.}
#'   \item{B_hat}{A list of study-specific loading matrices
#'     (\eqn{p \times r_specific[s]}), scaled by \eqn{\sqrt{p}}.}
#'   \item{F_hat}{A list of estimated shared factor score matrices
#'     (\eqn{n_s \times r_shared}).}
#'   \item{H_hat}{A list of estimated study-specific factor score matrices
#'     (\eqn{n_s \times r_specific[s]}).}
#'   \item{U_hat}{A list of full orthonormal bases for the residual factor
#'     spaces.}
#'   \item{residual_cov}{A list of estimated residual covariance matrices.}
#'   \item{pilot_beta_p_by_q}{A list of pilot coefficient estimates in
#'     \eqn{p \times q} convention.}
#'   \item{study_weights}{The normalized study weights used in estimation.}
#' }
#'
#' @details
#' The estimator proceeds in four steps:
#' \enumerate{
#'   \item Pairwise IPW moments \eqn{\hat\Sigma_{xz}}, \eqn{\hat\Sigma_{zz}},
#'     and \eqn{\hat\Sigma_{xx}} are computed using only jointly observed
#'     entries, with denominators given by joint observation counts.
#'   \item Pilot estimators of the coefficient matrix are obtained via a
#'     ridge-regularized generalized least squares fit, and the residual
#'     covariance is used to estimate the latent factor spaces.
#'   \item The final coefficient estimate combines study-specific orthogonal
#'     projections of \eqn{\hat\Sigma_{xz}}.
#'   \item Shared and study-specific loadings and factor scores are recovered
#'     from the final residual covariance.
#' }
#'
#' The function requires at least one observed entry per column of \code{X}
#' and \code{Z} within each study, and at least \code{min_pair_count} jointly
#' observed pairs for each column pair used in the covariance estimation.
#'
#' @references
#' Add the manuscript reference here.
#'
#' @seealso \code{\link{missing_x_multifrm_alternating_cpp}} for the
#'   alternating estimator when \eqn{Z} is fully observed.
#'
#' @examples
#' \donttest{
#' # Generate data with missing entries in both X and Z.
#' dat <- generate_data_miss(
#'   S = 2, n = 80, p = 20, q = 5,
#'   rank_beta = 2, r_shared = 2, r_specific = c(1, 1),
#'   missing_case = "both",
#'   missing_rate_x = 0.1, missing_rate_z = 0.1,
#'   seed = 1
#' )
#'
#' fit <- MultiFRM.Miss(
#'   X_list = dat$X_list,
#'   Z_list = dat$Z_list,
#'   rank_beta = 2,
#'   r_shared = 2,
#'   r_specific = 1
#' )
#' str(fit, max.level = 1)
#' }
#' @export
MultiFRM.Miss <- function(
    X_list,
    Z_list,
    study_weights = NULL,
    rank_beta = 3L,
    r_shared = 3L,
    r_specific = 2L,
    high_dim = TRUE,
    ridge_pilot = 1e-3,
    ridge_final = 1e-6,
    factor_ridge = 1e-6,
    pilot_shrinkage = 1,
    covariance_eigen_floor = 1e-8,
    min_pair_count = 3L
) {
  # ---- Input validation ----------------------------------------------------
  if (!is.list(X_list) || length(X_list) == 0L) {
    stop("`X_list` must be a non-empty list of numeric matrices.", call. = FALSE)
  }
  if (!is.list(Z_list) || length(Z_list) != length(X_list)) {
    stop("`Z_list` must be a list of the same length as `X_list`.", call. = FALSE)
  }
  S <- length(X_list)
  for (s in seq_len(S)) {
    if (!is.matrix(X_list[[s]]) || !is.numeric(X_list[[s]])) {
      stop(sprintf("`X_list[[%d]]` must be a numeric matrix.", s), call. = FALSE)
    }
    if (!is.matrix(Z_list[[s]]) || !is.numeric(Z_list[[s]])) {
      stop(sprintf("`Z_list[[%d]]` must be a numeric matrix.", s), call. = FALSE)
    }
    if (nrow(X_list[[s]]) != nrow(Z_list[[s]])) {
      stop(sprintf(
        "`X_list[[%d]]` and `Z_list[[%d]]` must have the same number of rows.",
        s, s
      ), call. = FALSE)
    }
  }

  if (!is.null(study_weights)) {
    if (!is.numeric(study_weights) || length(study_weights) != S) {
      stop("`study_weights` must be a numeric vector of length S.", call. = FALSE)
    }
    if (any(!is.finite(study_weights)) || any(study_weights < 0)) {
      stop("`study_weights` must be finite and nonnegative.", call. = FALSE)
    }
    if (sum(study_weights) <= 0) {
      stop("At least one study weight must be positive.", call. = FALSE)
    }
    study_weights <- as.numeric(study_weights)
  }

  if (!is.numeric(rank_beta) || length(rank_beta) != 1L || rank_beta < 0) {
    stop("`rank_beta` must be a nonnegative integer.", call. = FALSE)
  }
  if (!is.numeric(r_shared) || length(r_shared) != 1L || r_shared < 0) {
    stop("`r_shared` must be a nonnegative integer.", call. = FALSE)
  }
  if (!is.numeric(r_specific) || !length(r_specific) %in% c(1L, S)) {
    stop("`r_specific` must be a nonnegative integer vector of length 1 or S.",
         call. = FALSE)
  }
  if (any(r_specific < 0)) {
    stop("`r_specific` must contain nonnegative integers.", call. = FALSE)
  }
  if (!is.logical(high_dim) || length(high_dim) != 1L || is.na(high_dim)) {
    stop("`high_dim` must be a single logical value.", call. = FALSE)
  }
  if (!is.numeric(pilot_shrinkage) || length(pilot_shrinkage) != 1L ||
      pilot_shrinkage < 0 || pilot_shrinkage > 1) {
    stop("`pilot_shrinkage` must be a single numeric value in [0, 1].",
         call. = FALSE)
  }
  if (!is.numeric(min_pair_count) || length(min_pair_count) != 1L ||
      min_pair_count < 1) {
    stop("`min_pair_count` must be a positive integer.", call. = FALSE)
  }
  tic <- proc.time()
  # ---- Call compiled backend ----------------------------------------------
  res <- missing_multifrm_intersection_cpp(
    X_list                = X_list,
    Z_list                = Z_list,
    study_weights         = study_weights,
    rank_beta             = as.integer(rank_beta),
    r_shared              = as.integer(r_shared),
    r_specific            = as.integer(r_specific),
    high_dim              = high_dim,
    ridge_pilot           = as.numeric(ridge_pilot),
    ridge_final           = as.numeric(ridge_final),
    factor_ridge          = as.numeric(factor_ridge),
    pilot_shrinkage       = as.numeric(pilot_shrinkage),
    covariance_eigen_floor = as.numeric(covariance_eigen_floor),
    min_pair_count        = as.integer(min_pair_count)
  )
  toc <- proc.time()
  res$time.use <- toc[3] - tic[3]
  return(res)
}




#' Distributed Two-Round Multi-study Factor Regression Model
#'
#' Fits the distributed MultiFRM estimator of the form
#' \deqn{X_s = Z_s \Beta^\top + F_s A^\top + H_s B_s^\top + E_s}
#' under a communication-efficient, two-round protocol. Center \eqn{s}
#' computes local second-order moments and a local ridge pilot estimator,
#' transmits a \eqn{p \times q} summary \eqn{M_s} and a \eqn{q \times q}
#' summary \eqn{G_s}, and never sends individual-level data. The coordinator
#' aggregates to obtain \eqn{\hat\Beta}, broadcasts it back, and a second
#' communication round returns the local subspaces needed to recover the
#' shared and study-specific loadings.
#'
#' @param X_list A list of length \eqn{S} of numeric response matrices. Each
#'   element has \eqn{n_s} rows and a common number of columns \eqn{p}.
#' @param Z_list A list of length \eqn{S} of numeric predictor matrices. Each
#'   element has \eqn{n_s} rows and a common number of columns \eqn{q}.
#'   Row counts must match the corresponding element of \code{X_list}.
#' @param rank_beta Integer. Rank used in the low-rank spectral projection of
#'   the aggregated coefficient estimate. Defaults to \code{3L}.
#' @param r_shared Integer. Number of shared latent factors across all
#'   studies. Defaults to \code{3L}.
#' @param r_specific Integer vector of length 1 or \eqn{S}. Number of
#'   study-specific latent factors per study. Recycled to length \eqn{S} when
#'   needed. Defaults to \code{rep(2L, length(X_list))}.
#' @param study_weights Optional numeric vector of length \eqn{S} giving
#'   nonnegative center weights. Defaults to \code{NULL}, in which case the
#'   empirical sample-size weights \eqn{n_s / N} are used. When supplied,
#'   they are also used in the second-round aggregation of shared loadings.
#' @param lambda_pilot Numeric. Ridge penalty in the local pilot regression.
#'   Defaults to \code{1e-6}, matching the C++ default. The simulation script
#'   uses \code{1e-4}; either is acceptable — larger values add more
#'   shrinkage at the cost of bias in the pilot step.
#' @param lambda_final Numeric. Ridge penalty used in the coordinator-side
#'   aggregation \eqn{\hat\Beta = M (G + \lambda_N I)^{-1}}. Defaults to
#'   \code{1e-6}.
#'
#' @return A named list with the following components:
#' \describe{
#'   \item{Beta_tilde}{Unprojected coefficient estimate from the coordinator,
#'     in \eqn{p \times q} convention.}
#'   \item{Beta_hat}{Low-rank projected coefficient estimate in \eqn{p \times
#'     q} convention (the computational convention is \eqn{X \approx Z
#'     \mathrm{Beta\_hat}^\top}).}
#'   \item{A_hat}{Estimated shared loading matrix (\eqn{p \times r_shared}),
#'     scaled by \eqn{\sqrt{p}}.}
#'   \item{B_list}{List of \eqn{S} study-specific loading matrices
#'     (\eqn{p \times r_specific[s]}).}
#'   \item{F_list}{List of \eqn{S} shared factor score matrices
#'     (\eqn{n_s \times r_shared}).}
#'   \item{H_list}{List of \eqn{S} study-specific factor score matrices
#'     (\eqn{n_s \times r_specific[s]}).}
#'   \item{pilot_beta}{List of \eqn{S} local pilot coefficient estimates.}
#'   \item{settings}{Named list recording \code{rank_beta}, \code{r_shared},
#'     \code{r_specific}, \code{study_weights}, \code{lambda_pilot}, and
#'     \code{lambda_final}.}
#' }
#'
#' @details
#' **Distributed protocol.** Each of the \eqn{S} centers returns only two
#' matrices to the coordinator: the summary
#' \deqn{M_s = \omega_s P_s^\perp \hat\Sigma_{xz,s},
#'       \qquad G_s = \omega_s \hat\Sigma_{zz,s},}
#' where \eqn{P_s^\perp} is the orthogonal projector onto the complement of
#' the leading \eqn{r + r_s} eigenspace of the local residual covariance.
#' These are combined at the coordinator as
#' \deqn{\hat\Beta = \Big(\sum_s M_s\Big) \Big(\sum_s G_s + \lambda_N I_q
#'   \Big)^{-1},}
#' followed by a rank-\code{rank_beta} spectral projection. A second round
#' collects \eqn{U_{\hat s}} from each center; the coordinator averages the
#' projection matrices and extracts the shared factor basis.
#'
#' **Privacy / communication.** The protocol never transfers \eqn{X_s} or
#' \eqn{Z_s} between centers and the coordinator; it transfers only
#' \eqn{p \times q} and \eqn{q \times q} summary matrices per round. This is
#' the distributed analogue of \code{\link{MultiFRM}}.
#'
#' **Runtime dependency.** The C++ backend uses \pkg{irlba} for truncated SVD
#' and eigendecomposition. The package must list \pkg{irlba} under
#' \code{Imports:} in \code{DESCRIPTION} and import \code{irlba} in
#' \code{NAMESPACE} (typically through a package-level Roxygen block).
#'
#' @section Assumptions about the C++ backend:
#' The dispatcher calls \code{.distributed_multifrm_cpp} and assumes the
#' returned list contains the fields described under \emph{Value}. If you
#' later rename the C++ export, update the dispatch line at the bottom of
#' the function accordingly.
#'
#' @seealso \code{\link{MultiFRM}} for the centralized non-robust estimator;
#'   \code{\link{robust_multifrm_irlba}} for the robust estimator;
#'   \code{\link{generate_data}} and \code{\link{generate_data_miss}} for
#'   data generators.
#'
#' @examples
#' # Small fast example
#' # Use the built-in data generator to create a multi-study dataset.
#' dat <- generate_data(
#'   S = 2, n = 60, p = 20, q = 8,
#'   rank_beta = 2, r_shared = 2, r_specific = c(1, 1),
#'   seed = 1
#' )
#'
#' fit <- MultiFRM.Distributed(
#'   X_list = dat$X_list,
#'   Z_list = dat$Z_list,
#'   rank_beta = 2L,
#'   r_shared = 2L,
#'   r_specific = c(1L, 1L),
#'   lambda_pilot = 1e-4,
#'   lambda_final = 1e-4
#' )
#'
#' names(fit)
#' str(fit, max.level = 1)
#'
#' \donttest{
#' #  larger n and p (exercise irlba).
#' dat_big <- generate_data(
#'   S = 2, n = 100, p = 200, q = 80,
#'   rank_beta = 2, r_shared = 2, r_specific = c(1, 1),
#'   seed = 1
#' )
#'
#' fit_big <- MultiFRM.Distributed(
#'   X_list = dat_big$X_list,
#'   Z_list = dat_big$Z_list,
#'   rank_beta = 3L,
#'   r_shared = 3L,
#'   r_specific = c(2L, 2L, 2L),
#'   lambda_pilot = 1e-4,
#'   lambda_final = 1e-4
#' )
#' }
#' @export
MultiFRM.Distributed <- function(
    X_list,
    Z_list,
    rank_beta = 3L,
    r_shared = 3L,
    r_specific = rep(2L, length(X_list)),
    study_weights = NULL,
    lambda_pilot = 1e-6,
    lambda_final = 1e-6
) {
  # ---- Input validation ----------------------------------------------------
  if (!is.list(X_list) || length(X_list) == 0L) {
    stop("`X_list` must be a non-empty list of numeric matrices.", call. = FALSE)
  }
  if (!is.list(Z_list) || length(Z_list) != length(X_list)) {
    stop("`Z_list` must be a list of the same length as `X_list`.", call. = FALSE)
  }
  S <- length(X_list)

  for (s in seq_len(S)) {
    if (!is.matrix(X_list[[s]]) || !is.numeric(X_list[[s]])) {
      stop(sprintf("`X_list[[%d]]` must be a numeric matrix.", s), call. = FALSE)
    }
    if (!is.matrix(Z_list[[s]]) || !is.numeric(Z_list[[s]])) {
      stop(sprintf("`Z_list[[%d]]` must be a numeric matrix.", s), call. = FALSE)
    }
    if (nrow(X_list[[s]]) != nrow(Z_list[[s]])) {
      stop(sprintf(
        "`X_list[[%d]]` and `Z_list[[%d]]` must have the same number of rows.",
        s, s
      ), call. = FALSE)
    }
    if (s > 1L) {
      if (ncol(X_list[[s]]) != ncol(X_list[[1L]])) {
        stop("All elements of `X_list` must have the same number of columns.",
             call. = FALSE)
      }
      if (ncol(Z_list[[s]]) != ncol(Z_list[[1L]])) {
        stop("All elements of `Z_list` must have the same number of columns.",
             call. = FALSE)
      }
    }
  }

  if (!is.numeric(rank_beta) || length(rank_beta) != 1L || rank_beta < 1) {
    stop("`rank_beta` must be a positive integer.", call. = FALSE)
  }
  if (!is.numeric(r_shared) || length(r_shared) != 1L || r_shared < 0) {
    stop("`r_shared` must be a nonnegative integer.", call. = FALSE)
  }
  if (!is.numeric(r_specific) || !length(r_specific) %in% c(1L, S) ||
      any(r_specific < 0)) {
    stop("`r_specific` must be a nonnegative integer vector of length 1 or S.",
         call. = FALSE)
  }
  r_specific <- rep_len(as.integer(r_specific), S)

  p <- ncol(X_list[[1L]])
  if (r_shared + max(r_specific) > p) {
    stop("`r_shared + max(r_specific)` cannot exceed `p`.", call. = FALSE)
  }
  if (rank_beta > min(p, ncol(Z_list[[1L]]))) {
    stop("`rank_beta` cannot exceed min(p, q).", call. = FALSE)
  }

  if (!is.numeric(lambda_pilot) || length(lambda_pilot) != 1L ||
      !is.finite(lambda_pilot) || lambda_pilot < 0) {
    stop("`lambda_pilot` must be a finite nonnegative scalar.", call. = FALSE)
  }
  if (!is.numeric(lambda_final) || length(lambda_final) != 1L ||
      !is.finite(lambda_final) || lambda_final < 0) {
    stop("`lambda_final` must be a finite nonnegative scalar.", call. = FALSE)
  }

  if (!is.null(study_weights)) {
    if (!is.numeric(study_weights) || length(study_weights) != S) {
      stop("`study_weights` must be a numeric vector of length S.",
           call. = FALSE)
    }
    if (any(!is.finite(study_weights)) || any(study_weights < 0)) {
      stop("`study_weights` must be finite and nonnegative.", call. = FALSE)
    }
    if (sum(study_weights) <= 0) {
      stop("At least one study weight must be positive.", call. = FALSE)
    }
    study_weights <- as.numeric(study_weights)
  }

  # ---- Dispatch to compiled backend ---------------------------------------
  tic <- proc.time()
  res <- .distributed_multifrm_cpp(
    X_list           = X_list,
    Z_list           = Z_list,
    rank_beta        = as.integer(rank_beta),
    r_shared         = as.integer(r_shared),
    r_specific       = as.integer(r_specific),
    study_weights_in = study_weights,
    lambda_pilot     = as.numeric(lambda_pilot),
    lambda_final     = as.numeric(lambda_final)
  )
  toc <- proc.time()
  res$time.use <- toc[3] - tic[3]
  return(res)
}

#' Select Tuning Parameters for the Multi-study Factor Regression Model
#'
#' Estimates the ranks \eqn{r} (shared), \eqn{r_s} (study-specific), and
#' \eqn{d} (coefficient) for the MultiFRM family of estimators using
#' regularized eigenvalue-ratio and singular-value-ratio selection. The
#' procedure has three stages:
#' \enumerate{
#'   \item For each study, a local ridge pilot is fit, the residual
#'     covariance is computed, and the total latent rank \eqn{r + r_s} is
#'     chosen by maximization of the regularized eigenvalue-ratio sequence
#'     \eqn{(\lambda_k + \gamma_s)/(\lambda_{k+1} + \gamma_s)}.
#'   \item The shared rank \eqn{r} is obtained from a near-one threshold
#'     \eqn{\tau_n} applied to the study-weighted average projection matrix.
#'   \item After projecting out the estimated factor spaces, the full-sample
#'     coefficient is recovered and the coefficient rank \eqn{d} is chosen
#'     by a regularized singular-value-ratio sequence with regularizer
#'     \eqn{\gamma_\beta}.
#' }
#'
#' @param X_list A list of length \eqn{S} of numeric response matrices, each
#'   \eqn{n_s \times p}. Matrices must be complete (no \code{NA}); they are
#'   centered column-wise by the function.
#' @param Z_list A list of length \eqn{S} of numeric predictor matrices, each
#'   \eqn{n_s \times q}. Must have the same row counts as \code{X_list}.
#' @param r_shared_max Integer. Upper bound on the shared rank \eqn{r}.
#'   Defaults to \code{10L}.
#' @param r_specific_max Integer. Upper bound on each study-specific rank
#'   \eqn{r_s}. Defaults to \code{5L}.
#' @param rank_beta_max Integer. Upper bound on the coefficient rank
#'   \eqn{d}. Defaults to \code{10L}.
#' @param tau_n Numeric in \eqn{(0, 1)} or \code{NULL}. Threshold for the
#'   shared-rank selection step. If \code{NULL} (default), a theoretical
#'   data-adaptive threshold is computed. Eigenvalues of the average
#'   projection matrix exceeding \eqn{1 - \tau_n} count toward \eqn{r}.
#' @param high_dim Logical. If \code{TRUE}, the coefficient rank is chosen
#'   by the regularized singular-value-ratio rule. If \code{FALSE} (default),
#'   the full coefficient rank is retained.
#' @param lambda_ridge Numeric. Ridge penalty for the local pilot and for
#'   the full-sample factor-adjusted regression. Defaults to \code{1e-6}.
#' @param gamma_factor Numeric vector of length 1 or \eqn{S}, or \code{NULL}.
#'   Positive regularization values added to the residual eigenvalues. If
#'   \code{NULL} (default), theoretical values are computed adaptively based
#'   on sample sizes. If supplied, caps at 5.
#' @param gamma_beta Numeric or \code{NULL}. Positive regularization value
#'   added to the singular values of the coefficient matrix. Required when
#'   \code{high_dim = TRUE}. If \code{NULL} (default), a data-adaptive
#'   default is used.
#' @param seed Integer. Seed set before calling the C++ backend. Defaults to
#'   \code{1L}.
#'
#' @return A list with the following components:
#' \describe{
#'   \item{rank_beta}{Selected coefficient rank \eqn{\hat d}.}
#'   \item{r_hat}{Selected shared factor rank \eqn{\hat r}.}
#'   \item{rs_vec}{Integer vector of length \eqn{S} with selected
#'     study-specific ranks.}
#'   \item{total_rank}{Integer vector of length \eqn{S} with selected local
#'     total ranks \eqn{\hat r + \hat r_s}.}
#'   \item{sv_Beta}{Singular values of the factor-adjusted coefficient.}
#'   \item{beta_ratios}{Regularized singular-value ratios used for selecting
#'     \eqn{\hat d}.}
#'   \item{sv_Pmean}{Eigenvalues of the average projection matrix.}
#'   \item{Beta_tilde}{Factor-adjusted coefficient matrix, in \eqn{q \times p}
#'     convention.}
#'   \item{local_eigenvalues}{List of local residual eigenvalue vectors.}
#'   \item{local_ratios}{List of local eigenvalue-ratio vectors.}
#'   \item{local_candidate_max}{Integer vector of upper bounds used in each
#'     local selection.}
#'   \item{d_max_used}{Integer. Number of singular values used to compute the
#'     beta ratio sequence.}
#'   \item{gamma_factor}{Echo of the \code{gamma_factor} vector actually
#'     used (after recycling).}
#'   \item{gamma_beta}{Echo of \code{gamma_beta}.}
#'   \item{study_weights}{Empirical study weights \eqn{n_s / N}.}
#'   \item{time.use}{Wall-clock elapsed time of the backend call, in
#'     seconds.}
#'   \item{tuning}{A list containing all the theoretically computed or
#'     user-supplied tuning parameters.}
#' }
#'
#' @details
#' **Centering.** The backend assumes each matrix has zero column means.
#' This wrapper calls \code{scale(x, scale = FALSE)} on every element of
#' \code{X_list} and \code{Z_list}.
#'
#' **Low- vs high-dimensional regime.** When \code{high_dim = FALSE} and
#' \eqn{q < \min(100, N)}, the ridge penalty is set to zero inside the
#' wrapper, matching the low-dimensional asymptotics.
#'
#' **Theoretical tuning defaults.** If \code{gamma_factor}, \code{gamma_beta},
#' or \code{tau_n} are not supplied, the function computes them based on
#' the asymptotic scales \eqn{\eta_s = 1/p + 1/\sqrt{n_s} + q^2/n_s} and
#' the operator norm error scale \eqn{a_n}.
#'
#' @seealso \code{\link{MultiFRM}} and \code{\link{MultiFRM.Robust}}
#'   for the estimators that consume the selected ranks.
#' @examples
#' # Small fast example, suitable for CRAN checks.
#' dat <- generate_data(
#'   S = 2, n = 60, p = 20, q = 8,
#'   rank_beta = 2, r_shared = 2, r_specific = c(1, 1),
#'   seed = 1
#' )
#'
#' sel <- SelectParam.MultiFRM(
#'   X_list = dat$X_list,
#'   Z_list = dat$Z_list,
#'   r_shared_max = 3L,
#'   r_specific_max = 2L,
#'   rank_beta_max = 3L,
#'   high_dim = FALSE
#' )
#' sel$rank_beta
#' sel$r_hat
#'
#' \donttest{
#' # High-dimensional regime example
#' dat_hd <- generate_data(
#'   S = 2, n = 100, p = 200, q = 80,
#'   rank_beta = 2, r_shared = 2, r_specific = c(1, 1),
#'   seed = 1
#' )
#' sel_hd <- SelectParam.MultiFRM(
#'   X_list = dat_hd$X_list,
#'   Z_list = dat_hd$Z_list,
#'   r_shared_max = 3L,
#'   r_specific_max = 2L,
#'   rank_beta_max = 3L,
#'   high_dim = TRUE
#' )
#' sel_hd$rank_beta
#' }
#' @export
SelectParam.MultiFRM <- function(
    X_list,
    Z_list,
    r_shared_max = 10L,
    r_specific_max = 5L,
    rank_beta_max = 10L,
    tau_n = NULL,
    high_dim = FALSE,
    lambda_ridge = 1e-6,
    gamma_factor = NULL,
    gamma_beta = NULL,
    seed = 1L
) {
  # ---- 1. Input Validation -------------------------------------------------
  if (!is.list(X_list) || !is.list(Z_list) ||
      length(X_list) == 0L || length(X_list) != length(Z_list)) {
    stop("X_list and Z_list must be nonempty lists of equal length.", call. = FALSE)
  }

  S <- length(X_list)
  ns <- vapply(X_list, nrow, integer(1))
  p <- ncol(X_list[[1]])
  q <- ncol(Z_list[[1]])
  N <- sum(ns)

  for (s in seq_len(S)) {
    if (!is.matrix(X_list[[s]]) || !is.matrix(Z_list[[s]]) ||
        !is.numeric(X_list[[s]]) || !is.numeric(Z_list[[s]]) ||
        nrow(X_list[[s]]) != nrow(Z_list[[s]]) ||
        ncol(X_list[[s]]) != p || ncol(Z_list[[s]]) != q ||
        ns[s] < 2L ||
        any(!is.finite(X_list[[s]])) || any(!is.finite(Z_list[[s]]))) {
      stop("Each study must contain compatible, finite numeric matrices with at least 2 rows.", call. = FALSE)
    }
  }

  if (!is.numeric(r_shared_max) || length(r_shared_max) != 1L || r_shared_max < 0) {
    stop("`r_shared_max` must be a nonnegative integer.", call. = FALSE)
  }
  if (!is.numeric(r_specific_max) || length(r_specific_max) != 1L || r_specific_max < 0) {
    stop("`r_specific_max` must be a nonnegative integer.", call. = FALSE)
  }
  if (!is.numeric(rank_beta_max) || length(rank_beta_max) != 1L || rank_beta_max < 1) {
    stop("`rank_beta_max` must be a positive integer.", call. = FALSE)
  }
  if (!is.logical(high_dim) || length(high_dim) != 1L || is.na(high_dim)) {
    stop("`high_dim` must be a single logical value.", call. = FALSE)
  }
  if (length(lambda_ridge) != 1L || !is.finite(lambda_ridge) || lambda_ridge < 0) {
    stop("`lambda_ridge` must be finite and nonnegative.", call. = FALSE)
  }
  if (!is.numeric(seed) || length(seed) != 1L) {
    stop("`seed` must be an integer.", call. = FALSE)
  }
  if (p < 2) {
    stop("The C++ backend requires `p >= 2`.", call. = FALSE)
  }

  # ---- 2. Theoretical Scales -----------------------------------------------
  eta_s <- 1 / p + 1 / sqrt(ns) + q^2 / ns
  eta_n <- 0.1 * max(eta_s)

  # Unnormalized operator-norm error scale from the theorem.
  a_n <- sqrt(q / p) + sqrt(p * q / N) + lambda_ridge * sqrt(p * q) / N

  # ---- 3. Tuning Parameters (Adaptive Defaults) ----------------------------
  # 3a. gamma_factor
  if (is.null(gamma_factor)) {
    gamma_factor <- 1 * p * sqrt(eta_s)
    gamma_factor <- pmin(gamma_factor, 5)
  }
  if (!is.numeric(gamma_factor) || !length(gamma_factor) %in% c(1L, S) ||
      any(!is.finite(gamma_factor)) || any(gamma_factor <= 0)) {
    stop("`gamma_factor` must contain finite positive values of length 1 or S.", call. = FALSE)
  }
  gamma_factor <- rep(gamma_factor, length.out = S)

  # 3b. gamma_beta & adaptive ridge
  beta_signal_scale <- NA_real_
  if (high_dim) {
    if (is.null(gamma_beta)) {
      beta_signal_scale <- 0.1 * sqrt(p * q)
      gamma_beta <- 1 * sqrt(a_n * beta_signal_scale)
      gamma_beta <- min(gamma_beta, 5)
    }
    if (!is.numeric(gamma_beta) || length(gamma_beta) != 1L ||
        !is.finite(gamma_beta) || gamma_beta <= 0) {
      stop("`gamma_beta` must be a finite positive scalar when `high_dim = TRUE`.", call. = FALSE)
    }
  }else{
    gamma_beta <- 5
  }

  if (!high_dim && q < min(100, N)) {
    lambda_ridge <- 0
  }

  # 3c. tau_n
  if (is.null(tau_n)) {
    tau_n <- 0.1 * sqrt(eta_n)
    tau_n <- max(0.1, tau_n)
  }
  if (!is.numeric(tau_n) || length(tau_n) != 1L || !is.finite(tau_n) || tau_n <= 0 || tau_n >= 1) {
    stop("`tau_n` must be a scalar in (0, 1).", call. = FALSE)
  }

  # ---- 4. Center Data ------------------------------------------------------
  X_centered <- lapply(X_list, function(x) scale(x, center = TRUE, scale = FALSE))
  Z_centered <- lapply(Z_list, function(z) scale(z, center = TRUE, scale = FALSE))

  # ---- 5. RNG State Restoration --------------------------------------------
  old_seed <- if (exists(".Random.seed", envir = globalenv(), inherits = FALSE)) {
    get(".Random.seed", envir = globalenv(), inherits = FALSE)
  } else {
    NULL
  }
  on.exit({
    if (is.null(old_seed)) {
      if (exists(".Random.seed", envir = globalenv(), inherits = FALSE)) {
        rm(".Random.seed", envir = globalenv())
      }
    } else {
      assign(".Random.seed", old_seed, envir = globalenv())
    }
  }, add = TRUE)

  # ---- 6. Dispatch to C++ Backend ------------------------------------------
  set.seed(seed)
  tic <- proc.time()[["elapsed"]]

  fit <- selectParam_cpp(
    X_list        = X_centered,
    Z_list        = Z_centered,
    rank_beta_max = as.integer(rank_beta_max),
    r_shared_max  = as.integer(r_shared_max),
    r_specific_max = as.integer(r_specific_max),
    tau_n         = as.numeric(tau_n),
    high_dim      = high_dim,
    ridge         = as.numeric(lambda_ridge),
    gamma_factor  = as.numeric(gamma_factor),
    gamma_beta    = as.numeric(gamma_beta)
  )

  # ---- 7. Attach Metadata --------------------------------------------------
  fit$time.use <- unname(proc.time()[["elapsed"]] - tic)
  fit$tuning <- list(
    gamma_factor = gamma_factor,
    gamma_beta = gamma_beta,
    tau_n = tau_n,
    lambda_ridge = lambda_ridge,
    eta_s = eta_s,
    a_n = a_n,
    beta_signal_scale = beta_signal_scale
  )

  return(fit)
}
