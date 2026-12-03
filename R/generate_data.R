#' Generate Multi-study Factor Regression Data (Complete Observations)
#'
#' Simulates a multi-study factor regression model
#' \deqn{X_s = Z_s \Beta^\top + F_s A^\top + H_s B_s^\top + E_s,}
#' where \eqn{A} is a shared loading matrix orthogonal to each
#' study-specific \eqn{B_s}, and \eqn{\Beta} lies in the orthogonal complement
#' of \eqn{\mathrm{span}([A, B_1, \dots, B_S])} when
#' \code{parallel_strength = 0}. This is the complete-data sibling of
#' \code{\link{generate_data_miss}}, which additionally imposes MCAR
#' missingness and returns observation indicators.
#'
#' @param S Integer. Number of studies. Defaults to \code{3}.
#' @param n Integer. Number of observations per study. Defaults to
#'   \code{100}.
#' @param p Integer. Number of response columns. Defaults to \code{40}.
#' @param q Integer. Number of predictor columns. Defaults to \code{80}.
#' @param rank_beta Integer. Rank of the true coefficient matrix.
#'   Defaults to \code{3}.
#' @param r_shared Integer. Number of shared latent factors. Defaults to
#'   \code{3}.
#' @param r_specific Integer vector of length 1 or \eqn{S}. Number of
#'   study-specific latent factors per study. Length 1 is recycled.
#'   Defaults to \code{rep(2, S)}.
#' @param signal_factor Numeric. Signal scale of the shared loadings \eqn{A}.
#'   Defaults to \code{3}.
#' @param signal_specific Numeric. Signal scale of the study-specific
#'   loadings \eqn{B_s}. Defaults to \code{2}.
#' @param signal_reg Numeric. Inverse-scale of the regression coefficient
#'   matrix \eqn{\Beta}. Larger values produce smaller regression signal.
#'   Defaults to \code{3}.
#' @param sigma_eps Numeric. Standard deviation of the isotropic Gaussian
#'   noise \eqn{E_s}. Defaults to \code{1}.
#' @param parallel_strength Numeric in \eqn{[0, 1]}. Interpolates between
#'   the strict identifiability geometry
#'   \eqn{\mathrm{col}(\Beta) \perp \mathrm{span}(A, B_1, \dots, B_S)}
#'   (\code{0}, default) and the saturated setting with no such restriction
#'   (\code{1}).
#' @param signal_cov Numeric vector of length 1 or \eqn{S}. Study-specific
#'   multiplicative scalars applied to the shared latent factor \eqn{F_s}
#'   before it enters the response. Defaults to \code{rep(1, S)}.
#' @param q_f Numeric. Linear association strength between \eqn{Z} and the
#'   shared confounder. Defaults to \code{1}.
#' @param q_h Numeric. Linear association strength between \eqn{Z} and the
#'   study-specific confounder. Defaults to \code{1}.
#' @param relation_use Character. Form of the \eqn{Z \to (F, H)} relation.
#'   One of \code{"linear"} (default), \code{"sin"}, or
#'   \code{"polynomial"}.
#' @param seed Integer. RNG seed used when drawing the observed data.
#'   Defaults to \code{1}.
#'
#' @return A named list with the following components:
#' \describe{
#'   \item{X_list}{List of \eqn{S} response matrices
#'     (\eqn{n \times p}), fully observed.}
#'   \item{Xb_list}{List of \eqn{S} latent-signal-plus-noise matrices
#'     \eqn{F_s A^\top + H_s B_s^\top + E_s}.}
#'   \item{Xf_list}{List of \eqn{S} regression-plus-noise matrices
#'     \eqn{Z_s \Beta^\top + E_s}.}
#'   \item{Z_list}{List of \eqn{S} predictor matrices
#'     (\eqn{n \times q}), fully observed.}
#'   \item{Beta}{True coefficient matrix in \eqn{q \times p} convention
#'     (\eqn{X \approx Z \Beta}).}
#'   \item{A}{True shared loading matrix (\eqn{p \times r_shared}).}
#'   \item{B_list}{List of \eqn{S} study-specific loading matrices
#'     (\eqn{p \times r_s}).}
#'   \item{F_list}{List of \eqn{S} shared factor score matrices, each
#'     multiplied by \code{signal_cov[s]}.}
#'   \item{H_list}{List of \eqn{S} study-specific factor score matrices.}
#' }
#'
#' @details
#' The generator uses a fixed seed (\code{1}) for the model parameters
#' (\eqn{\Beta, A, \{B_s\}}), independent of \code{seed}. This matches the
#' original implementation and means the ground truth is stable across
#' calls; only the per-study data differ when \code{seed} is changed. If you
#' need fully independent ground truths, pass a different value by editing
#' the function or by wrapping it in a helper that re-seeds the R global
#' state. Making \code{parameter_seed} a formal argument would be a
#' breaking API change; the analogous argument is already available in
#' \code{\link{generate_data_miss}}.
#'
#' The argument \code{signal_cov} multiplies \eqn{F_s} **before**
#' \eqn{U_s = F_s A^\top + H_s B_s^\top} is formed, so study \eqn{s} with
#' \code{signal_cov[s] = c} has a shared latent signal scaled by \eqn{c}
#' relative to the others. (If you need the older behaviour in which
#' \code{signal_cov} only rescales the stored \code{F_list} but not
#' \eqn{X}, set \code{signal_cov = rep(1, S)} and rescale afterwards.)
#'
#' The function restores the caller's RNG state on exit, as required by
#' CRAN policy for functions with a \code{seed} argument.
#'
#' @seealso \code{\link{generate_data_miss}} for the missing-data variant;
#'   \code{\link{generate_robust_data}} for heavy-tailed and outlier
#'   noise; \code{\link{missing_multifrm_intersection_cpp}} and
#'   \code{\link{missing_x_multifrm_alternating_cpp}} for the estimators
#'   these generators target.
#'
#' @examples
#' # Fast, CRAN-friendly example.
#' d <- generate_data(
#'   S = 2, n = 50, p = 20, q = 10,
#'   rank_beta = 2, r_shared = 2, r_specific = c(1, 1),
#'   seed = 1
#' )
#' str(d, max.level = 1)
#' dim(d$X_list[[1]])          # 50 x 20
#' dim(d$Z_list[[1]])          # 50 x 10
#'
#' # Orthogonality of beta vs. latent loadings under the default
#' L1 <- cbind(d$A, d$B_list[[1]])
#' max(abs(crossprod(L1, t(d$Beta)))) < 1e-8
#'
#' # Non-linear relation between Z and confounders
#' \donttest{
#' d_sin <- generate_data(
#'   S = 3, n = 150, p = 50, q = 30,
#'   relation_use = "sin",
#'   seed = 7
#' )
#' d_poly <- generate_data(
#'   S = 3, n = 150, p = 50, q = 30,
#'   relation_use = "polynomial",
#'   seed = 8
#' )
#' }
#'
#' @export
generate_data <- function(
    S = 3,
    n = 100,
    p = 40,
    q = 80,
    rank_beta = 3,
    r_shared = 3,
    r_specific = rep(2, S),
    signal_factor = 3,
    signal_specific = 2,
    signal_reg = 3,
    sigma_eps = 1,
    parallel_strength = 0,
    signal_cov = rep(1, S),
    q_f = 1,
    q_h = 1,
    relation_use = c("linear", "sin", "polynomial"),
    seed = 1
) {
  # ---- Argument handling ---------------------------------------------------
  relation_use <- match.arg(relation_use)

  # ---- Validation ----------------------------------------------------------
  if (!is.numeric(S) || length(S) != 1L || S < 1) {
    stop("`S` must be a positive integer.", call. = FALSE)
  }
  if (!is.numeric(n) || length(n) != 1L || n < 2) {
    stop("`n` must be a positive integer (>= 2).", call. = FALSE)
  }
  if (!is.numeric(p) || length(p) != 1L || p < 1) {
    stop("`p` must be a positive integer.", call. = FALSE)
  }
  if (!is.numeric(q) || length(q) != 1L || q < 1) {
    stop("`q` must be a positive integer.", call. = FALSE)
  }
  if (!is.numeric(rank_beta) || length(rank_beta) != 1L || rank_beta < 1) {
    stop("`rank_beta` must be a positive integer.", call. = FALSE)
  }
  if (!is.numeric(r_shared) || length(r_shared) != 1L || r_shared < 0) {
    stop("`r_shared` must be a nonnegative integer.", call. = FALSE)
  }
  if (!is.numeric(r_specific) || any(r_specific < 0)) {
    stop("`r_specific` must be nonnegative.", call. = FALSE)
  }
  if (!is.numeric(signal_factor) || length(signal_factor) != 1L ||
      signal_factor < 0) {
    stop("`signal_factor` must be a nonnegative scalar.", call. = FALSE)
  }
  if (!is.numeric(signal_specific) || length(signal_specific) != 1L ||
      signal_specific < 0) {
    stop("`signal_specific` must be a nonnegative scalar.", call. = FALSE)
  }
  if (!is.numeric(signal_reg) || length(signal_reg) != 1L ||
      signal_reg <= 0) {
    stop("`signal_reg` must be a positive scalar.", call. = FALSE)
  }
  if (!is.numeric(sigma_eps) || length(sigma_eps) != 1L || sigma_eps <= 0) {
    stop("`sigma_eps` must be a positive scalar.", call. = FALSE)
  }
  if (!is.numeric(parallel_strength) || length(parallel_strength) != 1L ||
      parallel_strength < 0 || parallel_strength > 1) {
    stop("`parallel_strength` must be a scalar in [0, 1].", call. = FALSE)
  }
  if (!is.numeric(q_f) || length(q_f) != 1L) {
    stop("`q_f` must be a numeric scalar.", call. = FALSE)
  }
  if (!is.numeric(q_h) || length(q_h) != 1L) {
    stop("`q_h` must be a numeric scalar.", call. = FALSE)
  }
  if (!is.numeric(seed) || length(seed) != 1L) {
    stop("`seed` must be an integer.", call. = FALSE)
  }
  if (rank_beta > min(p, q)) {
    stop("`rank_beta` cannot exceed min(p, q).", call. = FALSE)
  }
  if (r_shared + max(r_specific) > p) {
    stop("`r_shared + max(r_specific)` cannot exceed `p`.", call. = FALSE)
  }

  # ---- Recycling -----------------------------------------------------------
  r_specific <- rep_len(r_specific, S)
  signal_cov <- rep_len(signal_cov, S)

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

  ##########################################################
  ## Low-rank coefficient matrix
  ##########################################################
  set.seed(1) ## Fixed seed -> parameters are stable across calls
  U <- matrix(rnorm(q * rank_beta), q, rank_beta)
  V <- matrix(rnorm(p * rank_beta), p, rank_beta)

  ## Shared loading
  A <- matrix(rnorm(p * r_shared), p, r_shared)
  A <- qr.Q(qr(A))
  A <- A * sqrt(p) * signal_factor

  ## Study-specific loadings
  B_list <- vector("list", S)

  for (s in seq_len(S)) {
    r_s <- r_specific[s]
    B_s_mat <- matrix(rnorm(p * r_s), p, r_s)

    # Orthogonalize B_s against A.
    B_s_mat <- B_s_mat -
      A %*% qr.solve(t(A) %*% A) %*% crossprod(A, B_s_mat)

    B_s_mat <- qr.Q(qr(B_s_mat))
    B_s_mat <- B_s_mat * sqrt(p) * signal_specific

    B_list[[s]] <- B_s_mat
  }

  AB         <- cbind(A, do.call(cbind, B_list))
  P_AB       <- AB %*% solve(t(AB) %*% AB) %*% t(AB)
  V_parallel <- P_AB %*% V
  V_perp     <- V - V_parallel
  V_adjusted <- parallel_strength * V_parallel + V_perp

  Beta <- U %*% t(V_adjusted)
  Beta <- Beta / signal_reg

  ##########################################################
  ## Generate studies
  ##########################################################

  X_list  <- vector("list", S)
  Z_list  <- vector("list", S)
  F_list  <- vector("list", S)
  H_list  <- vector("list", S)
  Xb_list <- vector("list", S)
  Xf_list <- vector("list", S)

  set.seed(seed)

  for (s in seq_len(S)) {
    ## Covariates
    Z <- matrix(rnorm(n * q), n, q)

    ## Confounded factors
    Gamma_f <- q_f * matrix(rnorm(q * r_shared), q, r_shared)
    Gamma_h <- q_h * matrix(rnorm(q * r_specific[s]), q, r_specific[s])

    if (relation_use == "linear") {
      F <- Z %*% Gamma_f +
        matrix(rnorm(n * r_shared), n, r_shared)
      H <- Z %*% Gamma_h +
        matrix(rnorm(n * r_specific[s]), n, r_specific[s])
    } else if (relation_use == "sin") {
      F <- 3 * sin(Z %*% Gamma_f) +
        matrix(rnorm(n * r_shared), n, r_shared)
      H <- 3 * sin(Z %*% Gamma_h) +
        matrix(rnorm(n * r_specific[s]), n, r_specific[s])
    } else {
      F <- (Z^2) %*% Gamma_f +
        matrix(rnorm(n * r_shared), n, r_shared)
      H <- (Z^2) %*% Gamma_h +
        matrix(rnorm(n * r_specific[s]), n, r_specific[s])
    }

    # Study-specific scaling of the shared factor.
    # The scaling enters U_signal so that it actually affects X.
    F <- signal_cov[s] * F

    F_list[[s]] <- F
    H_list[[s]] <- H

    ## Latent signal
    U_signal <- F %*% t(A) + H %*% t(B_list[[s]])

    ## Noise
    Eps <- matrix(rnorm(n * p, sd = sigma_eps), n, p)

    ## Response
    X <- Z %*% Beta + U_signal + Eps

    Xf_list[[s]] <- Z %*% Beta + Eps
    Xb_list[[s]] <- U_signal + Eps
    X_list[[s]]  <- X
    Z_list[[s]]  <- Z
  }

  list(
    X_list  = X_list,
    Xb_list = Xb_list,
    Xf_list = Xf_list,
    Z_list  = Z_list,
    Beta    = Beta,
    A       = A,
    B_list  = B_list,
    F_list  = F_list,
    H_list  = H_list
  )
}




#' Generate Multi-study Factor Regression Data with MCAR Missingness
#'
#' Simulates a multi-study factor regression model with optional entrywise
#' missingness in the response \eqn{X} and/or the predictor \eqn{Z} under
#' a Missing Completely At Random (MCAR) mechanism. The generative model is
#' \deqn{X_s = Z_s \Beta^\top + F_s A^\top + H_s B_s^\top + E_s,}
#' where \eqn{A} is a shared loading matrix orthogonal to each
#' study-specific \eqn{B_s}, and \eqn{\Beta} lies in the orthogonal complement
#' of \eqn{\mathrm{span}([A, B_1, \dots, B_S])} when
#' \code{parallel_strength = 0}.
#'
#' Both complete and missing-data versions of every matrix are returned so
#' that the user can compute oracle comparisons and realized missingness
#' rates.
#'
#' @param S Integer. Number of studies. Defaults to \code{3}.
#' @param n Integer vector of length 1 or \eqn{S}. Number of observations per
#'   study. If length 1 it is recycled. Defaults to \code{100}.
#' @param p Integer. Number of response columns. Defaults to \code{40}.
#' @param q Integer. Number of predictor columns. Defaults to \code{80}.
#' @param rank_beta Integer. Rank of the true coefficient matrix.
#'   Defaults to \code{3}.
#' @param r_shared Integer. Number of shared latent factors. Defaults to
#'   \code{3}.
#' @param r_specific Integer vector of length 1 or \eqn{S}. Number of
#'   study-specific latent factors per study. Defaults to \code{rep(2, S)}.
#' @param signal_factor Numeric. Signal scale of the shared loadings \eqn{A}.
#'   Defaults to \code{3}.
#' @param signal_specific Numeric. Signal scale of the study-specific
#'   loadings \eqn{B_s}. Defaults to \code{2}.
#' @param signal_reg Numeric. Inverse-scale of the regression coefficient
#'   matrix \eqn{\Beta}. Larger values produce smaller regression signal.
#'   Defaults to \code{3}.
#' @param sigma_eps Numeric. Standard deviation of the isotropic Gaussian
#'   noise \eqn{E_s}. Defaults to \code{1}.
#' @param parallel_strength Numeric in \eqn{[0, 1]}. Controls how much of the
#'   coefficient matrix is allowed to fall inside the span of the latent
#'   loadings. \code{0} (default) enforces the strict orthogonality
#'   \eqn{L_s^\top \Beta = 0}; \code{1} fully projects onto that span.
#' @param signal_cov Numeric vector of length 1 or \eqn{S}. Study-specific
#'   multiplicative scalars applied to the shared latent factor \eqn{F_s}.
#'   Defaults to \code{rep(1, S)}.
#' @param q_f Numeric. Linear association strength between \eqn{Z} and the
#'   shared confounder. Defaults to \code{1}.
#' @param q_h Numeric. Linear association strength between \eqn{Z} and the
#'   study-specific confounder. Defaults to \code{1}.
#' @param relation_use Character. Form of the \eqn{Z \to (F, H)} relation.
#'   One of \code{"linear"} (default), \code{"sin"}, or \code{"polynomial"}.
#' @param missing_case Character. Which matrices receive MCAR missingness:
#'   \code{"none"}, \code{"x"}, \code{"z"}, or \code{"both"} (default).
#' @param missing_rate_x Numeric vector of length 1 or \eqn{S}. Target
#'   missing rate for \eqn{X} in each study, in \eqn{[0, 1)}. Recycled if
#'   length 1. Defaults to \code{0.2}.
#' @param missing_rate_z Numeric vector of length 1 or \eqn{S}. Target
#'   missing rate for \eqn{Z}. Recycled if length 1. Defaults to \code{0.2}.
#' @param seed Integer. RNG seed used when drawing the observed data.
#'   Defaults to \code{1}.
#' @param parameter_seed Integer. RNG seed used when drawing the fixed model
#'   parameters (\eqn{\Beta, A, \{B_s\}}). Defaults to \code{1}. Keeping it
#'   separate from \code{seed} lets you vary the data without changing the
#'   ground truth, or vice versa.
#'
#' @return A named list with the following components:
#' \describe{
#'   \item{X_list}{List of \eqn{S} matrices of dimension \eqn{n_s \times p}
#'     with MCAR missing entries as \code{NA}.}
#'   \item{Z_list}{List of \eqn{S} matrices of dimension \eqn{n_s \times q}
#'     with MCAR missing entries as \code{NA}.}
#'   \item{X_complete_list}{List of \eqn{S} complete response matrices.}
#'   \item{Z_complete_list}{List of \eqn{S} complete predictor matrices.}
#'   \item{R_x_list}{List of \eqn{S} 0/1 observation indicators for \eqn{X}.}
#'   \item{R_z_list}{List of \eqn{S} 0/1 observation indicators for \eqn{Z}.}
#'   \item{Beta}{True coefficient matrix in \eqn{q \times p} convention.}
#'   \item{A}{True shared loading matrix (\eqn{p \times r_shared}).}
#'   \item{B_list}{List of \eqn{S} study-specific loading matrices.}
#'   \item{F_list}{List of \eqn{S} shared factor score matrices.}
#'   \item{H_list}{List of \eqn{S} study-specific factor score matrices.}
#'   \item{Xb_list}{List of \eqn{S} noiseless signals
#'     \eqn{Z_s \Beta^\top + \mathrm{signal}}.}
#'   \item{Xf_list}{List of \eqn{S} signals without latent part, i.e.
#'     \eqn{Z_s \Beta^\top + E_s}.}
#'   \item{Xb_observed_list}{List of \eqn{S} copies of \code{Xb_list} with
#'     the same NA pattern as \code{X_list}.}
#'   \item{Xf_observed_list}{List of \eqn{S} copies of \code{Xf_list} with
#'     the same NA pattern as \code{X_list}.}
#'   \item{missing_info}{Named list with the missingness case, the target
#'     rates, and the realized rates per study.}
#' }
#'
#' @details
#' The argument \code{parallel_strength} interpolates between the strict
#' identifiability geometry
#' \eqn{\mathrm{col}(\Beta) \perp \mathrm{span}(A, B_1, \dots, B_S)}
#' (when \code{0}) and the saturated setting in which no such restriction
#' holds (when \code{1}). The default \code{0} matches the theory in the
#' accompanying manuscript.
#'
#' The generator uses two independent seeds: \code{parameter_seed} for the
#' fixed coefficients and loadings, and \code{seed} for the per-study draws.
#' This lets you fix the ground truth while sweeping over data replicates
#' by changing only \code{seed}.
#'
#' The function restores the caller's RNG state on exit, as required by
#' CRAN policy for functions that take a \code{seed} argument.
#'
#' @seealso \code{\link{generate_robust_data}},
#'   \code{\link{missing_multifrm_intersection_cpp}},
#'   \code{\link{missing_x_multifrm_alternating_cpp}}.
#'
#' @examples
#' # Fast, CRAN-friendly example.
#' d <- generate_data_miss(
#'   S = 2, n = 50, p = 20, q = 10,
#'   rank_beta = 2, r_shared = 2, r_specific = c(1, 1),
#'   missing_case = "both",
#'   missing_rate_x = 0.2, missing_rate_z = 0.2,
#'   seed = 1
#' )
#' str(d, max.level = 1)
#'
#' # Realized missingness should be close to the target
#' round(d$missing_info$realized_rate_x, 3)
#' round(d$missing_info$realized_rate_z, 3)
#'
#' # Cross-check: complete-data dimensions agree
#' identical(dim(d$X_list[[1]]), dim(d$X_complete_list[[1]]))
#'
#' # Strict orthogonality of beta vs. the latent loading space when
#' # parallel_strength = 0 (default)
#' L1 <- cbind(d$A, d$B_list[[1]])
#' max(abs(crossprod(L1, t(d$Beta)))) < 1e-8
#'
#' # Heavy missingness scenarios
#' \donttest{
#' d_x <- generate_data_miss(
#'   S = 3, n = 150, p = 50, q = 30,
#'   missing_case = "x",
#'   missing_rate_x = c(0.1, 0.2, 0.3),
#'   seed = 10
#' )
#' d_z <- generate_data_miss(
#'   S = 3, n = 150, p = 50, q = 30,
#'   missing_case = "z",
#'   missing_rate_z = 0.25,
#'   relation_use = "sin",
#'   seed = 11
#' )
#' }
#'
#' @export
generate_data_miss <- function(
    S = 3,
    n = 100,
    p = 40,
    q = 80,
    rank_beta = 3,
    r_shared = 3,
    r_specific = rep(2, S),
    signal_factor = 3,
    signal_specific = 2,
    signal_reg = 3,
    sigma_eps = 1,
    parallel_strength = 0,
    signal_cov = rep(1, S),
    q_f = 1,
    q_h = 1,
    relation_use = c("linear", "sin", "polynomial"),
    missing_case = c("none", "x", "z", "both"),
    missing_rate_x = 0.2,
    missing_rate_z = 0.2,
    seed = 1,
    parameter_seed = 1
) {
  # ---- Argument handling ---------------------------------------------------
  relation_use <- match.arg(relation_use)
  missing_case <- match.arg(missing_case)

  # ---- Basic validation ----------------------------------------------------
  if (!is.numeric(S) || length(S) != 1L || S < 1) {
    stop("`S` must be a positive integer.", call. = FALSE)
  }
  if (!is.numeric(p) || length(p) != 1L || p < 1) {
    stop("`p` must be a positive integer.", call. = FALSE)
  }
  if (!is.numeric(q) || length(q) != 1L || q < 1) {
    stop("`q` must be a positive integer.", call. = FALSE)
  }
  if (!is.numeric(rank_beta) || length(rank_beta) != 1L || rank_beta < 1) {
    stop("`rank_beta` must be a positive integer.", call. = FALSE)
  }
  if (!is.numeric(r_shared) || length(r_shared) != 1L || r_shared < 0) {
    stop("`r_shared` must be a nonnegative integer.", call. = FALSE)
  }
  if (!is.numeric(n) || any(n <= 0)) {
    stop("`n` must be positive.", call. = FALSE)
  }
  if (!is.numeric(r_specific) || any(r_specific < 0)) {
    stop("`r_specific` must be nonnegative.", call. = FALSE)
  }
  if (!is.numeric(signal_factor) || length(signal_factor) != 1L ||
      signal_factor < 0) {
    stop("`signal_factor` must be a nonnegative scalar.", call. = FALSE)
  }
  if (!is.numeric(signal_specific) || length(signal_specific) != 1L ||
      signal_specific < 0) {
    stop("`signal_specific` must be a nonnegative scalar.", call. = FALSE)
  }
  if (!is.numeric(signal_reg) || length(signal_reg) != 1L ||
      signal_reg <= 0) {
    stop("`signal_reg` must be a positive scalar.", call. = FALSE)
  }
  if (!is.numeric(sigma_eps) || length(sigma_eps) != 1L || sigma_eps <= 0) {
    stop("`sigma_eps` must be a positive scalar.", call. = FALSE)
  }
  if (!is.numeric(parallel_strength) || length(parallel_strength) != 1L ||
      parallel_strength < 0 || parallel_strength > 1) {
    stop("`parallel_strength` must be a scalar in [0, 1].", call. = FALSE)
  }
  if (!is.numeric(q_f) || length(q_f) != 1L) {
    stop("`q_f` must be a numeric scalar.", call. = FALSE)
  }
  if (!is.numeric(q_h) || length(q_h) != 1L) {
    stop("`q_h` must be a numeric scalar.", call. = FALSE)
  }
  if (!is.numeric(missing_rate_x) || any(missing_rate_x < 0 | missing_rate_x >= 1)) {
    stop("`missing_rate_x` must lie in [0, 1).", call. = FALSE)
  }
  if (!is.numeric(missing_rate_z) || any(missing_rate_z < 0 | missing_rate_z >= 1)) {
    stop("`missing_rate_z` must lie in [0, 1).", call. = FALSE)
  }
  if (!is.numeric(seed) || length(seed) != 1L) {
    stop("`seed` must be an integer.", call. = FALSE)
  }
  if (!is.numeric(parameter_seed) || length(parameter_seed) != 1L) {
    stop("`parameter_seed` must be an integer.", call. = FALSE)
  }

  # ---- Recycling -----------------------------------------------------------
  n_vec          <- rep_len(n, S)
  r_specific     <- rep_len(r_specific, S)
  signal_cov     <- rep_len(signal_cov, S)
  missing_rate_x <- rep_len(missing_rate_x, S)
  missing_rate_z <- rep_len(missing_rate_z, S)

  if (any(n_vec <= 0L) || any(r_specific < 0L)) {
    stop("n must be positive and r_specific must be nonnegative.", call. = FALSE)
  }
  if (rank_beta > min(p, q)) {
    stop("`rank_beta` cannot exceed min(p, q).", call. = FALSE)
  }
  if (r_shared + max(r_specific) > p) {
    stop("`r_shared + max(r_specific)` cannot exceed `p`.", call. = FALSE)
  }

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

  # ---------------------------------------------------------------------------
  # Fixed model parameters
  # ---------------------------------------------------------------------------

  set.seed(parameter_seed)

  U <- matrix(rnorm(q * rank_beta), q, rank_beta)
  V <- matrix(rnorm(p * rank_beta), p, rank_beta)

  A <- matrix(rnorm(p * r_shared), p, r_shared)
  A <- qr.Q(qr(A))[, seq_len(r_shared), drop = FALSE]
  A <- A * sqrt(p) * signal_factor

  B_list <- vector("list", S)

  for (s in seq_len(S)) {
    r_s <- r_specific[s]

    if (r_s == 0L) {
      B_list[[s]] <- matrix(0, p, 0)
      next
    }

    B_s <- matrix(rnorm(p * r_s), p, r_s)

    # Orthogonalize B_s against A.
    B_s <- B_s - A %*% solve(crossprod(A), crossprod(A, B_s))

    B_s <- qr.Q(qr(B_s))[, seq_len(r_s), drop = FALSE]
    B_list[[s]] <- B_s * sqrt(p) * signal_specific
  }

  # Enforce beta' L_s = 0 when parallel_strength = 0.
  AB    <- cbind(A, do.call(cbind, B_list))
  Q_AB  <- qr.Q(qr(AB))
  P_AB  <- tcrossprod(Q_AB)

  V_parallel <- P_AB %*% V
  V_perp     <- V - V_parallel
  V_adjusted <- parallel_strength * V_parallel + V_perp

  # q x p, matching the computational convention X = Z %*% Beta.
  Beta <- U %*% t(V_adjusted)
  Beta <- Beta / signal_reg

  # ---------------------------------------------------------------------------
  # Generate complete data, then impose MCAR missingness
  # ---------------------------------------------------------------------------

  X_complete_list    <- vector("list", S)
  Z_complete_list    <- vector("list", S)
  X_list             <- vector("list", S)
  Z_list             <- vector("list", S)
  R_x_list           <- vector("list", S)
  R_z_list           <- vector("list", S)
  F_list             <- vector("list", S)
  H_list             <- vector("list", S)
  Xb_list            <- vector("list", S)
  Xf_list            <- vector("list", S)
  Xb_observed_list   <- vector("list", S)
  Xf_observed_list   <- vector("list", S)

  set.seed(seed)

  for (s in seq_len(S)) {
    n_s <- n_vec[s]
    r_s <- r_specific[s]

    Z <- matrix(rnorm(n_s * q), n_s, q)

    Gamma_f <- q_f * matrix(rnorm(q * r_shared), q, r_shared)
    Gamma_h <- q_h * matrix(rnorm(q * r_s), q, r_s)

    if (relation_use == "linear") {
      F <- Z %*% Gamma_f + matrix(rnorm(n_s * r_shared), n_s, r_shared)
      H <- Z %*% Gamma_h + matrix(rnorm(n_s * r_s), n_s, r_s)
    } else if (relation_use == "sin") {
      F <- 3 * sin(Z %*% Gamma_f) +
        matrix(rnorm(n_s * r_shared), n_s, r_shared)
      H <- 3 * sin(Z %*% Gamma_h) +
        matrix(rnorm(n_s * r_s), n_s, r_s)
    } else {
      F <- (Z^2) %*% Gamma_f +
        matrix(rnorm(n_s * r_shared), n_s, r_shared)
      H <- (Z^2) %*% Gamma_h +
        matrix(rnorm(n_s * r_s), n_s, r_s)
    }

    # Study-specific scaling of the shared-factor covariance/signal.
    F <- signal_cov[s] * F

    U_signal <- F %*% t(A)
    if (r_s > 0L) {
      U_signal <- U_signal + H %*% t(B_list[[s]])
    }

    Eps <- matrix(rnorm(n_s * p, sd = sigma_eps), n_s, p)
    X   <- Z %*% Beta + U_signal + Eps

    # Observation indicators: 1 = observed and 0 = missing.
    if (missing_case %in% c("x", "both")) {
      R_x <- matrix(
        rbinom(n_s * p, 1, 1 - missing_rate_x[s]), n_s, p
      )
    } else {
      R_x <- matrix(1L, n_s, p)
    }

    if (missing_case %in% c("z", "both")) {
      R_z <- matrix(
        rbinom(n_s * q, 1, 1 - missing_rate_z[s]), n_s, q
      )
    } else {
      R_z <- matrix(1L, n_s, q)
    }

    X_observed <- X
    Z_observed <- Z
    X_observed[R_x == 0L] <- NA_real_
    Z_observed[R_z == 0L] <- NA_real_

    X_complete_list[[s]] <- X
    Z_complete_list[[s]] <- Z
    X_list[[s]]          <- X_observed
    Z_list[[s]]          <- Z_observed
    R_x_list[[s]]        <- R_x
    R_z_list[[s]]        <- R_z
    F_list[[s]]          <- F
    H_list[[s]]          <- H
    Xf_list[[s]]         <- Z %*% Beta + Eps
    Xb_list[[s]]         <- U_signal + Eps

    Xf_observed_list[[s]] <- Xf_list[[s]]
    Xb_observed_list[[s]] <- Xb_list[[s]]
    Xf_observed_list[[s]][R_x == 0L] <- NA_real_
    Xb_observed_list[[s]][R_x == 0L] <- NA_real_
  }

  realized_missing_x <- vapply(
    R_x_list, function(R) mean(R == 0L), numeric(1)
  )
  realized_missing_z <- vapply(
    R_z_list, function(R) mean(R == 0L), numeric(1)
  )

  list(
    # Data supplied to the missing-data estimator
    X_list = X_list,
    Z_list = Z_list,

    # Complete data for oracle comparisons
    X_complete_list = X_complete_list,
    Z_complete_list = Z_complete_list,

    # Missingness indicators
    R_x_list = R_x_list,
    R_z_list = R_z_list,

    # True parameters and latent quantities
    Beta = Beta,
    A = A,
    B_list = B_list,
    F_list = F_list,
    H_list = H_list,
    Xb_list = Xb_list,
    Xf_list = Xf_list,
    Xb_observed_list = Xb_observed_list,
    Xf_observed_list = Xf_observed_list,

    missing_info = list(
      case = missing_case,
      target_rate_x = missing_rate_x,
      target_rate_z = missing_rate_z,
      realized_rate_x = realized_missing_x,
      realized_rate_z = realized_missing_z
    )
  )
}


#' Generate Multi-study Factor Regression Data with Robust Noise Options
#'
#' Simulates a multi-study factor regression model
#' \deqn{X_s = Z_s \Beta^\top + F_s A^\top + H_s B_s^\top + E_s,}
#' where \eqn{A} is a shared loading matrix orthogonal to the study-specific
#' loadings \eqn{B_s}, and \eqn{\Beta} lies in the orthogonal complement of the
#' column span of \eqn{[A, B_1, \dots, B_S]}. This construction satisfies the
#' identifiability geometry \eqn{L_s^\top \Beta = 0} assumed by the estimators
#' \code{\link{missing_multifrm_intersection_cpp}} and
#' \code{\link{missing_x_multifrm_alternating_cpp}}.
#'
#' The user may inject heavy-tailed errors (\eqn{t}-distribution) or
#' Gaussian outliers to stress-test robustness of the estimators.
#'
#' @param S Integer. Number of studies. Defaults to \code{3}.
#' @param n Integer. Number of observations per study. Defaults to \code{100}.
#' @param p Integer. Number of response columns (dimension of \eqn{X}).
#'   Defaults to \code{120}.
#' @param q Integer. Number of predictor columns (dimension of \eqn{Z}).
#'   Defaults to \code{40}.
#' @param rank_beta Integer. Rank of the true coefficient matrix \eqn{\Beta}.
#'   Defaults to \code{3}.
#' @param r_shared Integer. Number of shared latent factors. Defaults to
#'   \code{3}.
#' @param r_specific Integer vector of length \eqn{S}. Number of
#'   study-specific latent factors for each study. Defaults to
#'   \code{c(2, 2, 2)}.
#' @param rho_A Numeric. Signal scale of the shared loadings \eqn{A}.
#'   Defaults to \code{0.3}.
#' @param rho_B Numeric. Signal scale of the study-specific loadings
#'   \eqn{B_s}. Defaults to \code{0.1}.
#' @param rho_beta Numeric. Inverse-scale of the coefficient matrix
#'   \eqn{\Beta}. Smaller values produce larger regression signal. Defaults to
#'   \code{0.2}.
#' @param q_f Numeric. Linear association strength between \eqn{Z} and the
#'   shared latent confounder \eqn{F}. Defaults to \code{0.3}.
#' @param q_h Numeric. Linear association strength between \eqn{Z} and the
#'   study-specific latent confounder \eqn{H_s}. Defaults to \code{0.3}.
#' @param error_type Character. One of \code{"heavy_tailed"},
#'   \code{"normal"}, or \code{"outlier"}. Controls the noise distribution:
#'   \code{"normal"} uses \eqn{N(0, 1)}; \code{"heavy_tailed"} uses a
#'   \eqn{t}-distribution with \code{t_df} degrees of freedom;
#'   \code{"outlier"} uses a Gaussian mixture with random outliers.
#'   Defaults to \code{"heavy_tailed"} (first element, via
#'   \code{match.arg}).
#' @param outlier_prob Numeric in \eqn{[0, 1]}. Probability that any given
#'   entry receives an outlier. Only used when \code{error_type = "outlier"}.
#'   Defaults to \code{0.05}.
#' @param outlier_scale Numeric. Standard deviation of the outlier component.
#'   Only used when \code{error_type = "outlier"}. Defaults to \code{10}.
#' @param t_df Numeric. Degrees of freedom of the \eqn{t}-distribution.
#'   Only used when \code{error_type = "heavy_tailed"}. Defaults to \code{3}.
#' @param seed Integer. Random seed used at the start of the function.
#'   Defaults to \code{1}.
#'
#' @return A named list with the following components:
#' \describe{
#'   \item{X_list}{List of \eqn{S} numeric matrices of dimension
#'     \eqn{n \times p}, centered to zero column means.}
#'   \item{Z_list}{List of \eqn{S} numeric matrices of dimension
#'     \eqn{n \times q}, centered to zero column means.}
#'   \item{A}{The true shared loading matrix (\eqn{p \times r_shared}).}
#'   \item{B_list}{List of \eqn{S} study-specific loading matrices
#'     (\eqn{p \times r_specific[s]}). Each \eqn{B_s} is orthogonal to
#'     \eqn{A}.}
#'   \item{Beta}{The true coefficient matrix in \eqn{p \times q} convention
#'     (\eqn{X \approx \Beta Z^\top}).}
#'   \item{F_list}{List of shared factor score matrices
#'     (\eqn{n \times r_shared}).}
#'   \item{H_list}{List of study-specific factor score matrices
#'     (\eqn{n \times r_specific[s]}).}
#'   \item{p, q, S, n}{The dimension settings used.}
#' }
#'
#' @details
#' The construction enforces three identifiability constraints:
#' \itemize{
#'   \item The shared loadings \eqn{A} have orthonormal columns after scaling
#'     by \eqn{\rho_A \sqrt{p}}.
#'   \item Each study-specific \eqn{B_s} is drawn from the orthogonal
#'     complement of \eqn{\mathrm{span}(A)}, then re-orthonormalized.
#'   \item \eqn{\Beta} is drawn from the orthogonal complement of
#'     \eqn{\mathrm{span}([A, B_1, \dots, B_S])}, so
#'     \eqn{L_s^\top \Beta = 0} holds by construction.
#' }
#'
#' The response and predictors are centered column-wise before being returned.
#' This matches the centering convention assumed by the estimation routines.
#'
#' @seealso \code{\link{missing_multifrm_intersection_cpp}},
#'   \code{\link{missing_x_multifrm_alternating_cpp}}.
#'
#' @examples
#' # Small quick example (fits CRAN timing budget)
#' d <- generate_robust_data(
#'   S = 2, n = 40, p = 20, q = 5,
#'   rank_beta = 2, r_shared = 2, r_specific = c(1, 1),
#'   seed = 42
#' )
#' str(d, max.level = 1)
#' dim(d$X_list[[1]])     # 40 x 20
#' dim(d$Z_list[[1]])     # 40 x 5
#'
#' # Orthogonality check: t(A) %*% B_s should be ~ 0
#' max(abs(crossprod(d$A, d$B_list[[1]]))) < 1e-8
#'
#' # Heavy-tailed errors
#' \donttest{
#' d_t <- generate_robust_data(
#'   S = 3, n = 150, p = 60, q = 20,
#'   error_type = "heavy_tailed", t_df = 3, seed = 1
#' )
#' # Outlier contamination
#' d_o <- generate_robust_data(
#'   S = 3, n = 150, p = 60, q = 20,
#'   error_type = "outlier",
#'   outlier_prob = 0.05, outlier_scale = 10, seed = 2
#' )
#' }
#' @importFrom stats rnorm rt rbinom
#' @export
generate_robust_data <- function(
    S = 3,
    n = 100,
    p = 120,
    q = 40,
    rank_beta = 3,
    r_shared = 3,
    r_specific = c(2, 2, 2),
    rho_A = 0.3,
    rho_B = 0.1,
    rho_beta = 0.2,
    q_f = 0.3,
    q_h = 0.3,
    error_type = c("heavy_tailed", "normal", "outlier"),
    outlier_prob = 0.05,
    outlier_scale = 10,
    t_df = 3,
    seed = 1
) {
  # ---- Argument handling ---------------------------------------------------
  error_type <- match.arg(error_type)

  # ---- Input validation ----------------------------------------------------
  if (!is.numeric(S) || length(S) != 1L || S < 1) {
    stop("`S` must be a positive integer.", call. = FALSE)
  }
  if (!is.numeric(n) || length(n) != 1L || n < 2) {
    stop("`n` must be a positive integer (>= 2).", call. = FALSE)
  }
  if (!is.numeric(p) || length(p) != 1L || p < 1) {
    stop("`p` must be a positive integer.", call. = FALSE)
  }
  if (!is.numeric(q) || length(q) != 1L || q < 1) {
    stop("`q` must be a positive integer.", call. = FALSE)
  }
  if (!is.numeric(rank_beta) || length(rank_beta) != 1L || rank_beta < 1) {
    stop("`rank_beta` must be a positive integer.", call. = FALSE)
  }
  if (!is.numeric(r_shared) || length(r_shared) != 1L || r_shared < 0) {
    stop("`r_shared` must be a nonnegative integer.", call. = FALSE)
  }
  if (!is.numeric(r_specific) || length(r_specific) != S || any(r_specific < 0)) {
    stop("`r_specific` must be a nonnegative integer vector of length S.",
         call. = FALSE)
  }
  if (!is.numeric(rho_A) || length(rho_A) != 1L || rho_A <= 0) {
    stop("`rho_A` must be a positive numeric value.", call. = FALSE)
  }
  if (!is.numeric(rho_B) || length(rho_B) != 1L || rho_B <= 0) {
    stop("`rho_B` must be a positive numeric value.", call. = FALSE)
  }
  if (!is.numeric(rho_beta) || length(rho_beta) != 1L || rho_beta <= 0) {
    stop("`rho_beta` must be a positive numeric value.", call. = FALSE)
  }
  if (!is.numeric(q_f) || length(q_f) != 1L) {
    stop("`q_f` must be a numeric scalar.", call. = FALSE)
  }
  if (!is.numeric(q_h) || length(q_h) != 1L) {
    stop("`q_h` must be a numeric scalar.", call. = FALSE)
  }
  if (!is.numeric(outlier_prob) || length(outlier_prob) != 1L ||
      outlier_prob < 0 || outlier_prob > 1) {
    stop("`outlier_prob` must be a single numeric value in [0, 1].",
         call. = FALSE)
  }
  if (!is.numeric(outlier_scale) || length(outlier_scale) != 1L ||
      outlier_scale < 0) {
    stop("`outlier_scale` must be a nonnegative numeric scalar.", call. = FALSE)
  }
  if (!is.numeric(t_df) || length(t_df) != 1L || t_df <= 0) {
    stop("`t_df` must be a positive numeric scalar.", call. = FALSE)
  }
  if (!is.numeric(seed) || length(seed) != 1L) {
    stop("`seed` must be an integer.", call. = FALSE)
  }
  if (r_shared + max(r_specific) > p) {
    stop("`r_shared + max(r_specific)` cannot exceed `p`.", call. = FALSE)
  }
  if (rank_beta > p) {
    stop("`rank_beta` cannot exceed `p`.", call. = FALSE)
  }

  # Ensure the package's RNG state is restored after we return. This is
  # CRAN policy: a function with a `seed` argument must not permanently
  # perturb the caller's RNG state.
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

  set.seed(seed)

  # ---- 1. Shared loadings A and study-specific loadings B_s ----------------
  A_raw <- matrix(rnorm(p * r_shared), nrow = p, ncol = r_shared)
  Q_A   <- qr.Q(qr(A_raw))
  A     <- rho_A * sqrt(p) * Q_A

  B_list <- vector("list", S)
  L_cols <- vector("list", S + 1L)
  L_cols[[1L]] <- A

  for (s in seq_len(S)) {
    B_raw  <- matrix(rnorm(p * r_specific[s]), nrow = p, ncol = r_specific[s])
    P_A    <- Q_A %*% t(Q_A)
    B_orth <- (diag(p) - P_A) %*% B_raw
    Q_B    <- qr.Q(qr(B_orth))
    B_s    <- rho_B * sqrt(p) * Q_B
    B_list[[s]]   <- B_s
    L_cols[[s + 1L]] <- B_s
  }

  # ---- 2. Low-rank coefficient Beta orthogonal to span(L) ------------------
  L_all <- do.call(cbind, L_cols)
  Q_L   <- qr.Q(qr(L_all))
  P_L   <- Q_L %*% t(Q_L)

  V_raw  <- matrix(rnorm(p * rank_beta), nrow = p, ncol = rank_beta)
  V_orth <- (diag(p) - P_L) %*% V_raw
  U_raw  <- matrix(rnorm(q * rank_beta), nrow = q, ncol = rank_beta)

  Beta <- (V_orth %*% t(U_raw)) / rho_beta

  # ---- 3. Confounders and observed data -----------------------------------
  Gamma_f      <- matrix(rnorm(q * r_shared), q, r_shared)
  Gamma_h_list <- lapply(
    seq_len(S),
    function(s) matrix(rnorm(q * r_specific[s]), q, r_specific[s])
  )

  X_list <- vector("list", S)
  Z_list <- vector("list", S)
  F_list <- vector("list", S)
  H_list <- vector("list", S)

  for (s in seq_len(S)) {
    Z_s <- matrix(rnorm(n * q), nrow = n, ncol = q)

    F_s <- q_f * (Z_s %*% Gamma_f) +
      matrix(rnorm(n * r_shared), n, r_shared)
    H_s <- q_h * (Z_s %*% Gamma_h_list[[s]]) +
      matrix(rnorm(n * r_specific[s]), n, r_specific[s])

    Eps_s <- switch(
      error_type,
      normal = matrix(rnorm(n * p), nrow = n, ncol = p),
      heavy_tailed = matrix(rt(n * p, df = t_df), nrow = n, ncol = p),
      outlier = {
        base   <- matrix(rnorm(n * p), nrow = n, ncol = p)
        mask   <- matrix(rbinom(n * p, 1, outlier_prob), nrow = n, ncol = p)
        base + mask * matrix(rnorm(n * p, mean = 0, sd = outlier_scale),
                             n, p)
      }
    )

    X_s <- Z_s %*% t(Beta) +
      F_s %*% t(A) +
      H_s %*% t(B_list[[s]]) +
      Eps_s

    X_s <- scale(X_s, center = TRUE, scale = FALSE)
    Z_s <- scale(Z_s, center = TRUE, scale = FALSE)

    X_list[[s]] <- X_s
    Z_list[[s]] <- Z_s
    F_list[[s]] <- F_s
    H_list[[s]] <- H_s
  }

  list(
    X_list = X_list,
    Z_list = Z_list,
    A      = A,
    B_list = B_list,
    Beta   = Beta,
    F_list = F_list,
    H_list = H_list,
    p = p, q = q, S = S, n = n
  )
}
