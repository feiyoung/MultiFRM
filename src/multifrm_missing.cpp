// [[Rcpp::depends(RcppArmadillo)]]

#include <RcppArmadillo.h>
#include <cmath>
#include <vector>

using arma::mat;
using arma::vec;
using arma::uword;

// -----------------------------------------------------------------------------
// Utilities for matrices containing R NA/NaN values
// -----------------------------------------------------------------------------

struct PreparedMatrix {
  mat centered_zero;  // centered observed entries; missing entries replaced by 0
  mat observed;       // 0/1 observation indicators
  vec mean;
  vec probability;
};

PreparedMatrix prepare_matrix(const mat& X) {
  const uword n = X.n_rows;
  const uword d = X.n_cols;

  PreparedMatrix out;
  out.centered_zero.zeros(n, d);
  out.observed.zeros(n, d);
  out.mean.zeros(d);
  out.probability.zeros(d);

  for (uword j = 0; j < d; ++j) {
    double total = 0.0;
    uword count = 0;

    for (uword i = 0; i < n; ++i) {
      const double value = X(i, j);
      if (std::isfinite(value)) {
        total += value;
        ++count;
      }
    }

    if (count > 0) {
      out.mean(j) = total / static_cast<double>(count);
      out.probability(j) = static_cast<double>(count) /
        static_cast<double>(n);

      for (uword i = 0; i < n; ++i) {
        const double value = X(i, j);
        if (std::isfinite(value)) {
          out.observed(i, j) = 1.0;
          out.centered_zero(i, j) = value - out.mean(j);
        }
      }
    }
  }

  return out;
}

// With estimated joint observation probabilities, the pairwise IPW estimator
// equals the centered cross-product divided by the number of jointly observed
// entries. The denominator is count (not count - 1), matching the 1/n moment
// convention in the manuscript.
mat pairwise_cross_cov(
    const PreparedMatrix& A,
    const PreparedMatrix& B,
    const int min_pair_count = 3
) {
  mat numerator = A.centered_zero.t() * B.centered_zero;
  mat counts = A.observed.t() * B.observed;
  mat result(numerator.n_rows, numerator.n_cols, arma::fill::zeros);

  for (uword j = 0; j < numerator.n_rows; ++j) {
    for (uword k = 0; k < numerator.n_cols; ++k) {
      if (counts(j, k) >= static_cast<double>(min_pair_count)) {
        result(j, k) = numerator(j, k) / counts(j, k);
      }
    }
  }

  return result;
}

mat symmetrize(const mat& A) {
  return 0.5 * (A + A.t());
}

// Pairwise covariance matrices need not be positive semidefinite in finite
// samples. This projection is used only when a stable inverse is required.
mat psd_floor(const mat& A, const double eigen_floor) {
  mat S = symmetrize(A);
  vec eigenvalues;
  mat eigenvectors;

  if (!arma::eig_sym(eigenvalues, eigenvectors, S)) {
    Rcpp::stop("Eigenvalue decomposition failed.");
  }

  eigenvalues.transform([eigen_floor](double value) {
    return std::max(value, eigen_floor);
  });

  return eigenvectors * arma::diagmat(eigenvalues) * eigenvectors.t();
}

mat top_eigenvectors(const mat& A, const int rank) {
  if (rank <= 0) {
    return mat(A.n_rows, 0);
  }
  if (rank > static_cast<int>(A.n_rows)) {
    Rcpp::stop("Requested eigenspace rank exceeds the matrix dimension.");
  }

  vec eigenvalues;
  mat eigenvectors;
  if (!arma::eig_sym(eigenvalues, eigenvectors, symmetrize(A))) {
    Rcpp::stop("Eigenvalue decomposition failed.");
  }

  mat answer(A.n_rows, rank);
  for (int k = 0; k < rank; ++k) {
    answer.col(k) = eigenvectors.col(A.n_rows - 1 - k);
  }
  return answer;
}

mat rank_projection_missing(const mat& B, const int rank) {
  if (rank <= 0) {
    return mat(B.n_rows, B.n_cols, arma::fill::zeros);
  }

  mat U;
  vec singular_values;
  mat V;
  if (!arma::svd_econ(U, singular_values, V, B, "both")) {
    Rcpp::stop("SVD failed in the low-rank projection.");
  }

  const int retained_rank = std::min(rank,
    static_cast<int>(singular_values.n_elem));

  return U.cols(0, retained_rank - 1) *
    arma::diagmat(singular_values.subvec(0, retained_rank - 1)) *
    V.cols(0, retained_rank - 1).t();
}

// Returns A(C + ridge I)^{-1}. C is first projected onto the PSD cone to
// stabilize pairwise covariance estimates.
mat right_ridge_solve(
    const mat& A,
    const mat& C,
    const double ridge,
    const double eigen_floor
) {
  mat C_stable = psd_floor(C, eigen_floor);
  C_stable.diag() += ridge;

  mat result_transposed;
  bool solved = arma::solve(
    result_transposed,
    C_stable,
    A.t(),
    arma::solve_opts::likely_sympd
  );

  if (!solved) {
    result_transposed = arma::pinv(C_stable) * A.t();
  }
  return result_transposed.t();
}

struct StudyMoments {
  mat Sxx;
  mat Sxz;
  mat Szz;
  vec mean_x;
  vec mean_z;
  vec pi_x;
  vec pi_z;
  int n;
};

StudyMoments estimate_study_moments(
    const mat& X,
    const mat& Z,
    const int min_pair_count
) {
  PreparedMatrix Xp = prepare_matrix(X);
  PreparedMatrix Zp = prepare_matrix(Z);

  StudyMoments out;
  out.Sxx = symmetrize(pairwise_cross_cov(Xp, Xp, min_pair_count));
  out.Sxz = pairwise_cross_cov(Xp, Zp, min_pair_count);
  out.Szz = symmetrize(pairwise_cross_cov(Zp, Zp, min_pair_count));
  out.mean_x = Xp.mean;
  out.mean_z = Zp.mean;
  out.pi_x = Xp.probability;
  out.pi_z = Zp.probability;
  out.n = X.n_rows;
  return out;
}

mat residual_covariance(
    const StudyMoments& moments,
    const mat& beta_p_by_q
) {
  mat result = moments.Sxx
    - beta_p_by_q * moments.Sxz.t()
    - moments.Sxz * beta_p_by_q.t()
    + beta_p_by_q * moments.Szz * beta_p_by_q.t();
  return symmetrize(result);
}

arma::vec parse_study_weights(
    const int S,
    Rcpp::Nullable<Rcpp::NumericVector> study_weights
) {
  vec weights(S, arma::fill::ones);

  if (study_weights.isNotNull()) {
    Rcpp::NumericVector supplied(study_weights.get());
    if (supplied.size() != S) {
      Rcpp::stop("study_weights must have length S.");
    }
    weights = Rcpp::as<vec>(supplied);
  }

  if (!weights.is_finite() || arma::any(weights < 0.0)) {
    Rcpp::stop("study_weights must be finite and nonnegative.");
  }
  if (arma::accu(weights) <= 0.0) {
    Rcpp::stop("At least one study weight must be positive.");
  }
  return weights;
}

// Estimate u_si. If z_si is complete, use the observed residual entries. If
// z_si is incomplete, use the orthogonality L_s' beta = 0 and project x_si
// directly; IPW weights are then used when x_si is also incomplete.
mat estimate_factor_scores(
    const mat& X,
    const mat& Z,
    const mat& beta_p_by_q,
    const mat& loading,
    const vec& mean_x,
    const vec& mean_z,
    const vec& pi_x,
    const double factor_ridge
) {
  const uword n = X.n_rows;
  const uword p = X.n_cols;
  const uword latent_rank = loading.n_cols;
  mat scores(n, latent_rank, arma::fill::zeros);

  for (uword i = 0; i < n; ++i) {
    bool z_complete = true;
    for (uword k = 0; k < Z.n_cols; ++k) {
      if (!std::isfinite(Z(i, k))) {
        z_complete = false;
        break;
      }
    }

    vec z_i;
    if (z_complete) {
      z_i = Z.row(i).t() - mean_z;
    }

    mat gram(latent_rank, latent_rank, arma::fill::zeros);
    vec rhs(latent_rank, arma::fill::zeros);
    int observed_x = 0;

    for (uword j = 0; j < p; ++j) {
      const double x_value = X(i, j);
      if (!std::isfinite(x_value)) {
        continue;
      }

      ++observed_x;
      double response = x_value - mean_x(j);
      double weight = 1.0;

      if (z_complete) {
        response -= arma::as_scalar(beta_p_by_q.row(j) * z_i);
      } else {
        if (pi_x(j) <= 0.0) {
          continue;
        }
        weight = 1.0 / pi_x(j);
      }

      vec loading_row = loading.row(j).t();
      gram += weight * (loading_row * loading_row.t());
      rhs += weight * loading_row * response;
    }

    if (observed_x == 0) {
      scores.row(i).fill(arma::datum::nan);
      continue;
    }

    gram.diag() += factor_ridge;
    vec score;
    bool solved = arma::solve(score, gram, rhs, arma::solve_opts::likely_sympd);
    if (!solved) {
      score = arma::pinv(gram) * rhs;
    }
    scores.row(i) = score.t();
  }

  return scores;
}

// -----------------------------------------------------------------------------
// Unified MCAR estimator for missing X, missing Z, or both missing
// -----------------------------------------------------------------------------

// [[Rcpp::export]]
Rcpp::List missing_multifrm_intersection_cpp(
    Rcpp::List X_list,
    Rcpp::List Z_list,
    Rcpp::Nullable<Rcpp::NumericVector> study_weights = R_NilValue,
    const int rank_beta = 3,
    const int r_shared = 3,
    Rcpp::IntegerVector r_specific = Rcpp::IntegerVector::create(2),
    const bool high_dim = true,
    const double ridge_pilot = 1e-3,
    const double ridge_final = 1e-6,
    const double factor_ridge = 1e-6,
    const double pilot_shrinkage = 1.0,
    const double covariance_eigen_floor = 1e-8,
    const int min_pair_count = 3
) {
  const int S = X_list.size();
  if (S <= 0 || Z_list.size() != S) {
    Rcpp::stop("X_list and Z_list must be nonempty and have equal length.");
  }
  if (r_specific.size() == 1 && S > 1) {
    r_specific = Rcpp::IntegerVector(S, r_specific[0]);
  }
  if (r_specific.size() != S) {
    Rcpp::stop("r_specific must have length 1 or S.");
  }
  if (pilot_shrinkage < 0.0 || pilot_shrinkage > 1.0) {
    Rcpp::stop("pilot_shrinkage must lie in [0, 1].");
  }
  if (min_pair_count < 1) {
    Rcpp::stop("min_pair_count must be positive.");
  }

  std::vector<mat> Xvec(S);
  std::vector<mat> Zvec(S);
  std::vector<StudyMoments> moments;
  moments.reserve(S);

  int p = -1;
  int q = -1;
  int total_n = 0;

  for (int s = 0; s < S; ++s) {
    Xvec[s] = Rcpp::as<mat>(X_list[s]);
    Zvec[s] = Rcpp::as<mat>(Z_list[s]);

    if (Xvec[s].n_rows != Zvec[s].n_rows) {
      Rcpp::stop("X and Z must have the same number of rows within each study.");
    }
    if (s == 0) {
      p = Xvec[s].n_cols;
      q = Zvec[s].n_cols;
    } else if (Xvec[s].n_cols != static_cast<uword>(p) ||
               Zvec[s].n_cols != static_cast<uword>(q)) {
      Rcpp::stop("All studies must share common X and Z dimensions.");
    }
    if (r_shared + r_specific[s] > p) {
      Rcpp::stop("r_shared + r_specific[s] cannot exceed p.");
    }

    total_n += Xvec[s].n_rows;
    moments.push_back(estimate_study_moments(
      Xvec[s], Zvec[s], min_pair_count
    ));
  }

  vec weights = parse_study_weights(S, study_weights);

  // ---------------------------------------------------------------------------
  // Step 1: pooled and study-specific pilot estimators
  // pilot_shrinkage = 0 gives the empirically stable pooled pilot;
  // pilot_shrinkage = 1 gives the study-specific pilot
  // ---------------------------------------------------------------------------

  mat pooled_Sxz(p, q, arma::fill::zeros);
  mat pooled_Szz(q, q, arma::fill::zeros);
  double pooled_n = 0.0;

  for (int s = 0; s < S; ++s) {
    const double ns = static_cast<double>(moments[s].n);
    pooled_Sxz += ns * moments[s].Sxz;
    pooled_Szz += ns * moments[s].Szz;
    pooled_n += ns;
  }
  pooled_Sxz /= pooled_n;
  pooled_Szz /= pooled_n;

  mat beta_pool = right_ridge_solve(
    pooled_Sxz, pooled_Szz, ridge_pilot, covariance_eigen_floor
  );

  std::vector<mat> pilot_beta(S);
  std::vector<mat> pilot_residual_cov(S);
  std::vector<mat> pilot_U(S);
  std::vector<mat> pilot_projection(S);

  for (int s = 0; s < S; ++s) {
    mat beta_study = right_ridge_solve(
      moments[s].Sxz,
      moments[s].Szz,
      ridge_pilot,
      covariance_eigen_floor
    );

    pilot_beta[s] = (1.0 - pilot_shrinkage) * beta_pool +
      pilot_shrinkage * beta_study;

    pilot_residual_cov[s] = residual_covariance(
      moments[s], pilot_beta[s]
    );

    const int total_rank_s = r_shared + r_specific[s];
    pilot_U[s] = top_eigenvectors(
      pilot_residual_cov[s], total_rank_s
    );
    pilot_projection[s] = pilot_U[s] * pilot_U[s].t();
  }

  // ---------------------------------------------------------------------------
  // Step 2: beta = [sum w_s P_s^perp Sigma_xz,s]
  //                 [sum w_s Sigma_zz,s + lambda I]^{-1}
  // ---------------------------------------------------------------------------

  mat beta_numerator(p, q, arma::fill::zeros);
  mat beta_denominator(q, q, arma::fill::zeros);
  mat identity_p = arma::eye(p, p);

  for (int s = 0; s < S; ++s) {
    mat projection_perp = identity_p - pilot_projection[s];
    beta_numerator +=  projection_perp * moments[s].Sxz;
    beta_denominator +=  moments[s].Szz;
  }

  mat beta_tilde = right_ridge_solve(
    beta_numerator,
    beta_denominator,
    ridge_final,
    covariance_eigen_floor
  );

  mat beta_hat_p_by_q = high_dim ?
    rank_projection_missing(beta_tilde, rank_beta) : beta_tilde;

  // ---------------------------------------------------------------------------
  // Step 3: refit study-wise spaces using final moment residual covariances
  // ---------------------------------------------------------------------------

  std::vector<mat> final_residual_cov(S);
  std::vector<mat> final_U(S);
  mat average_projection(p, p, arma::fill::zeros);
  const double weight_sum = arma::accu(weights);

  for (int s = 0; s < S; ++s) {
    final_residual_cov[s] = residual_covariance(
      moments[s], beta_hat_p_by_q
    );
    const int total_rank_s = r_shared + r_specific[s];
    final_U[s] = top_eigenvectors(final_residual_cov[s], total_rank_s);
    average_projection += (weights(s) / weight_sum) *
      final_U[s] * final_U[s].t();
  }

  mat shared_basis = top_eigenvectors(average_projection, r_shared);
  mat A_hat = std::sqrt(static_cast<double>(p)) * shared_basis;
  mat shared_perp = identity_p - shared_basis * shared_basis.t();

  // ---------------------------------------------------------------------------
  // Step 4: study-specific spaces and factor scores
  // ---------------------------------------------------------------------------

  Rcpp::List B_hat_list(S);
  Rcpp::List F_hat_list(S);
  Rcpp::List H_hat_list(S);
  Rcpp::List U_hat_list(S);
  Rcpp::List residual_cov_list(S);
  Rcpp::List pilot_beta_list(S);

  for (int s = 0; s < S; ++s) {
    mat specific_cov = shared_perp * final_residual_cov[s] * shared_perp;
    mat specific_basis = top_eigenvectors(specific_cov, r_specific[s]);
    mat B_hat = std::sqrt(static_cast<double>(p)) * specific_basis;
    mat loading = arma::join_rows(A_hat, B_hat);

    mat scores = estimate_factor_scores(
      Xvec[s],
      Zvec[s],
      beta_hat_p_by_q,
      loading,
      moments[s].mean_x,
      moments[s].mean_z,
      moments[s].pi_x,
      factor_ridge
    );

    B_hat_list[s] = B_hat;
    F_hat_list[s] = scores.cols(0, r_shared - 1);
    H_hat_list[s] = scores.cols(
      r_shared, r_shared + r_specific[s] - 1
    );
    U_hat_list[s] = final_U[s];
    residual_cov_list[s] = final_residual_cov[s];
    pilot_beta_list[s] = pilot_beta[s];
  }

  // Beta_hat retains the original code convention q x p so that
  // X - Z * Beta_hat is dimensionally valid. Beta_hat_p_by_q matches the paper.
  return Rcpp::List::create(
    Rcpp::Named("Beta_hat") = beta_hat_p_by_q.t(),
    Rcpp::Named("Beta_hat_p_by_q") = beta_hat_p_by_q,
    Rcpp::Named("Beta_tilde_p_by_q") = beta_tilde,
    Rcpp::Named("A_hat") = A_hat,
    Rcpp::Named("B_hat") = B_hat_list,
    Rcpp::Named("F_hat") = F_hat_list,
    Rcpp::Named("H_hat") = H_hat_list,
    Rcpp::Named("U_hat") = U_hat_list,
    Rcpp::Named("residual_cov") = residual_cov_list,
    Rcpp::Named("pilot_beta_p_by_q") = pilot_beta_list,
    Rcpp::Named("study_weights") = weights
  );
}


// -----------------------------------------------------------------------------
// Alternating estimator for entrywise-missing X and fully observed Z
// -----------------------------------------------------------------------------

struct AdjustedResponseResult {
  mat adjusted_response;  // observed x_ij - l_j' u_i; NA where x_ij is missing
  mat scores;
};

AdjustedResponseResult factor_adjust_response_x_missing(
    const mat& X,
    const mat& Z,
    const mat& beta_p_by_q,
    const mat& loading,
    const vec& mean_x,
    const vec& mean_z,
    const vec& pi_x,
    const double score_ridge
) {
  const uword n = X.n_rows;
  const uword p = X.n_cols;
  const uword latent_rank = loading.n_cols;

  AdjustedResponseResult out;
  out.adjusted_response.set_size(n, p);
  out.adjusted_response.fill(arma::datum::nan);
  out.scores.zeros(n, latent_rank);

  for (uword i = 0; i < n; ++i) {
    vec z_centered = Z.row(i).t() - mean_z;
    mat gram(latent_rank, latent_rank, arma::fill::zeros);
    vec rhs(latent_rank, arma::fill::zeros);
    int observed_count = 0;

    // Estimate u_si from the observed entries of
    // x_si - beta z_si using IPW weighted least squares.
    for (uword j = 0; j < p; ++j) {
      const double x_value = X(i, j);
      if (!std::isfinite(x_value) || pi_x(j) <= 0.0) {
        continue;
      }

      ++observed_count;
      const double weight = 1.0 / pi_x(j);
      const double residual = x_value - mean_x(j) -
        arma::as_scalar(beta_p_by_q.row(j) * z_centered);
      vec loading_row = loading.row(j).t();

      gram += weight * loading_row * loading_row.t();
      rhs += weight * loading_row * residual;
    }

    if (observed_count == 0) {
      out.scores.row(i).fill(arma::datum::nan);
      continue;
    }

    gram.diag() += score_ridge;
    vec score;
    bool solved = arma::solve(
      score, gram, rhs, arma::solve_opts::likely_sympd
    );
    if (!solved) {
      score = arma::pinv(gram) * rhs;
    }
    out.scores.row(i) = score.t();

    // Remove only the estimated latent signal. The regression component is
    // retained in y_si so that Cov(y_si, z_si) identifies beta Sigma_zz.
    for (uword j = 0; j < p; ++j) {
      const double x_value = X(i, j);
      if (!std::isfinite(x_value)) {
        continue;
      }
      out.adjusted_response(i, j) = x_value - mean_x(j) -
        arma::as_scalar(loading.row(j) * score);
    }
  }

  return out;
}


// [[Rcpp::export]]
Rcpp::List missing_x_multifrm_alternating_cpp(
    Rcpp::List X_list,
    Rcpp::List Z_list,
    Rcpp::Nullable<Rcpp::NumericVector> study_weights = R_NilValue,
    const int rank_beta = 3,
    const int r_shared = 3,
    Rcpp::IntegerVector r_specific = Rcpp::IntegerVector::create(2),
    const bool high_dim = true,
    const double ridge_pilot = 1e-3,
    const double ridge_beta = 1e-6,
    const double ridge_score = 1e-6,
    const double pilot_shrinkage = 0.0,
    const double damping = 1.0,
    const int max_iter = 10,
    const double tolerance = 1e-4,
    const double covariance_eigen_floor = 1e-8,
    const int min_pair_count = 3
) {
  const int S = X_list.size();
  if (S <= 0 || Z_list.size() != S) {
    Rcpp::stop("X_list and Z_list must be nonempty and have equal length.");
  }
  if (r_specific.size() == 1 && S > 1) {
    r_specific = Rcpp::IntegerVector(S, r_specific[0]);
  }
  if (r_specific.size() != S) {
    Rcpp::stop("r_specific must have length 1 or S.");
  }
  if (pilot_shrinkage < 0.0 || pilot_shrinkage > 1.0) {
    Rcpp::stop("pilot_shrinkage must lie in [0, 1].");
  }
  if (damping <= 0.0 || damping > 1.0) {
    Rcpp::stop("damping must lie in (0, 1].");
  }
  if (max_iter < 1 || tolerance <= 0.0) {
    Rcpp::stop("max_iter and tolerance must be positive.");
  }

  std::vector<mat> Xvec(S);
  std::vector<mat> Zvec(S);
  std::vector<StudyMoments> moments;
  moments.reserve(S);

  int p = -1;
  int q = -1;
  double total_n = 0.0;

  for (int s = 0; s < S; ++s) {
    Xvec[s] = Rcpp::as<mat>(X_list[s]);
    Zvec[s] = Rcpp::as<mat>(Z_list[s]);

    if (Xvec[s].n_rows != Zvec[s].n_rows) {
      Rcpp::stop("X and Z must have equal row counts within each study.");
    }
    if (!Zvec[s].is_finite()) {
      Rcpp::stop(
        "missing_x_multifrm_alternating_cpp requires fully observed Z."
      );
    }
    if (s == 0) {
      p = Xvec[s].n_cols;
      q = Zvec[s].n_cols;
    } else if (Xvec[s].n_cols != static_cast<uword>(p) ||
               Zvec[s].n_cols != static_cast<uword>(q)) {
      Rcpp::stop("All studies must have common X and Z dimensions.");
    }
    if (r_shared + r_specific[s] > p) {
      Rcpp::stop("r_shared + r_specific[s] cannot exceed p.");
    }

    StudyMoments current = estimate_study_moments(
      Xvec[s], Zvec[s], min_pair_count
    );
    if (arma::any(current.pi_x <= 0.0)) {
      Rcpp::stop("Every X coordinate must have a positive observation rate.");
    }
    moments.push_back(current);
    total_n += static_cast<double>(Xvec[s].n_rows);
  }

  vec weights = parse_study_weights(S, study_weights);
  mat identity_p = arma::eye(p, p);

  // ---------------------------------------------------------------------------
  // Initial pairwise-moment estimator
  // ---------------------------------------------------------------------------

  mat pooled_Sxz(p, q, arma::fill::zeros);
  mat pooled_Szz(q, q, arma::fill::zeros);
  for (int s = 0; s < S; ++s) {
    const double ns = static_cast<double>(moments[s].n);
    pooled_Sxz += ns * moments[s].Sxz / total_n;
    pooled_Szz += ns * moments[s].Szz / total_n;
  }

  mat beta_pool = right_ridge_solve(
    pooled_Sxz,
    pooled_Szz,
    ridge_pilot,
    covariance_eigen_floor
  );

  std::vector<mat> initial_projection(S);
  Rcpp::List pilot_beta_list(S);

  for (int s = 0; s < S; ++s) {
    mat beta_study = right_ridge_solve(
      moments[s].Sxz,
      moments[s].Szz,
      ridge_pilot,
      covariance_eigen_floor
    );
    mat beta_pilot = (1.0 - pilot_shrinkage) * beta_pool +
      pilot_shrinkage * beta_study;

    mat Sigma_res = residual_covariance(moments[s], beta_pilot);
    const int total_rank_s = r_shared + r_specific[s];
    mat U = top_eigenvectors(Sigma_res, total_rank_s);
    initial_projection[s] = U * U.t();
    pilot_beta_list[s] = beta_pilot;
  }

  mat initial_numerator(p, q, arma::fill::zeros);
  mat beta_denominator(q, q, arma::fill::zeros);
  for (int s = 0; s < S; ++s) {
    initial_numerator += weights(s) *
      (identity_p - initial_projection[s]) * moments[s].Sxz;
    beta_denominator += weights(s) * moments[s].Szz;
  }

  mat beta_current = right_ridge_solve(
    initial_numerator,
    beta_denominator,
    ridge_beta,
    covariance_eigen_floor
  );
  if (high_dim) {
    beta_current = rank_projection_missing(beta_current, rank_beta);
  }

  Rcpp::List beta_path(max_iter + 1);
  beta_path[0] = beta_current;
  vec relative_change(max_iter, arma::fill::value(arma::datum::nan));

  std::vector<mat> current_U(S);
  std::vector<mat> current_scores(S);
  std::vector<mat> current_adjusted_response(S);
  bool converged = false;
  int iterations_used = 0;

  // ---------------------------------------------------------------------------
  // Alternation: beta -> loading spaces -> scores -> adjusted Y -> beta
  // ---------------------------------------------------------------------------

  for (int iteration = 0; iteration < max_iter; ++iteration) {
    mat yz_numerator(p, q, arma::fill::zeros);

    for (int s = 0; s < S; ++s) {
      mat Sigma_res = residual_covariance(moments[s], beta_current);
      const int total_rank_s = r_shared + r_specific[s];
      current_U[s] = top_eigenvectors(Sigma_res, total_rank_s);

      AdjustedResponseResult adjusted = factor_adjust_response_x_missing(
        Xvec[s],
        Zvec[s],
        beta_current,
        current_U[s],
        moments[s].mean_x,
        moments[s].mean_z,
        moments[s].pi_x,
        ridge_score
      );

      current_scores[s] = adjusted.scores;
      current_adjusted_response[s] = adjusted.adjusted_response;

      PreparedMatrix Yp = prepare_matrix(adjusted.adjusted_response);
      PreparedMatrix Zp = prepare_matrix(Zvec[s]);
      mat Sigma_yz = pairwise_cross_cov(
        Yp, Zp, min_pair_count
      );
      yz_numerator += weights(s) * Sigma_yz;
    }

    mat beta_candidate = right_ridge_solve(
      yz_numerator,
      beta_denominator,
      ridge_beta,
      covariance_eigen_floor
    );
    if (high_dim) {
      beta_candidate = rank_projection_missing(beta_candidate, rank_beta);
    }

    mat beta_new = (1.0 - damping) * beta_current +
      damping * beta_candidate;
    if (high_dim) {
      beta_new = rank_projection_missing(beta_new, rank_beta);
    }

    const double denominator = std::max(
      arma::norm(beta_current, "fro"), 1e-12
    );
    relative_change(iteration) =
      arma::norm(beta_new - beta_current, "fro") / denominator;

    beta_current = beta_new;
    beta_path[iteration + 1] = beta_current;
    iterations_used = iteration + 1;

    if (relative_change(iteration) < tolerance) {
      converged = true;
      break;
    }
  }

  relative_change = relative_change.head(iterations_used);
  Rcpp::List beta_path_used(iterations_used + 1);
  for (int k = 0; k <= iterations_used; ++k) {
    beta_path_used[k] = beta_path[k];
  }

  // ---------------------------------------------------------------------------
  // Final shared/specific loadings and scores
  // ---------------------------------------------------------------------------

  std::vector<mat> final_residual_cov(S);
  std::vector<mat> final_U(S);
  mat average_projection(p, p, arma::fill::zeros);
  const double weight_sum = arma::accu(weights);

  for (int s = 0; s < S; ++s) {
    final_residual_cov[s] = residual_covariance(
      moments[s], beta_current
    );
    const int total_rank_s = r_shared + r_specific[s];
    final_U[s] = top_eigenvectors(final_residual_cov[s], total_rank_s);
    average_projection += (weights(s) / weight_sum) *
      final_U[s] * final_U[s].t();
  }

  mat shared_basis = top_eigenvectors(average_projection, r_shared);
  mat A_hat = std::sqrt(static_cast<double>(p)) * shared_basis;
  mat shared_perp = identity_p - shared_basis * shared_basis.t();

  Rcpp::List B_hat_list(S);
  Rcpp::List F_hat_list(S);
  Rcpp::List H_hat_list(S);
  Rcpp::List U_hat_list(S);

  for (int s = 0; s < S; ++s) {
    mat Sigma_specific = shared_perp *
      final_residual_cov[s] * shared_perp;
    mat specific_basis = top_eigenvectors(
      Sigma_specific, r_specific[s]
    );
    mat B_hat = std::sqrt(static_cast<double>(p)) * specific_basis;
    mat loading = arma::join_rows(A_hat, B_hat);

    AdjustedResponseResult final_adjusted =
      factor_adjust_response_x_missing(
        Xvec[s],
        Zvec[s],
        beta_current,
        loading,
        moments[s].mean_x,
        moments[s].mean_z,
        moments[s].pi_x,
        ridge_score
      );

    B_hat_list[s] = B_hat;
    F_hat_list[s] = final_adjusted.scores.cols(
      0, r_shared - 1
    );
    H_hat_list[s] = final_adjusted.scores.cols(
      r_shared, r_shared + r_specific[s] - 1
    );
    U_hat_list[s] = final_U[s];
  }

  return Rcpp::List::create(
    // q x p: computational convention X = Z Beta
    Rcpp::Named("Beta_hat") = beta_current.t(),
    // p x q: notation used in the manuscript
    Rcpp::Named("Beta_hat_p_by_q") = beta_current,
    Rcpp::Named("A_hat") = A_hat,
    Rcpp::Named("B_hat") = B_hat_list,
    Rcpp::Named("F_hat") = F_hat_list,
    Rcpp::Named("H_hat") = H_hat_list,
    Rcpp::Named("U_hat") = U_hat_list,
    Rcpp::Named("beta_path_p_by_q") = beta_path_used,
    Rcpp::Named("relative_change") = relative_change,
    Rcpp::Named("iterations") = iterations_used,
    Rcpp::Named("converged") = converged,
    Rcpp::Named("pilot_beta_p_by_q") = pilot_beta_list,
    Rcpp::Named("study_weights") = weights
  );
}
