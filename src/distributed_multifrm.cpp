// [[Rcpp::depends(RcppArmadillo)]]
// [[Rcpp::plugins(cpp11)]]

#include <RcppArmadillo.h>
#include <algorithm>
#include <cmath>
#include <vector>

using namespace Rcpp;
using namespace arma;

namespace {

// Truncated SVD via IRLBA or direct economic SVD for rank projection P_d(M)
Rcpp::List irlbaCpp(const arma::mat& X, const int rank) {
  if (rank <= 0) {
    Rcpp::stop("rank must be positive in irlbaCpp().");
  }
  const int max_rank = std::min(X.n_rows, X.n_cols);
  if (rank > max_rank) {
    Rcpp::stop("rank cannot exceed min(nrow(X), ncol(X)).");
  }
  Rcpp::Environment irlba_env = Rcpp::Environment::namespace_env("irlba");
  Rcpp::Function irlba = irlba_env["irlba"];
  return irlba(
    Rcpp::Named("A")  = X,
    Rcpp::Named("nv") = rank,
    Rcpp::Named("nu") = rank
  );
}

arma::mat leading_eigenvectors(const arma::mat& covariance, const int rank) {
  const int p = static_cast<int>(covariance.n_rows);
  if (covariance.n_rows != covariance.n_cols) {
    Rcpp::stop("Covariance matrix must be square.");
  }
  if (rank < 0 || rank > p) {
    Rcpp::stop("Requested latent rank must lie in [0, p].");
  }
  if (rank == 0) {
    return arma::mat(p, 0);
  }

  if (rank == p) {
    arma::vec eigenvalues;
    arma::mat eigenvectors;
    bool success = arma::eig_sym(eigenvalues, eigenvectors, covariance);
    if (!success) {
      Rcpp::stop("Full eigen decomposition failed.");
    }
    // Return eigenvectors in descending order of eigenvalues
    return arma::fliplr(eigenvectors);
  }

  // Use IRLBA for efficient partial SVD/eigen-decomposition of symmetric PSD matrices
  Rcpp::List svd_fit = irlbaCpp(covariance, rank);
  arma::mat U = Rcpp::as<arma::mat>(svd_fit["u"]);
  if (U.n_rows != covariance.n_rows || U.n_cols < static_cast<arma::uword>(rank)) {
    Rcpp::stop("irlba returned an invalid left singular-vector matrix.");
  }
  return U.cols(0, rank - 1);
}

arma::mat truncated_svd(const arma::mat& beta, const int rank) {
  const int max_rank = std::min(beta.n_rows, beta.n_cols);
  if (rank < 0 || rank > max_rank) {
    Rcpp::stop("rank_beta must lie between 0 and min(p, q).");
  }
  if (rank == 0) {
    return arma::mat(beta.n_rows, beta.n_cols, arma::fill::zeros);
  }

  if (rank == max_rank) {
    arma::mat U, V;
    arma::vec d;
    bool success = arma::svd_econ(U, d, V, beta, "both", "std");
    if (!success) {
      Rcpp::stop("Economy SVD failed in truncated_svd.");
    }
    return U.cols(0, rank - 1) * arma::diagmat(d.head(rank)) * V.cols(0, rank - 1).t();
  }

  Rcpp::List svd_fit = irlbaCpp(beta, rank);
  arma::mat U = Rcpp::as<arma::mat>(svd_fit["u"]);
  arma::mat V = Rcpp::as<arma::mat>(svd_fit["v"]);
  arma::vec d = Rcpp::as<arma::vec>(svd_fit["d"]);

  return U.cols(0, rank - 1) * arma::diagmat(d.head(rank)) * V.cols(0, rank - 1).t();
}

} // namespace

// ============================================================================
// 1. Center-Side Local Worker Functions (No individual-level data leaves center)
// ============================================================================

// Round 1 (Local): Compute local moments, pilot regression, residual covariance,
// and extract summary matrices Ms and Gs for master aggregation.
// [[Rcpp::export]]
Rcpp::List local_round1_worker(
    const arma::mat& Xs,
    const arma::mat& Zs,
    const int r_tot,             // r + r_s
    const double omega_s,
    const double lambda_pilot = 1e-6) {

  const uword ns = Xs.n_rows;
  const uword p  = Xs.n_cols;
  const uword q  = Zs.n_cols;

  if (Zs.n_rows != ns) {
    Rcpp::stop("Row dimension mismatch between Xs and Zs in local worker.");
  }

  // Second-order sample moments (assuming centered data within center)
  mat Sigma_xx = (Xs.t() * Xs) / static_cast<double>(ns);
  mat Sigma_xz = (Xs.t() * Zs) / static_cast<double>(ns);
  mat Sigma_zz = (Zs.t() * Zs) / static_cast<double>(ns);

  // Local ridge pilot estimator: beta_s^(0) = Sigma_xz * (Sigma_zz + lambda_0 * I_q)^(-1)
  mat reg_inv = Sigma_zz;
  reg_inv.diag() += lambda_pilot;
  mat beta_pilot;
  bool ok = arma::solve(beta_pilot, reg_inv.t(), Sigma_xz.t(),
                        arma::solve_opts::likely_sympd + arma::solve_opts::no_approx);
  if (!ok) {
    beta_pilot = arma::pinv(reg_inv.t()) * Sigma_xz.t();
  }
  beta_pilot = beta_pilot.t(); // p x q

  // Residual covariance: Sigma_res,s = Sigma_xx - beta^(0) Sigma_zx - Sigma_xz beta^(0)T + beta^(0) Sigma_zz beta^(0)T
  mat Sigma_res = Sigma_xx - beta_pilot * Sigma_xz.t() - Sigma_xz * beta_pilot.t() +
                  beta_pilot * Sigma_zz * beta_pilot.t();
  Sigma_res = 0.5 * (Sigma_res + Sigma_res.t()); // Ensure numerical symmetry

  // Extract latent loading subspace U_s in R^(p x (r + r_s))
  mat U_tilde = leading_eigenvectors(Sigma_res, r_tot);

  // Projection operator: P_s = U_tilde * U_tilde^T, P_s^perp = I_p - P_s
  mat P_tilde = U_tilde * U_tilde.t();
  mat P_tilde_perp = eye<mat>(p, p) - P_tilde;

  // Compute transmission summary matrices: M_s = omega_s * P_tilde_perp * Sigma_xz, G_s = omega_s * Sigma_zz
  mat M_s = omega_s * (P_tilde_perp * Sigma_xz); // p x q
  mat G_s = omega_s * Sigma_zz;                   // q x q

  return Rcpp::List::create(
    _["M_s"] = M_s,
    _["G_s"] = G_s,
    _["Sigma_xx"] = Sigma_xx,
    _["Sigma_xz"] = Sigma_xz,
    _["Sigma_zz"] = Sigma_zz,
    _["beta_pilot"] = beta_pilot
  );
}

// Round 2 (Local): Receive beta_hat from Master, update residual covariance,
// and extract updated loading subspace U_hat_s for shared space aggregation.
// [[Rcpp::export]]
Rcpp::List local_round2_worker(
    const arma::mat& Sigma_xx,
    const arma::mat& Sigma_xz,
    const arma::mat& Sigma_zz,
    const arma::mat& beta_hat,
    const int r_tot) {

  // Update residual covariance with beta_hat:
  mat Sigma_res_hat = Sigma_xx - beta_hat * Sigma_xz.t() - Sigma_xz * beta_hat.t() +
                      beta_hat * Sigma_zz * beta_hat.t();
  Sigma_res_hat = 0.5 * (Sigma_res_hat + Sigma_res_hat.t());

  // Leading r + r_s eigenvectors
  mat U_hat_s = leading_eigenvectors(Sigma_res_hat, r_tot);

  return Rcpp::List::create(
    _["U_hat_s"] = U_hat_s,
    _["Sigma_res_hat"] = Sigma_res_hat
  );
}

// Post-Processing (Local): Receive A_hat from Master, recover study-specific loading B_s,
// and optionally estimate individual latent factor scores f_si, h_si locally.
// [[Rcpp::export]]
Rcpp::List local_final_worker(
    const arma::mat& Xs,
    const arma::mat& Zs,
    const arma::mat& Sigma_res_hat,
    const arma::mat& A_hat,
    const arma::mat& beta_hat,
    const int r_specific) {

  const uword p = Xs.n_cols;
  const uword ns = Xs.n_rows;

  // Normalized orthogonal projector of shared loadings
  // By Theorem 5.1, A_hat has scale sqrt(p) * Gamma. Projector P_A = Gamma * Gamma^T
  mat Gamma_A = arma::orth(A_hat);
  mat P_A = Gamma_A * Gamma_A.t();
  mat P_A_perp = eye<mat>(p, p) - P_A;

  // Deflated residual covariance: Sigma_res^(s) = P_A_perp * Sigma_res_hat * P_A_perp
  mat Sigma_res_specific = P_A_perp * Sigma_res_hat * P_A_perp;
  Sigma_res_specific = 0.5 * (Sigma_res_specific + Sigma_res_specific.t());

  // Top r_s eigenvectors give B_s
  mat B_s = leading_eigenvectors(Sigma_res_specific, r_specific);

  // Residualized individual observations: X_tilde = X - Z * beta_hat^T
  mat X_tilde = Xs - Zs * beta_hat.t();

  // Factor scores via orthogonal projection (scaled by 1/p as defined in Section 3.3)
  mat F_s(ns, A_hat.n_cols, fill::zeros);
  mat H_s(ns, r_specific, fill::zeros);

  if (A_hat.n_cols > 0) {
    F_s = (X_tilde * A_hat) / static_cast<double>(p);
  }
  if (r_specific > 0) {
    H_s = (X_tilde * B_s) / static_cast<double>(p);
  }

  return Rcpp::List::create(
    _["B_s"] = B_s,
    _["F_s"] = F_s,
    _["H_s"] = H_s
  );
}

// ============================================================================
// 2. Master Coordinating Server Functions (Aggregator)
// ============================================================================

// Master Aggregation 1: Aggregate summary matrices M_s and G_s to solve for beta_hat
// [[Rcpp::export]]
Rcpp::List master_aggregate_beta(
    const Rcpp::List& M_list,
    const Rcpp::List& G_list,
    const int rank_beta,
    const double lambda_N = 1e-6) {

  const int S = M_list.size();
  if (S == 0 || G_list.size() != S) {
    Rcpp::stop("M_list and G_list must be nonempty lists of equal length.");
  }

  mat M = Rcpp::as<mat>(M_list[0]);
  mat G = Rcpp::as<mat>(G_list[0]);
  for (int s = 1; s < S; ++s) {
    M += Rcpp::as<mat>(M_list[s]);
    G += Rcpp::as<mat>(G_list[s]);
  }

  const uword q = G.n_cols;
  mat G_reg = G;
  G_reg.diag() += lambda_N;

  // beta_tilde = M * (G + lambda_N * I_q)^(-1)
  mat beta_tilde;
  bool ok = arma::solve(beta_tilde, G_reg.t(), M.t(),
                        arma::solve_opts::likely_sympd + arma::solve_opts::no_approx);
  if (!ok) {
    beta_tilde = arma::pinv(G_reg.t()) * M.t();
  }
  beta_tilde = beta_tilde.t(); // p x q

  // Low-rank spectral projection: beta_hat = P_d(beta_tilde)
  mat beta_hat = truncated_svd(beta_tilde, rank_beta);

  return Rcpp::List::create(
    _["beta_tilde"] = beta_tilde,
    _["beta_hat"]   = beta_hat,
    _["M_aggregated"] = M,
    _["G_aggregated"] = G
  );
}

// Master Aggregation 2: Aggregate low-rank subspaces U_hat_s to extract shared loadings A_hat
// [[Rcpp::export]]
Rcpp::List master_aggregate_shared_loadings(
    const Rcpp::List& U_list,
    const int r_shared,
    Rcpp::Nullable<Rcpp::NumericVector> omega_P_in = R_NilValue) {

  const int S = U_list.size();
  if (S == 0) {
    Rcpp::stop("U_list must be nonempty.");
  }

  NumericVector omega_P(S, 1.0 / static_cast<double>(S));
  if (omega_P_in.isNotNull()) {
    omega_P = Rcpp::as<NumericVector>(omega_P_in.get());
  }

  mat U0 = Rcpp::as<mat>(U_list[0]);
  const uword p = U0.n_rows;

  // Average projection operator: P_bar = sum_{s=1}^S omega_s^P * (U_s * U_s^T)
  mat P_bar(p, p, fill::zeros);
  for (int s = 0; s < S; ++s) {
    mat Us = Rcpp::as<mat>(U_list[s]);
    P_bar += omega_P[s] * (Us * Us.t());
  }
  P_bar = 0.5 * (P_bar + P_bar.t());

  // Leading r eigenvectors of P_bar: Gamma
  mat Gamma = leading_eigenvectors(P_bar, r_shared);

  // Scaled shared loading matrix: A_hat = sqrt(p) * Gamma
  mat A_hat = std::sqrt(static_cast<double>(p)) * Gamma;

  return Rcpp::List::create(
    _["A_hat"] = A_hat,
    _["Gamma"] = Gamma,
    _["P_bar"] = P_bar
  );
}

// ============================================================================
// 3. Complete Two-Round Distributed MultiFRM Pipeline
// ============================================================================

// End-to-end execution of the Distributed MultiFRM algorithm.
// Takes list of study matrices X_list and Z_list, executes Round 1 and Round 2
// communication between simulated centers and coordinator master.
// [[Rcpp::export(name = ".distributed_multifrm_cpp")]]
Rcpp::List distributed_multifrm_cpp(
    const Rcpp::List& X_list,
    const Rcpp::List& Z_list,
    const int rank_beta,
    const int r_shared,
    const Rcpp::IntegerVector& r_specific,
    Rcpp::Nullable<Rcpp::NumericVector> study_weights_in = R_NilValue,
    const double lambda_pilot = 1e-6,
    const double lambda_final = 1e-6) {

  const int S = X_list.size();
  if (S == 0 || Z_list.size() != S) {
    Rcpp::stop("X_list and Z_list must be nonempty lists of equal length.");
  }
  if (r_specific.size() != S) {
    Rcpp::stop("r_specific must have length equal to the number of studies S.");
  }

  // Calculate sample sizes and default weights omega_s = n_s / N
  double total_N = 0.0;
  std::vector<double> n_vec(S);
  for (int s = 0; s < S; ++s) {
    mat Xs = Rcpp::as<mat>(X_list[s]);
    n_vec[s] = static_cast<double>(Xs.n_rows);
    total_N += n_vec[s];
  }

  NumericVector study_weights(S);
  if (study_weights_in.isNotNull()) {
    study_weights = Rcpp::as<NumericVector>(study_weights_in.get());
  } else {
    for (int s = 0; s < S; ++s) {
      study_weights[s] = n_vec[s] / total_N;
    }
  }

  // --------------------------------------------------------------------------
  // ROUND 1: LOCAL SUMMARY COMPUTATION & TRANSMISSION
  // --------------------------------------------------------------------------
  List M_list(S);
  List G_list(S);
  List Sigma_xx_list(S);
  List Sigma_xz_list(S);
  List Sigma_zz_list(S);
  List pilot_beta_list(S);

  for (int s = 0; s < S; ++s) {
    mat Xs = Rcpp::as<mat>(X_list[s]);
    mat Zs = Rcpp::as<mat>(Z_list[s]);
    const int r_tot = r_shared + r_specific[s];

    Rcpp::List local_res1 = local_round1_worker(
      Xs, Zs, r_tot, study_weights[s], lambda_pilot
    );

    M_list[s] = local_res1["M_s"];
    G_list[s] = local_res1["G_s"];
    Sigma_xx_list[s] = local_res1["Sigma_xx"];
    Sigma_xz_list[s] = local_res1["Sigma_xz"];
    Sigma_zz_list[s] = local_res1["Sigma_zz"];
    pilot_beta_list[s] = local_res1["beta_pilot"];
  }

  // --------------------------------------------------------------------------
  // ROUND 1: MASTER AGGREGATION & BROADCAST OF BETA_HAT
  // --------------------------------------------------------------------------
  Rcpp::List master_beta_res = master_aggregate_beta(
    M_list, G_list, rank_beta, lambda_final
  );
  mat beta_hat = Rcpp::as<mat>(master_beta_res["beta_hat"]);
  mat beta_tilde = Rcpp::as<mat>(master_beta_res["beta_tilde"]);

  // --------------------------------------------------------------------------
  // ROUND 2: LOCAL SUBSPACE UPDATE & TRANSMISSION
  // --------------------------------------------------------------------------
  List U_hat_list(S);
  List Sigma_res_hat_list(S);

  for (int s = 0; s < S; ++s) {
    mat Sigma_xx = Rcpp::as<mat>(Sigma_xx_list[s]);
    mat Sigma_xz = Rcpp::as<mat>(Sigma_xz_list[s]);
    mat Sigma_zz = Rcpp::as<mat>(Sigma_zz_list[s]);
    const int r_tot = r_shared + r_specific[s];

    Rcpp::List local_res2 = local_round2_worker(
      Sigma_xx, Sigma_xz, Sigma_zz, beta_hat, r_tot
    );

    U_hat_list[s] = local_res2["U_hat_s"];
    Sigma_res_hat_list[s] = local_res2["Sigma_res_hat"];
  }

  // --------------------------------------------------------------------------
  // ROUND 2: MASTER AGGREGATION & BROADCAST OF A_HAT
  // --------------------------------------------------------------------------
  Rcpp::List master_loading_res = master_aggregate_shared_loadings(
    U_hat_list, r_shared, study_weights
  );
  mat A_hat = Rcpp::as<mat>(master_loading_res["A_hat"]);

  // --------------------------------------------------------------------------
  // POST-PROCESSING: LOCAL SPECIFIC LOADINGS AND FACTOR SCORES
  // --------------------------------------------------------------------------
  List B_list(S);
  List F_list(S);
  List H_list(S);

  for (int s = 0; s < S; ++s) {
    mat Xs = Rcpp::as<mat>(X_list[s]);
    mat Zs = Rcpp::as<mat>(Z_list[s]);
    mat Sigma_res_hat = Rcpp::as<mat>(Sigma_res_hat_list[s]);

    Rcpp::List local_final = local_final_worker(
      Xs, Zs, Sigma_res_hat, A_hat, beta_hat, r_specific[s]
    );

    B_list[s] = local_final["B_s"];
    F_list[s] = local_final["F_s"];
    H_list[s] = local_final["H_s"];
  }

  return Rcpp::List::create(
    _["Beta_tilde"] = beta_tilde,
    _["Beta_hat"]   = beta_hat,
    _["A_hat"]      = A_hat,
    _["B_list"]     = B_list,
    _["F_list"]     = F_list,
    _["H_list"]     = H_list,
    _["pilot_beta"] = pilot_beta_list,
    _["settings"]   = Rcpp::List::create(
      _["rank_beta"]     = rank_beta,
      _["r_shared"]      = r_shared,
      _["r_specific"]    = r_specific,
      _["study_weights"] = study_weights,
      _["lambda_pilot"]  = lambda_pilot,
      _["lambda_final"]  = lambda_final
    )
  );
}
