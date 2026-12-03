// Standalone replacement: Rcpp::sourceCpp("SelectParam.cpp")
// Inputs are complete, already centered matrices. Beta_hat has dimensions q x p.
// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace multifrm_selection {
struct Decomposition {
  arma::mat U, V;
  arma::vec d;
};

Decomposition svd(const arma::mat& X, const int ncomp) {
  const int max_rank =
    static_cast<int>(std::min(X.n_rows, X.n_cols));
  
  if (ncomp < 1 || ncomp > max_rank)
    Rcpp::stop("ncomp must lie in [1, min(nrow(X), ncol(X))].");
  
  Decomposition a;
  
  // Near-full decompositions are better handled by the exact SVD.
  if (ncomp >= max_rank - 1) {
    if (!arma::svd_econ(a.U, a.d, a.V, X, "both", "std"))
      Rcpp::stop("SVD failed in dimension selection.");
    
    a.U = a.U.cols(0, ncomp - 1);
    a.V = a.V.cols(0, ncomp - 1);
    a.d = a.d.head(ncomp);
    return a;
  }
  
  // Use the namespace so library(irlba) is not required.
  Rcpp::Environment ns =
    Rcpp::Environment::namespace_env("irlba");
  Rcpp::Function irlba = ns["irlba"];
  
  Rcpp::List fit = irlba(
    Rcpp::Named("A")  = X,
    Rcpp::Named("nv") = ncomp,
    Rcpp::Named("nu") = ncomp
  );
  
  a.U = Rcpp::as<arma::mat>(fit["u"]);
  a.V = Rcpp::as<arma::mat>(fit["v"]);
  a.d = Rcpp::as<arma::vec>(fit["d"]);
  
  return a;
}
// Regress Y on Z using the unnormalized sum-of-squares penalty ridge.
arma::mat regress(const arma::mat& Z, const arma::mat& Y, double ridge) {
  if (ridge == 0.0) return arma::pinv(Z) * Y;
  arma::mat result;
  if (Z.n_cols <= Z.n_rows) {
    arma::mat G = Z.t() * Z;
    G.diag() += ridge;
    if (!arma::solve(result, G, Z.t() * Y,
                     arma::solve_opts::likely_sympd + arma::solve_opts::no_approx))
      Rcpp::stop("Primal ridge solve failed.");
  } else {
    arma::mat G = Z * Z.t();
    G.diag() += ridge;
    arma::mat dual;
    if (!arma::solve(dual, G, Y,
                     arma::solve_opts::likely_sympd + arma::solve_opts::no_approx))
      Rcpp::stop("Dual ridge solve failed.");
    result = Z.t() * dual;
  }
  return result;
}

// k=1,...,upper needs upper+1 spectral values. Ratios with a numerically
// zero denominator are regularized solely to avoid 0/0 and roundoff spikes.
int ratio_rank(const arma::vec& values, int upper, arma::vec& ratios) {
  upper = std::min(upper, static_cast<int>(values.n_elem) - 1);
  if (upper < 1) Rcpp::stop("At least two spectral values are required.");
  const double floor = std::max(values(0) * 1e-12,
                               std::numeric_limits<double>::min());
  ratios.set_size(upper);
  if (values(0) <= std::numeric_limits<double>::min()) {
    ratios.ones();
    Rcpp::warning("Zero spectrum: positive-rank ratio selection is not informative.");
    return 1;
  }
  for (int k = 0; k < upper; ++k)
    ratios(k) = values(k) / std::max(values(k + 1), floor);
  return static_cast<int>(ratios.index_max()) + 1;
}
arma::mat truncate(const Decomposition& a, int k) {
  return a.U.cols(0,k-1) * arma::diagmat(a.d.head(k)) * a.V.cols(0,k-1).t();
}
int regularized_ratio_rank(
    const arma::vec& values,
    const int upper,
    const double gamma,
    arma::vec& ratios
) {
  if (!std::isfinite(gamma) || gamma <= 0.0)
    Rcpp::stop("Ratio regularization must be finite and positive.");
  
  if (upper < 1 ||
      values.n_elem < static_cast<arma::uword>(upper + 1))
    Rcpp::stop("Ratio selection requires upper + 1 spectral values.");
  
  if (!values.is_finite() || arma::any(values < 0.0))
    Rcpp::stop("Spectral values must be finite and nonnegative.");
  
  ratios.set_size(upper);
  
  for (int k = 0; k < upper; ++k) {
    ratios(k) =
      (values(k) + gamma) / (values(k + 1) + gamma);
  }
  
  return static_cast<int>(ratios.index_max()) + 1;
}
}
// Inputs must be complete and already centered.
// gamma_factor: positive scalar or length-S vector, in covariance-eigenvalue units.
// gamma_beta: positive scalar, in regression-singular-value units.
// [[Rcpp::export]]
Rcpp::List selectParam_cpp(
    Rcpp::List X_list,
    Rcpp::List Z_list,
    const int rank_beta_max = 3,
    const int r_shared_max = 6,
    const int r_specific_max = 3,
    const double tau_n = 0.1,
    const bool high_dim = true,
    const double ridge = 1e-6,
    Rcpp::Nullable<Rcpp::NumericVector> gamma_factor = R_NilValue,
    const double gamma_beta = NA_REAL
) {
  using namespace arma;
  using namespace Rcpp;
  using namespace multifrm_selection;
  
  const int S = X_list.size();
  
  if (S < 1 || Z_list.size() != S)
    stop("Provide equally sized nonempty lists.");
  
  if (rank_beta_max < 1 ||
      r_shared_max < 0 || r_specific_max < 0)
    stop("Invalid rank bounds.");
  
  const double upper_sum =
    double(r_shared_max) + double(r_specific_max);
  
  if (upper_sum < 1.0 ||
      upper_sum > std::numeric_limits<int>::max())
    stop("The sum of latent rank bounds must be positive and representable.");
  
  if (!std::isfinite(tau_n) || tau_n <= 0.0 || tau_n >= 1.0)
    stop("tau_n must lie in (0,1).");
  
  if (!std::isfinite(ridge) || ridge < 0.0)
    stop("ridge must be finite and nonnegative.");
  
  // Explicit inputs avoid imposing an arbitrary theoretical tuning rule.
  if (gamma_factor.isNull())
    stop("Supply gamma_factor as a positive scalar or a length-S vector.");
  
  NumericVector gamma_input =
    as<NumericVector>(gamma_factor.get());
  
  if (gamma_input.size() != 1 && gamma_input.size() != S)
    stop("gamma_factor must have length 1 or S.");
  
  NumericVector gamma_s(S);
  
  for (int s = 0; s < S; ++s) {
    const double value =
      gamma_input[gamma_input.size() == 1 ? 0 : s];
    
    if (!std::isfinite(value) || value <= 0.0)
      stop("All gamma_factor values must be finite and positive.");
    
    gamma_s[s] = value;
  }
  
  if (high_dim &&
      (!std::isfinite(gamma_beta) || gamma_beta <= 0.0))
    stop("Supply a finite positive gamma_beta when high_dim = TRUE.");
  
  std::vector<mat> X(S), Z(S), U(S);
  
  uword N = 0;
  uword p = 0;
  uword q = 0;
  
  IntegerVector total_rank(S), rs(S), candidate_max(S);
  NumericVector weights(S);
  List local_eigenvalues(S), local_ratios(S);
  
  for (int s = 0; s < S; ++s) {
    X[s] = as<mat>(X_list[s]);
    Z[s] = as<mat>(Z_list[s]);
    
    if (s == 0) {
      p = X[s].n_cols;
      q = Z[s].n_cols;
    }
    
    if (p < 2 || q == 0 ||
        X[s].n_rows < 2 ||
        X[s].n_rows != Z[s].n_rows ||
        X[s].n_cols != p ||
        Z[s].n_cols != q)
      stop("Invalid or incompatible study dimensions; p must be at least 2.");
    
    if (!X[s].is_finite() || !Z[s].is_finite())
      stop("Inputs must be finite.");
    
    N += X[s].n_rows;
  }
  
  // ----------------------------------------------------------
  // 1. Local total dimensions: regularized eigenvalue ratios
  // ----------------------------------------------------------
  mat Pavg(p, p, fill::zeros);
  
  for (int s = 0; s < S; ++s) {
    checkUserInterrupt();
    
    mat b0 = regress(Z[s], X[s], ridge);
    
    const int upper = std::min(
      static_cast<int>(upper_sum),
      static_cast<int>(std::min(X[s].n_rows, p)) - 1
    );
    
    candidate_max[s] = upper;
    
    Decomposition a = multifrm_selection::svd(
      X[s] - Z[s] * b0,
      upper + 1
    );
    
    vec eigenvalues =
      square(a.d) / double(X[s].n_rows);
    
    vec ratios;
    
    const int k = regularized_ratio_rank(
      eigenvalues, upper, gamma_s[s], ratios
    );
    
    total_rank[s] = k;
    U[s] = a.V.cols(0, k - 1);
    
    weights[s] = double(X[s].n_rows) / double(N);
    Pavg += weights[s] * U[s] * U[s].t();
    
    local_eigenvalues[s] = eigenvalues;
    local_ratios[s] = ratios;
  }
  
  // ----------------------------------------------------------
  // 2. Shared dimension: unchanged near-one threshold
  // ----------------------------------------------------------
  vec mu;
  
  if (!eig_sym(mu, 0.5 * (Pavg + Pavg.t())))
    stop("Projection eigendecomposition failed.");
  
  mu = reverse(mu);
  
  int r = 0;
  
  for (uword j = 0; j < mu.n_elem; ++j) {
    if (mu(j) >= 1.0 - tau_n)
      ++r;
  }
  
  for (int s = 0; s < S; ++s) {
    if (r > total_rank[s])
      stop(
        "Shared rank exceeds a local total rank. "
        "Inspect tau_n and the local selections."
      );
    
    rs[s] = total_rank[s] - r;
  }
  
  if (r > r_shared_max)
    warning("Selected shared rank exceeds r_shared_max.");
  
  for (int s = 0; s < S; ++s) {
    if (rs[s] > r_specific_max) {
      warning("A selected specific rank exceeds r_specific_max.");
      break;
    }
  }
  
  // ----------------------------------------------------------
  // 3. Full-sample factor-adjusted regression
  // ----------------------------------------------------------
  mat Zall(N, q);
  mat Yall(N, p);
  
  uword offset = 0;
  
  for (int s = 0; s < S; ++s) {
    const uword last = offset + X[s].n_rows - 1;
    
    Zall.rows(offset, last) = Z[s];
    Yall.rows(offset, last) =
      X[s] - (X[s] * U[s]) * U[s].t();
    
    offset = last + 1;
  }
  
  // q x p, the transpose of the coefficient matrix in the paper.
  mat beta_tilde = regress(Zall, Yall, ridge);
  
  // ----------------------------------------------------------
  // 4. Regression rank: regularized singular-value ratios
  // ----------------------------------------------------------
  const int beta_max_rank =
    static_cast<int>(std::min(p, q));
  
  int d = beta_max_rank;
  int d_max_used = 0;
  
  vec beta_sv;
  vec beta_ratios;
  
  if (high_dim) {
    if (beta_max_rank == 1) {
      Decomposition b =
        multifrm_selection::svd(beta_tilde, 1);
      
      beta_sv = b.d;
      d = 1;
    } else {
      d_max_used =
        std::min(rank_beta_max, beta_max_rank - 1);
      
      Decomposition b = multifrm_selection::svd(
        beta_tilde, d_max_used + 1
      );
      
      beta_sv = b.d;
      
      d = regularized_ratio_rank(
        beta_sv, d_max_used, gamma_beta, beta_ratios
      );
    }
  } else {
    Decomposition b = multifrm_selection::svd(
      beta_tilde, beta_max_rank
    );
    
    beta_sv = b.d;
  }
  
  return List::create(
    _["rank_beta"] = d,
    _["r_hat"] = r,
    _["rs_vec"] = rs,
    _["total_rank"] = total_rank,
    _["sv_Beta"] = beta_sv,
    _["beta_ratios"] = beta_ratios,
    _["sv_Pmean"] = mu,
    _["Beta_tilde"] = beta_tilde,
    _["local_eigenvalues"] = local_eigenvalues,
    _["local_ratios"] = local_ratios,
    _["local_candidate_max"] = candidate_max,
    _["d_max_used"] = d_max_used,
    _["gamma_factor"] = gamma_s,
    _["gamma_beta"] = gamma_beta,
    _["study_weights"] = weights
  );
}
// // New order: local total ranks -> shared threshold -> specific ranks -> beta rank.
// // min(n_s,p)-1), rather than estimating it. high_dim=FALSE preserves full beta.
// // tau_n is supplied by the caller; its asymptotic sequence is not chosen here.
// // [[Rcpp::export]]
// Rcpp::List selectParam_cpp(
//     Rcpp::List X_list,
//     Rcpp::List Z_list,
//     const int rank_beta_max = 3,
//     const int r_shared_max = 6,
//     const int r_specific_max = 3,
//     const double tau_n = 0.1,
//     const bool high_dim = true,
//     const double ridge = 1e-6) {
//   using namespace arma;
//   using namespace Rcpp;
//   using namespace multifrm_selection;
//   const int S = X_list.size();
//   if (S < 1 || Z_list.size() != S) stop("Provide equally sized nonempty lists.");
//   if (rank_beta_max < 1 || r_shared_max < 0 || r_specific_max < 0)
//     stop("Rank bounds must be nonnegative; rank_beta_max must be positive.");
//   const double upper_sum = double(r_shared_max) + double(r_specific_max);
//   if (upper_sum < 1 || upper_sum > std::numeric_limits<int>::max())
//     stop("The sum of latent rank bounds must be positive and representable.");
//   if (!std::isfinite(tau_n) || tau_n <= 0 || tau_n >= 1)
//     stop("tau_n must lie in (0,1).");
//   if (!std::isfinite(ridge) || ridge < 0) stop("ridge must be finite and nonnegative.");
//   std::vector<mat> X(S), Z(S), U(S), residual(S);
//   uword N = 0, p = 0, q = 0;
//   IntegerVector total_rank(S), rs(S), candidate_max(S);
//   NumericVector weights(S);
//   List pilot_beta(S), local_eigenvalues(S), local_ratios(S);
//   mat Pavg;
//   for (int s = 0; s < S; ++s) {
//     X[s] = as<mat>(X_list[s]); Z[s] = as<mat>(Z_list[s]);
//     if (s == 0) { p = X[s].n_cols; q = Z[s].n_cols; }
//     if (p == 0 || q == 0 || X[s].n_rows < 2 ||
//         X[s].n_rows != Z[s].n_rows || X[s].n_cols != p || Z[s].n_cols != q)
//       stop("All studies need compatible positive dimensions and at least two rows.");
//     if (!X[s].is_finite() || !Z[s].is_finite()) stop("Inputs must be finite.");
//     N += X[s].n_rows;
//   }
//   Pavg.zeros(p,p);
//   // Each study has its own pilot and local eigenvalue-ratio selection.
//   for (int s = 0; s < S; ++s) {
//     checkUserInterrupt();
//     mat b0 = regress(Z[s], X[s], ridge);
//     pilot_beta[s] = b0;
//     const int upper = std::min(
//       static_cast<int>(upper_sum),
//       static_cast<int>(std::min(X[s].n_rows, p)) - 1
//     );
//     candidate_max[s] = upper;
//     
//     Decomposition a = multifrm_selection::svd(
//       X[s] - Z[s] * b0, upper + 1
//     );
//     
//     vec eigenvalues = square(a.d) / double(X[s].n_rows);
//     vec ratios;
//     const int k =  ratio_rank(eigenvalues, upper, ratios);
//     total_rank[s] = k;
//     U[s] = a.V.cols(0,k-1);
//     weights[s] = double(X[s].n_rows) / double(N);
//     Pavg += weights[s] * U[s] * U[s].t();
//     local_eigenvalues[s] = eigenvalues; local_ratios[s] = ratios;
//   }
//   vec mu; mat Q;
//   if (!eig_sym(mu,Q,0.5*(Pavg+Pavg.t()))) stop("Projection eigendecomposition failed.");
//   mu = reverse(mu); Q = fliplr(Q);
//   // Inclusive threshold, exactly as in the manuscript; no forced r>=1.
//   int r = 0;
//   for (uword j = 0; j < mu.n_elem; ++j) if (mu(j) >= 1.0-tau_n) ++r;
//   for (int s = 0; s < S; ++s) {
//     if (r > total_rank[s])
//       stop("Threshold selected more shared factors than a local total rank; reduce tau_n or inspect local ranks.");
//     rs[s] = total_rank[s] - r;
//   }
//   if (r > r_shared_max)
//     warning("Selected shared rank exceeds r_shared_max, which only defines the local search bound here.");
//   for (int s=0;s<S;++s) if (rs[s] > r_specific_max) {
//     warning("A selected specific rank exceeds r_specific_max; inspect diagnostics."); break;
//   }
//   // Full-sample projected regression; each observation receives equal weight.
//   mat Zall(N,q), Yall(N,p);
//   uword offset=0;
//   for (int s=0;s<S;++s) {
//     const uword last=offset+X[s].n_rows-1;
//     Zall.rows(offset,last)=Z[s];
//     Yall.rows(offset,last)=X[s]-(X[s]*U[s])*U[s].t();
//     offset=last+1;
//   }
//   mat beta_tilde = regress(Zall,Yall,ridge);
//   const int beta_max_rank = static_cast<int>(std::min(p, q));
//   const int d_max = std::min(rank_beta_max, beta_max_rank - 1);
//   Decomposition b = multifrm_selection::svd(beta_tilde, d_max+1);
//   vec beta_ratios;
//   int d = static_cast<int>(std::min(p,q));
//   if (high_dim) {
//     if (b.d.n_elem == 1) d=1;
//     else d=ratio_rank(b.d,rank_beta_max,beta_ratios);
//   }
//   
//   return List::create(
//     _["rank_beta"]=d, _["r_hat"]=r, _["rs_vec"]=rs,
//     _["sv_Beta"]=b.d, _["sv_Pmean"]=mu, 
//     _["Beta_tilde"]=beta_tilde, _["local_eigenvalues"]=local_eigenvalues,
//     _["local_ratios"]=local_ratios);
// }
