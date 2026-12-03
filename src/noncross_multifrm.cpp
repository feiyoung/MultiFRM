// MultiEFM: Unified Low/High-Dimensional Cross-Fitted
// Factor-Adjusted Estimation Framework
//
// Author: Wei Liu; 2026-05-24
//
// Features:
//   1. Cross-fitted factor-adjusted estimation
//   2. Low-dimensional projected OLS
//   3. High-dimensional reduced-rank regression (RRR)
//   4. Shared factor estimation
//   5. Study-specific factor estimation
//   6. Truncated SVD rank projection
//   7. Memory-efficient Armadillo implementation
//
// Dependencies:
//   RcppArmadillo
//
// ================================================================

// [[Rcpp::depends(RcppArmadillo)]]

#include <RcppArmadillo.h>

using namespace Rcpp;
using namespace arma;

// ================================================================
// Utility: truncated SVD rank projection
// ================================================================

Rcpp::List irlbaCpp(
    const arma::mat& X,
    const int q
){

  Rcpp::Function irlba = Rcpp::Function("irlba", Rcpp::Environment::namespace_env("irlba"));
  return irlba(
    Rcpp::Named("A")  = X,
    Rcpp::Named("nv") = q,
    Rcpp::Named("nu") = q
  );
}


// ============================================================
// Rank-d projection
// ============================================================

arma::mat rank_projection(
    const arma::mat& B,
    const int rank_d,
    const bool fast_svd = true
) {

  arma::mat U;
  arma::vec s;
  arma::mat V;

  // ==========================================================
  // Fast truncated SVD
  // ==========================================================

  if(fast_svd) {

    Rcpp::List svdX = irlbaCpp(B, rank_d);

    U = Rcpp::as<arma::mat>(svdX["u"]);

    V = Rcpp::as<arma::mat>(svdX["v"]);

    s = Rcpp::as<arma::vec>(svdX["d"]);

  } else {

    arma::svd_econ(U, s, V, B, "both");
  }

  // ==========================================================
  // Safety
  // ==========================================================

  int d = std::min(rank_d, (int)s.n_elem);

  if(d <= 0) {

    return arma::zeros(B.n_rows, B.n_cols);
  }

  // ==========================================================
  // Truncated reconstruction
  // ==========================================================

  arma::mat Ud = U.cols(0, d - 1);

  arma::vec sd = s.subvec(0, d - 1);

  arma::mat Vd = V.cols(0, d - 1);

  arma::mat B_rank =
    Ud * arma::diagmat(sd) * Vd.t();

  return B_rank;
}



arma::mat top_factor_vectors(
    const arma::mat& X,
    const int r,
    const bool fast_svd = true
) {

  arma::mat Xc =
    X.each_row() - arma::mean(X, 0);

  arma::mat V;

  // ==========================================================
  // Fast SVD
  // ==========================================================

  if(fast_svd) {

    Rcpp::List svdX = irlbaCpp(Xc, r);

    V = Rcpp::as<arma::mat>(svdX["v"]);

  } else {

    arma::mat U;
    arma::vec s;

    arma::svd_econ(U, s, V, Xc, "right");
  }

  return V.cols(0, r - 1);
}

arma::mat ridge_fit(
    const arma::mat& Y,
    const arma::mat& Z,
    const double ridge = 1e-6
){

  int q = Z.n_cols;

  arma::mat ZTZ =
    Z.t() * Z +
    ridge * arma::eye(q,q);

  arma::mat Beta =
    arma::solve(
      ZTZ,
      Z.t() * Y
    );

  return Beta;
}
Rcpp::List estimate_rank_beta(
    const arma::mat& Beta,
    const int rank_max
){

  Rcpp::List svdB =
    irlbaCpp(Beta, rank_max);

  arma::vec d =
    Rcpp::as<arma::vec>(
      svdB["d"]
    );

  int K =
    std::min(
      rank_max,
      (int)d.n_elem
    );

  arma::vec ratio =
    d.subvec(0,K-2) /
      d.subvec(1,K-1);

  int rank_hat =
    arma::index_max(ratio)+1;

  return Rcpp::List::create(
    Rcpp::Named("rank") = rank_hat,
    Rcpp::Named("sv") = d,
    Rcpp::Named("ratio") = ratio
  );
}
Rcpp::List fit_one_fold_ridge(
    const arma::mat& X_all,
    const arma::mat& Z_all,
    const std::vector<arma::mat>& Xvec,
    const arma::uvec& train_idx,
    const arma::uvec& test_idx,
    const arma::uvec& rank_factor,
    const bool high_dim,
    const double ridge = 1e-6
) {

 const int S = Xvec.size();

  const int p = X_all.n_cols;
  const int q = Z_all.n_cols;

  // ============================================================
// Step 1: study-specific pilot ridge regressions
//
// Mathematical definition:
//   beta_hat_s^(0)
//     = argmin_beta {
//           sum_i ||x_si - beta z_si||_2^2
//           + lambda_N ||beta||_F^2
//       }
//
// With observations stored by rows:
//   Beta0_list[s] = (beta_hat_s^(0))^T
//
// Therefore:
//   Beta0_list[s]
//     = (Z_s^T Z_s + lambda_N I_q)^(-1) Z_s^T X_s
// ============================================================

std::vector<arma::mat> Beta0_list(S);

int start = 0;

for (int s = 0; s < S; s++) {

  const int ns = Xvec[s].n_rows;
  const int end = start + ns - 1;

  // Training observations belonging to study s
  arma::uvec mask =
    arma::find(
      (train_idx >= static_cast<arma::uword>(start)) %
      (train_idx <= static_cast<arma::uword>(end))
    );

  arma::uvec idx =
    train_idx.elem(mask);

  if (idx.n_elem > 0) {

    arma::mat Xtr_s =
      X_all.rows(idx);          // n_{s,tr} x p

    arma::mat Ztr_s =
      Z_all.rows(idx);          // n_{s,tr} x q

    arma::mat ZTZ =
      Ztr_s.t() * Ztr_s;        // q x q

    // Ridge penalty exactly as in the objective:
    //   sum_i ||x_si - beta z_si||^2
    //   + lambda_N ||beta||_F^2
    ZTZ += ridge * arma::eye<arma::mat>(q, q);

    arma::mat ZTX =
      Ztr_s.t() * Xtr_s;        // q x p

    bool ok = arma::solve(
      Beta0_list[s],
      ZTZ,
      ZTX,
      arma::solve_opts::likely_sympd
    );

    // Numerical fallback
    if (!ok) {
      Beta0_list[s] =
        arma::pinv(ZTZ) * ZTX;
    }

  } else {

    Beta0_list[s] =
      arma::zeros<arma::mat>(q, p);
  }

  start = end + 1;
}


// ============================================================
// Step 2: compute study-specific residuals and estimate
//         study-specific factor spaces
//
//   Xtilde_s = X_s - Z_s Beta0_s
//
// corresponding to
//
//   x_tilde_si
//     = x_si - beta_hat_s^(0) z_si
//
// and
//
//   Sigma_tilde_s
//     = (1/n_{s,tr}) Xtilde_s^T Xtilde_s.
// ============================================================

std::vector<arma::mat> U_list(S);

start = 0;

for (int s = 0; s < S; s++) {

  const int ns = Xvec[s].n_rows;
  const int end = start + ns - 1;

  arma::uvec mask =
    arma::find(
      (train_idx >= static_cast<arma::uword>(start)) %
      (train_idx <= static_cast<arma::uword>(end))
    );

  arma::uvec idx =
    train_idx.elem(mask);

  if (idx.n_elem >
      static_cast<arma::uword>(rank_factor(s) + 2)) {

    arma::mat Xtrain =
      X_all.rows(idx);          // n_{s,tr} x p

    arma::mat Ztrain =
      Z_all.rows(idx);          // n_{s,tr} x q

    // Study-specific residuals
    arma::mat Xtilde =
      Xtrain -
      Ztrain * Beta0_list[s];   // n_{s,tr} x p

    // top_factor_vectors(Xtilde, r) should return the
    // leading r eigenvectors of Xtilde^T Xtilde / n_{s,tr}.
    U_list[s] =
      top_factor_vectors(
        Xtilde,
        rank_factor(s)
      );

  } else {

    U_list[s] =
      arma::zeros<arma::mat>(
        p,
        rank_factor(s)
      );
  }

  start = end + 1;
}


  // ============================================================
  // Step 3: projection
  // ============================================================

  int ntest =
    test_idx.n_elem;

  arma::mat Yproj(
      ntest,
      p,
      arma::fill::zeros
  );

  arma::mat Zproj(
      ntest,
      q,
      arma::fill::zeros
  );

  int cursor = 0;

  start = 0;

  for(int s = 0; s < S; s++) {

    int ns =
      Xvec[s].n_rows;

    int end =
      start + ns - 1;

    arma::uvec mask =
      arma::find(
        (test_idx >= (unsigned)start) %
          (test_idx <= (unsigned)end)
      );

    arma::uvec idx =
      test_idx.elem(mask);

    if(idx.n_elem > 0) {

      arma::mat Xt =
        X_all.rows(idx);

      arma::mat Zt =
        Z_all.rows(idx);

      arma::mat& U =
        U_list[s];

      arma::mat XtU =
        Xt * U;

      arma::mat Yp =
        Xt -
        XtU * U.t();

      int ni =
        Yp.n_rows;

      Yproj.rows(
        cursor,
        cursor + ni - 1
      ) = Yp;

      Zproj.rows(
        cursor,
        cursor + ni - 1
      ) = Zt;

      cursor += ni;
    }

    start = end + 1;
  }

  // ============================================================
  // Step 4: final Ridge / OLS
  // ============================================================

  arma::mat Beta_hat;

  {
    arma::mat ZTZ =
      Zproj.t() * Zproj;

    if(high_dim)
      ZTZ += ridge * arma::eye(q,q);
    else
      ZTZ += 1e-8 * arma::eye(q,q);

    arma::mat ZTY =
      Zproj.t() * Yproj;

    arma::solve(
      Beta_hat,
      ZTZ,
      ZTY,
      arma::solve_opts::fast
    );
  }

  return Rcpp::List::create(
    Rcpp::Named("Beta") = Beta_hat
  );
}




// ================================================================
// Cross-fitted estimation for one fold
// ================================================================
// ================================================================
// Cross-fitted one-fold estimation (optimized version)
// ================================================================




// ================================================================
// Main function
// ================================================================

// [[Rcpp::export]]
Rcpp::List noncross_multifrm_cpp(
    Rcpp::List X_list,
    Rcpp::List Z_list,
    const int rank_beta,
    const int r_shared,
    Rcpp::IntegerVector r_specific,
    const bool high_dim = true,
    const double& ridge=1e-6
) {

  const int S = X_list.size();

  // ============================================================
  // Convert once (avoid repeated Rcpp::as)
  // ============================================================

  std::vector<arma::mat> Xvec(S);
  std::vector<arma::mat> Zvec(S);

  int total_n = 0;

  for(int s = 0; s < S; s++) {

    Xvec[s] = Rcpp::as<arma::mat>(X_list[s]);
    Zvec[s] = Rcpp::as<arma::mat>(Z_list[s]);

    total_n += Xvec[s].n_rows;
  }

  const int p = Xvec[0].n_cols;
  const int q = Zvec[0].n_cols;

  // ============================================================
  // Preallocate combined matrices
  // ============================================================

  arma::mat X_all(total_n, p);
  arma::mat Z_all(total_n, q);
  arma::uvec rank_factor(S);

  for (int s = 0; s < S; ++s) {
    rank_factor(s) =
      static_cast<arma::uword>(
        r_shared + r_specific[s]
      );
  }

  int cursor = 0;

  for(int s = 0; s < S; s++) {

    int ns = Xvec[s].n_rows;

    X_all.rows(cursor, cursor + ns - 1) = Xvec[s];
    Z_all.rows(cursor, cursor + ns - 1) = Zvec[s];

    cursor += ns;
  }

  // ============================================================
  // Sample splitting
  // ============================================================

  arma::uvec perm = arma::regspace<arma::uvec>(0, total_n- 1);
  arma::uvec idx1 = perm;
  arma::uvec idx2 = perm;

  // ============================================================
  // Cross fitting
  // ============================================================

  Rcpp::List fit1 = fit_one_fold_ridge(
    X_all,
    Z_all,
    Xvec,
    idx1,
    idx2,
    rank_factor,
    high_dim,
    ridge
  );

  Rcpp::List fit2 =fit1;
  arma::mat Beta1 = fit1["Beta"];
  arma::mat Beta2 = fit2["Beta"];

  arma::mat Beta_avg = 0.5 * (Beta1 + Beta2);

  // ============================================================
  // Rank projection
  // ============================================================

  arma::mat Beta_hat;

  if(high_dim) {

    Beta_hat = rank_projection(
      Beta_avg,
      rank_beta
    );

  } else {

    Beta_hat = Beta_avg;
  }

  // ============================================================
  // Residualize all studies
  // ============================================================

  std::vector<arma::mat> Xt_list(S);

  // pooled residual matrix for shared factors

  arma::mat X_pool(total_n, p);

  cursor = 0;

  for(int s = 0; s < S; s++) {

    arma::mat Xt =
      Xvec[s] - Zvec[s] * Beta_hat;

    Xt_list[s] = Xt;

    int ns = Xt.n_rows;

    double weight =
      std::sqrt((double)ns / total_n);

    X_pool.rows(cursor, cursor + ns - 1)
      = weight * Xt;

    cursor += ns;
  }

  // ============================================================
  // Shared loadings via fast SVD
  // NO covariance matrix
  // ============================================================

  arma::mat A_hat =
    top_factor_vectors(
      X_pool,
      r_shared
    );
  A_hat = sqrt(p) * A_hat; // increase the magnitude
  // ============================================================
  // Study-specific structures
  // ============================================================

  Rcpp::List B_hat_list(S);
  Rcpp::List F_hat_list(S);
  Rcpp::List H_hat_list(S);

  for(int s = 0; s < S; s++) {

    arma::mat& Xt = Xt_list[s];

    // ------------------------------------------------------------
    // Shared factors
    // ------------------------------------------------------------

    arma::mat Fhat = Xt * A_hat / p ;

    // ------------------------------------------------------------
    // Remove shared structure
    // Xt_res = Xt(I-AA')
    //        = Xt - (XtA)A'
    // ------------------------------------------------------------

    arma::mat Xt_res =
      Xt - Fhat * A_hat.t();

    // ------------------------------------------------------------
    // Study-specific loadings
    // NO covariance matrix
    // ------------------------------------------------------------

    int rs = r_specific[s];

    arma::mat Bhat =
      top_factor_vectors(
        Xt_res,
        rs
      );
    Bhat = sqrt(p) * Bhat;
    // ------------------------------------------------------------
    // Study-specific factors
    // ------------------------------------------------------------

    arma::mat Hhat =
      Xt_res * Bhat / p;

    B_hat_list[s] = Bhat;
    F_hat_list[s] = Fhat;
    H_hat_list[s] = Hhat;
  }

  // ============================================================
  // Return
  // ============================================================

  return Rcpp::List::create(

    Rcpp::Named("Beta_hat") = Beta_hat,

    Rcpp::Named("A_hat") = A_hat,

    Rcpp::Named("B_hat") = B_hat_list,

    Rcpp::Named("F_hat") = F_hat_list,

    Rcpp::Named("H_hat") = H_hat_list,

    Rcpp::Named("Beta_fold1") = Beta1,

    Rcpp::Named("Beta_fold2") = Beta2
  );
}


// [[Rcpp::export]]
Rcpp::List noncross_multifrm_intersection_cpp(
    const Rcpp::List& X_list,
    const Rcpp::List& Z_list,
    const int rank_beta,
    const int r_shared,
    Rcpp::IntegerVector r_specific,
    const bool high_dim = true,
    const double& ridge=1e-6
) {

  const int S = X_list.size();

  // ============================================================
  // Convert once (avoid repeated Rcpp::as)
  // ============================================================

  std::vector<arma::mat> Xvec(S);
  std::vector<arma::mat> Zvec(S);

  int total_n = 0;

  for(int s = 0; s < S; s++) {

    Xvec[s] = Rcpp::as<arma::mat>(X_list[s]);
    Zvec[s] = Rcpp::as<arma::mat>(Z_list[s]);

    total_n += Xvec[s].n_rows;
  }

  const int p = Xvec[0].n_cols;
  const int q = Zvec[0].n_cols;

  // ============================================================
  // Preallocate combined matrices
  // ============================================================

  arma::mat X_all(total_n, p);
  arma::mat Z_all(total_n, q);
  arma::uvec rank_factor(S);

  for (int s = 0; s < S; ++s) {
    rank_factor(s) =
      static_cast<arma::uword>(
        r_shared + r_specific[s]
      );
  }

  int cursor = 0;

  for(int s = 0; s < S; s++) {

    int ns = Xvec[s].n_rows;

    X_all.rows(cursor, cursor + ns - 1) = Xvec[s];
    Z_all.rows(cursor, cursor + ns - 1) = Zvec[s];

    cursor += ns;
  }

  // ============================================================
  // Sample splitting
  // ============================================================

  arma::uvec perm = arma::randperm(total_n);

  arma::uvec idx1 = perm;
  arma::uvec idx2 = perm;

  // ============================================================
  // Cross fitting
  // ============================================================
  Rcpp::List fit1 = fit_one_fold_ridge(
    X_all,
    Z_all,
    Xvec,
    idx1,
    idx2,
    rank_factor,
    high_dim,
    ridge
  );

  Rcpp::List fit2 = fit1;
  arma::mat Beta1 = fit1["Beta"];
  arma::mat Beta2 = fit2["Beta"];

  arma::mat Beta_avg = 0.5 * (Beta1 + Beta2);

  // ============================================================
  // Rank projection
  // ============================================================

  arma::mat Beta_hat;
  if(high_dim) {
    Beta_hat = rank_projection(
      Beta_avg,
      rank_beta
    );
  } else {

    Beta_hat = Beta_avg;
  }


  // ============================================================
  // Residualize all studies
  // ============================================================

  std::vector<arma::mat> Xt_list(S);

  // pooled residual matrix for shared factors

  arma::mat X_pool(total_n, p);

  cursor = 0;

  for(int s = 0; s < S; s++) {

    arma::mat Xt =
      Xvec[s] - Zvec[s] * Beta_hat;

    Xt_list[s] = Xt;

    int ns = Xt.n_rows;

    double weight =
      std::sqrt((double)ns / total_n);

    X_pool.rows(cursor, cursor + ns - 1)
      = weight * Xt;

    cursor += ns;
  }


  // ======================================================
  // Study-wise signal spaces
  // ======================================================
  std::vector<arma::mat> U_list(S);

  int total_rank = 0;

  for(int s = 0; s < S; s++) {

    total_rank +=
      r_shared + r_specific[s];
  }

  for(int s = 0; s < S; s++) {

    arma::mat& Xt = Xt_list[s];

    int ro_s = r_shared + r_specific[s];
    // require ro_s strictly less than p!

    List svdXs_tmp =
      irlbaCpp(Xt, ro_s);

    U_list[s] =
      as<arma::mat>(svdXs_tmp["v"]);
  }

  // ============================================================
  // Stack weighted study bases
  //
  // M = [ sqrt(w1)U1 , ..., sqrt(wS)US ]
  // MM' = sum ws UsUs'
  // ============================================================

  arma::mat M(p, total_rank, arma::fill::zeros);

  cursor = 0;

  for(int s = 0; s < S; s++) {

    int ro_s =
      r_shared + r_specific[s];

    int ns =
      Xt_list[s].n_rows;

    double ws =
      std::sqrt(
        (double) ns / total_n
      );

    M.cols(
      cursor,
      cursor + ro_s - 1
    ) = ws * U_list[s];

    cursor += ro_s;
  }

  // ============================================================
  // Shared loading estimation
  // ============================================================

  int rank_M =
    std::min(p, total_rank);
  // ======================================================
  // Shared factor estimation
  // ======================================================

  List svdM = irlbaCpp(M, r_shared); // We only require leading r_shared eigenvectors
  mat A_hat = as<mat>(svdM["u"]).cols(0, r_shared - 1);
  A_hat = sqrt(p) * A_hat; // increase the magnitude
  // ============================================================
  // Study-specific structures
  // ============================================================

  Rcpp::List B_hat_list(S);
  Rcpp::List F_hat_list(S);
  Rcpp::List H_hat_list(S);
  Rcpp::List sv_B_list(S);
  arma::vec rs_vec_hat(S);

  for(int s = 0; s < S; s++) {

    arma::mat& Xt = Xt_list[s];

    // ==========================================================
    // Shared factor scores
    // ==========================================================

    arma::mat Fhat = Xt * A_hat/ p ;;

    arma::mat Xt_res = Xt;

    Xt_res -= Fhat * A_hat.t();

    // ==========================================================
    // Study-specific structure
    // ==========================================================

    List svdR = irlbaCpp(Xt_res, r_specific[s]);
    arma::mat Bhat;
    arma::mat Hhat;
    Bhat =as<mat>(svdR["v"]).cols(0, r_specific[s] - 1);
    Bhat = sqrt(p) * Bhat;

    Hhat = Xt_res * Bhat / p;


    B_hat_list[s] = Bhat;

    F_hat_list[s] = Fhat;

    H_hat_list[s] = Hhat;
  }
  // ============================================================
  // Return
  // ============================================================

  return Rcpp::List::create(
    Rcpp::Named("Beta_hat") = Beta_hat,
    Rcpp::Named("A_hat") = A_hat,
    Rcpp::Named("B_hat") = B_hat_list,
    Rcpp::Named("F_hat") = F_hat_list,
    Rcpp::Named("H_hat") = H_hat_list,
    Rcpp::Named("Beta_fold1") = Beta1,
    Rcpp::Named("Beta_fold2") = Beta2
  );
}


