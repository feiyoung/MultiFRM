// [[Rcpp::depends(RcppArmadillo)]]
// [[Rcpp::plugins(cpp11)]]

#include <RcppArmadillo.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

using namespace Rcpp;
using namespace arma;

namespace {

// 快速稳健尺度估计 (基于向量化中位数与 MAD)
double median_abs_dev(const vec& x) {
  if (x.n_elem == 0) return 0.0;
  const double med = arma::median(x);
  const double mad = arma::median(arma::abs(x - med));
  return 1.4826 * mad;
}

// -----------------------------------------------------------------------------
// 高性能 irlba 截断 SVD / 特征分解调用接口
// -----------------------------------------------------------------------------
List call_irlba_r(const mat& X, int k, int maxit = 100, double tol = 1e-5) {
  Environment irlba_env = Environment::namespace_env("irlba");
  Function irlba_fn = irlba_env["irlba"];
  return irlba_fn(Named("A") = X,
                  Named("nv") = k,
                  Named("nu") = k,
                  Named("maxit") = maxit,
                  Named("tol") = tol);
}

// 提取对称方阵前 rank 个特征向量 (使用 irlba 快速截断)
mat leading_eigenvectors_irlba(const mat& S, int rank) {
  const int p = static_cast<int>(S.n_rows);
  if (rank <= 0) return mat(p, 0);
  if (rank >= p) {
    vec eigval;
    mat eigvec;
    arma::eig_sym(eigval, eigvec, S);
    return arma::fliplr(eigvec); // 升序翻转为降序
  }

  // 当 rank 极小且 p 较大时调用 irlba
  try {
    List svd_res = call_irlba_r(S, rank);
    mat U = as<mat>(svd_res["u"]);
    return U.cols(0, rank - 1);
  } catch (...) {
    // 若 irlba 收敛困难则平滑回退到全特征分解
    vec eigval;
    mat eigvec;
    arma::eig_sym(eigval, eigvec, S);
    mat sel = eigvec.cols(p - rank, p - 1);
    return arma::fliplr(sel);
  }
}

// 截断 SVD 低秩投影 (使用 irlba 快速截断)
mat truncated_svd_irlba(const mat& beta, int rank) {
  const int max_rank = std::min(beta.n_rows, beta.n_cols);
  if (rank <= 0) return mat(beta.n_rows, beta.n_cols, fill::zeros);
  if (rank >= max_rank) {
    mat U, V;
    vec s;
    arma::svd_econ(U, s, V, beta, "both", "std");
    return U.cols(0, rank - 1) * diagmat(s.head(rank)) * V.cols(0, rank - 1).t();
  }

  try {
    List svd_res = call_irlba_r(beta, rank);
    mat U = as<mat>(svd_res["u"]);
    mat V = as<mat>(svd_res["v"]);
    vec d = as<vec>(svd_res["d"]);
    return U.cols(0, rank - 1) * diagmat(d.head(rank)) * V.cols(0, rank - 1).t();
  } catch (...) {
    mat U, V;
    vec s;
    arma::svd_econ(U, s, V, beta, "both", "std");
    return U.cols(0, rank - 1) * diagmat(s.head(rank)) * V.cols(0, rank - 1).t();
  }
}

// -----------------------------------------------------------------------------
// 高性能矩阵级自适应 Huber 协方差估计 (矢量化加速，消除 O(p^2) 二分查找)
// -----------------------------------------------------------------------------
mat fast_adaptive_huber_covariance(const mat& E, double tau_multiplier, double psd_floor) {
  const uword n = E.n_rows;
  const uword p = E.n_cols;
  const double logp = std::log(std::max(2.0, static_cast<double>(p)));
  const double rate = std::sqrt(static_cast<double>(n) / logp);

  // 1. 列中心化 (使用向量化中位数)
  mat centered = E;
  for (uword j = 0; j < p; ++j) {
    double med = arma::median(E.col(j));
    centered.col(j) -= med;
  }

  // 2. 估计残差尺度并构建截断阈值矩阵
  vec col_scale(p);
  for (uword j = 0; j < p; ++j) {
    double s = median_abs_dev(centered.col(j));
    if (!std::isfinite(s) || s < 1e-6) s = 1.0;
    col_scale(j) = s;
  }

  // 3. 矩阵级截断样本交叉乘积 (快速向量化稳健化)
  mat S_rob(p, p, fill::zeros);
  for (uword j = 0; j < p; ++j) {
    for (uword k = j; k < p; ++k) {
      vec prod = centered.col(j) % centered.col(k);
      double tau_jk = tau_multiplier * col_scale(j) * col_scale(k) * rate;
      tau_jk = std::max(1e-4, tau_jk);

      // 矢量化 Huber 稳健截断
      vec clamped_prod = arma::clamp(prod, -tau_jk, tau_jk);
      double val = arma::mean(clamped_prod);
      S_rob(j, k) = val;
      S_rob(k, j) = val;
    }
  }

  // 4. 正半定投影 (PSD Projection)
  S_rob = 0.5 * (S_rob + S_rob.t());
  vec eigval;
  mat eigvec;
  if (!arma::eig_sym(eigval, eigvec, S_rob)) {
    stop("PSD 投影特征分解失败。");
  }
  vec clipped = arma::clamp(eigval, psd_floor, std::numeric_limits<double>::infinity());
  mat S_psd = eigvec * diagmat(clipped) * eigvec.t();
  return 0.5 * (S_psd + S_psd.t());
}

// -----------------------------------------------------------------------------
// 多元 Huber 岭回归快速 IRLS
// -----------------------------------------------------------------------------
struct RegressionFit {
  vec coefficient;
  int iterations;
  bool converged;
};

RegressionFit huber_ridge_irls(
    const mat& Z, const vec& y, const vec& base_weight,
    double tau, double ridge, int max_iter, double tol) {
  const uword n = Z.n_rows;
  mat gram = Z.t() * (Z.each_col() % base_weight);
  gram.diag() += 2.0 * ridge;
  vec rhs = Z.t() * (base_weight % y);
  vec b;
  bool ok = arma::solve(b, gram, rhs, arma::solve_opts::likely_sympd + arma::solve_opts::no_approx);
  if (!ok) b = arma::pinv(gram) * rhs;

  bool converged = false;
  int used = 0;
  for (int it = 0; it < max_iter; ++it) {
    vec residual = y - Z * b;
    vec robust_weight(n, fill::ones);
    uvec large = arma::find(arma::abs(residual) > tau);
    robust_weight.elem(large) = tau / arma::abs(residual.elem(large));
    vec w = base_weight % robust_weight;

    mat lhs = Z.t() * (Z.each_col() % w);
    lhs.diag() += 2.0 * ridge;
    vec right = Z.t() * (w % y);
    vec b_new;
    ok = arma::solve(b_new, lhs, right, arma::solve_opts::likely_sympd + arma::solve_opts::no_approx);
    if (!ok) b_new = arma::pinv(lhs) * right;

    const double change = arma::norm(b_new - b, 2) / std::max(1.0, arma::norm(b, 2));
    b = b_new;
    used = it + 1;
    if (change < tol) {
      converged = true;
      break;
    }
  }
  return {b, used, converged};
}

mat fit_multivariate_huber(
    const mat& X, const mat& Z, const vec& base_weight,
    double tau, double ridge, int max_iter, double tol) {
  const uword p = X.n_cols;
  const uword q = Z.n_cols;
  mat beta(p, q, fill::zeros);

  for (uword j = 0; j < p; ++j) {
    RegressionFit fit = huber_ridge_irls(Z, X.col(j), base_weight, tau, ridge, max_iter, tol);
    beta.row(j) = fit.coefficient.t();
  }
  return beta;
}

} // namespace

// =============================================================================
// =============================================================================
// [[Rcpp::export(name = ".robust_multifrm_irlba_cpp")]]
Rcpp::List robust_multifrm_irlba_cpp(
    const Rcpp::List& X_list,
    const Rcpp::List& Z_list,
    const int rank_beta,
    const int r_shared,
    const Rcpp::IntegerVector& r_specific,
    Rcpp::Nullable<Rcpp::NumericVector> study_weights_in = R_NilValue,
    const double tau_pilot = 1.345,
    const double tau_final = 1.345,
    const double tau_cov_multiplier = 1.0,
    const double ridge_pilot = 1e-4,
    const double ridge_final = 1e-4,
    const double psd_floor = 0.0,
    const int max_iter = 50,
    const double tol = 1e-6,
    const bool refit_loading_spaces = true) {

  const int S = X_list.size();
  NumericVector study_weights(S, 1.0);
  if (study_weights_in.isNotNull()) {
    study_weights = as<NumericVector>(study_weights_in.get());
  }

  mat X0 = as<mat>(X_list[0]);
  mat Z0 = as<mat>(Z_list[0]);
  const uword p = X0.n_cols;
  const uword q = Z0.n_cols;

  uword total_n = 0;
  for (int s = 0; s < S; ++s) {
    mat X = as<mat>(X_list[s]);
    total_n += X.n_rows;
  }

  // 1. 第一阶段：各中心估计局部 Huber 回归与局部投影算子
  mat Y_stack(total_n, p, fill::zeros);
  mat Z_stack(total_n, q, fill::zeros);
  vec weight_stack(total_n, fill::zeros);

  List pilot_cov(S), pilot_U(S);
  uword offset = 0;
  for (int s = 0; s < S; ++s) {
    mat X = as<mat>(X_list[s]);
    mat Z = as<mat>(Z_list[s]);
    vec unit_weight(X.n_rows, fill::ones);

    mat pilot_beta = fit_multivariate_huber(X, Z, unit_weight, tau_pilot, ridge_pilot, max_iter, tol);
    mat E = X - Z * pilot_beta.t();

    // 快速自适应 Huber 协方差
    mat cov_psd = fast_adaptive_huber_covariance(E, tau_cov_multiplier, psd_floor);

    // 关键优化点：使用 irlba 提取前 (r + r_s) 个主特征向量
    const int latent_rank = r_shared + r_specific[s];
    mat U = leading_eigenvectors_irlba(cov_psd, latent_rank);
    mat P = U * U.t();
    mat Pperp = eye<mat>(p, p) - P;

    pilot_cov[s] = cov_psd;
    pilot_U[s] = U;

    const uword end = offset + X.n_rows - 1;
    Y_stack.rows(offset, end) = X * Pperp;
    Z_stack.rows(offset, end) = Z;
    weight_stack.subvec(offset, end).fill(1.0);
    offset = end + 1;
  }

  // 2. 估计 Beta_tilde，并通过 irlba 截断 SVD 得到 Beta_hat
  mat beta_tilde = fit_multivariate_huber(Y_stack, Z_stack, weight_stack, tau_final, ridge_final, max_iter, tol);
  mat beta_hat = truncated_svd_irlba(beta_tilde, rank_beta);

  // 3. 可选：更新投影空间以提升有限样本精度
  if (refit_loading_spaces) {
    offset = 0;
    for (int s = 0; s < S; ++s) {
      mat X = as<mat>(X_list[s]);
      mat Z = as<mat>(Z_list[s]);
      mat E = X - Z * beta_hat.t();
      mat cov_psd = fast_adaptive_huber_covariance(E, tau_cov_multiplier, psd_floor);
      mat U = leading_eigenvectors_irlba(cov_psd, r_shared + r_specific[s]);
      mat P = U * U.t();
      mat Pperp = eye<mat>(p, p) - P;

      const uword end = offset + X.n_rows - 1;
      Y_stack.rows(offset, end) = X * Pperp;
      offset = end + 1;
    }
    beta_tilde = fit_multivariate_huber(Y_stack, Z_stack, weight_stack, tau_final, ridge_final, max_iter, tol);
    beta_hat = truncated_svd_irlba(beta_tilde, rank_beta);
  }

  // 4. 重构全样本残差，聚合平均投影算子提取共享与特异载荷
  mat average_projection(p, p, fill::zeros);
  double total_w = 0.0;
  List final_P(S);

  for (int s = 0; s < S; ++s) {
    mat X = as<mat>(X_list[s]);
    mat Z = as<mat>(Z_list[s]);
    mat E = X - Z * beta_hat.t();
    mat cov_psd = fast_adaptive_huber_covariance(E, tau_cov_multiplier, psd_floor);
    mat U = leading_eigenvectors_irlba(cov_psd, r_shared + r_specific[s]);
    mat P = U * U.t();
    final_P[s] = P;
    average_projection += study_weights[s] * P;
    total_w += study_weights[s];
  }
  average_projection /= total_w;

  // 使用 irlba 提取前 r 个共享特征向量并缩放 sqrt(p)[cite: 1]
  mat A_basis = leading_eigenvectors_irlba(average_projection, r_shared);
  mat A_hat = std::sqrt(static_cast<double>(p)) * A_basis;
  mat P_A = A_basis * A_basis.t();

  List B_hat(S), F_hat(S), H_hat(S);
  for (int s = 0; s < S; ++s) {
    mat Ps = as<mat>(final_P[s]);
    mat spec_op = (eye<mat>(p, p) - P_A) * Ps * (eye<mat>(p, p) - P_A);
    spec_op = 0.5 * (spec_op + spec_op.t());

    mat Bs = leading_eigenvectors_irlba(spec_op, r_specific[s]);
    B_hat[s] = Bs;

    // 快速闭式投影计算因子得分[cite: 1]
    mat X = as<mat>(X_list[s]);
    mat Z = as<mat>(Z_list[s]);
    mat res = X - Z * beta_hat.t();

    mat Fs(X.n_rows, r_shared, fill::zeros);
    if (r_shared > 0) {
      Fs = res * A_hat / static_cast<double>(p);
    }
    mat Hs(X.n_rows, r_specific[s], fill::zeros);
    if (r_specific[s] > 0) {
      Hs = res * Bs;
    }
    F_hat[s] = Fs;
    H_hat[s] = Hs;
  }

  return List::create(
    _["Beta_hat"] = beta_hat,
    _["Beta_tilde"] = beta_tilde,
    _["A_hat"] = A_hat,
    _["B_hat"] = B_hat,
    _["F_hat"] = F_hat,
    _["H_hat"] = H_hat,
    _["A_basis"] = A_basis
  );
}
