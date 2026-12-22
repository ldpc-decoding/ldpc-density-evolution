#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

inline double xor_prob(double a, double b) {
    return a * (1.0 - b) + (1.0 - a) * b;
}

inline void check_forward_row(
    const double* w_row,
    const double* v_row,
    int n,
    double* u,
    double* left,
    double* right,
    double* q_row
) {
    for (int j = 0; j < n; ++j) {
        u[j] = w_row[j] * v_row[j];
    }
    left[0] = 0.0;
    for (int j = 1; j < n; ++j) {
        left[j] = xor_prob(left[j - 1], u[j - 1]);
    }
    right[n - 1] = 0.0;
    for (int j = n - 2; j >= 0; --j) {
        right[j] = xor_prob(right[j + 1], u[j + 1]);
    }
    for (int j = 0; j < n; ++j) {
        q_row[j] = xor_prob(left[j], right[j]);
    }
}

inline void check_backward_row(
    const double* w_row,
    const double* v_row,
    const double* dq_row,
    int n,
    double* u,
    double* left,
    double* right,
    double* dleft,
    double* dright,
    double* du,
    double* dw_row,
    double* dv_prev_row
) {
    for (int j = 0; j < n; ++j) {
        u[j] = w_row[j] * v_row[j];
    }
    left[0] = 0.0;
    for (int j = 1; j < n; ++j) {
        left[j] = xor_prob(left[j - 1], u[j - 1]);
    }
    right[n - 1] = 0.0;
    for (int j = n - 2; j >= 0; --j) {
        right[j] = xor_prob(right[j + 1], u[j + 1]);
    }

    for (int j = 0; j < n; ++j) {
        const double dq = dq_row[j];
        dleft[j] = dq * (1.0 - 2.0 * right[j]);
        dright[j] = dq * (1.0 - 2.0 * left[j]);
        du[j] = 0.0;
    }
    for (int j = n - 1; j >= 1; --j) {
        const double dl = dleft[j];
        du[j - 1] += dl * (1.0 - 2.0 * left[j - 1]);
        dleft[j - 1] += dl * (1.0 - 2.0 * u[j - 1]);
    }
    for (int j = 0; j < n - 1; ++j) {
        const double dr = dright[j];
        du[j + 1] += dr * (1.0 - 2.0 * right[j + 1]);
        dright[j + 1] += dr * (1.0 - 2.0 * u[j + 1]);
    }
    for (int j = 0; j < n; ++j) {
        dw_row[j] += du[j] * v_row[j];
        dv_prev_row[j] = du[j] * w_row[j];
    }
}

inline int pref_offset(int r) {
    return (r * (r + 1)) / 2;
}

inline int suff_offset(int r, int m) {
    const int k = m - r;
    return (k * (k + 1)) / 2;
}

inline void build_bernoulli_prefix_suffix(
    int m,
    const double* a,
    const double* b,
    double* pref,
    double* suff
) {
    pref[0] = 1.0;
    for (int r = 0; r < m; ++r) {
        const double* p_prev = pref + pref_offset(r);
        double* p_next = pref + pref_offset(r + 1);
        const int len = r + 1;
        const double ar = a[r];
        const double br = b[r];
        std::fill(p_next, p_next + len + 1, 0.0);
        for (int k = 0; k < len; ++k) {
            const double val = p_prev[k];
            p_next[k] += val * ar;
            p_next[k + 1] += val * br;
        }
    }

    suff[0] = 1.0;  // S[m], length 1
    for (int r = m - 1; r >= 0; --r) {
        const double* s_next = suff + suff_offset(r + 1, m);
        double* s_curr = suff + suff_offset(r, m);
        const int len = m - r;
        const double ar = a[r];
        const double br = b[r];
        std::fill(s_curr, s_curr + len + 1, 0.0);
        for (int k = 0; k < len; ++k) {
            const double val = s_next[k];
            s_curr[k] += val * ar;
            s_curr[k + 1] += val * br;
        }
    }
}

inline void convolve(
    const double* left,
    int len_left,
    const double* right,
    int len_right,
    double* out
) {
    const int out_len = len_left + len_right - 1;
    std::fill(out, out + out_len, 0.0);
    for (int u = 0; u < len_left; ++u) {
        const double lv = left[u];
        for (int v = 0; v < len_right; ++v) {
            out[u + v] += lv * right[v];
        }
    }
}

inline void backward_bernoulli_prefix_suffix(
    int m,
    const double* a,
    const double* b,
    const double* pref,
    const double* suff,
    double* dpref,
    double* dsuff,
    double* da,
    double* db
) {
    std::fill(da, da + m, 0.0);
    std::fill(db, db + m, 0.0);

    // Reverse suffix chain: r = 0..m-1
    for (int r = 0; r < m; ++r) {
        const double* s_next = suff + suff_offset(r + 1, m);
        const double* ds_curr = dsuff + suff_offset(r, m);
        double* ds_next = dsuff + suff_offset(r + 1, m);
        const int len = m - r;
        const double ar = a[r];
        const double br = b[r];
        double dar = 0.0;
        double dbr = 0.0;
        for (int k = 0; k < len; ++k) {
            const double g0 = ds_curr[k];
            const double g1 = ds_curr[k + 1];
            const double sn = s_next[k];
            dar += g0 * sn;
            dbr += g1 * sn;
            ds_next[k] += g0 * ar + g1 * br;
        }
        da[r] += dar;
        db[r] += dbr;
    }

    // Reverse prefix chain: r = m-1..0
    for (int r = m - 1; r >= 0; --r) {
        const double* p_prev = pref + pref_offset(r);
        double* dp_prev = dpref + pref_offset(r);
        const double* dp_next = dpref + pref_offset(r + 1);
        const int len = r + 1;
        const double ar = a[r];
        const double br = b[r];
        double dar = 0.0;
        double dbr = 0.0;
        for (int k = 0; k < len; ++k) {
            const double g0 = dp_next[k];
            const double g1 = dp_next[k + 1];
            const double pp = p_prev[k];
            dar += g0 * pp;
            dbr += g1 * pp;
            dp_prev[k] += g0 * ar + g1 * br;
        }
        da[r] += dar;
        db[r] += dbr;
    }
}

inline int compute_target_errors(
    const double* dist_w,
    const double* dist_r,
    int deg,
    int max_t,
    double tau,
    double* intro_buf,
    double* err_buf,
    double* out_best_err
) {
    const double one_minus_tau = 1.0 - tau;
    if (deg == 0) {
        intro_buf[0] = 0.0;
    } else {
        double suf = 0.0;
        for (int b = deg; b >= 1; --b) {
            suf += dist_r[b];
            intro_buf[b - 1] = suf;
        }
        for (int b = deg + 1; b <= max_t; ++b) {
            intro_buf[b - 1] = 0.0;
        }
    }

    double ret = 0.0;
    double best_err = std::numeric_limits<double>::infinity();
    int best_b = 1;
    for (int b = 1; b <= max_t; ++b) {
        if (b - 1 <= deg) {
            ret += dist_w[b - 1];
        }
        const double e = tau * ret + one_minus_tau * intro_buf[b - 1];
        err_buf[b - 1] = e;
        if (e < best_err) {
            best_err = e;
            best_b = b;
        }
    }
    *out_best_err = best_err;
    return best_b;
}

}  // namespace

#ifdef _WIN32
#define DE_EXPORT __declspec(dllexport)
#else
#define DE_EXPORT
#endif

extern "C" {

DE_EXPORT void gallager_b_forward(
    const double* weights,
    int m,
    int n,
    double tau,
    int iterations,
    int collect_thresholds,
    double* ber_out,
    int64_t* dec_thr_out,
    int64_t* msg_thr_out,
    double* v_hist_out,
    double* q_hist_out
) {
    const int mn = m * n;
    ber_out[0] = tau;
    if (iterations == 0) {
        return;
    }

    std::vector<int> col_nz(n, 0);
    for (int r = 0; r < m; ++r) {
        for (int j = 0; j < n; ++j) {
            if (weights[r * n + j] != 0.0) {
                col_nz[j] += 1;
            }
        }
    }

    std::vector<double> v_curr(mn, tau);
    std::vector<double> v_next(mn, 0.0);
    std::vector<double> q_curr(mn, 0.0);

    std::vector<double> u(n), left(n), right(n);

    const int dp_size = ((m + 1) * (m + 2)) / 2;
    std::vector<double> aw(m), bw(m), ar(m), br(m);
    std::vector<double> pw(dp_size), pr(dp_size), sw(dp_size), sr(dp_size);
    std::vector<double> dw(m + 1), dr(m + 1);
    std::vector<double> intro_buf(m), err_buf(m);

    const double inv_n = 1.0 / static_cast<double>(n);

    for (int t = 0; t < iterations; ++t) {
        if (v_hist_out != nullptr) {
            std::copy(v_curr.begin(), v_curr.end(), v_hist_out + static_cast<int64_t>(t) * mn);
        }

        for (int i = 0; i < m; ++i) {
            check_forward_row(
                weights + i * n,
                v_curr.data() + i * n,
                n,
                u.data(),
                left.data(),
                right.data(),
                q_curr.data() + i * n
            );
        }

        if (q_hist_out != nullptr) {
            std::copy(q_curr.begin(), q_curr.end(), q_hist_out + static_cast<int64_t>(t) * mn);
        }

        double ber_sum = 0.0;
        for (int j = 0; j < n; ++j) {
            for (int r = 0; r < m; ++r) {
                const int idx = r * n + j;
                const double w = weights[idx];
                const double q = q_curr[idx];
                const double absent = 1.0 - w;
                bw[r] = w * (1.0 - q);
                aw[r] = absent + w * q;
                br[r] = w * q;
                ar[r] = absent + w * (1.0 - q);
            }

            build_bernoulli_prefix_suffix(m, aw.data(), bw.data(), pw.data(), sw.data());
            build_bernoulli_prefix_suffix(m, ar.data(), br.data(), pr.data(), sr.data());

            // Target s = m (decision)
            {
                const int max_t = std::max(col_nz[j], 1);
                double best_err = 0.0;
                const int best_b = compute_target_errors(
                    pw.data() + pref_offset(m),
                    pr.data() + pref_offset(m),
                    m,
                    max_t,
                    tau,
                    intro_buf.data(),
                    err_buf.data(),
                    &best_err
                );
                ber_sum += best_err;
                if (collect_thresholds && dec_thr_out != nullptr) {
                    dec_thr_out[static_cast<int64_t>(t) * n + j] = best_b;
                }
            }

            // Targets s = 0..m-1 (outgoing variable-to-check messages)
            for (int s = 0; s < m; ++s) {
                const int idx = s * n + j;
                const int drop = (weights[idx] != 0.0) ? 1 : 0;
                const int max_t = std::max(col_nz[j] - drop, 1);
                const int len_p = s + 1;
                const int len_s = m - s;
                convolve(
                    pw.data() + pref_offset(s),
                    len_p,
                    sw.data() + suff_offset(s + 1, m),
                    len_s,
                    dw.data()
                );
                convolve(
                    pr.data() + pref_offset(s),
                    len_p,
                    sr.data() + suff_offset(s + 1, m),
                    len_s,
                    dr.data()
                );
                double best_err = 0.0;
                const int best_b = compute_target_errors(
                    dw.data(),
                    dr.data(),
                    m - 1,
                    max_t,
                    tau,
                    intro_buf.data(),
                    err_buf.data(),
                    &best_err
                );
                v_next[idx] = best_err;
                if (collect_thresholds && msg_thr_out != nullptr) {
                    msg_thr_out[(static_cast<int64_t>(t) * m + s) * n + j] = best_b;
                }
            }
        }

        ber_out[t + 1] = ber_sum * inv_n;
        v_curr.swap(v_next);
    }
}

DE_EXPORT void gallager_b_backward(
    const double* weights,
    int m,
    int n,
    double tau,
    int iterations,
    const double* v_hist,
    const double* q_hist,
    const double* grad_ber,
    double* grad_weights_out
) {
    const int mn = m * n;
    std::fill(grad_weights_out, grad_weights_out + mn, 0.0);
    if (iterations == 0) {
        return;
    }

    std::vector<int> col_nz(n, 0);
    for (int r = 0; r < m; ++r) {
        for (int j = 0; j < n; ++j) {
            if (weights[r * n + j] != 0.0) {
                col_nz[j] += 1;
            }
        }
    }

    std::vector<double> dv(mn, 0.0);
    std::vector<double> dv_prev(mn, 0.0);
    std::vector<double> dq(mn, 0.0);

    std::vector<double> u(n), left(n), right(n), dleft(n), dright(n), du(n);

    const int dp_size = ((m + 1) * (m + 2)) / 2;
    std::vector<double> aw(m), bw(m), ar(m), br(m);
    std::vector<double> pw(dp_size), pr(dp_size), sw(dp_size), sr(dp_size);
    std::vector<double> dpw(dp_size), dpr(dp_size), dsw(dp_size), dsr(dp_size);
    std::vector<double> daw(m), dbw(m), dar(m), dbr(m);
    std::vector<double> dw(m + 1), dr(m + 1), ddw(m + 1), ddr(m + 1);
    std::vector<double> intro_buf(m), err_buf(m);

    const double inv_n = 1.0 / static_cast<double>(n);
    const double one_minus_tau = 1.0 - tau;

    for (int t = iterations - 1; t >= 0; --t) {
        const double* q_curr = q_hist + static_cast<int64_t>(t) * mn;
        const double* v_curr = v_hist + static_cast<int64_t>(t) * mn;
        const double g_dec = grad_ber[t + 1] * inv_n;

        for (int j = 0; j < n; ++j) {
            bool any_grad = (g_dec != 0.0);
            if (!any_grad) {
                for (int s = 0; s < m; ++s) {
                    if (dv[s * n + j] != 0.0) {
                        any_grad = true;
                        break;
                    }
                }
            }
            if (!any_grad) {
                for (int r = 0; r < m; ++r) {
                    dq[r * n + j] = 0.0;
                }
                continue;
            }

            for (int r = 0; r < m; ++r) {
                const int idx = r * n + j;
                const double w = weights[idx];
                const double q = q_curr[idx];
                const double absent = 1.0 - w;
                bw[r] = w * (1.0 - q);
                aw[r] = absent + w * q;
                br[r] = w * q;
                ar[r] = absent + w * (1.0 - q);
            }

            build_bernoulli_prefix_suffix(m, aw.data(), bw.data(), pw.data(), sw.data());
            build_bernoulli_prefix_suffix(m, ar.data(), br.data(), pr.data(), sr.data());

            std::fill(dpw.begin(), dpw.end(), 0.0);
            std::fill(dpr.begin(), dpr.end(), 0.0);
            std::fill(dsw.begin(), dsw.end(), 0.0);
            std::fill(dsr.begin(), dsr.end(), 0.0);

            // Decision target s = m
            if (g_dec != 0.0) {
                const int max_t = std::max(col_nz[j], 1);
                double best_err = 0.0;
                compute_target_errors(
                    pw.data() + pref_offset(m),
                    pr.data() + pref_offset(m),
                    m,
                    max_t,
                    tau,
                    intro_buf.data(),
                    err_buf.data(),
                    &best_err
                );
                int ties = 0;
                for (int b = 1; b <= max_t; ++b) {
                    if (err_buf[b - 1] == best_err) {
                        ++ties;
                    }
                }
                if (ties > 0) {
                    const double gb = g_dec / static_cast<double>(ties);
                    const double gw = gb * tau;
                    const double gr = gb * one_minus_tau;
                    double* dpm_w = dpw.data() + pref_offset(m);
                    double* dpm_r = dpr.data() + pref_offset(m);
                    for (int b = 1; b <= max_t; ++b) {
                        if (err_buf[b - 1] == best_err) {
                            const int ret_hi = std::min(b - 1, m);
                            for (int c = 0; c <= ret_hi; ++c) {
                                dpm_w[c] += gw;
                            }
                            for (int c = b; c <= m; ++c) {
                                dpm_r[c] += gr;
                            }
                        }
                    }
                }
            }

            // Message targets s = 0..m-1
            const int deg_msg = m - 1;
            for (int s = 0; s < m; ++s) {
                const int idx = s * n + j;
                const double gs = dv[idx];
                if (gs == 0.0) {
                    continue;
                }
                const int drop = (weights[idx] != 0.0) ? 1 : 0;
                const int max_t = std::max(col_nz[j] - drop, 1);
                const int len_p = s + 1;
                const int len_s = m - s;
                const double* ps_w = pw.data() + pref_offset(s);
                const double* ps_r = pr.data() + pref_offset(s);
                const double* ss_w = sw.data() + suff_offset(s + 1, m);
                const double* ss_r = sr.data() + suff_offset(s + 1, m);

                convolve(ps_w, len_p, ss_w, len_s, dw.data());
                convolve(ps_r, len_p, ss_r, len_s, dr.data());

                double best_err = 0.0;
                compute_target_errors(
                    dw.data(),
                    dr.data(),
                    deg_msg,
                    max_t,
                    tau,
                    intro_buf.data(),
                    err_buf.data(),
                    &best_err
                );

                int ties = 0;
                for (int b = 1; b <= max_t; ++b) {
                    if (err_buf[b - 1] == best_err) {
                        ++ties;
                    }
                }
                if (ties == 0) {
                    continue;
                }

                std::fill(ddw.begin(), ddw.begin() + m, 0.0);
                std::fill(ddr.begin(), ddr.begin() + m, 0.0);
                const double gb = gs / static_cast<double>(ties);
                const double gw = gb * tau;
                const double gr = gb * one_minus_tau;
                for (int b = 1; b <= max_t; ++b) {
                    if (err_buf[b - 1] == best_err) {
                        const int ret_hi = std::min(b - 1, deg_msg);
                        for (int c = 0; c <= ret_hi; ++c) {
                            ddw[c] += gw;
                        }
                        for (int c = b; c <= deg_msg; ++c) {
                            ddr[c] += gr;
                        }
                    }
                }

                double* dps_w = dpw.data() + pref_offset(s);
                double* dps_r = dpr.data() + pref_offset(s);
                double* dss_w = dsw.data() + suff_offset(s + 1, m);
                double* dss_r = dsr.data() + suff_offset(s + 1, m);
                for (int uu = 0; uu < len_p; ++uu) {
                    const double pw_u = ps_w[uu];
                    const double pr_u = ps_r[uu];
                    double acc_pw = 0.0;
                    double acc_pr = 0.0;
                    for (int vv = 0; vv < len_s; ++vv) {
                        const double gw_uv = ddw[uu + vv];
                        const double gr_uv = ddr[uu + vv];
                        acc_pw += gw_uv * ss_w[vv];
                        dss_w[vv] += gw_uv * pw_u;
                        acc_pr += gr_uv * ss_r[vv];
                        dss_r[vv] += gr_uv * pr_u;
                    }
                    dps_w[uu] += acc_pw;
                    dps_r[uu] += acc_pr;
                }
            }

            backward_bernoulli_prefix_suffix(
                m, aw.data(), bw.data(), pw.data(), sw.data(),
                dpw.data(), dsw.data(), daw.data(), dbw.data()
            );
            backward_bernoulli_prefix_suffix(
                m, ar.data(), br.data(), pr.data(), sr.data(),
                dpr.data(), dsr.data(), dar.data(), dbr.data()
            );

            for (int r = 0; r < m; ++r) {
                const int idx = r * n + j;
                const double w = weights[idx];
                const double q = q_curr[idx];
                const double diff_w = dbw[r] - daw[r];
                const double diff_r = dbr[r] - dar[r];
                grad_weights_out[idx] += diff_w * (1.0 - q) + diff_r * q;
                dq[idx] = (diff_r - diff_w) * w;
            }
        }

        for (int i = 0; i < m; ++i) {
            check_backward_row(
                weights + i * n,
                v_curr + i * n,
                dq.data() + i * n,
                n,
                u.data(),
                left.data(),
                right.data(),
                dleft.data(),
                dright.data(),
                du.data(),
                grad_weights_out + i * n,
                dv_prev.data() + i * n
            );
        }

        dv.swap(dv_prev);
    }
}

DE_EXPORT void gallager_a_forward(
    const double* weights,
    int m,
    int n,
    double tau,
    int iterations,
    double* ber_out,
    double* v_hist_out,
    double* q_hist_out
) {
    const int mn = m * n;
    ber_out[0] = tau;
    if (iterations == 0) {
        return;
    }

    std::vector<double> v_curr(mn, tau);
    std::vector<double> v_next(mn, 0.0);
    std::vector<double> q_curr(mn, 0.0);
    std::vector<double> u(n), left(n), right(n);

    const double inv_n = 1.0 / static_cast<double>(n);
    const double one_minus_tau = 1.0 - tau;

    for (int t = 0; t < iterations; ++t) {
        if (v_hist_out != nullptr) {
            std::copy(v_curr.begin(), v_curr.end(), v_hist_out + static_cast<int64_t>(t) * mn);
        }

        for (int i = 0; i < m; ++i) {
            check_forward_row(
                weights + i * n,
                v_curr.data() + i * n,
                n,
                u.data(),
                left.data(),
                right.data(),
                q_curr.data() + i * n
            );
        }

        if (q_hist_out != nullptr) {
            std::copy(q_curr.begin(), q_curr.end(), q_hist_out + static_cast<int64_t>(t) * mn);
        }

        double ber_sum = 0.0;
        for (int j = 0; j < n; ++j) {
            for (int s = 0; s <= m; ++s) {
                double aa = 1.0;
                double aw = 0.0;
                double uw = 0.0;
                for (int r = 0; r < m; ++r) {
                    if (r == s) {
                        continue;
                    }
                    const int idx = r * n + j;
                    const double w = weights[idx];
                    const double a = 1.0 - w;
                    const double x = w * q_curr[idx];
                    uw = uw * (a + x) + aa * x;
                    aw = aw + (1.0 - aw) * x;
                    aa = aa * a;
                }
                const double err = tau * (aa + aw) + one_minus_tau * uw;
                if (s == m) {
                    ber_sum += err;
                } else {
                    v_next[s * n + j] = err;
                }
            }
        }

        ber_out[t + 1] = ber_sum * inv_n;
        v_curr.swap(v_next);
    }
}

DE_EXPORT void gallager_a_backward(
    const double* weights,
    int m,
    int n,
    double tau,
    int iterations,
    const double* v_hist,
    const double* q_hist,
    const double* grad_ber,
    double* grad_weights_out
) {
    const int mn = m * n;
    std::fill(grad_weights_out, grad_weights_out + mn, 0.0);
    if (iterations == 0) {
        return;
    }

    std::vector<double> dv(mn, 0.0);
    std::vector<double> dv_prev(mn, 0.0);
    std::vector<double> dq(mn, 0.0);
    std::vector<double> u(n), left(n), right(n), dleft(n), dright(n), du(n);
    std::vector<double> aa_buf(m + 1), aw_buf(m + 1), uw_buf(m + 1);
    std::vector<int> rows_idx(m);

    const double inv_n = 1.0 / static_cast<double>(n);
    const double one_minus_tau = 1.0 - tau;

    for (int t = iterations - 1; t >= 0; --t) {
        const double* q_curr = q_hist + static_cast<int64_t>(t) * mn;
        const double* v_curr = v_hist + static_cast<int64_t>(t) * mn;
        const double g_dec = grad_ber[t + 1] * inv_n;

        std::fill(dq.begin(), dq.end(), 0.0);

        for (int j = 0; j < n; ++j) {
            for (int s = 0; s <= m; ++s) {
                const double gs = (s == m) ? g_dec : dv[s * n + j];
                if (gs == 0.0) {
                    continue;
                }

                int d = 0;
                double aa = 1.0;
                double aw = 0.0;
                double uw = 0.0;
                aa_buf[0] = aa;
                aw_buf[0] = aw;
                uw_buf[0] = uw;
                for (int r = 0; r < m; ++r) {
                    if (r == s) {
                        continue;
                    }
                    rows_idx[d] = r;
                    const int idx = r * n + j;
                    const double w = weights[idx];
                    const double a = 1.0 - w;
                    const double x = w * q_curr[idx];
                    uw = uw * (a + x) + aa * x;
                    aw = aw + (1.0 - aw) * x;
                    aa = aa * a;
                    ++d;
                    aa_buf[d] = aa;
                    aw_buf[d] = aw;
                    uw_buf[d] = uw;
                }

                double daa = gs * tau;
                double daw = gs * tau;
                double duw = gs * one_minus_tau;
                for (int k = d - 1; k >= 0; --k) {
                    const int r = rows_idx[k];
                    const int idx = r * n + j;
                    const double w = weights[idx];
                    const double q = q_curr[idx];
                    const double a = 1.0 - w;
                    const double x = w * q;
                    const double aa_p = aa_buf[k];
                    const double aw_p = aw_buf[k];
                    const double uw_p = uw_buf[k];

                    const double duw_prev = duw * (a + x);
                    const double da = duw * uw_p + daa * aa_p;
                    const double dx = duw * (uw_p + aa_p) + daw * (1.0 - aw_p);
                    const double daa_prev = daa * a + duw * x;
                    const double daw_prev = daw * (1.0 - x);

                    duw = duw_prev;
                    daw = daw_prev;
                    daa = daa_prev;

                    grad_weights_out[idx] += -da + dx * q;
                    dq[idx] += dx * w;
                }
            }
        }

        for (int i = 0; i < m; ++i) {
            check_backward_row(
                weights + i * n,
                v_curr + i * n,
                dq.data() + i * n,
                n,
                u.data(),
                left.data(),
                right.data(),
                dleft.data(),
                dright.data(),
                du.data(),
                grad_weights_out + i * n,
                dv_prev.data() + i * n
            );
        }

        dv.swap(dv_prev);
    }
}

}  // extern "C"
