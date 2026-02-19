import time
import csv
import re
import numpy as np
import cvxopt
from cvxopt import solvers
import matplotlib.pyplot as plt
import pandas as pd

# ==========================================================
# 1. PREPROCESSING & DATA LOADING
# ==========================================================

def clean_and_save_numeric_column(csv_path: str, numeric_col: str, 
                                  center: bool = False, standardize: bool = False) -> np.ndarray:
    """Pre processing function returning a cleaned numeric column."""
    cleaned_values = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        if numeric_col not in reader.fieldnames:
            raise ValueError(f"Column '{numeric_col}' not found in CSV.")
        for row in reader:
            cell = row[numeric_col]
            if cell is None: continue
            cleaned = re.sub(r"[^0-9.\-]", "", cell)
            if cleaned in ("", ".", "-", "-."): continue
            try:
                cleaned_values.append(float(cleaned))
            except ValueError: continue

    if not cleaned_values:
        raise ValueError("Cleaned column is empty.")

    vals = np.array(cleaned_values)
    if center:
        mean_val = np.mean(vals)
        if standardize:
            sd = np.std(vals)
            vals = (vals - mean_val) / sd if sd > 0 else vals - mean_val
        else:
            vals = vals - mean_val
    return vals

def create_sliding_window_dataset(series: np.ndarray, window: int):
    X, y = [], []
    for i in range(len(series) - window):
        X.append(series[i : i + window])
        y.append(series[i + window])
    return np.array(X), np.array(y)

# ==========================================================
# 2. SVR MATH & KERNEL
# ==========================================================

def build_kernel_matrix(X, Y=None, gamma=0.1):
    X = np.array(X)
    if Y is None: Y = X # Self-kernel
    else: Y = np.array(Y)
    
    sq_norms_X = np.sum(X**2, axis=1).reshape(-1, 1)
    sq_norms_Y = np.sum(Y**2, axis=1).reshape(1, -1)
    dist_sq = sq_norms_X + sq_norms_Y - 2 * np.dot(X, Y.T)
    return np.exp(-gamma * dist_sq)     # rbf kernel

def svr_dual_objective(z, K, y, eps):
    n = len(y)
    u = z[:n] - z[n:]
    return 0.5 * np.dot(u, K @ u) + eps * np.sum(z) - np.dot(y, u)

def svr_dual_gradient(z, K, y, eps):
    n = len(y)
    u = z[:n] - z[n:]
    Ku = K @ u
    g = np.zeros(2 * n)
    g[:n] = Ku + eps - y
    g[n:] = -Ku + eps + y
    return g

def norm2(x):
    return np.linalg.norm(x)

def analyze_condition_number(K):
    """
    Condition number computation of Kernel Matrix K.
    This is the value making the problem ill-conditioned or not.
    """
    # eingenvalues
    eig_K = np.linalg.eigvalsh(K)
    
    # Removing negative eigenvalues, could be present due to numerical errors.
    eig_K = eig_K[eig_K > 0]
    
    lambda_min = np.min(eig_K)
    lambda_max = np.max(eig_K)
    
    cond_K = lambda_max / lambda_min
    
    print(f"--- Kernel Matrix Analysis ---")
    print(f"Min Eigenvalue (K): {lambda_min:.6e}")
    print(f"Max Eigenvalue (K): {lambda_max:.6e}")
    print(f"Condition Number (K): {cond_K:.2f}")
        
    return cond_K

def predict_and_evaluate(X_train, y_train, z, C, eps, gamma, X_test, y_test):
    """
    Function used ONLY in the appendix of our project: in the main function remains commented
    """
    n = len(y_train)
    alpha = z[:n]
    alpha_star = z[n:]
    u = alpha - alpha_star
    
    # Calculate K for training data to compute f(x) without b
    K_train = build_kernel_matrix(X_train, gamma=gamma)
    f_nob = K_train @ u
    
    b_values = []
    # If alpha_i is free: y_i - f(x_i) - b = eps -> b = y_i - f_nob[i] - eps
    idx_alpha = np.where((alpha > 1e-5) & (alpha < C - 1e-5))[0]
    if len(idx_alpha) > 0:
        b_values.extend(y_train[idx_alpha] - f_nob[idx_alpha] - eps)
        
    # If alpha*_i is free: f(x_i) - y_i + b = eps -> b = y_i - f_nob[i] + eps
    idx_alpha_star = np.where((alpha_star > 1e-5) & (alpha_star < C - 1e-5))[0]
    if len(idx_alpha_star) > 0:
        b_values.extend(y_train[idx_alpha_star] - f_nob[idx_alpha_star] + eps)
        
    if not b_values:
        b = 0.0 # Fallback if no free SVs (rare)
    else:
        b = np.mean(b_values)
        
    # Predict on Test Set
    K_test = build_kernel_matrix(X_test, X_train, gamma=gamma) # Shape (n_test, n_train)
    y_pred = (K_test @ u) + b
    
    # RMSE
    rmse = np.sqrt(np.mean((y_test - y_pred)**2))
    
    return y_pred, b, rmse

# ==========================================================
# 3. PROJECTION (Bretthauer)
# ==========================================================

def bretthauer_projection(y_vec, C, tol=1e-12):
    """
    Bretthauer et al. (1995) version for SVR.

    """
    n_total = len(y_vec)
    n = n_total // 2  # Numero di campioni (metà del vettore duale)

    y_alpha = y_vec[:n]
    y_star  = y_vec[n:]

    # --- Objective g(lambda) ---
    def evaluate_g(lam):
        val_alpha = np.sum(np.clip(y_alpha - lam, 0.0, C))
        val_star  = np.sum(np.clip(y_star + lam, 0.0, C))
        
        return val_alpha - val_star

    # --- 1. Breakpoints ---
    # Breakpoints are lambda values where the constraints become active. There are 4 ways lambda can hit constraints:
    bps = np.concatenate([
        y_alpha,            # Alpha hits 0: lambda = y
        y_alpha - C,        # Alpha hits C: lambda = y - C
        -y_star,            # Star hits 0: lambda = -y
        C - y_star          # Star hits C: lambda = C - y
    ])

    # --- 2. Bounds ---
    lo = float(np.min(bps))
    hi = float(np.max(bps))

    g_lo = evaluate_g(lo)
    g_hi = evaluate_g(hi)

    # Edge cases
    if g_lo <= 0.0:
        lam_star = lo
    elif g_hi >= 0.0:
        lam_star = hi
    else:
        # --- 3. Median Search ---
        candidates = bps
        L, R = lo, hi
        
        while candidates.size > 2:
            # Pivot (median) selection
            k = candidates.size // 2
            
            # NOTA: np.partition sposta l'elemento k-esimo nella posizione corretta
            part = np.partition(candidates, k)
            med = float(part[k])
            
            g_med = evaluate_g(med)

            # g(lambda) is monotone decreasing:
            # If g(med) > 0, we have to increase lambda -> GO RIGHT
            # If g(med) < 0, we have to decrease lambda -> GO LEFT
            
            if abs(g_med) < tol: # Early exit if we're lucky
                L = R = med
                break
                
            if g_med > 0.0:
                L = med
                # keep only candidates > med
                candidates = candidates[candidates > med]
            else:
                R = med
                # keep only candidates < med
                candidates = candidates[candidates < med]

            # Safety break if candidates is empty (floating point)
            if candidates.size == 0:
                break

        # --- 4. Final Linear Interpolation ---
        # If we have 2 candidates, interpolate between L and R
        g_L = evaluate_g(L)
        g_R = evaluate_g(R)

        if abs(g_R - g_L) <= 1e-15:     # safety if L = R (1 point remained)
            lam_star = L
        else:
            # Interpolation (Secant method step)
            lam_star = L + (R - L) * (0.0 - g_L) / (g_R - g_L)

    # --- 5. Final Vector ---
    z_final = np.empty(n_total)
    z_final[:n] = np.clip(y_alpha - lam_star, 0.0, C)
    z_final[n:] = np.clip(y_star + lam_star, 0.0, C)
    
    return z_final

# ==========================================================
# 4. GPM TRAINING 
# ========================================================

def train_svr_dual_gpm(X, y, C=1.0, eps=0.1, gamma=0.1, max_iter=2000, tol_stop=1e-5, target_obj=None, verbose=True):
    
    start_time = time.perf_counter()
    n = len(X)
    m = 2 * n
    K = build_kernel_matrix(X, gamma=gamma)
    
    z = np.full(m, C / 2.0)
    history = []
    
    f_val = svr_dual_objective(z, K, y, eps)
    if verbose:
        print(f"[INIT] f(z0) = {f_val:.6e}")

    stop_reason = "max_iter"
    
    # Stopping Criterion based on objective unchanging for patience_limit iterations
    patience_cnt = 0
    patience_limit = 100
    tol_obj = tol_stop
    
    for t in range(1, max_iter + 1):
        g = svr_dual_gradient(z, K, y, eps)
        
        # --- 1. Exact Line Search ---
        u_g = g[:n] - g[n:]
        curvature = float(np.dot(u_g, K @ u_g))
        g_norm2 = float(np.dot(g, g))
        
        delta = 1e-6
        curv_tol = 1e-12

        if curvature > curv_tol:
            alpha_unc = g_norm2 / curvature
        else:
            alpha_unc = float("inf")

        # --- 2. Stabilization ---
        candidates = []
        mask_pos = g > 1e-15
        if np.any(mask_pos):
            steps_pos = z[mask_pos] / g[mask_pos]
            valid_pos = steps_pos[steps_pos > 0]
            if valid_pos.size > 0: candidates.append(np.min(valid_pos))

        mask_neg = g < -1e-15
        if np.any(mask_neg):
            steps_neg = (C - z[mask_neg]) / -g[mask_neg]
            valid_neg = steps_neg[steps_neg > 0]
            if valid_neg.size > 0: candidates.append(np.min(valid_neg))

        if candidates: alpha_bound = min(candidates)
        else: alpha_bound = 0.0 

        # --- 3. Step Selection ---
        if curvature <= curv_tol:
            alpha_t = alpha_bound + delta
            step_type = "lin"
        else:
            alpha_t = min(alpha_unc, alpha_bound + delta)
            step_type = "opt" if alpha_t == alpha_unc else "bound"
        
        # --- 4. Projection ---
        z_next = bretthauer_projection(z - alpha_t * g, C) 
        dist = np.linalg.norm(z_next - z)
        
        f_prev = f_val
        f_val = svr_dual_objective(z_next, K, y, eps)
        
        # --- Objective Function Stability Check ---
        rel_change = abs(f_val - f_prev) / max(abs(f_val), 1.0)
        
        if rel_change < tol_obj:
            patience_cnt += 1
        else:
            patience_cnt = 0 # Reset if significant change

        # history log every 5 iterations and the start
        if t % 5 == 0 or t == 1:
            count_as = np.sum((z < 0 + tol_stop) | (z > C - tol_stop))
            history.append({"iteration": t, "f_val": f_val, "step_dist": dist, "f_val_change": rel_change, "active_bound": count_as})

        # Print every 500 iterations
        if t % 500 == 0 and verbose:
            print(f"[Iter {t}] f={f_val:.6e} step={dist:.3e} rel_chg={rel_change:.2e} pat={patience_cnt}")

        # --- Combined Stopping Criterion ---
        # 1. Geometric distance (z) is small (dist < tol_stop)
        # or
        # 2. Objective is stable for 'patience_limit' rounds
        # 3. (Assessment of correctness) if we have a targt_obj and we are within tol_stop of it   
        if dist <= tol_stop or patience_cnt >= patience_limit or (target_obj is not None and f_val <= target_obj + 1e-6):
            if patience_cnt >= patience_limit:
                stop_reason = f"converged (obj stable for {patience_limit} iters)"
            elif dist <= tol_stop:
                stop_reason = f"converged (dist {dist:.2e} <= {tol_stop})"
            else: 
                stop_reason = f"converged (target obj {target_obj} reached)"
            z = z_next
            break
            
        z = z_next

    count = np.sum((z > 0 + tol_stop) & (z < C - tol_stop))   # SVs

    return z, {"iters": t, "obj": f_val, "time": time.perf_counter() - start_time, 
                "history": history, "stop_reason": stop_reason, "support_vectors_count": count}

# ==========================================================
# 5. CVXOPT SOLVER
# ==========================================================

def build_Q_c_a_for_svr_dual(K, y, eps):
    n = len(y)
    m = 2 * n
    Q = np.zeros((m, m))
    K = np.array(K)
    Q[:n, :n], Q[:n, n:], Q[n:, :n], Q[n:, n:] = K, -K, -K, K
    c = np.concatenate([eps - y, eps + y])
    a = np.concatenate([np.ones(n), -np.ones(n)])
    return Q, c, a

def train_svr_dual_cvxopt(X, y, C=1.0, eps=0.1, kernel="rbf", gamma=0.1):
    start_time = time.perf_counter()
    n, m = len(X), 2 * len(X)
    K = build_kernel_matrix(X, gamma=gamma)
    Q_np, c_np, a_np = build_Q_c_a_for_svr_dual(K, y, eps)

    P, q = cvxopt.matrix(Q_np), cvxopt.matrix(c_np)
    G = cvxopt.matrix(np.vstack([-np.eye(m), np.eye(m)]))
    h = cvxopt.matrix(np.concatenate([np.zeros(m), C * np.ones(m)]))
    A, b = cvxopt.matrix(a_np.reshape(1, m)), cvxopt.matrix(0.0)

    solvers.options['show_progress'] = False
    try:
        res = solvers.qp(P, q, G, h, A, b)
    except:
        res = solvers.qp(cvxopt.matrix(Q_np + 1e-8*np.eye(m)), q, G, h, A, b)

    z_opt = np.clip(np.array(res['x']).flatten(), 0.0, C)
    count = np.sum((z_opt > 0 + 1e-7) & (z_opt < C - 1e-7))

    return z_opt, {"obj_value": svr_dual_objective(z_opt, K, y, eps), "time": time.perf_counter() - start_time,
                   "iterations": res['iterations'], "support_vectors_count": count}

# ==========================================================
# 6. MAIN
# ==========================================================

def main():
    data_name = "synthetic_strongly_convex"
    csv_path = f"data/{data_name}.csv"
    col_name = 'target_value'
    
    try:
        series = clean_and_save_numeric_column(csv_path, col_name, center=True, standardize=True)
    except Exception as e:
        print(f"Error: {e}. Cannot import Data.")
        return

    window = 500
    X, y = create_sliding_window_dataset(series, window)
    
    # Train/Test Split: test set will be used only for the predicton task in the appendix
    train_size = int(len(X) * 0.85)
    X_train, y_train = X[:train_size], y[:train_size]
    X_test, y_test = X[train_size:], y[train_size:]
    
    # Epsilon and C based on Cherkassky's paper
    eps_svr = 3 * np.sqrt(np.log(len(y_train))/len(y_train))
    C_svr = 3.0
    gamma_num = 100
    gamma = gamma_num / window

    # Kernel Matrix Analysis
    cond_num = analyze_condition_number(build_kernel_matrix(X_train, gamma=gamma))
    print("\n[CONDITION NUMBER] = ", cond_num,'\n')
    
    print(f"Data: {len(X)} samples. Split: {len(X_train)} Train, {len(X_test)} Test.")
    print(f"Parameters: C={C_svr}, eps={eps_svr:.4f}, gamma={gamma:.4f}\n")

    # --- 1. CVXOPT Solver ---
    print("Running CVXOPT...")
    z_cvx, info_cvx = train_svr_dual_cvxopt(X_train, y_train, C=C_svr, eps=eps_svr, gamma=gamma)
    print(f"CVXOPT done in {info_cvx['time']:.2f}s, obj={info_cvx['obj_value']:.6e}, iters={info_cvx['iterations']}, SVs={info_cvx['support_vectors_count']}")

    # --- 2. GPM Solver ---
    print("Running GPM...")
    z_gpm, info_gpm = train_svr_dual_gpm(X_train, y_train, C=C_svr, eps=eps_svr, gamma=gamma, 
                                         verbose=True, max_iter=200000, tol_stop=1e-14, target_obj=info_cvx['obj_value'])
    
    #### saving hisotory:
    # history_list = info_gpm['history']
    # df_history = pd.DataFrame(history_list)
    # df_history['f_opt'] = [info_cvx['obj_value'] for _ in history_list]
    # df_history.to_csv(f"results/training_history_gamma{gamma_num}_window500_{data_name}.csv", index=False)
    
    # Evaluation
    pred_gpm, b_gpm, rmse_gpm = predict_and_evaluate(X_train, y_train, z_gpm, C_svr, eps_svr, gamma, X_test, y_test)
    pred_cvx, b_cvx, rmse_cvx = predict_and_evaluate(X_train, y_train, z_cvx, C_svr, eps_svr, gamma, X_test, y_test)
    
    # --- 3. Reporting & Visualization ---
    
    # Metric Table
    print("\n" + "="*100)
    print(f"{'Solver':<10} | {'Objective':<12} | {'RMSE (Test)':<12} | {'Time (s)':<8} | {'Iters':<8} | {'#SVs':<6} | {'Stop Reason'}")
    print("-" * 100)
    print(f"{'GPM':<10} | {info_gpm['obj']:.8e}   | {rmse_gpm:.5f}       | {info_gpm['time']:.2f}     | {info_gpm['iters']}     | {info_gpm['support_vectors_count']} | {info_gpm['stop_reason']}")
    print(f"{'CVXOPT':<10} | {info_cvx['obj_value']:.8e}   | {rmse_cvx:.5f}       | {info_cvx['time']:.2f}     | {info_cvx['iterations']}       | {info_cvx['support_vectors_count']} | converged ")
    print("="*100)
    print(f"Dist(z_gpm - z_cvx): {norm2(z_gpm - z_cvx):.3e}")


    #### Plotting for the appendix ####
    # fig, ax = plt.subplots(figsize=(12, 6))

    # # Full Series + Prediction
    # total_len = len(y_train) + len(y_test)
    # full_range = np.arange(total_len)
    # test_range = np.arange(len(y_train), total_len)
    # full_actual = np.concatenate([y_train, y_test])

    # # Plotting
    # ax.plot(full_range, full_actual, 'k-', label='Actual Series', alpha=0.5, linewidth=1)
    # # cvxopt
    # ax.plot(test_range, pred_cvx, color='cyan', linestyle='--', 
    #             label=f'CVXOPT Prediction (RMSE={rmse_cvx:.3f})', linewidth=2)
    # # gpm
    # ax.plot(test_range, pred_gpm, color='red', linestyle='-', 
    #             label=f'GPM Prediction (RMSE={rmse_gpm:.3f})', linewidth=1.5, alpha=0.8)

    # ax.axvline(x=len(y_train), color='blue', linestyle='--', label='Train/Test Split', alpha=0.8)
    # ax.axvspan(len(y_train), total_len, color='red', alpha=0.05, label='Test Region')

    # ax.set_title(f'SVR Forecasting: GPM vs CVXOPT (Window={window}, Gamma={gamma:.4f})')
    # ax.set_xlabel('Time Steps')
    # ax.set_ylabel('Value (Standardized)')
    # ax.legend(loc='upper left')
    # ax.grid(True, alpha=0.3)
    
    # plt.tight_layout()
    # plt.savefig(f"results/SVR_Report_{data_name}_Full.png")
    # print(f"\nPlots saved to results/SVR_Report_{data_name}_Full.png")
    # plt.show()

if __name__ == "__main__":
    main()