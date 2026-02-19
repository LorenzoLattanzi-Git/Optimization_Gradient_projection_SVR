import total_script_paper7 as gpm
import numpy as np
import pandas as pd


def main():
    data_name = "synthetic_strongly_convex_10000"
    csv_path = f"data/{data_name}.csv"
    col_name = 'target_value'
    
    try:
        series = gpm.clean_and_save_numeric_column(csv_path, col_name, center=True, standardize=True)
    except Exception as e:
        print(f"Error: {e}. Cannot import Data.")
        return

    #### GAMMA TEST ####
    # for gamma_num in [2, 5, 10, 100]:


    #### SIZE TEST ####
    for size, size_str in zip([0.1, 0.2, 0.3, 0.5, 0.75, 1], ['0.1', '0.2', '0.3', '0.5', '0.75', '1']):


    #### WINDOW TEST ####
    # for w in [1, 10, 100, 500, 1000]:

    
    #### EPSILON TEST ####
    # for eps_multiplier in [0.1, 1, 3, 5]:



    #### C Test ####
    # for c in [0.1, 1.0, 3.0, 10.0, 100.0]:
        window = 500
        X, y = gpm.create_sliding_window_dataset(series, window)
        size_frac = size
        size_str = size_str
        train_size = int(len(X) * size_frac)
        X_train, y_train = X[:train_size], y[:train_size]
        X_test, y_test = X[train_size:], y[train_size:]
        gamma_num = 2
        gamma = gamma_num / window
        # Epsilon and C based on Cherkassky's paper
        eps_svr = 3 * np.sqrt(np.log(len(y_train))/len(y_train))
        C_svr = 3

        print(f'\n=========== TESTING SIZE {size}  ============\n')
        print(f"Data: {len(X)} samples. Split: {len(X_train)} Train, {len(X_test)} Test.")
        print(f"Parameters: C={C_svr}, eps={eps_svr:.4f}, gamma={gamma:.4f}\n")

        # # Kernel Matrix Analysis
        # cond_num = gpm.analyze_condition_number(gpm.build_kernel_matrix(X_train, gamma=gamma))
        # print("\n[CONDITION NUMBER] = ", cond_num,'\n')

        # # --- 1. CVXOPT Solver ---
        # print("Running CVXOPT...")
        # z_cvx, info_cvx = gpm.train_svr_dual_cvxopt(X_train, y_train, C=C_svr, eps=eps_svr, gamma=gamma)
        # print(f"CVXOPT done in {info_cvx['time']:.2f}s, obj={info_cvx['obj_value']:.6e}, iters={info_cvx['iterations']}, SVs={info_cvx['support_vectors_count']}")

        # --- 2. GPM Solver ---
        print("Running GPM...")
        z_gpm, info_gpm = gpm.train_svr_dual_gpm(X_train, y_train, C=C_svr, eps=eps_svr, gamma=gamma,
                                            verbose=True, max_iter=1000000, tol_stop=1e-9, target_obj=None)

        #### saving hisotory:
        history_list = info_gpm['history']
        time_per_iter = np.array([(info_gpm['time'] / len(history_list)) / 5 for _ in history_list])     # 5 stand for verbose print frequency
        df_history = pd.DataFrame(history_list)
        df_history['time_per_iter'] = time_per_iter
        df_history['f_opt'] = [info_gpm['obj'] for _ in history_list]
        df_history.to_csv(f"results/sensitivity/history_C_{C_svr}_sizefrac_{size_str}_gamma{gamma_num}_window{window}_{data_name}.csv", index=False)
    
        # --- 3. Reporting & Visualization ---
        
        # Metric Table
        print("\n" + "="*100)
        print(f"{'Solver':<10} | {'Objective':<12} | {'Time (s)':<8} | {'Iters':<8} | {'#SVs':<6} | {'Stop Reason'}")
        print("-" * 100)
        print(f"{'GPM':<10} | {info_gpm['obj']:.8e}   |  {info_gpm['time']:.2f}     | {info_gpm['iters']}     | {info_gpm['support_vectors_count']} | {info_gpm['stop_reason']}")
        # print(f"{'CVXOPT':<10} | {info_cvx['obj_value']:.8e}   |  {info_cvx['time']:.2f}     | {info_cvx['iterations']}       | {info_cvx['support_vectors_count']} | converged ")
        # print("="*100)
        # print(f"Dist(z_gpm - z_cvx): {gpm.norm2(z_gpm - z_cvx):.3e}")

if __name__ == "__main__":
    main()