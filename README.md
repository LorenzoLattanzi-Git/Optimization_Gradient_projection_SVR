# Gradient Projection Method for Support Vector Regression (SVR) Dual Problem

## Project Overview
This project implements and evaluates the **Gradient Projection Method (GPM)** for solving the dual problem of **Support Vector Regression (SVR)**. The GPM is a first-order optimization algorithm suitable for convex problems with simple constraints, such as the intersection of a hyperplane and box constraints, typical of the SVR dual formulation.

The implementation is validated against **CVXOPT**, a general-purpose convex solver, across multiple datasets. The project demonstrates both the correctness and efficiency of the GPM, particularly for large datasets where per-iteration cost dominates.

This project was developed for the course **Optimization for Data Science** at the **University of Pisa**.

---

## Authors
- **Lorenzo Lattanzi** – [GitHub](https://github.com/LorenzoLattanzi-Git)
- **Stefano Carrera** – [GitHub](https://github.com/stefanocarrera7)  


---

## Folder Structure:

```

O4DS_Project/
│
├── data/                                     # Datasets used
│   ├── MSFT_5Y.csv
│   ├── selling_data.csv
│   ├── synthetic_strongly_convex.csv        # synthetic generated for correctness assessment and gamma sensitivity                
|   └── synthetic_strongly_convex_10000.csv  # synthetic generated for size fraction and running time analysis
|                                             
├── log/                                     # Logs of experimental results
│   ├── assessment_of_correctness/ 
│   ├── sensitivity_analysis/
|   └── running_time_size_frac.xlsx          # manual log of running times for efficiency analysis obtained by running gpm_cvxopt.py
│
├── py/                                      # Python scripts 
│   ├── data_generation.py                   # Synthetic data generation
│   ├── gpm_cvxopt.py                        # Implementation and GPM vs CVXOPT comparison
│   └── sensitivity_analysis.py              # Sensitivity analysis
│
├── notebooks/                  # Jupyter notebooks for analysis and plotting
│   └── convergence_analysis.ipynb
│
├── O4DS_Report_CARRERA_LATTANZI.pdf        # Project report in PDF
│
├── requirements.txt                        # Required Python dependencies

```
---

## Features
- Implements the **project-then-project GPM** for the SVR dual problem.
- Handles **RBF kernel** and preprocessing with sliding-window embedding for time series.
- Supports **exact line search** and stabilized stepsizes to ensure numerical stability.
- Performs **active set identification** to accelerate convergence.
- Benchmarks against **CVXOPT** for correctness and efficiency.

---

## Datasets
Three datasets are used for experiments:
1. **Synthetic** – Randomly generated time series for controlled testing.
2. **Selling** – Real-world daily sales data with seasonality.
3. **MSFT** – Microsoft stock closing prices over 5 years.

All data are standardized (zero mean, unit variance) and embedded with a **sliding window** (w=500) to create supervised regression datasets.

---

## Usage
1. Prepare your dataset as a `(X, y)` pair.
2. Set SVR hyperparameters:  
   - γ: RBF kernel parameter  
   - ε: ε-insensitive tube width  
   - C: box constraint for dual variables  
3. Run `gpm_solver.py` to compute optimal dual variables.
4. Optionally, use `cvxopt_solver.py` to obtain reference solutions for benchmarking.

---

## Experimental Findings
- **Correctness:** GPM achieves objective values practically identical to CVXOPT (difference ≈ 10⁻⁶).
- **Convergence:** Sublinear O(1/t) globally; linear convergence locally after active set identification.
- **Sensitivity:** Larger γ improves convergence speed; ill-conditioned kernels slow down GPM.
- **Efficiency:** GPM is competitive with CVXOPT for small datasets and **outperforms CVXOPT on large datasets** due to O(n²) per-iteration complexity versus O(n³) for CVXOPT.

---

## Requirements
- Python ≥ 3.8
- `numpy`, `scipy`
- `cvxopt` for benchmark comparisons
- `matplotlib` for plotting results

---

## References
- Goldstein, A. (1965). *Gradient projection methods for constrained optimization*.  
- Levitin, E. S., & Polyak, B. T. (1966). *Constrained minimization methods*.  
- Cherkassky, V., & Ma, Y. (2004). *Practical selection of ε and C in SVR*.  
- CVXOPT Library: [https://cvxopt.org](https://cvxopt.org)

