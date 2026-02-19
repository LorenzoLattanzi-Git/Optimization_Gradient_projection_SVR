# Optimization for Data Science Project

**Studenti:** Carrera Stefano, Lattanzi Lorenzo  
**Corso:** Optimization for Data Science  
**Anno Accademico:** 2024/2025  
**Project Number:** 18

---


## Folder Structure:

```text
O4DS_Project/
│
├── data/                # Dataset utilizzati 'grezzi'
│   ├── MSFT_5Y.csv
│   ├── selling_data.csv
│   ├── synthetic_strongly_convex.csv        # synthetic generated for
|   |                                          ssessment of correctness
|   |                                          and gamma sensitivity
|   └── synthetic_strongly_convex_10000.csv  # synthetic generated for
|                                              size fraction and running
|                                              time analysis
│
├── log/                             # Log dei risultati sperimentali
│   ├── assessment_of_correctness/ 
│   ├── sensitivity_analysis/
|   └── running_time_size_frac.xlsx  # manual log of running times for 
|                                      efficency analysis obtained by 
|                                      running gpm_cvxopt.py
│
├── py/                         # Python Scripts 
│   ├── data_generation.py      # Generazione dati sintetici
│   ├── gpm_cvxopt.py           # Implementazione e confronto GPM vs CVXOPT
│   └── sensitivity_analysis.py # Sensibility analysis
│
├── notebooks/                  # Notebook Jupyter per analisi e plot
│   └── convergence_analysis.ipynb
│
├── O4DS_Report_CARRERA_LATTANZI.pdf        # PDF report
│
├── requirements.txt                        # Dipendenze Python necessarie
└── README.md                               # Questo file