import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def generate_strongly_convex_series(n_samples=10000, output_file="data/synthetic_strongly_convex_10000.csv"):
    """
    Genera una serie temporale progettata per massimizzare la convessità
    del problema duale SVR (matrice Kernel ben condizionata).
    """
    np.random.seed(42)
    
    # 1. Base Temporale
    t = np.linspace(0, 100, n_samples)
    
    # 2. White Noise
    noise = np.random.normal(loc=0, scale=1.5, size=n_samples)
    
    # 3. Componenti ad Alta Frequenza
    # Aggiungiamo oscillazioni rapide per "rompere" la linearità locale
    high_freq = 0.5 * np.sin(2 * np.pi * 0.5 * t) + 0.3 * np.cos(2 * np.pi * 1.2 * t)
    
    # Combinazione
    y = high_freq + noise
    
    # 4. Creazione del DataFrame
    df = pd.DataFrame({
        'date': pd.date_range(start='1960-01-01', periods=n_samples, freq='D'),
        'target_value': y
    })
    
    # Salvataggio
    df.to_csv(output_file, index=False)
    print(f"File generato: {output_file}")
    print(f"Samples: {n_samples}")
    print(f"Struttura: Rumore dominante per decorrelare finestre di lag ampie (window=500).")

    # Plot di anteprima
    plt.figure(figsize=(12, 4))
    plt.plot(df['target_value'], color='purple', lw=0.8, label='Serie "Strongly Convex"')
    plt.title('Serie Sintetica per Test SVR (Alta Varianza Locale)')
    plt.xlabel('Time Step')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(alpha=0.3)
    # Salviamo il plot per riferimento visivo
    plt.savefig(output_file.replace('.csv', '.png'))
    print("Plot salvato.")

if __name__ == "__main__":
    import os
    if not os.path.exists('data'):
        os.makedirs('data')
        
    generate_strongly_convex_series()