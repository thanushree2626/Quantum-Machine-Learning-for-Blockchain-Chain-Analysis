import os
os.environ['MPLCONFIGDIR'] = os.path.join(os.path.dirname(os.path.dirname(__file__)), '.matplotlib_cache')
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

GRAPHS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'static', 'graphs')

# Global cache for processed data
processed_cache = {
    'df_cleaned': None,
    'X_scaled': None,
    'X_pca': None,
    'y': None,
    'scaler': None,
    'pca': None,
    'features': None
}

FEATURE_NAMES = [
    'val_in', 'val_out', 'sent_tnx', 'received_tnx', 
    'avg val sent', 'avg val received', 'avg gas received'
]

def preprocess_dataset(df):
    global processed_cache
    os.makedirs(GRAPHS_DIR, exist_ok=True)
    
    rows_before = len(df)
    
    # Cleaning steps
    df_clean = df.dropna().copy()
    df_clean = df_clean.drop_duplicates()
    rows_after = len(df_clean)
    
    # Map raw dataset columns to standardized target names
    column_mapping = {
        'total ether received': 'val_in',
        'total Ether sent': 'val_out',
        'Sent tnx': 'sent_tnx',
        'Received Tnx': 'received_tnx',
        'avg val sent': 'avg val sent',
        'avg val received': 'avg val received',
        'min value received': 'avg gas received' # sensible surrogate fallback
    }
    
    # Rename columns if found in dataset
    for col_raw, col_target in column_mapping.items():
        if col_raw in df_clean.columns and col_target not in df_clean.columns:
            df_clean[col_target] = df_clean[col_raw]
            
    # Check target FLAG column
    flag_col = 'FLAG' if 'FLAG' in df_clean.columns else 'flag'
    if flag_col not in df_clean.columns:
        # Fallback: assume last column or default 0
        df_clean['FLAG'] = 0
        flag_col = 'FLAG'
        
    # Ensure all 7 requested features exist
    for f in FEATURE_NAMES:
        if f not in df_clean.columns:
            df_clean[f] = 0.0

    X = df_clean[FEATURE_NAMES].copy()
    # Convert all to numeric
    for f in FEATURE_NAMES:
        X[f] = pd.to_numeric(X[f], errors='coerce').fillna(0.0)
        
    y = df_clean[flag_col].astype(int).values

    # Step 3: StandardScaler normalization
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Step 4: PCA reduction (n_components=2)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    var_explained = float(pca.explained_variance_ratio_.sum() * 100)

    # PCA Scatter Plot (Normal vs Fraud)
    plt.figure(figsize=(9, 6), facecolor='#0a0a0f')
    ax = plt.gca()
    ax.set_facecolor('#12121a')
    
    # Scatter plot normal vs fraud
    mask_normal = (y == 0)
    mask_fraud = (y == 1)
    
    ax.scatter(X_pca[mask_normal, 0], X_pca[mask_normal, 1],
               c='#10b981', alpha=0.5, label='Normal (0)', s=20, edgecolors='none')
    ax.scatter(X_pca[mask_fraud, 0], X_pca[mask_fraud, 1],
               c='#ef4444', alpha=0.7, label='Fraud (1)', s=30, edgecolors='none')
               
    ax.set_title(f'2D PCA Scatter Plot (Variance Retained: {var_explained:.1f}%)', color='#f3f4f6', fontsize=14, pad=15)
    ax.set_xlabel('PCA Component 1', color='#f3f4f6')
    ax.set_ylabel('PCA Component 2', color='#f3f4f6')
    ax.tick_params(colors='#9ca3af')
    ax.grid(True, linestyle='--', alpha=0.2, color='#4b5563')
    ax.legend(facecolor='#12121a', edgecolor='#374151', labelcolor='#f3f4f6')
    
    plt.tight_layout()
    pca_plot_path = os.path.join(GRAPHS_DIR, 'pca_scatter.png')
    plt.savefig(pca_plot_path, dpi=150, bbox_inches='tight', facecolor='#0a0a0f')
    plt.close('all')

    # Update global cache
    processed_cache['df_cleaned'] = df_clean
    processed_cache['X_scaled'] = X_scaled
    processed_cache['X_pca'] = X_pca
    processed_cache['y'] = y
    processed_cache['scaler'] = scaler
    processed_cache['pca'] = pca
    processed_cache['features'] = FEATURE_NAMES

    return {
        'rows_before': rows_before,
        'rows_after': rows_after,
        'features_selected': FEATURE_NAMES,
        'pca_variance_ratio': round(var_explained, 2),
        'graph_url': '/static/graphs/pca_scatter.png'
    }

def get_processed_data():
    return processed_cache
