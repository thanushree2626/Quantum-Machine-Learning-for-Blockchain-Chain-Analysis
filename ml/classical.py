import os
os.environ['MPLCONFIGDIR'] = os.path.join(os.path.dirname(os.path.dirname(__file__)), '.matplotlib_cache')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from ml.preprocess import get_processed_data

GRAPHS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'static', 'graphs')

classical_model_cache = {
    'model': None,
    'metrics': None
}

def train_classical_model():
    global classical_model_cache
    os.makedirs(GRAPHS_DIR, exist_ok=True)
    
    cache = get_processed_data()
    if cache['X_scaled'] is None:
        raise ValueError("Data has not been preprocessed yet. Please run preprocessing first.")
        
    X = cache['X_scaled']
    y = cache['y']
    feature_names = cache['features']
    
    # 80/20 train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    y_pred = rf.predict(X_test)
    
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    cm = confusion_matrix(y_test, y_pred).tolist()
    
    # 1. Confusion Matrix Plot
    fig, ax = plt.subplots(figsize=(6, 5), facecolor='#0a0a0f')
    ax.set_facecolor('#12121a')
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Legitimate', 'Fraud'],
                yticklabels=['Legitimate', 'Fraud'],
                cbar_kws={'label': 'Count'})
    ax.set_title('Random Forest Confusion Matrix', color='#f3f4f6', fontsize=13, pad=12)
    ax.set_xlabel('Predicted Label', color='#f3f4f6')
    ax.set_ylabel('True Label', color='#f3f4f6')
    ax.tick_params(colors='#9ca3af')
    
    plt.tight_layout()
    cm_path = os.path.join(GRAPHS_DIR, 'classical_cm.png')
    plt.savefig(cm_path, dpi=150, bbox_inches='tight', facecolor='#0a0a0f')
    plt.close('all')
    
    # 2. Feature Importance Chart
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    sorted_features = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]
    
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor='#0a0a0f')
    ax.set_facecolor('#12121a')
    bars = ax.barh(sorted_features[::-1], sorted_importances[::-1], color='#3b82f6', edgecolor='#1d4ed8')
    ax.set_xlabel('Relative Importance Score', color='#f3f4f6')
    ax.set_title('Random Forest Feature Importance', color='#f3f4f6', fontsize=13, pad=12)
    ax.tick_params(colors='#9ca3af')
    ax.grid(axis='x', linestyle='--', alpha=0.2, color='#4b5563')
    
    plt.tight_layout()
    fi_path = os.path.join(GRAPHS_DIR, 'feature_importance.png')
    plt.savefig(fi_path, dpi=150, bbox_inches='tight', facecolor='#0a0a0f')
    plt.close('all')

    metrics = {
        'accuracy': round(acc * 100, 2),
        'precision': round(prec * 100, 2),
        'recall': round(rec * 100, 2),
        'f1': round(f1 * 100, 2),
        'confusion_matrix': cm,
        'cm_graph_url': '/static/graphs/classical_cm.png',
        'fi_graph_url': '/static/graphs/feature_importance.png'
    }
    
    classical_model_cache['model'] = rf
    classical_model_cache['metrics'] = metrics
    
    return metrics

def get_classical_cache():
    return classical_model_cache
