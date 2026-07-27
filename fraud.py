import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# STEP 2: Load
df = pd.read_csv("ethereum_fraud.csv")
print(df.shape)
print(df['FLAG'].value_counts())

# STEP 3: Clean
df = df.dropna()
df = df.drop_duplicates()
df = df.drop(columns=['Address', 'Index'], errors='ignore')
print("Cleaned:", df.shape)

# STEP 4: Features
features = ['val_in','val_out','sent_tnx','received_tnx',
            'avg val sent','avg val received','avg gas received']
features = [f for f in features if f in df.columns]
X = df[features]
y = df['FLAG']
print("Features:", len(features))

# STEP 5: Normalize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("Normalized!")

# STEP 6: PCA + Graph
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
print(f"Variance kept: {pca.explained_variance_ratio_.sum()*100:.1f}%")

plt.figure(figsize=(8,6))
plt.scatter(X_pca[y==0,0], X_pca[y==0,1], c='green', alpha=0.4, label='Normal', s=15)
plt.scatter(X_pca[y==1,0], X_pca[y==1,1], c='red',   alpha=0.7, label='Fraud',  s=20)
plt.title('PCA: Normal vs Fraud Transactions')
plt.xlabel('Component 1')
plt.ylabel('Component 2')
plt.legend()
plt.savefig('pca_graph.png', dpi=150)
plt.show()
print("Graph saved!")