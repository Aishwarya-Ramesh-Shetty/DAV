import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Create dataset with injected outliers
np.random.seed(42)
N = 100
data = {
    'Age':           np.random.normal(38, 12, N),
    'Income':        np.random.normal(55000, 15000, N),
    'BMI':           np.random.normal(26, 5, N),
    'BloodPressure': np.random.normal(80, 12, N),
    'Glucose':       np.random.normal(100, 18, N),
    'Score':         np.random.normal(72, 15, N),
}
df = pd.DataFrame(data)

# Inject outliers
for col in df.columns:
    df.loc[10, col] = df[col].mean() + 3.5 * df[col].std()
    df.loc[40, col] = df[col].mean() - 3.5 * df[col].std()

# Step 2: IQR-based outlier detection
def detect_outliers_iqr(series):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return series[(series < lower) | (series > upper)]

print('Outlier Count per Column (IQR Method):')
for col in df.columns:
    outliers = detect_outliers_iqr(df[col])
    print(f'  {col}: {len(outliers)} outlier(s)')

# Step 3: Box plots for all columns
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
fig.suptitle('Box Plots – Outlier Detection (IQR Method)', fontsize=15, fontweight='bold')
colors = ['#378ADD', '#1D9E75', '#D85A30', '#D4537E', '#7F77DD', '#639922']

for ax, col, color in zip(axes.flat, df.columns, colors):
    ax.boxplot(df[col].dropna(), patch_artist=True,
               boxprops=dict(facecolor=color, alpha=0.4),
               medianprops=dict(color=color, linewidth=2),
               flierprops=dict(marker='o', color='#E24B4A', markersize=6, alpha=0.8))
    ax.set_title(col, fontweight='bold')
    ax.set_ylabel('Value')
    ax.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('outlier_boxplots.png', dpi=150)
plt.show()

# Step 4: Scatter plot highlighting outliers
fig, ax = plt.subplots(figsize=(8, 5))
col = 'Income'
Q1 = df[col].quantile(0.25)
Q3 = df[col].quantile(0.75)
IQR = Q3 - Q1
is_outlier = (df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)
ax.scatter(df.index[~is_outlier], df[col][~is_outlier],
           color='#378ADD', label='Normal', alpha=0.7, s=40)
ax.scatter(df.index[is_outlier], df[col][is_outlier],
           color='#E24B4A', label='Outlier', s=80, zorder=5)
ax.set_title(f'Scatter Plot – Outliers in {col}', fontsize=13, fontweight='bold')
ax.set_xlabel('Index')
ax.set_ylabel(col)
ax.legend()
ax.grid(linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig('outlier_scatter.png', dpi=150)
plt.show()
