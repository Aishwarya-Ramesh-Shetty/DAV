import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import missingno as msno

# Step 1: Create sample dataset with missing values
np.random.seed(42)
N = 100

data = {
    'Age':           np.where(np.random.rand(N) < 0.08,  np.nan, np.random.randint(20, 60, N).astype(float)),
    'Income':        np.where(np.random.rand(N) < 0.18,  np.nan, np.random.normal(55000, 15000, N)),
    'BMI':           np.where(np.random.rand(N) < 0.05,  np.nan, np.random.normal(26, 5, N)),
    'BloodPressure': np.where(np.random.rand(N) < 0.12,  np.nan, np.random.normal(80, 12, N)),
    'Glucose':       np.where(np.random.rand(N) < 0.22,  np.nan, np.random.normal(100, 18, N)),
    'Score':         np.where(np.random.rand(N) < 0.03,  np.nan, np.random.normal(72, 15, N)),
}
df = pd.DataFrame(data)

# Step 2: Summary of missing values
print('Missing Value Summary:')
print(df.isnull().sum())
print('\nMissing Percentage:')
print(df.isnull().mean() * 100)

# Step 3: Bar chart of missing percentages
missing_pct = df.isnull().mean() * 100
colors = ['#E24B4A' if v > 15 else '#EF9F27' if v > 8 else '#5DCAA5' for v in missing_pct]
plt.figure(figsize=(8, 5))
bars = plt.bar(missing_pct.index, missing_pct.values, color=colors, edgecolor='white', linewidth=0.8)
plt.title('Missing Values per Column (%)', fontsize=14, fontweight='bold')
plt.xlabel('Column')
plt.ylabel('Missing (%)')
plt.ylim(0, 35)
for bar, val in zip(bars, missing_pct.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{val:.1f}%', ha='center', va='bottom', fontsize=9)
plt.tight_layout()
plt.savefig('missing_bar.png', dpi=150)
plt.show()

# Step 4: Missingno matrix plot
msno.matrix(df, figsize=(10, 5), sparkline=False)
plt.title('Missingno Matrix – White = Missing', fontsize=13)
plt.savefig('missing_matrix.png', dpi=150)
plt.show()

# Step 5: Missingno heatmap (correlation of missingness)
msno.heatmap(df, figsize=(8, 5))
plt.title('Missing Value Correlation Heatmap', fontsize=13)
plt.savefig('missing_heatmap.png', dpi=150)
plt.show()
