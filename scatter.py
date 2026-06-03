import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Data Loading
file_path = r"c:\Users\HP\OneDrive\Desktop\BBL 588E- IMAGE ANALYSIS\TERM PROJECT\CODES\uav_smoke_features_FINAL.csv"
df = pd.read_csv(file_path)

# Map numeric labels to descriptive class categories
class_map = {0: 'Smoke', 1: 'Forest', 2: 'Challenging'}
df['Category'] = df['label'].map(class_map)

# 2. Define the Complete 6-Dimensional Feature Set
all_6_features = ['edge_density', 'edge_std', 'contrast', 'homogeneity', 'energy', 'correlation']

print(" Generating the comprehensive 6x6 Pairplot matrix for the full feature space...")

# Visualization Settings
# Note: Optimized marker size (s) and transparency (alpha) to maintain clarity across the dense 6x6 matrix layout
sns.set_theme(style="ticks")
g = sns.pairplot(df, vars=all_6_features, hue='Category', palette='Set1',
                 diag_kind="kde", plot_kws={'alpha': 0.3, 's': 10, 'edgecolor': 'none'})

# Configure title and formatting for academic presentation
g.fig.suptitle('Full 6-Dimensional Feature Space Analysis (Complete Proof)', y=1.02, fontsize=18)
plt.savefig('full_6d_analytical_proof.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n The comprehensive 6D pairplot has been successfully saved as 'full_6d_analytical_proof.png'.")
