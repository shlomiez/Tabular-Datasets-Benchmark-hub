from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
import numpy as np

# Generate dataset with 5 features: 2 informative, 3 noise (0 redundant)
X, y = make_classification(
    n_samples=20,
    n_features=5,
    n_informative=2,
    n_redundant=0,
    n_classes=2,
    shuffle=False,
    random_state=42
)

# 1. VERIFY ROW ORDER
print("Target vector (y):")
print(y)
# Output: [0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1 1 1]
# Notice all 0s come before all 1s.

# 2. VERIFY COLUMN ORDER
rf = RandomForestClassifier(random_state=42)
rf.fit(X, y)

print("\nFeature Importances:")
for i, importance in enumerate(rf.feature_importances_):
    print(f"Column {i}: {importance:.3f}")
# Output will show Columns 0 and 1 have ~100% of the importance.
# Columns 2, 3, and 4 will have near 0 importance because they are pure noise.

from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

X, y = make_classification(
    n_samples=1000,           # Increased from 20 to prevent overfitting to noise
    n_features=5,
    n_informative=2,
    n_redundant=0,
    n_classes=2,
    n_clusters_per_class=1,   # Forces one solid block per class
    flip_y=0.0,               # Removes the default 1% random label flipping
    shuffle=False,
    random_state=42
)

# 1. VERIFY ROW ORDER
print("\nFirst 10 y values:", y[:10])
print("Last 10 y values: ", y[-10:])
# Output will be all 0s at the start, all 1s at the end.

# 2. VERIFY COLUMN ORDER
rf = RandomForestClassifier(random_state=42)
rf.fit(X, y)

print("\nFeature Importances:")
for i, importance in enumerate(rf.feature_importances_):
    print(f"Column {i}: {importance:.3f}")
# Output will show Columns 0 and 1 have ~100% of the importance,
# and Columns 2, 3, and 4 have ~0.000.


from sklearn.tree import DecisionTreeClassifier

# A single tree, restricted to only 3 levels deep so it can't overfit
dt = DecisionTreeClassifier(max_depth=3, random_state=42)
dt.fit(X, y)

print("\nFeature Importances (Decision Tree):")
for i, importance in enumerate(dt.feature_importances_):
    print(f"Column {i}: {importance:.3f}")


import pandas as pd
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier

# 6 total features = 2 Inf + 2 Red + 1 Rep + 1 Noise
X, y = make_classification(
    n_samples=1000,
    n_features=6,
    n_informative=2,
    n_redundant=2,
    n_repeated=1,
    n_classes=2,
    n_clusters_per_class=1,
    flip_y=0.0,
    shuffle=False,
    random_state=42
)

# Labeling columns based on the strict shuffle=False order
col_names = ["Inf_0", "Inf_1", "Red_2", "Red_3", "Rep_4", "Noise_5"]
df = pd.DataFrame(X, columns=col_names)

print("--- CORRELATION MATRIX ---")
print(df.corr().round(2))

print("\n--- DECISION TREE IMPORTANCES ---")
dt = DecisionTreeClassifier(max_depth=3, random_state=42)
dt.fit(X, y)
for col, imp in zip(col_names, dt.feature_importances_):
    print(f"{col}: {imp:.3f}")