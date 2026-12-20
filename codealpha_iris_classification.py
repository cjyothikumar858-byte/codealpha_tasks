"""
CodeAlpha Task 1: Iris Flower Classification
Dataset: Built into scikit-learn; no CSV download required.
Run: python task1_iris_classification.py
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load the built-in Iris dataset
iris = load_iris(as_frame=True)
df = iris.frame
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))

print("First five rows:")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())
print("\nSpecies counts:\n", df["species"].value_counts())

# 2. Explore the data
sns.pairplot(df, hue="species", vars=iris.feature_names)
plt.suptitle("Iris flower measurements by species", y=1.02)
plt.savefig("iris_pairplot.png", bbox_inches="tight")
plt.show()

# 3. Select features and target
X = df[iris.feature_names]
y = df["target"]

# 4. Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 5. Build and train a classification model
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)
model.fit(X_train, y_train)

# 6. Evaluate the model
predictions = model.predict(X_test)
print("\nAccuracy:", round(accuracy_score(y_test, predictions), 4))
print("\nClassification report:\n",
      classification_report(y_test, predictions, target_names=iris.target_names))

cm = confusion_matrix(y_test, predictions)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=iris.target_names, yticklabels=iris.target_names)
plt.xlabel("Predicted species")
plt.ylabel("Actual species")
plt.title("Iris confusion matrix")
plt.savefig("iris_confusion_matrix.png", bbox_inches="tight")
plt.show()

# 7. Try a sample prediction (measurements are in cm)
sample = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=iris.feature_names
)
predicted_class = model.predict(sample)[0]
print("\nSample prediction:", iris.target_names[predicted_class])
