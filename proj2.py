# DecodeLabs Project 2 - Data Classification Using AI

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# Load the dataset
iris = load_iris()
X = iris.data
y = iris.target

print("="*50)
print("Project 2: Iris Flower Classification")
print("="*50)

# Display dataset information to understand the data
print("\n[Dataset Info]")
print("Total samples:", len(X))
print("Classes:", iris.target_names)
print("Features:", iris.feature_names)

# Show first 5 rows to see what the data looks like
print("\n[First 5 samples]")
for i in range(5):
    print(" ", X[i], "->", iris.target_names[y[i]])

# StandardScaler - normalizes features to mean=0, variance=1
# This is important for KNN because distance calculations need equal weight
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n[Feature Scaling]")
print("Before scaling - mean:", round(X[:,0].mean(), 2))
print("After scaling - mean:", round(X_scaled[:,0].mean(), 2))

# Split data into training (80%) and testing (20%)
# random_state ensures we get the same split each time
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print("\n[Train-Test Split]")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Create and train the KNN model with k=5
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# Make predictions on the test set
y_pred = knn.predict(X_test)

# Calculate accuracy to evaluate model performance
accuracy = accuracy_score(y_test, y_pred)
print("\n[Results]")
print("Accuracy:", round(accuracy * 100, 2), "%")

# Confusion matrix shows where the model made correct/wrong predictions
print("\n[Confusion Matrix]")
print(confusion_matrix(y_test, y_pred))

# Tune hyperparameter K to find the best value
print("\n[Tuning K Values]")
for k in [3, 5, 7, 9, 11]:
    knn_temp = KNeighborsClassifier(n_neighbors=k)
    knn_temp.fit(X_train, y_train)
    pred_temp = knn_temp.predict(X_test)
    acc_temp = accuracy_score(y_test, pred_temp)
    print(" K =", k, "->", round(acc_temp * 100, 2), "%")

print("\n" + "="*50)
print("Project 2 Complete")
print("="*50)