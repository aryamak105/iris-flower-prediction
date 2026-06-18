# ==========================================
# DecodeLabs Artificial Intelligence Internship
# Project 2: Data Classification Using AI
# Project Name: Iris Flower Classification
#
# Developed By: Arya Makwana
# Batch: 2026
# Internship: DecodeLabs
#
# Description:
# This project uses Machine Learning to classify
# Iris flowers into Setosa, Versicolor, and
# Virginica species using a Decision Tree
# Classification algorithm.
# ==========================================

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

print("=" * 60)
print("      IRIS FLOWER CLASSIFICATION USING AI")
print("=" * 60)

# Load Dataset
print("\nLoading Iris Dataset...")

iris = load_iris()

X = iris.data
y = iris.target

print("Dataset Loaded Successfully!")
print("Total Samples:", len(X))
print("Total Features:", len(X[0]))

# Display Flower Categories
print("\nFlower Categories:")
for i, flower in enumerate(iris.target_names):
    print(f"{i} --> {flower}")

# Split Dataset
print("\nSplitting Dataset into Training and Testing Data...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# Train Model
print("\nTraining AI Model...")

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

print("Model Training Completed!")

# Make Predictions
print("\nMaking Predictions...")

predictions = model.predict(X_test)

# Check Accuracy
accuracy = accuracy_score(y_test, predictions)

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(f"\nAccuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Custom Prediction Section
print("\n" + "=" * 60)
print("CUSTOM FLOWER PREDICTION")
print("=" * 60)

print("""
Enter Flower Measurements:

1. Sepal Length
2. Sepal Width
3. Petal Length
4. Petal Width
""")

try:
    sepal_length = float(input("Sepal Length: "))
    sepal_width = float(input("Sepal Width: "))
    petal_length = float(input("Petal Length: "))
    petal_width = float(input("Petal Width: "))

    user_data = [[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]]

    result = model.predict(user_data)

    flower_name = iris.target_names[result[0]]

    print("\nPredicted Flower Type:")
    print(">>>", flower_name.upper())

except ValueError:
    print("\nPlease enter valid numeric values.")

print("\n" + "=" * 60)
print("PROJECT SUMMARY")
print("=" * 60)

print("Project Name : Iris Flower Classification")
print("Algorithm    : Decision Tree Classifier")
print("Dataset      : Iris Dataset")
print("Developer    : Arya Makwana")
print("Internship   : DecodeLabs AI Internship")

print("\nThank You!")
print("Project Developed By: Arya Makwana")
print("DecodeLabs Artificial Intelligence Internship")
print("Project 2 Completed Successfully.")