
# First Machine Learning Classifier
# Python 3.14 - No external libraries required

import csv
import random
import urllib.request

# Step 1: Download Iris dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"

print("Downloading Iris Dataset...")

response = urllib.request.urlopen(url, timeout=30)
lines = response.read().decode("utf-8").splitlines()

X = []
y = []

# Convert dataset into numbers
for line in lines:
    if not line.strip():
        continue

    row = next(csv.reader([line]))
    X.append([float(value) for value in row[:4]])
    y.append(row[4])

print("Dataset Loaded Successfully!")
print("Total Records:", len(X))

# Step 2: Train/Test Split
data = list(zip(X, y))
random.seed(42)
random.shuffle(data)

split = int(len(data) * 0.8)

train_data = data[:split]
test_data = data[split:]

X_train = [item[0] for item in train_data]
y_train = [item[1] for item in train_data]

X_test = [item[0] for item in test_data]
y_test = [item[1] for item in test_data]

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# Step 3: Calculate Gini impurity
def gini(labels):
    total = len(labels)

    if total == 0:
        return 0

    counts = {}

    for label in labels:
        counts[label] = counts.get(label, 0) + 1

    score = 1

    for count in counts.values():
        probability = count / total
        score -= probability ** 2

    return score


# Step 4: Find best split
def best_split(features, labels):
    best_gain = 0
    best_feature = None
    best_value = None

    parent_gini = gini(labels)

    for feature_index in range(4):
        values = sorted(set(
            row[feature_index] for row in features
        ))

        for i in range(len(values) - 1):
            threshold = (values[i] + values[i + 1]) / 2

            left = [
                labels[j] for j in range(len(features))
                if features[j][feature_index] <= threshold
            ]

            right = [
                labels[j] for j in range(len(features))
                if features[j][feature_index] > threshold
            ]

            if not left or not right:
                continue

            weighted_gini = (
                len(left) / len(labels) * gini(left)
                + len(right) / len(labels) * gini(right)
            )

            gain = parent_gini - weighted_gini

            if gain > best_gain:
                best_gain = gain
                best_feature = feature_index
                best_value = threshold

    return best_feature, best_value


# Step 5: Train Decision Tree
def train_tree(features, labels, depth=0, max_depth=5):

    # Stop conditions
    if len(set(labels)) == 1 or depth >= max_depth:
        return max(set(labels), key=labels.count)

    feature, threshold = best_split(features, labels)

    if feature is None:
        return max(set(labels), key=labels.count)

    left_X = []
    left_y = []
    right_X = []
    right_y = []

    for row, label in zip(features, labels):
        if row[feature] <= threshold:
            left_X.append(row)
            left_y.append(label)
        else:
            right_X.append(row)
            right_y.append(label)

    return {
        "feature": feature,
        "threshold": threshold,
        "left": train_tree(left_X, left_y, depth + 1, max_depth),
        "right": train_tree(right_X, right_y, depth + 1, max_depth)
    }


# Step 6: Predict using Decision Tree
def predict(tree, row):

    if not isinstance(tree, dict):
        return tree

    if row[tree["feature"]] <= tree["threshold"]:
        return predict(tree["left"], row)

    return predict(tree["right"], row)


model = train_tree(X_train, y_train)

print("\nModel Trained Successfully!")

# Step 7: Make predictions
y_pred = [predict(model, row) for row in X_test]

print("\nActual Values:")
print(y_test)

print("\nPredicted Values:")
print(y_pred)

# Step 8: Calculate Accuracy
correct = sum(
    actual == predicted
    for actual, predicted in zip(y_test, y_pred)
)

accuracy = correct / len(y_test) * 100

print("\nModel Accuracy:", round(accuracy, 2), "%")

# Step 9: Confusion Matrix
classes = sorted(set(y))

matrix = []

for actual_class in classes:
    row = []

    for predicted_class in classes:
        count = sum(
            actual == actual_class and predicted == predicted_class
            for actual, predicted in zip(y_test, y_pred)
        )

        row.append(count)

    matrix.append(row)

print("\nConfusion Matrix:")
print("Classes:", classes)

for row in matrix:
    print(row)

# Step 10: Calculate MSE
class_numbers = {
    name: index for index, name in enumerate(classes)
}

actual_numbers = [class_numbers[value] for value in y_test]
predicted_numbers = [class_numbers[value] for value in y_pred]

mse = sum(
    (actual - predicted) ** 2
    for actual, predicted in zip(actual_numbers, predicted_numbers)
) / len(actual_numbers)

print("\nMean Squared Error:", round(mse, 4))

# Step 11: Save results
with open("model_results.txt", "w") as file:
    file.write("FIRST MACHINE LEARNING CLASSIFIER\n")
    file.write("Decision Tree Classifier\n\n")
    file.write(f"Accuracy: {accuracy:.2f}%\n")
    file.write(f"Mean Squared Error: {mse:.4f}\n")
    file.write("\nConfusion Matrix:\n")

    for row in matrix:
        file.write(str(row) + "\n")

print("\nProject Completed Successfully!")
print("Results saved in model_results.txt")
