
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load test data
X_test = joblib.load("X_test.pkl")
y_test = joblib.load("y_test.pkl")

# Load KNN model
model = joblib.load("svm_model.pkl")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("SVM Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))