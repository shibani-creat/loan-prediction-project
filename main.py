import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import os
import joblib

print("="*50)
print(" STUDENT PERFORMANCE PREDICTION MODEL")
print("="*50)

# --- Step 1: Data Collection / Loading ---
print("\n[Step 1: Loading Data]")
file_path = "data.csv"
if not os.path.exists(file_path):
    print(f"Error: {file_path} not found. Please create the dataset first.")
    exit()

data = pd.read_csv(file_path)
print("First 5 rows of the dataset:")
print(data.head())


# --- Step 2: Data Preprocessing ---
print("\n[Step 2: Data Preprocessing]")
# Convert categorical data ('Pass'/'Fail') into numeric format
data['Result'] = data['Result'].map({'Pass': 1, 'Fail': 0})
print("Categorical variable 'Result' converted (Pass=1, Fail=0).")
# Handling missing values (if any)
if data.isnull().sum().sum() > 0:
    data = data.dropna()
    print("Handled missing values.")
else:
    print("No missing values found.")


# --- Step 3: Feature Selection ---
print("\n[Step 3: Feature Selection]")
# Input attributes used for prediction
X = data[['Hours', 'Attendance', 'PreviousMarks', 'Sleep']]
# Output variable to predict
y = data['Result']
print(f"Features (X) selected: {list(X.columns)}")
print(f"Target (y) selected: {y.name}")


# --- Step 4: Model Training ---
print("\n[Step 4: Model Training]")
# Split data: 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Data split into {len(X_train)} training samples and {len(X_test)} testing samples.")

# Train Logistic Regression Model
print("Training Logistic Regression Model...")
log_reg_model = LogisticRegression()
log_reg_model.fit(X_train, y_train)

# Train Decision Tree Model
print("Training Decision Tree Model...")
decision_tree_model = DecisionTreeClassifier(random_state=42)
decision_tree_model.fit(X_train, y_train)


# --- Step 5: Model Evaluation ---
print("\n[Step 5: Model Evaluation]")
# Predictions
log_reg_prediction = log_reg_model.predict(X_test)
dt_prediction = decision_tree_model.predict(X_test)

# Accuracy calculation
log_reg_accuracy = accuracy_score(y_test, log_reg_prediction)
dt_accuracy = accuracy_score(y_test, dt_prediction)

print(f"Logistic Regression Accuracy: {log_reg_accuracy * 100:.2f}%")
print(f"Decision Tree Accuracy:       {dt_accuracy * 100:.2f}%")


# --- Output Explanation & Comparison ---
print("\n[Output Explanation]")
print("The accuracy score indicates the percentage of correct predictions made by the model on test data.")
if log_reg_accuracy > dt_accuracy:
    print("-> Logistic Regression performed better on this dataset.")
elif dt_accuracy > log_reg_accuracy:
    print("-> Decision Tree performed better on this dataset.")
else:
    print("-> Both models performed equally well.")

print("\n[Testing with a New Sample]")
# Simulating a new student prediction
new_student = pd.DataFrame([{'Hours': 6, 'Attendance': 85, 'PreviousMarks': 70, 'Sleep': 7}])
pred = log_reg_model.predict(new_student)
pred_label = "Pass" if pred[0] == 1 else "Fail"
print(f"New Student Data: 6 Hours study, 85% Attendance, 70 Prev Marks, 7 Hours sleep")
print(f"Predicted Result (using Logistic Regression): {pred_label}")

# --- Step 6: Saving the Model for Web UI ---
print("\n[Step 6: Saving the Model]")
joblib.dump(log_reg_model, 'model.pkl')
print("Model saved as 'model.pkl' successfully!")
print("="*50)
