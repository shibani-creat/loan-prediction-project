# Student Performance Prediction Using Machine Learning

This project is a complete end-to-end Machine Learning pipeline designed for a 1-month internship submission. It predicts whether a student will "Pass" or "Fail" based on 4 key features: Study Hours, Attendance, Previous Marks, and Sleep Hours.

## Project Structure
- `data.csv`: A sample dataset containing student records (Features + Result).
- `main.py`: The complete ML code encompassing data loading, preprocessing, model training, and evaluation.
- `README.md`: Project documentation and explanations.

## Step-by-Step Explanation

### 1. Data Collection/Loading
We use `pandas.read_csv()` to load the synthetic dataset from `data.csv`. `pandas` structures the data into a DataFrame, which is simple to read, analyze, and manipulate.

### 2. Data Preprocessing
Machine learning algorithms mathematically process numerical data. In our dataset, the `Result` target column contains text ('Pass' or 'Fail'). We map these categorical values into numbers:
- 'Pass' -> `1`
- 'Fail' -> `0`
We also have checks in place for missing or null values to ensure the model receives pure data.

### 3. Feature Selection
The dataset is split into two components:
- **Features (X)**: Our input parameters (`Hours`, `Attendance`, `PreviousMarks`, `Sleep`). These are what the model uses to base its judgments on.
- **Target (y)**: The outcome we want to predict (`Result`).

### 4. Model Training
Using `scikit-learn`, we divide the dataset into two disjoint subsets using `train_test_split`:
- **Training Set (80%)**: Used to train the algorithm to recognize patterns.
- **Testing Set (20%)**: Kept hidden from the training phase to test the model's accuracy on unfamiliar, unseen data later.

Two algorithms are trained for comparison:
1. **Logistic Regression**: A baseline mathematical classification algorithm that estimates the probability of binary outcomes.
2. **Decision Tree**: A flowchart-like algorithm that splits data into branches based on feature conditions (e.g., if Hours > 5) to make predictions.

### 5. Model Evaluation & Output Explanation
After training, we make predictions on the 20% testing set using `model.predict(X_test)` and compare the predictions against the actual given labels (`y_test`).
- **Accuracy Score**: Evaluating how exactly the model's predictions line up with truth. It is the percentage correct of the observations.
- The console will output the accuracy scores for both Logistic Regression and the Decision Tree to see which one has captured the dataset's rules better.

---

## Output Comparison Between Models

When you run the project, the console will output:
- First 5 rows of the dataset to verify it loaded correctly.
- Step-by-step model training confirmations.
- Accuracy scores represented as percentages.

**Model Comparison Breakdown:**
- **Logistic Regression** is great for linear relationships (e.g., higher marks always equal better chances to pass). It is clean, avoids overfitting on simple datasets like this one, and is very fast.
- **Decision Trees** analyze complex non-linear combinations (e.g., student studies a lot but sleeps very little). They might sometimes "overfit" (memorize) a small dataset directly causing them to seem uncharacteristically accurate, but they are extremely visually interpretable.

---

## Suggestions for Future Improvement (Enhancements)
1. **Data Visualization**: Integrate `matplotlib` or `seaborn` graphs to plot correlations (e.g., how Attendance relates to Passing Rates).
2. **Model Saving**: Use the `pickle` library to save the trained model to a `.pkl` file so it doesn't have to be retrained on every execution.
3. **Web Application Interface**: Use **Flask** to build a graphical user interface (GUI) where users can input student data on a website to get real-time pass/fail predictions.
4. **Deep Learning**: For a much larger real-world dataset, integrate advanced neural networks using `TensorFlow`.
