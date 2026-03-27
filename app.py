from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load the trained model. If it doesn't exist, we run main.py to generate it.
if not os.path.exists('model.pkl'):
    print("Model not found. Running main.py to train and save the model...")
    os.system('python main.py')

# Load the trained ML model
model = joblib.load('model.pkl')

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction_text = None
    prediction_class = None
    
    if request.method == 'POST':
        try:
            # Get values from the form
            hours = float(request.form.get('hours'))
            attendance = float(request.form.get('attendance'))
            previous_marks = float(request.form.get('previous_marks'))
            sleep = float(request.form.get('sleep'))
            
            # Predict
            features = pd.DataFrame([{'Hours': hours, 'Attendance': attendance, 'PreviousMarks': previous_marks, 'Sleep': sleep}])
            prediction = model.predict(features)
            
            if prediction[0] == 1:
                prediction_text = "PASS"
                prediction_class = "pass"
            else:
                prediction_text = "FAIL"
                prediction_class = "fail"
                
        except Exception as e:
            prediction_text = f"Error in input variables: {e}"
            prediction_class = "error"
            
    return render_template('index.html', prediction_text=prediction_text, prediction_class=prediction_class)

if __name__ == '__main__':
    print("Serving Student Performance UI. Go to http://127.0.0.1:5000")
    app.run(debug=True, port=5000)
