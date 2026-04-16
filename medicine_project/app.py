from flask import Flask, render_template, request
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

app = Flask(__name__)

# Load dataset
data = pd.read_csv("medicine_data.csv")

# Encode categorical columns
le_disease = LabelEncoder()
le_medicine = LabelEncoder()
le_last = LabelEncoder()
le_reminder = LabelEncoder()

data['Disease'] = le_disease.fit_transform(data['Disease'])
data['Medicine'] = le_medicine.fit_transform(data['Medicine'])
data['Last_Taken'] = le_last.fit_transform(data['Last_Taken'])
data['Reminder'] = le_reminder.fit_transform(data['Reminder'])

# Split data
X = data.drop('Reminder', axis=1)
y = data['Reminder']

# Train model
model = DecisionTreeClassifier()
model.fit(X, y)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    age = int(request.form['age'])
    disease = int(request.form['disease'])
    medicine = int(request.form['medicine'])
    dosage = int(request.form['dosage'])
    frequency = int(request.form['frequency'])
    last_taken = int(request.form['last_taken'])

    prediction = model.predict([[age, disease, medicine, dosage, frequency, last_taken]])

    result = le_reminder.inverse_transform(prediction)[0]

    return render_template('index.html', result=result)

if __name__ == "__main__":
    app.run(debug=True)