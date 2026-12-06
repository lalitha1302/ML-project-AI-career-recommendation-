from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load('model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    programming = int(request.form['programming'])
    communication = int(request.form['communication'])
    math = int(request.form['math'])
    creativity = int(request.form['creativity'])

    result = model.predict([[programming,
                             communication,
                             math,
                             creativity]])

    return render_template(
        'index.html',
        prediction=result[0]
    )

if __name__ == "__main__":
    app.run(debug=True)