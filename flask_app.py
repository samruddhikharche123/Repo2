from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

with open("trained_model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("form.html")

    elif request.method == "POST":
        age = int(request.form["age"])
        salary = int(request.form["salary"])
        gender = int(request.form["gender"])
        purchases = int(request.form["purchases"])

        prediction = model.predict([[age, salary, gender, purchases]])

        result = "Will Purchase" if prediction[0] == 1 else "Will Not Purchase"

        return render_template("result.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)