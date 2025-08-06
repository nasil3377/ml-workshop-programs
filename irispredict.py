import joblib
model = joblib.load("iris_model.pkl")
print(model.predict([[4.6,3.4,1.4,0.3]]))