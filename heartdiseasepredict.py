import joblib
model = joblib.load("heartdisease_model.pkl")
result=model.predict([[51,0,2,140,308,0,0,142,0,1.5,2,1,2]])
if result[0] == 1:
    print("heart disease Detected")
else:
    print("No heart disease Detected")