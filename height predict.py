import joblib
knn_model = joblib.load("knn_model.pkl")
p=int(input("Enter height: "))
print(knn_model.predict([[p]]))