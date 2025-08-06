import pandas as pd
import sklearn.neighbors as ng

mydata=pd.read_csv("diabetes.csv")
print(mydata)

x=mydata[["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age"]]
y=mydata[["Outcome"]]



model= ng.KNeighborsClassifier(n_neighbors=3)
model.fit(x, y)




result=model.predict([(7, 100, 0, 0, 0, 30, 0.484, 32)])
if result[0] == 1:
    print("Diabetes Detected")
else:
    print("No Diabetes Detected")