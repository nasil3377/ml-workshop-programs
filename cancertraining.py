import pandas as pd
import sklearn.neighbors as ng
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import joblib
import math

mydata=pd.read_csv("cancer.csv")

x=mydata[["id","radius_mean","texture_mean","perimeter_mean","area_mean"]]
y=mydata[["diagnosis"]]
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)


model= ng.KNeighborsClassifier(n_neighbors=10)
model.fit(x_train, y_train)

print("training has been completed")

joblib.dump(model, "cancer_model.pkl")
test_result=model.predict(x_test)

print("Accuracy:", accuracy_score(y_test, test_result)*100)


