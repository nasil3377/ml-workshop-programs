import pandas as pd
import sklearn.linear_model as lm
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as mt
mydata = pd.read_csv("big_salary_data.csv")
x = mydata[["education_qualification"]]
y = mydata[["salary"]]
print(mydata)


le= LabelEncoder()
mydata["new_education"] = le.fit_transform(mydata[["education_qualification"]])
x_new = mydata[["new_education"]]


model = lm.LinearRegression()
model.fit(x_new, y)
print(model.predict([[0]]))
