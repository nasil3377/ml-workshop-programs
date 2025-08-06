klearn.linear_model as lm
from sklearn.preprocessing import LabelEncoder
import matplotliimport pandas as pd
import sb.pyplot as mt

mydata=pd.read_csv("weight_prediction_dataset.csv")
print(mydata)

x=mydata[["height","age","bmi","muscle_mass","body_fat"]]
y=mydata[["weight"]]


model = lm.LinearRegression()
model.fit(x, y)
print(model.predict([[180, 19, 22.5, 60, 18]]))


