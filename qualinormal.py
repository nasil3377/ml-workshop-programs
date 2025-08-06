import pandas as pd
import sklearn.linear_model as lm
import matplotlib.pyplot as mt
mydata = pd.read_csv("quali.csv")
x = mydata[["qualification"]]
y = mydata[["salary"]]
mt.scatter(x, y)
mt.xlabel("qualification")
mt.ylabel("salary")
mt.title("Qualification vs Salary")
mt.show()
model = lm.LinearRegression()
model.fit(x, y)
print(model.predict([[0]]))