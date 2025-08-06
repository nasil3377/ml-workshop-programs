import pandas as pd
import sklearn.linear_model as lm
import matplotlib.pyplot as mt
mydata=pd.read_csv("study.csv")
x=mydata[["studyhour"]]
y=mydata[["score"]]
mt.scatter(x,y)
mt.xlabel("Studyhour")
mt.ylabel("Score")
mt.title("Study Hours vs Score")
mt.show()
model=lm.LinearRegression()
model.fit(x,y)
print(model.predict([[7]]))