#getting input from user to predict the flower name
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
model=DecisionTreeClassifier()
iris=load_iris()
a=iris.data
b=iris.target
model=model.fit(a,b)
print("enter spectal lenght to find flower name")
sl=float(input("input the spectal lenght:"))
sw=float(input("input the spectal width:"))
pl=float(input("input the petal lenght:"))
pw=float(input("input the petal width:"))
predict=model.predict([[sl,sw,pl,pw]])
confidence=model.predict_proba([[sl,sw,pl,pw]])
print("the confidence of predicted flower is",confidence)
flower_name=iris.target_names[predict[0]]
print("the predicted flower is:",flower_name)
