from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
iris=load_iris()
model=DecisionTreeClassifier()
model=model.fit(iris.data,iris.target)
try:
    sl=float(input("input the spectal lenght:"))
    sw=float(input("input the spectal width:"))
    pl=float(input("input the petal lenght:"))
    pw=float(input("input the petal width:"))
    prediction=model.predict([[sl,sw,pl,pw]])
    names=iris.target_names[prediction[0]]
    print("Predicted flower:", names)
except ValueError:
    print("Please enter valid numbers for all inputs.")
else:
    print("program completed successfully")