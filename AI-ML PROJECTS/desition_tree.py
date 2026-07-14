from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
iris=load_iris()
model=DecisionTreeClassifier()
model=model.fit(iris.data,iris.target)
prediction=model.predict([[5.1,3.5,1.4,0.2]])
flower=iris.target_names[prediction[0]]
print("the prediction is:",flower)