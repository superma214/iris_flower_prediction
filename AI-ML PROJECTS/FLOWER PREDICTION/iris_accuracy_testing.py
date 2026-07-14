from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
iris=load_iris()
model=DecisionTreeClassifier()
a=iris.data
b=iris.target
x1,x2,y1,y2=train_test_split(a,b,test_size=0.2)
model=model.fit(x1,y1)
prediction=model.predict(x2)
accuracy=accuracy_score(y2,prediction)
print("Accuracy of the model is:",accuracy*100,"%")