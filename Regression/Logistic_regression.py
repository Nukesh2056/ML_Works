# Train a logisticc regression classifier to predict wether a Iris flower is verginica or not 

from sklearn import datasets 
from sklearn.linear_model import LogisticRegression
import numpy as np
import matplotlib.pyplot as plt
iris = datasets.load_iris()
# print(iris.values())
# print(iris.keys())

print(list(iris.keys())) 
# ['data', 'target', 'frame', 'target_names', 'DESCR', 'feature_names', 'filename', 'data_module']
print(iris['data'].shape)
# print(iris['target'])
# print(iris['frame'])
# print(iris['target_names'])
# print(iris['DESCR'])
# print(iris['feature_names'])
# print(iris['filename'])
# print(iris['data_module'])


x = iris["data"][ : , 3:]
# y = (iris["target"] == 2 )
y = (iris["target"] == 2 ).astype(int)
print(x)
# print(iris["target"])  
print(y)


# Train the Model with the data 
classifier = LogisticRegression()
classifier.fit(x, y)


example_predict = classifier.predict([[1.6]])
print(f"{example_predict} is the result" )


# Usign matplotlib we are plotting the vizualization

X_new = np.linspace(0 ,3 , 1000 ).reshape(-1,1)
y_prob = classifier.predict_proba(X_new)
plt.plot(X_new ,y_prob[:,1], label="verginica" )
plt.show()



