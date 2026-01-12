from sklearn import datasets 
from sklearn.neighbors import KNeighborsClassifier

iris = datasets.load_iris() # laoding Iris flower species datasets 

# Printing discription , datasets and features 
print(iris)
print(iris.DESCR)
features = iris.data
labels = iris.target
print(features[0] , labels[0])

# Traning and Classifier 
clf = KNeighborsClassifier()
clf.fit(features , labels)

# Giving the Trained model a new data and ask to predict what Iris species it can be .
predict_it = clf.predict([[1 , 1, 1, 1 ]])
print(predict_it)



 