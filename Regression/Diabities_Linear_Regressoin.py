import matplotlib.pyplot as mpl
import numpy as np
from sklearn import datasets , linear_model
from sklearn.metrics import mean_squared_error

diabities = datasets.load_diabetes()
# (['data', 'target', 'frame', 'DESCR', 'feature_names', 'data_filename', 'target_filename', 'data_module'])

# print(diabities.DESCR)
diabities_x = diabities.data
# print(diabities_x)

diabities_x_train = diabities_x[:-30]
diabities_x_test = diabities_x[-30 : ]

diabities_y_train = diabities.target[:-30]
diabities_y_test = diabities.target[-30:]

model = linear_model.LinearRegression()

model.fit(diabities_x_train , diabities_y_train)
diabities_y_predict = model.predict(diabities_x_test)

print("Mean Squared error is :", mean_squared_error(diabities_y_test , diabities_y_predict))

# mpl.scatter(diabities_x_test , diabities_y_test)
# mpl.plot(diabities_x_test , diabities_y_predict)
# mpl.show()


# Mean Squared error is : 3035.060115291269


