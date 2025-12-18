import numpy as np
#-----------------------------------------
#          import dataset
#-----------------------------------------
import pandas as pd
from sklearn.datasets import fetch_california_housing

#-----------------------------------------
#           create (X) and (y)
#-----------------------------------------
data = fetch_california_housing()
X = data.data
y = data.target

print(f"X_shape:{X.shape}\ny_shape:{y.shape}")


#---------------------------------------------------------------
#  splitting the dataset into the training set and test set
#---------------------------------------------------------------
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=42)




#---------------------------------------------------------------
#    Standardization of training and testing data
#---------------------------------------------------------------
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)



