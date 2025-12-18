import numpy as np
#-----------------------------------------
#          import dataset
#-----------------------------------------
import pandas as pd
from sklearn.datasets import fetch_california_housing

data = fetch_california_housing()
df = pd.DataFrame(data.data, columns=data.feature_names)
print(data.target_names)
print(data.feature_names)



#-----------------------------------------
#           create (X) and (y)
#-----------------------------------------
X = data.data
y = data.target
print(f"shape of X: {X.shape}")


#---------------------------------------------------------------
#  splitting the dataset into the training set and test set
#---------------------------------------------------------------
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)



#---------------------------------------------------------------
#    Standardization of training and testing data
#---------------------------------------------------------------
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)



#------------------------------------------------------------------------
#    Training the simple Linear Regression model on the Training set
#------------------------------------------------------------------------
from sklearn.linear_model import LinearRegression
import numpy as np
regressor = LinearRegression()
regressor.fit(x_train_scaled, y_train)

#-----------------------------------------------
#        prediction the test and train set results
#-----------------------------------------------
test_pred_linreg = regressor.predict(x_test_scaled)
train_pred_linreg = regressor.predict(x_train_scaled)

#---------------------------------
#         check overfitting
#---------------------------------
from sklearn.metrics import r2_score
test_r2_linreg = r2_score(y_test, test_pred_linreg)
train_r2_linreg = r2_score(y_train, train_pred_linreg)

print(f"R² score of (train) LinearRegression: {train_r2_linreg:.3f}")
print(f"R² score of (test) LinearRegression: {test_r2_linreg:.3f}")

def check_overfit(train, test):
    diff = abs(train - test)
    if diff < 0.05:
        print(f"Difference between train and test R²: {diff:.3f}")
        print("This indicates low overfitting.")
    elif diff < 0.15:
        print(f"Difference between train and test R²: {diff:.3f}")
        print("This indicates moderate overfitting.")
    else:
        print(f"Difference between train and test R²: {diff:.3f}")
        print("This indicates high overfitting.")
check_overfit(train_r2_linreg, test_r2_linreg)

coefs_reg = regressor.coef_
idx = coefs_reg.argsort()
sorted_coefs = coefs_reg[idx]
sorted_features = [data.feature_names[x] for x in idx]

for i, value in enumerate(sorted_coefs):
    print(f"Coefficient of degree {sorted_features[i]}: {value:.3f}")




#----------------------------------------------------
#            ElasticNet
#----------------------------------------------------
from sklearn.linear_model import ElasticNet
elastic_model = ElasticNet(alpha=0.1, l1_ratio=0.5)  #Ridge (L2) , Lasso (L1)
elastic_model.fit(x_train_scaled, y_train)

#---------------------------------------------------
#             predictions
#---------------------------------------------------
train_pred_els = elastic_model.predict(x_train_scaled)
test_pred_els = elastic_model.predict(x_test_scaled)

#---------------------------------
#         check overfitting
#---------------------------------
from sklearn.metrics import r2_score
test_r2_els = r2_score(y_test, test_pred_els)
train_r2_els = r2_score(y_train, train_pred_els)

print(f"R² score of (train) ElasticNet: {train_r2_els:.3f}")
print(f"R² score of (test) Elasticnet: {test_r2_els:.3f}")

def check_overfit(train, test):
    diff = abs(train - test)
    if diff < 0.05:
        print(f"Difference between train and test R²: {diff:.3f}")
        print("This indicates low overfitting.")
    elif diff < 0.15:
        print(f"Difference between train and test R²: {diff:.3f}")
        print("This indicates moderate overfitting.")
    else:
        print(f"Difference between train and test R²: {diff:.3f}")
        print("This indicates high overfitting.")
check_overfit(train_r2_els, test_r2_els)

coefs_els = elastic_model.coef_
idx = coefs_els.argsort()
sorted_coefs = coefs_els[idx]
sorted_features = [data.feature_names[x] for x in idx]

for i, value in enumerate(sorted_coefs):
    print(f"Coefficient of degree {sorted_features[i]}: {value:.3f}")
