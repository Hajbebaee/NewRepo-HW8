#-----------------------------------------
#          import dataset
#-----------------------------------------
import pandas as pd

df = pd.read_csv('heart_cleveland_upload.csv')
print(df.columns)


#-----------------------------------------
#           create (X) and (y)
#-----------------------------------------
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values
print(f"x_shape: {X.shape}, y_shape: {y.shape}")




#---------------------------------------------------------------
#  splitting the dataset into the training set and test set
#---------------------------------------------------------------
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)



#------------------------------------------------------------------------
#    Training the RandomForestClassifier on the Training set
#------------------------------------------------------------------------
from sklearn.ensemble import RandomForestClassifier
model_random_forest = RandomForestClassifier(n_estimators=100,max_depth=4, criterion='gini', random_state=42)
model_random_forest.fit(x_train, y_train)

#-----------------------------------------------
#        prediction the test and train set results
#-----------------------------------------------
y_train_pre = model_random_forest.predict(x_train)
y_test_pre = model_random_forest.predict(x_test)

#--------------------------------------------------
#           accuracy score
#--------------------------------------------------
from sklearn.metrics import accuracy_score

train_acc = accuracy_score(y_train, y_train_pre)
test_acc = accuracy_score(y_test, y_test_pre)

print(f"Train Accuracy: {train_acc}")
print(f"Test Accuracy: {test_acc}")

feature_importances = pd.Series(model_random_forest.feature_importances_, index=df.columns[:-1])
feature_importances_sorted = feature_importances.sort_values(ascending=False)
print(feature_importances_sorted)
#----------------------------------------
#           plot
#----------------------------------------
import matplotlib.pyplot as plt
plt.figure(figsize=(10,5))
plt.bar(feature_importances_sorted.index, feature_importances_sorted.values)
plt.title("Feature Importance - Random Forest")
plt.xticks(rotation=45)
plt.ylabel("Importance")
plt.show()



#--------------------------------------------------------------------
#             RandomForestClassifier with top 5 feature importance
#--------------------------------------------------------------------
top_features = feature_importances_sorted [:5].index.tolist()
top_idx = [list(df.columns[:-1]).index(i) for i in top_features]
print(f"top_features: {top_features} and top_idx: {top_idx}")

x_top_5 = X[:, top_idx]

#---------------------------------------------------------------
#  splitting the dataset into the training set and test set
#---------------------------------------------------------------

x_train_2, x_test_2, y_train_2, y_test_2 = train_test_split(x_top_5, y, test_size=0.3, random_state=42)
model_random_forest_2 = RandomForestClassifier(n_estimators=100,max_depth=4, criterion='gini', random_state=42)
model_random_forest_2.fit(x_train_2, y_train_2)

#-----------------------------------------------
#        prediction the test and train set results
#-----------------------------------------------
y_train_pre_2 = model_random_forest_2.predict(x_train_2)
y_test_pre_2 = model_random_forest_2.predict(x_test_2)

#--------------------------------------------------
#           accuracy score
#--------------------------------------------------
from sklearn.metrics import accuracy_score

train_acc_2 = accuracy_score(y_train_2, y_train_pre_2)
test_acc_2 = accuracy_score(y_test_2, y_test_pre_2)

print(f"Train Accuracy: {train_acc_2}")
print(f"Test Accuracy: {test_acc_2}")



from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_test_pre)
TN, FP, FN, TP = cm.ravel()
print(f"TP: {TP}, \nTN: {TN}, \nFP: {FP}, \nFN: {FN}")

from sklearn.metrics import precision_score, recall_score, f1_score

precision = precision_score(y_test, y_test_pre)
recall = recall_score(y_test, y_test_pre)
f1 = f1_score(y_test, y_test_pre)

print(f"Precision: {precision}")
print(f"Recall: {recall}")
print(f"F1-Score: {f1}")




import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['healthy', 'sick'])
disp.plot(cmap=plt.cm.coolwarm, values_format='d')
plt.title("Confusion Matrix - Random Forest (Gini)")
plt.show()
