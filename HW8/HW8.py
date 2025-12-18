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
