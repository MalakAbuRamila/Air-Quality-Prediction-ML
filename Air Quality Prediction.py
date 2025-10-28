"""
Improve models to get better results
Using the Random Forest algorithm to improve the MAE.
"""

from io import BytesIO
from zipfile import ZipFile
from urllib.request import urlopen

import numpy as np
import pandas as pd
import scipy.stats as st
import matplotlib.pyplot as plt

plt.style.use('bmh')
from dateutil import parser
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import Normalizer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import RepeatedKFold
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import TransformedTargetRegressor

# read data
file_url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00360/AirQualityUCI.zip'
resp = urlopen(file_url)
zipfile = ZipFile(BytesIO(resp.read()))
data = zipfile.open('AirQualityUCI.csv')
df = pd.read_csv(data, sep=';')

# print('Initial shape: ' + str(df.shape))
df[df['Date'].isnull()]
df.dropna(how='all', inplace=True)
# print('Result shape: ' + str(df.shape))

# check if the last 2 columns has values
[df['Unnamed: 15'].unique(), df['Unnamed: 16'].unique()]

# drop last 2 columns
df.drop(['Unnamed: 15', 'Unnamed: 16'], axis=1, inplace=True)

df['DateTime'] = (df['Date'] + ' ' + df['Time'].str.replace('.', ':')).map(parser.parse)
df['Date'] = df['Date'].map(parser.parse)
df['Hour'] = df['Time'].map(lambda x: int(x[0:2]))
df['C6H6(GT)'] = df['C6H6(GT)'].map(lambda x: float(x.replace(',', '.')))
df['CO(GT)'] = df['CO(GT)'].map(lambda x: float(x.replace(',', '.')))
df['T'] = df['T'].map(lambda x: float(x.replace(',', '.')))
df['RH'] = df['RH'].map(lambda x: float(x.replace(',', '.')))
df['AH'] = df['AH'].map(lambda x: float(x.replace(',', '.')))

df.describe(percentiles=[.1, .2, .3, .4, .5, .6, .7, .8, .9])

df.replace(-200, np.nan, inplace=True)

df[df['T'].isna()]

df.dropna(thresh=10, inplace=True)

df["CO(GT)"].fillna(value=np.mean(df["CO(GT)"]))

X = df.iloc[:, 2:15]
# X.info()
imputer = SimpleImputer(missing_values=np.nan, strategy='median')
imputer = imputer.fit(X)

X = imputer.transform(X)
df.iloc[:, 2:15] = X

df['Weekday'] = df['Date'].dt.dayofweek

colName = "Weekday"
st.pearsonr(df[colName], df['C6H6(GT)'])

df['Weekday_revo'] = abs(3 - df['Date'].dt.dayofweek)

df['Month'] = df['Date'].dt.month

# -----Build Models------
Y_df = df["C6H6(GT)"]
X_df = df.drop(labels=['C6H6(GT)', 'PT08.S2(NMHC)', 'Date', 'Time', 'DateTime'], inplace=False, axis=1)
X_df_c = X_df.copy()

# split the data
X_train, X_test, y_train, y_test = train_test_split(X_df, Y_df, random_state=42)

# ------Linear Regression-------
# define model
preprocessor = make_column_transformer(

    (Normalizer(), []),  # do nothing with the data transformation
    remainder="passthrough",
    verbose_feature_names_out=False,  # avoid prepending the preprocessor names
)

model = make_pipeline(
    preprocessor,
    TransformedTargetRegressor(
        regressor=LinearRegression()  # simple linear regression model, do nothing with the dependent variable
    ),
)

# define model evaluation method
cv = RepeatedKFold(n_splits=10, n_repeats=3, random_state=1)
# evaluate model
scores = cross_val_score(model, X_df, Y_df, scoring='neg_mean_absolute_error', cv=cv, n_jobs=-1)
# force scores to be positive
scores = np.absolute(scores)
print('Mean MAE: %.3f (%.3f)' % (np.mean(scores), np.std(scores)))

# improving the MAE by using the Random Forest algorithm.
# with the Linear Regression the MAE was 1.384 (0.050)
# with the Random Forest algorithm we get 0.766 (0.038) which is a lot better.
# -------Random Forest-------
# define model
preprocessor = make_column_transformer(
    (StandardScaler(), X_df.columns),  # normalize all features
    remainder="passthrough",
    verbose_feature_names_out=False,  # avoid prepending the preprocessor names
)

# optimized forest to make it faster but still give a lower MAE
model = make_pipeline(
    preprocessor,
    TransformedTargetRegressor(
        regressor=RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            max_features="sqrt",
            random_state=1,
            n_jobs=-1
        ),
        func=np.log1p,
        inverse_func=np.expm1
    )
)

# define model evaluation method
cv = RepeatedKFold(n_splits=10, n_repeats=3, random_state=1)

# evaluate model
scores = cross_val_score(model, X_df, Y_df, scoring='neg_mean_absolute_error', cv=cv, n_jobs=-1)
# force scores to be positive
scores = np.absolute(scores)
print('Mean MAE: %.3f (%.3f)' % (np.mean(scores), np.std(scores)))
