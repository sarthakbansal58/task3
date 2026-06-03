# %%
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns 
from  sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
 

# %%
df=pd.read_csv("Housing.csv")
df.head()

# %%
df.isnull().sum() 
# it has no null values

# %%
df.info()

# %%
df["furnishingstatus"].value_counts()
# df["furnishingstatus"].unique()

# %%


# %%
# firstly we will plot the data to find the correlation between the features and the target variable "price".
sns.scatterplot(x=df["area"],y=df["price"], data=df)
plt.show()

# %%
categorical_cols = [
    'mainroad',
    'guestroom',
    'basement',
    'hotwaterheating',
    'airconditioning',
    'prefarea',
    'furnishingstatus'
]

df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)




# %%
# remove all the categorical columns and keep only the numerical columns for correlation analysis

df.head()

# %%
# now we will perform regressiom analysis
X=df.drop("price",axis=1)
y=df["price"]
# we use 20% of the data for testing and 80% for training the model

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(X_train,y_train)




# %%
y_pred=model.predict(X_test)


# %%
from sklearn.metrics import mean_squared_error, r2_score,mean_absolute_error
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
print("Mean Squared Error:", mse)
print("R-squared:", r2)
print("Mean Absolute Error:", mae)


# %%
plt.scatter(y_test,y_pred )
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Actual vs Predicted Values")
plt.show()


