import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score
from joblib import dump

# load data
df = pd.read_csv("weather.csv")

# cleaning
df.dropna(subset=['Wind_Speed_kmh','Visibility_km','Pressure_millibars'], inplace=True)
df.drop_duplicates(inplace=True)

# feature target
X = df[['Temperature_c','Humidity','Wind_Speed_kmh','Wind_Bearing_degrees','Visibility_km','Pressure_millibars','Rain']]
y = df["Description"]

# split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

# preprocessing
numeric_columns = X.columns

preprocessing = ColumnTransformer([
    ("scaler", StandardScaler(), numeric_columns)
])

# pipeline
model = Pipeline([
    ("preprocessing", preprocessing),
    ("model", DecisionTreeClassifier())
])

# train
model.fit(X_train, y_train)

# evaluate
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

# save
dump(model, "model_dt.pkl")

print("Model saved.")