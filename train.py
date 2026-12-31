import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
df = pd.read_csv(r"C:\Users\Admin\Desktop\GCP_CICD\MLOPS\data.csv")
x = df[['hours']]
y = df[['marks']]
model = LinearRegression()
model.fit(x,y)
joblib.dump(model, 'model.pkl') #save model
print("Model Trained")