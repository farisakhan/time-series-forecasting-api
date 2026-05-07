import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
import joblib

# Create sample time series data
dates = pd.date_range('2020-01-01', periods=100, freq='W')
values = np.random.randn(100).cumsum() + 1000
df = pd.DataFrame({'value': values}, index=dates)

# Fit SARIMA model
model = SARIMAX(df['value'], order=(1,1,1), seasonal_order=(1,1,1,4))
result = model.fit(disp=False)

# Save the model
joblib.dump(result, 'best_model.pkl')
print('Sample SARIMA model saved as best_model.pkl')