import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Create sample dataset
np.random.seed(42)
data = {
    'size_sqft': np.random.randint(800, 5000, 100),
    'bedrooms': np.random.randint(1, 6, 100),
    'age_years': np.random.randint(1, 50, 100),
}
df = pd.DataFrame(data)
df['price_rm'] = (df['size_sqft'] * 300) + (df['bedrooms'] * 10000) - (df['age_years'] * 500) + np.random.randint(-10000, 10000, 100)

# Split data
X = df[['size_sqft', 'bedrooms', 'age_years']]
y = df['price_rm']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print(f"R2 Score: {r2_score(y_test, y_pred):.2f}")
print(f"MSE: {mean_squared_error(y_test, y_pred):.2f}")

# Plot
plt.scatter(y_test, y_pred, color='blue', alpha=0.5)
plt.xlabel("Actual Price (RM)")
plt.ylabel("Predicted Price (RM)")
plt.title("Actual vs Predicted House Prices")
plt.tight_layout()
plt.savefig("prediction_plot.png")
plt.show()
print("Done! Plot saved.")