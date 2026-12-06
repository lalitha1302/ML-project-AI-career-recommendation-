import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import joblib

# Load dataset
df = pd.read_csv("career_dataset.csv")

# Features
X = df[['Programming', 'Communication', 'Math', 'Creativity']]

# Target
y = df['Career']

# Train model
model = DecisionTreeClassifier()
model.fit(X, y)

# Save model
joblib.dump(model, 'model.pkl')

print("Model trained successfully!")