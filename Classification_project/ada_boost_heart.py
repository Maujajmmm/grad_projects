from sklearn import datasets
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn import metrics
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score
import numpy as np
np.random.seed(42)

df = pd.read_csv('sampleheart.csv')

X=df[['BMI', 'Smoking', 'AlcoholDrinking',
      'Stroke', 'PhysicalHealth', 'MentalHealth', 'DiffWalking',
      'Sex', 'AgeCategory', 'Diabetic', 'PhysicalActivity',
      'GenHealth', 'SleepTime', 'Asthma', 'KidneyDisease',
      'SkinCancer', 'White', 'Black', 'Hispanic',
      'Other', 'Asian', 'American Indian/Alaskan Native']]  # Features
y=df['HeartDisease']

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
#
# param_grid = {
#     'n_estimators': [140, 150, 160],
#     'learning_rate': [0.07, 0.1, 0.2]
# }
# adaboost_classifier = AdaBoostClassifier(random_state=42)
# grid_search = GridSearchCV(adaboost_classifier, param_grid, cv=3, scoring='accuracy')
# grid_search.fit(X_train, y_train)
# best_params = grid_search.best_params_
# best_estimator = grid_search.best_estimator_
# print(best_params)

adaboost_classifier = AdaBoostClassifier(n_estimators=150, learning_rate=0.1, random_state=42)
# Train the AdaBoost classifier
adaboost_classifier.fit(X_train, y_train)

# Make predictions
y_pred = adaboost_classifier.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")