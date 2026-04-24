from sklearn import datasets
import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics
import matplotlib.pyplot as plt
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

param_grid = {
    'max_samples': [230, 240, 250, 260, 270, 280, 290],
    'max_features': [8, 9, 10],
}

#rlf=RandomForestClassifier(random_state=42)
#CV_rfc = GridSearchCV(estimator=rlf, param_grid=param_grid, cv= 3)
#CV_rfc.fit(X_train, y_train)
#print(CV_rfc.best_params_)
#rlf.fit(X_train,y_train)
clf=RandomForestClassifier(max_samples=250, max_features=5, random_state=42)
clf.fit(X_train, y_train)
y_pred=clf.predict(X_val)
print("Accuracy:",metrics.accuracy_score(y_val, y_pred))
importance = clf.feature_importances_
dict = {}
for i in range(22):
      dict[i] = {X.columns.values.tolist()[i]:importance[i]}
print(dict)
importance = np.sort(importance)
print(importance)
y_pred=clf.predict(X_test)


print("Accuracy:",metrics.accuracy_score(y_test, y_pred))
plt.bar(['Age','BMI','Genetics','Physical Health', 'SleepTime'],[0.213,0.155,0.124,0.0789,.0689])
plt.ylabel('Importance')

plt.title('Random Forest Top 5 Important Features')
plt.savefig('RFHeartBargraph')
plt.show()