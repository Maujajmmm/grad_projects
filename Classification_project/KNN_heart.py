from sklearn import datasets
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn import metrics
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt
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

param_grid = {
    'n_neighbors': [20, 24, 27, 30, 34],
}

#clf = KNeighborsClassifier()
#CV_rfc = GridSearchCV(estimator=clf, param_grid=param_grid, cv= 3)
#CV_rfc.fit(X_train, y_train)
#print(CV_rfc.best_params_)
#clf.fit(X_train,y_train)


clf = KNeighborsClassifier(n_neighbors=39)
clf.fit(X_train,y_train)
y_pred = clf.predict(X_val)
print(metrics.accuracy_score(y_val, y_pred))
x = []
y = []
for i in range(5):
      clf = KNeighborsClassifier(n_neighbors=3**i)
      clf.fit(X_train, y_train)
      y_pred = clf.predict(X_test)
      x.append(3**i)
      y.append(metrics.accuracy_score(y_test, y_pred))

plt.scatter(x,y)
plt.xticks([1,3,9,27,81])
plt.ylabel('Accuracy')
plt.xlabel('k')
plt.title('Accuracy of KNN')
plt.savefig('KNNkcoarse')
plt.show()
plt.clf()
x=[]
y=[]
for i in range(16):
      clf = KNeighborsClassifier(n_neighbors=35+i)
      clf.fit(X_train, y_train)
      y_pred = clf.predict(X_test)
      x.append(35+i)
      y.append(metrics.accuracy_score(y_test, y_pred))

plt.scatter(x,y)

plt.ylabel('Accuracy')
plt.xlabel('k')
plt.title('Accuracy of KNN')
plt.savefig('KNNkfine')
plt.show()