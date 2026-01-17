import pandas as pd
import numpy as np
import pickle

#sklearn preprocessing
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_val_score,GridSearchCV
from sklearn.preprocessing import StandardScaler,OneHotEncoder,LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier



df = pd.read_csv('loan_prediction.csv').drop(columns=['Loan_ID'])
df['Dependents'] = df['Dependents'].replace('3+', '3').astype(float)

X = df.drop(columns=['Loan_Status'])
y = df['Loan_Status']  

le = LabelEncoder() 
y = le.fit_transform(y)

numeric_features = [
    'ApplicantIncome',
    'CoapplicantIncome',
    'LoanAmount',
    'Loan_Amount_Term',
    'Credit_History',
    'Dependents', 
]

categorical_features = [
    'Gender',
    'Married',
    'Education',
    'Self_Employed',
    'Property_Area'
]

num_pipeline = Pipeline(steps=[
    ('imputer',SimpleImputer(strategy='median')),
    ('scaler',StandardScaler())
])

cat_pipeline = Pipeline(steps=[
    ('imputer',SimpleImputer(strategy='most_frequent')),
    ('encoder',OneHotEncoder(handle_unknown='ignore',drop='first'))
])

preprocessor = ColumnTransformer(transformers=[
    ('num',num_pipeline, numeric_features),
    ('cat',cat_pipeline, categorical_features)
])

model_pipe = Pipeline(steps=[
    ('preprocessor',preprocessor),
    ('classifier',XGBClassifier(
        n_estimators=100, 
        max_depth=4, 
        learning_rate=0.05, 
        subsample=0.8, 
        eval_metric='logloss',
        random_state=42
    ))
])

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42,stratify=y)

model_pipe.fit(X_train,y_train)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_scores = cross_val_score(
    model_pipe,
    X_train,
    y_train,
    cv=cv,
)

#print("Standard Deviation:", cv_scores.std())

param_grid = {
    'classifier__n_estimators': [100, 200],
    'classifier__max_depth': [None,3, 4, 5,10,20],
    'classifier__learning_rate': [0.05, 0.1],
    'classifier__subsample': [0.8, 1.0],
    'classifier__colsample_bytree': [0.8, 1.0]
}

grid_search = GridSearchCV(
    model_pipe, 
    param_grid, 
    cv=5, 
    scoring = 'roc_auc',
    n_jobs =-1
)

grid_search.fit(X_train,y_train) 

best_model = grid_search.best_estimator_ 


with open('loan_predict_xgboost.pkl','wb') as file:
    pickle.dump(best_model,file)



# with open('loan_predict_xgboost.pkl','rb') as file:
#     loaded_model = pickle.load(file)


# print(loaded_model.predict(X_test))