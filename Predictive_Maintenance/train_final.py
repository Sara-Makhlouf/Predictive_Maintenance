from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline as SkPipeline
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    average_precision_score, roc_auc_score, confusion_matrix, classification_report)

BASE = Path(__file__).resolve().parent
OUT = BASE / 'final_model_results'
OUT.mkdir(exist_ok=True)
TARGET = 'machine_failure'
FEATURES = ['type','air_temperature_k','process_temperature_k','rotational_speed_rpm','torque_nm','tool_wear_min']
NUMERIC = FEATURES[1:]
RANDOM_STATE = 42

# Always start from the cleaned, unbalanced source data.
df = pd.read_csv(BASE / 'cleaned_data.csv')
X = df[FEATURES].copy()
y = df[TARGET].astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)

preprocessor = ColumnTransformer([
    ('type', OneHotEncoder(handle_unknown='ignore'), ['type']),
    ('numeric', StandardScaler(), NUMERIC),
], remainder='drop')

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
models = {
    'Logistic Regression': (
        LogisticRegression(max_iter=3000, class_weight=None, random_state=RANDOM_STATE),
        {'classifier__C':[0.01,0.1,1,10,100], 'classifier__solver':['lbfgs']}
    ),
    'SVM': (
        CalibratedClassifierCV(LinearSVC(random_state=RANDOM_STATE, max_iter=5000), cv=2),
        {'classifier__estimator__C':[0.01,0.1,1,10]}
    ),
    'KNN': (
        KNeighborsClassifier(),
        {'classifier__n_neighbors':[3,5,7,11,15], 'classifier__weights':['uniform','distance'], 'classifier__p':[1,2]}
    ),
}

results=[]
trained={}
for name,(classifier,params) in models.items():
    print(f'\n===== TUNING {name} =====', flush=True)
    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('oversampler', RandomOverSampler(random_state=RANDOM_STATE)),
        ('classifier', classifier),
    ])
    search = RandomizedSearchCV(
        pipe, params, n_iter=2, scoring='average_precision', cv=cv,
        random_state=RANDOM_STATE, n_jobs=1, refit=True, verbose=1,
        error_score='raise'
    )
    search.fit(X_train,y_train)
    model=search.best_estimator_
    trained[name]=model
    pred=model.predict(X_test)
    prob=model.predict_proba(X_test)[:,1]
    row={
        'Model':name,
        'CV PR-AUC':search.best_score_,
        'Accuracy':accuracy_score(y_test,pred),
        'Precision':precision_score(y_test,pred,zero_division=0),
        'Recall':recall_score(y_test,pred,zero_division=0),
        'F1':f1_score(y_test,pred,zero_division=0),
        'PR-AUC':average_precision_score(y_test,prob),
        'ROC-AUC':roc_auc_score(y_test,prob),
        'Best Parameters':json.dumps(search.best_params_,default=str),
    }
    results.append(row)
    print(row,flush=True)
    print(classification_report(y_test,pred,zero_division=0),flush=True)

    cm=confusion_matrix(y_test,pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=['No Failure','Failure'],yticklabels=['No Failure','Failure'])
    plt.xlabel('Predicted');plt.ylabel('Actual');plt.title(f'{name} - Test Confusion Matrix');plt.tight_layout()
    plt.savefig(OUT/f"{name.lower().replace(' ','_')}_confusion_matrix.png",dpi=140);plt.close()

results_df=pd.DataFrame(results).sort_values('CV PR-AUC',ascending=False)
results_df.to_csv(OUT/'model_comparison.csv',index=False)
best_name=results_df.iloc[0]['Model']
best_model=trained[best_name]
joblib.dump(best_model,OUT/'final_model.joblib')

# Keep the untouched hold-out set available for reproducible audit.
test_out=X_test.copy();test_out[TARGET]=y_test.values
test_out.to_csv(OUT/'holdout_test.csv',index=False)
metadata={
    'model_name':best_name,
    'features':FEATURES,
    'target':TARGET,
    'default_threshold':0.5,
    'random_state':RANDOM_STATE,
    'test_size':0.20,
    'training_rows':int(len(X_train)),
    'test_rows':int(len(X_test)),
    'note':'Preprocessing and RandomOverSampler are fitted inside the imblearn Pipeline. Oversampling is applied only to training folds.'
}
(OUT/'model_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
print('\nFINAL MODEL:',best_name)
print(results_df.to_string(index=False))
print('Saved:',OUT/'final_model.joblib')
