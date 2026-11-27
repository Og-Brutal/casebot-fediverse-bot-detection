"""Exploratory tuning on a DIFFERENT CV seed (7) than final evaluation (42)."""
import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd, warnings, optuna; warnings.filterwarnings('ignore'); optuna.logging.set_verbosity(optuna.logging.WARNING)
from common.data import *; from proposed.features import *
from sklearn.model_selection import StratifiedKFold, cross_val_score
import lightgbm as lgb
m,n,p=load(mmap=False); y=m.bot.values
B=behavioural(m); D=embedding_descriptors(n,p); L,_=language_codes(m)
views={'meta':m[META].astype(np.float32),'meta+B':pd.concat([m[META],B],axis=1),'meta+B+D+L':pd.concat([m[META],B,D,L],axis=1)}
cv=StratifiedKFold(5,shuffle=True,random_state=7)
for vn,X in views.items():
    def obj(t):
        prm=dict(n_estimators=t.suggest_int('n',200,1500,step=100),learning_rate=t.suggest_float('lr',0.01,0.1,log=True),
                 num_leaves=t.suggest_int('nl',8,64),min_child_samples=t.suggest_int('mcs',5,50),subsample=t.suggest_float('ss',0.5,1.0),subsample_freq=1,
                 colsample_bytree=t.suggest_float('cs',0.3,1.0),reg_lambda=t.suggest_float('l2',1e-3,10,log=True),verbose=-1,random_state=0,n_jobs=12)
        return cross_val_score(lgb.LGBMClassifier(**prm),X,y,cv=cv,scoring='accuracy').mean()
    s=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=0)); s.optimize(obj,n_trials=40)
    print(vn,'best acc %.4f'%s.best_value,s.best_params,flush=True)
