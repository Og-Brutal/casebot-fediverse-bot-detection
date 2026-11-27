"""Exploratory feature-block ablation (CV seeds 7,8,9 -- NOT the final evaluation seeds)."""
import sys; sys.path.insert(0,'.')
import numpy as np, warnings; warnings.filterwarnings('ignore')
from common.data import *; from common.metrics import evaluate
from proposed.model import CaseBot, default_learners
from sklearn.model_selection import StratifiedKFold
m,n,p=load(mmap=False); y=m.bot.values
off=dict(use_behavioural=0,use_descriptors=0,use_language=0,use_probes=0,use_pca=0)
cfgs={'+probes':{**off,'use_probes':1},'+pca':{**off,'use_pca':1},'all':{}}
for a in sys.argv[1:]: cfgs={k:v for k,v in cfgs.items() if k in sys.argv[1:]}
for name,c in cfgs.items():
  accs=[];aucs=[]
  for s in [7,8,9]:
    cv=StratifiedKFold(5,shuffle=True,random_state=s); pr=np.zeros((len(y),2))
    for tr,te in cv.split(m,y):
      mod=CaseBot(learners={'lgbm':default_learners(0)['lgbm']},stack=False,**c).fit((m.iloc[tr],n[tr],p[tr]),y[tr]); pr[te]=mod.predict_proba((m.iloc[te],n[te],p[te]))
    e=evaluate(y,pr); accs.append(e['accuracy']); aucs.append(e['roc_auc'])
  print(f'{name:10s} acc={np.mean(accs):.4f} auc={np.mean(aucs):.4f}',flush=True)
