"""Exploratory comparison of final candidates (CV seeds 7,8,9 -- not final eval seeds)."""
import sys; sys.path.insert(0,'.')
import numpy as np, warnings; warnings.filterwarnings('ignore')
from common.data import *; from common.metrics import evaluate
from common.models import xgboost_base
from proposed.model import CaseBot, default_learners
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone
m,n,p=load(mmap=False); y=m.bot.values
off=dict(use_behavioural=0,use_descriptors=0,use_pca=0)
def lg(s): return default_learners(s)['lgbm']
def cbm(s): return default_learners(s)['catboost']
class Bag:
  def __init__(s,makers): s.makers=makers
  def fit(s,X,y): s.m=[mk().fit(X,y) for mk in s.makers]; s.classes_=s.m[0].classes_; return s
  def predict_proba(s,X): return np.mean([e.predict_proba(X) for e in s.m],0)
  def get_params(s,deep=False): return {'makers':s.makers}
  def set_params(s,**k): s.makers=k['makers']; return s
cands={
 'A meta+lang LGB':lambda: CaseBot(learners={'l':lg(0)},stack=False,use_language=1,use_probes=0,**off),
 'B +probes LGB':lambda: CaseBot(learners={'l':lg(0)},stack=False,use_language=1,use_probes=1,**off),
 'C B bag5':lambda: CaseBot(learners={'l':Bag([lambda s=s: lg(s) for s in range(5)])},stack=False,use_language=1,use_probes=1,**off),
 'E meta+lang Cat':lambda: CaseBot(learners={'c':cbm(0)},stack=False,use_language=1,use_probes=0,**off),
 'F +probes Cat':lambda: CaseBot(learners={'c':cbm(0)},stack=False,use_language=1,use_probes=1,**off),
 'G stack LGB@static+LGB+Cat':lambda: CaseBot(learners={'l@static':lg(0),'l':lg(1),'c':cbm(0)},stack=True,use_language=1,use_probes=1,**off),
 'D stack LGB+Cat +probes':lambda: CaseBot(learners={'l':lg(0),'c':cbm(0)},stack=True,use_language=1,use_probes=1,**off),
}
sel=sys.argv[1:] or [c.split()[0] for c in cands]
for name in [c for c in cands if c.split()[0] in sel]:
  accs=[];aucs=[];lls=[]
  for s in [7,8,9]:
    cv=StratifiedKFold(5,shuffle=True,random_state=s); pr=np.zeros((len(y),2))
    for tr,te in cv.split(m,y):
      mod=cands[name]().fit((m.iloc[tr],n[tr],p[tr]),y[tr]); pr[te]=mod.predict_proba((m.iloc[te],n[te],p[te]))
    e=evaluate(y,pr); accs.append(e['accuracy']); aucs.append(e['roc_auc']); lls.append(e['log_loss'])
  print(f'{name:26s} acc={np.mean(accs):.4f} auc={np.mean(aucs):.4f} ll={np.mean(lls):.4f} per-seed={np.round(accs,4)}',flush=True)
