import pathlib,sys,numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score,average_precision_score
from scipy.special import expit,xlogy
from threadpoolctl import threadpool_limits
from sklearn.linear_model import LogisticRegression
P=pathlib.Path(__file__).parent; B=P.parent
def unit(a):
 n=np.linalg.norm(a,axis=1,keepdims=True);return np.divide(a,n,out=np.zeros_like(a),where=n>0)
def dist(a,b):return np.linalg.norm(unit(a)-unit(b),axis=1)
def logit(m,x):
 if isinstance(m,LogisticRegression):return x@m.coef_[0]+m.intercept_[0]
 for w,b in zip(m.coefs_[:-1],m.intercepts_[:-1]):x=np.maximum(x@w+b,0)
 return (x@m.coefs_[-1]+m.intercepts_[-1]).ravel()
def grad(m,x):
 if isinstance(m,LogisticRegression):return np.broadcast_to(m.coef_[0],x.shape)
 h=x; masks=[]
 for w,b in zip(m.coefs_[:-1],m.intercepts_[:-1]):
  h=h@w+b;masks.append(h>0);h=np.maximum(h,0)
 g=np.broadcast_to(m.coefs_[-1].ravel(),h.shape)
 for w,mask in zip(m.coefs_[-2::-1],masks[::-1]):g=(g*mask)@w.T
 return g
def ig(m,x,ref):
 return np.concatenate([(v-ref)*sum(grad(m,ref+(v-ref)*a) for a in (np.arange(32)+.5)/32)/32 for v in np.array_split(x,max(1,int(np.ceil(len(x)/2048))))],axis=0) if len(x) else np.empty_like(x)
def evidence(m,x,ref):
 base=logit(m,x); a=[]
 for j in range(x.shape[1]):
  b=x.copy();b[:,j]=ref[j];a.append(base-logit(m,b))
 return np.column_stack(a)
def admit(p,q):
 mid=(p+q)/2
 def kl(a,b):return xlogy(a,a/b)+xlogy(1-a,(1-a)/(1-b))
 return ((p>=.5)==(q>=.5))&(abs(p-q)<=.15)&((kl(p,mid)+kl(q,mid))/2<=.03)
def load(name):
 if name=='CICV5G':
  d=pd.read_csv(B/'eri_next/dedup.csv',low_memory=False);F=['sinr','rsrp','velocity','heading']
 else:
  d=pd.read_csv(B/'nordicdat.csv',low_memory=False).sort_values('timestamp');d=d[(d.delay>0)&(d.delay<=2000)&(d.service_status!=-1)].copy();d['session']=np.r_[0,np.cumsum(np.diff(d.timestamp)>60)];d=d[d.session.isin(d.session.value_counts().loc[lambda x:x>=500].index)].copy();d['day']=pd.to_datetime(d.timestamp,unit='s',utc=True).dt.date.astype(str);F=['rsrq','rssi','rsrp','sinr','velocity_abs','acceleration_abs','velocity_long','acceleration_lat','acceleration_long','heading','elevation']
 return d.sort_values(['session','timestamp']),F
def scores(d,Z,m):
 p=np.clip(expit(logit(m,Z)),1e-12,1-1e-12);g=ig(m,Z,np.zeros(Z.shape[1]));s=d.session.to_numpy();t=d.timestamp.to_numpy();delay=d.delay.to_numpy();cell=d.serving_cell_id.to_numpy();n=len(d)
 i=np.arange(5,n);valid=(s[i]==s[i-5]);valid &= np.logical_and.reduce([(t[i-j]-t[i-j-1]>=0)&(t[i-j]-t[i-j-1]<=5) for j in range(5)]);i=i[valid];out=pd.DataFrame(dict(session=s[i],timestamp=t[i],cell=(cell[i]!=cell[i-1])&pd.notna(cell[i])&pd.notna(cell[i-1]),cell_observed=pd.notna(cell[i])&pd.notna(cell[i-1]),delay=(delay[i-1]<=100)&(delay[i]>100)))
 for w in [1,5]:
  j=i[:,None]-np.arange(1,w+1);refg=g[j].mean(axis=1);refx=Z[j].mean(axis=1);refp=p[j].mean(axis=1)
  out[f'eri{w}']=dist(g[i],refg);out[f'raw{w}']=np.linalg.norm(g[i]-refg,axis=1);out[f'input{w}']=np.linalg.norm(Z[i]-refx,axis=1);out[f'pred{w}']=abs(p[i]-refp);r=np.linalg.norm(g[i],axis=1);q=np.linalg.norm(refg,axis=1);out[f'mag{w}']=np.divide(abs(r-q),r+q,out=np.zeros_like(r),where=r+q>0);out[f'ok{w}']=admit(p[i],refp)&(r>1e-12)&(q>1e-12)
 return out
def run(name):
 d,F=load(name);days=sorted(d.day.unique());print(name,days,flush=True)
 for ix in range(2,len(days)):
  day=days[ix];dest=P/f'{name}_{day}.csv';
  if dest.exists():continue
  tr=d[d.day<days[ix-1]];ca=d[d.day==days[ix-1]];te=d[d.day==day];med=tr[F].median();sc=StandardScaler().fit(tr[F].fillna(med));X=sc.transform(tr[F].fillna(med));y=(tr.delay.to_numpy()>100).astype(int);rng=np.random.default_rng(2027+ix-2);j=rng.choice(len(X),min(20000,len(X)),replace=False);m=MLPClassifier(hidden_layer_sizes=(128,64),random_state=2027,batch_size=256,learning_rate_init=.001)
  for _ in range(16):m.partial_fit(X[j],y[j],classes=[0,1])
  a=scores(ca,sc.transform(ca[F].fillna(med)),m);b=scores(te,sc.transform(te[F].fillna(med)),m);rows=[]
  for event in ['cell','delay']:
   for mask in ['all','common']:
    ac=np.ones(len(a),bool);bc=np.ones(len(b),bool)
    if event=='cell':ac &= a.cell_observed;bc &= b.cell_observed
    total=int(b.loc[bc,event].sum());den=int(bc.sum())
    if mask=='common':ac &= a.ok1&a.ok5;bc &= b.ok1&b.ok5
    yy=b.loc[bc,event].to_numpy(bool)
    for w in [1,5]:
     for metric in ['eri','raw','input','pred','mag']:
      col=f'{metric}{w}';cal=a.loc[ac&~a[event],col].to_numpy();z=b.loc[bc,col].to_numpy();th=np.quantile(cal,.95) if len(cal) else np.nan;al=z>th;pos=yy.sum();neg=(~yy).sum();rows.append(dict(dataset=name,day=day,calibration_day=days[ix-1],event=event,mask=mask,window=w,metric=metric,n=len(yy),events=pos,total_events=total,total_n=den,coverage=len(yy)/den if den else np.nan,event_coverage=pos/total if total else np.nan,auc=roc_auc_score(yy,z) if pos and neg else np.nan,ap=average_precision_score(yy,z) if pos and neg else np.nan,recall=(al&yy).sum()/pos if pos else np.nan,fpr=(al&~yy).sum()/neg if neg else np.nan,recall_all=(al&yy).sum()/total if total else np.nan,threshold=th))
  pd.DataFrame(rows).to_csv(dest,index=False);print(name,day,len(b),'done',flush=True)
with threadpool_limits(limits=1):
 for name in sys.argv[1:] or ['NordicDat','CICV5G']:run(name)
