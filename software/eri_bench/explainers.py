"""Official LIME adapter with explicit class, seed, and query budget."""
import numpy as np

class LimeAdapter:
    def __init__(self,training_data,predict_proba,*,num_samples=500):
        x=np.asarray(training_data,float)
        if x.ndim!=2 or min(x.shape)<1 or not np.isfinite(x).all():
            raise ValueError("Expected finite 2D training data")
        if int(num_samples)!=num_samples or num_samples<2:
            raise ValueError("num_samples must be an integer >=2")
        self.training_data=x.copy()
        self.predict_proba=predict_proba
        self.num_samples=int(num_samples)
    def explain(self,x,*,target,seed):
        from lime.lime_tabular import LimeTabularExplainer
        x=np.asarray(x,float)
        if x.shape!=(self.training_data.shape[1],) or not np.isfinite(x).all():
            raise ValueError("Invalid input shape or value")
        if int(target)!=target or target<0:
            raise ValueError("target must be a nonnegative class index")
        e=LimeTabularExplainer(self.training_data,mode="classification",
            discretize_continuous=False,feature_selection="none",
            sample_around_instance=True,random_state=int(seed))
        calls=0
        def predict(z):
            nonlocal calls
            calls+=len(z)
            p=np.asarray(self.predict_proba(z),float)
            if p.ndim!=2 or len(p)!=len(z) or target>=p.shape[1] or not np.isfinite(p).all() or np.any(p<0) or not np.allclose(p.sum(1),1):
                raise ValueError("predict_proba must return valid class probabilities")
            return p
        exp=e.explain_instance(x,predict,labels=(int(target),),
            num_features=len(x),num_samples=self.num_samples)
        g=np.zeros(len(x))
        for j,w in exp.local_exp[int(target)]:g[j]=w
        return g,calls

def collect_replicates(adapter,inputs,targets,*,replicates,seed):
    """Generate reproducible independent seed streams; retain query cost."""
    x=np.asarray(inputs,float); targets=np.asarray(targets)
    if x.ndim!=2 or len(x)==0 or targets.shape!=(len(x),) or int(replicates)!=replicates or replicates<1:
        raise ValueError("Invalid collection configuration")
    children=np.random.SeedSequence(seed).spawn(len(x)*int(replicates))
    maps=[]; costs=[]
    for i,v in enumerate(x):
        a=[];c=[]
        for j in range(int(replicates)):
            s=int(children[i*int(replicates)+j].generate_state(1)[0])
            g,n=adapter.explain(v,target=targets[i],seed=s)
            g=np.asarray(g,float)
            if g.shape!=v.shape or not np.isfinite(g).all() or int(n)!=n or n<0:
                raise ValueError("Adapter returned invalid map or cost")
            a.append(g);c.append(n)
        maps.append(a);costs.append(c)
    return np.asarray(maps),np.asarray(costs)

class KernelShapAdapter:
    """Official KernelExplainer, scalar probability target, explicit background.
    SHAP uses legacy NumPy global RNG; calls must not run concurrently with
    unrelated global-RNG users. The original RNG state is restored.
    Query count includes background initialization and model rows.
    """
    def __init__(self,background,predict_proba,*,nsamples=100):
        x=np.asarray(background,float)
        if x.ndim!=2 or min(x.shape)<1 or not np.isfinite(x).all():
            raise ValueError("Expected finite 2D background")
        if int(nsamples)!=nsamples or nsamples<2:
            raise ValueError("nsamples must be integer >=2")
        self.background=x.copy()
        self.predict_proba=predict_proba
        self.nsamples=int(nsamples)
    def explain(self,x,*,target,seed):
        import shap
        x=np.asarray(x,float)
        if x.shape!=(self.background.shape[1],) or not np.isfinite(x).all():
            raise ValueError("Invalid input shape or value")
        if int(target)!=target or target<0:
            raise ValueError("Invalid target")
        calls=0
        def predict(z):
            nonlocal calls
            calls+=len(z)
            p=np.asarray(self.predict_proba(z),float)
            if p.ndim!=2 or len(p)!=len(z) or target>=p.shape[1] or not np.isfinite(p).all() or np.any(p<0) or not np.allclose(p.sum(1),1):
                raise ValueError("Invalid class probabilities")
            return p[:,int(target)]
        state=np.random.get_state()
        try:
            np.random.seed(int(seed))
            e=shap.KernelExplainer(predict,self.background)
            g=np.asarray(e.shap_values(x,nsamples=self.nsamples,l1_reg=0,silent=True),float)
        finally:
            np.random.set_state(state)
        if g.shape!=x.shape or not np.isfinite(g).all():
            raise ValueError("Invalid SHAP attribution")
        return g,calls
