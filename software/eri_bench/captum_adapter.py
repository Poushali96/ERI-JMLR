"""Optional CPU Captum integration. Model must be deterministic and in eval mode."""
import numpy as np

class CaptumAdapter:
    """Signed attributions to an explicit output column of a torch module.
    Input is a flat feature vector reshaped to input_shape (without batch).
    Cost counts forward input rows, not FLOPs or backward operations.
    CPU only; serial use. Baseline and noise configuration are fixed per adapter.
    """
    def __init__(self,model,*,method="integrated_gradients",baseline=None,
                 input_shape=None,n_steps=32,n_samples=16,stdev=.1):
        if method not in ("saliency","input_x_gradient","integrated_gradients","smoothgrad","gradient_shap"):
            raise ValueError("Unknown Captum method")
        if int(n_steps)!=n_steps or n_steps<2 or int(n_samples)!=n_samples or n_samples<1 or not np.isfinite(stdev) or stdev<0:
            raise ValueError("Invalid attribution budget")
        self.model=model
        self.method=method
        self.baseline=None if baseline is None else np.asarray(baseline,float).copy()
        self.input_shape=None if input_shape is None else tuple(input_shape)
        self.n_steps=int(n_steps); self.n_samples=int(n_samples); self.stdev=float(stdev)

    def explain(self,x,*,target,seed):
        import torch
        from captum.attr import Saliency, InputXGradient, IntegratedGradients, NoiseTunnel, GradientShap
        x=np.asarray(x,float)
        if x.ndim!=1 or not np.isfinite(x).all() or int(target)!=target or target<0:
            raise ValueError("Invalid feature vector or target")
        if any(m.training for m in self.model.modules()):
            raise ValueError("Model must be in eval mode")
        params=list(self.model.parameters())+list(self.model.buffers())
        if any(p.device.type!="cpu" for p in params):
            raise ValueError("CPU model required")
        dtype=next((p.dtype for p in params if p.is_floating_point()),torch.float32)
        shape=self.input_shape or x.shape
        z=torch.tensor(x.reshape((1,)+shape),dtype=dtype)
        base=np.zeros_like(x) if self.baseline is None else self.baseline
        if base.shape!=x.shape or not np.isfinite(base).all():
            raise ValueError("Baseline must match flattened input")
        b=torch.tensor(base.reshape((1,)+shape),dtype=dtype)
        cost=0
        def forward(v):
            nonlocal cost
            cost+=len(v)
            y=self.model(v)
            if y.ndim!=2 or len(y)!=len(v) or target>=y.shape[1]:
                raise ValueError("Model must return (batch, classes)")
            return y
        rng=np.random.get_state()
        try:
            np.random.seed(int(seed))
            with torch.random.fork_rng(devices=[]), torch.enable_grad():
                torch.random.default_generator.manual_seed(int(seed))
                if self.method=="saliency":
                    g=Saliency(forward).attribute(z,target=int(target),abs=False)
                elif self.method=="input_x_gradient":
                    g=InputXGradient(forward).attribute(z,target=int(target))
                elif self.method=="integrated_gradients":
                    g=IntegratedGradients(forward).attribute(z,baselines=b,target=int(target),n_steps=self.n_steps)
                elif self.method=="smoothgrad":
                    g=NoiseTunnel(Saliency(forward)).attribute(z,target=int(target),abs=False,nt_type="smoothgrad",nt_samples=self.n_samples,stdevs=self.stdev)
                else:
                    g=GradientShap(forward).attribute(z,baselines=b,target=int(target),n_samples=self.n_samples,stdevs=self.stdev)
        finally:
            np.random.set_state(rng)
        a=g.detach().cpu().numpy().reshape(-1).astype(float)
        if a.shape!=x.shape or not np.isfinite(a).all():
            raise ValueError("Invalid Captum map")
        return a,cost
