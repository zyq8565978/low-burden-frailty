"""Seven questionnaire indicators with held-reference measurement parameters only."""
import hashlib
import numpy as np
from scipy.special import logsumexp,expit,softmax
from scipy.stats import chi2
from scipy.optimize import minimize
from numpy.polynomial.hermite import hermgauss
from missing_types import KIND
COLS=['asinmiss','extreme','logresvar','mdistance','gnorm','lz','u3']
def patterns(x):
    obs=np.isfinite(x)
    for m in np.unique(obs,axis=0):
        if m.any():yield m,np.flatnonzero((obs==m).all(axis=1))
def fit_normal(x):
    """Unrestricted Gaussian observed-data EM; separate one-factor Gaussian FIML."""
    n,j=x.shape;mu=np.nanmean(x,0);im=np.where(np.isfinite(x),x,mu);cov=np.cov(im,rowvar=False)+np.eye(j)*.01
    sets=list(patterns(x));reg=np.eye(j)*1e-8
    for it in range(160):
        s=np.zeros(j);ss=np.zeros((j,j))
        for m,ix in sets:
            u=~m;o=x[ix][:,m];z=np.tile(mu,(len(ix),1));z[:,m]=o
            if u.any():
                beta=np.linalg.solve(cov[np.ix_(m,m)],cov[np.ix_(m,u)])
                z[:,u]=mu[u]+(o-mu[m])@beta
                ss[np.ix_(u,u)]+=len(ix)*(cov[np.ix_(u,u)]-cov[np.ix_(u,m)]@beta)
            s+=z.sum(0);ss+=z.T@z
        mu2=s/n;cv2=ss/n-np.outer(mu2,mu2)+reg;change=max(np.max(abs(cv2-cov)),np.max(abs(mu2-mu)));cov,mu=cv2,mu2
        if change<1e-6:break
    em_ok=change<1e-5 and np.linalg.eigvalsh(cov).min()>0
    eig,vec=np.linalg.eigh(cov);load=vec[:,-1]*np.sqrt(max(eig[-1]-np.mean(eig[:-1]),.05));noise=np.maximum(np.diag(cov)-load**2,1e-5)
    fmu=mu.copy();obs=np.isfinite(x)
    for fi in range(380):
        ez=np.zeros(n);e2=np.ones(n)
        for m,ix in sets:
            var=1/(1+(load[m]**2/noise[m]).sum());e=var*((x[ix][:,m]-fmu[m])@(load[m]/noise[m]));ez[ix]=e;e2[ix]=var+e*e
        old=np.r_[fmu,load,noise]
        for k in range(j):
            use=obs[:,k];ex=ez[use];eex=e2[use];v=x[use,k];nv=len(v)
            aa,bb=np.linalg.solve([[nv,ex.sum()],[ex.sum(),eex.sum()]],[v.sum(),ex@v]);fmu[k]=aa;load[k]=bb
            noise[k]=max(1e-7,((v-aa)@(v-aa)-2*bb*(ex@(v-aa))+bb**2*eex.sum())/nv)
        change=np.max(abs(old-np.r_[fmu,load,noise]))
        if change<3e-5:break
    return mu,cov,fmu,load,noise,em_ok,change<2e-3 and noise.min()>1e-6,it+1,fi+1
def onehot(x,K):
    return np.concatenate([(x==k).astype(float)[:,:,None] for k in range(K)],axis=2).reshape(len(x),-1)
def item_response(x,K,kind):
    """Observed-data marginal likelihood: two-factor nominal vs separate GRM. No FI argument."""
    import torch
    torch.set_num_threads(2);n,j=x.shape
    vals,counts=np.unique(np.nan_to_num(x,nan=-1),axis=0,return_counts=True)
    design=onehot(vals,K);counts=counts.astype(float)
    z,wt=hermgauss(9 if kind=='nrm' else 19);z=z*np.sqrt(2);wt=wt/np.sqrt(np.pi)
    if kind=='nrm':
        xx,yy=np.meshgrid(z,z,indexing='ij');z0=xx.ravel();z1=yy.ravel();wt=np.outer(wt,wt).ravel()
    else:z0=z;z1=np.zeros_like(z)
    ts=lambda u:torch.as_tensor(u,dtype=torch.float64)
    agrid=ts(z0)[:,None,None];bgrid=ts(z1)[:,None,None]
    cats=ts(np.linspace(-1,1,K));end=ts(np.r_[1.,np.zeros(K-2),1.]);end=end-end.mean()
    logw=np.log(wt);marg=np.array([np.nanmean(x==i,axis=0) for i in range(K)]).T+.01;marg/=marg.sum(1,keepdims=True)
    if kind=='nrm':start=np.c_[np.log(marg[:,1:]/marg[:,:1]),np.zeros(j),np.full(j,-.5)]
    else:
        th=np.maximum.accumulate(-np.log(np.clip(np.cumsum(marg[:,::-1],1)[:,::-1][:,1:],1e-4,.9999)/(1-np.clip(np.cumsum(marg[:,::-1],1)[:,::-1][:,1:],1e-4,.9999))),axis=1)
        start=np.c_[np.zeros(j),th[:,0],np.log(np.maximum(.04,np.diff(th,axis=1)))]
    shape=start.shape
    def lp(v,grid=agrid):
        if kind=='nrm':
            b=torch.cat((torch.zeros((j,1),dtype=v.dtype),v[:,:K-1]),1)
            return torch.log_softmax(b[None]+grid*torch.exp(v[:,K-1])[None,:,None]*cats+bgrid*torch.exp(v[:,K])[None,:,None]*end,dim=-1)
        th=torch.cat([v[:,1:2],v[:,1:2]+torch.cumsum(torch.exp(v[:,2:]),dim=1)],dim=1)
        ge=torch.sigmoid(torch.exp(v[:,0])[None,:,None]*(grid-th[None]))
        pro=torch.cat([torch.ones_like(ge[:,:,:1]),ge],2)-torch.cat([ge,torch.zeros_like(ge[:,:,:1])],2)
        return torch.log(torch.clamp(pro,min=1e-14))
    def fun(theta):
        v=ts(theta.reshape(shape)).requires_grad_(True);l=lp(v);arr=l.detach().numpy().reshape(len(wt),-1)
        logpost=design@arr.T+logw;norm=logsumexp(logpost,axis=1);post=np.exp(logpost-norm[:,None])*counts[:,None]
        # weak, fixed numerical regularization; independent of labels.
        pen=1e-4;loss=-(norm@counts)/n+pen*np.sum(theta**2)/2
        g=torch.autograd.grad(l,v,grad_outputs=ts(-(post.T@design).reshape(l.shape)/n))[0].detach().numpy().ravel()+pen*theta
        return float(loss),g
    bounds=[(-7.,7.)]*len(start.ravel())
    result=minimize(fun,start.ravel(),jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':160,'ftol':1e-10,'gtol':4e-5,'maxls':30})
    if not result.success:
        result=minimize(fun,result.x,jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':170,'ftol':1e-11,'gtol':4e-5,'maxls':40})
    v=ts(result.x.reshape(shape));l=lp(v).detach().numpy()
    ok=bool(np.isfinite(l).all() and result.success and np.max(np.abs(result.jac))<.008)
    return dict(logp=l,z0=z0,z1=z1,lw=logw,theta=v.numpy(),ok=ok,iterations=int(result.nit),gradient=float(max(abs(result.jac))))
def hd(x,donors,ids,allowed=None):
    y=x.copy()
    for m,ii in patterns(x):
        if m.all() or m.sum()<2 or not len(donors):continue
        if allowed is not None:ii=ii[allowed[ii]]
        for v in np.unique(x[ii][:,m],axis=0):
            hit=ii[(x[ii][:,m]==v).all(1)];dist=abs(donors[:,m]-v).sum(1);closest=np.flatnonzero(dist==dist.min())
            for h in hit:
                key=int.from_bytes(hashlib.sha256(('V3hd13|'+str(ids[h])).encode()).digest()[:8],'big')
                y[h,~m]=donors[closest[key%len(closest)],:][~m]
    return y
def dp(cost,op):
    a=np.array([0.]);j,K=cost.shape
    for row in cost:
        tmp=np.full((K,len(a)+K-1),np.inf if op==np.min else -np.inf)
        for k in range(K):tmp[k,k:k+len(a)]=a+row[k]
        a=op(tmp,axis=0)
    return a
def order_stats(ref,K):
    j=ref.shape[1];M=K-1;s=np.array([np.mean(ref>=k,axis=0) for k in range(1,K)]).T
    order=np.argsort(-s.ravel(),kind='stable');ranks=np.argsort(order).reshape(j,M)+1;nc=np.arange(1+j*M)
    cum=lambda y:np.column_stack((np.zeros(j),np.cumsum(y,axis=1)))
    maxG=dp(cum(ranks),np.max)-nc*(nc+1)/2
    l=np.zeros_like(s);ok=(s>0)&(s<1);l[ok]=np.log(s[ok]/(1-s[ok]))
    return cum(ranks),maxG,cum(l),np.r_[0,np.cumsum(np.sort(l.ravel())[::-1])],dp(cum(l),np.min)
class Battery:
    def fit(self,x,K,ids,allowed=None):
        self.K=K;self.donors=x[np.isfinite(x).all(1)]
        self.normal=fit_normal(x*10/(K-1));self.nrm=item_response(x,K,'nrm');self.grm=item_response(x,K,'grm')
        ref=hd(x,self.donors,ids,allowed);self.ordered=order_stats(ref[np.isfinite(ref).all(1)],K) if len(self.donors) else None
        return self
    def transform(self,x,ids,allowed=None):
        n,j=x.shape;K=self.K;N=np.isfinite(x).sum(1);out=np.full((n,7),np.nan);out[:,0]=np.arcsin(np.sqrt(1-N/j))
        mu,cv,fmu,lam,noise,emok,faok,*_=self.normal
        for m,i in patterns(x):
            if m.sum()<2:continue
            v=x[i][:,m]*10/(K-1);c=v-mu[m]
            if emok:out[i,3]=chi2.cdf(np.sum(c*np.linalg.solve(cv[np.ix_(m,m)],c.T).T,axis=1),m.sum())
            if m.sum()>=3 and faok:
                e=((v-fmu[m])@(lam[m]/noise[m]))/(1+(lam[m]**2/noise[m]).sum())
                out[i,2]=np.std(v-fmu[m]-np.outer(e,lam[m]),axis=1,ddof=1)
        h=onehot(np.nan_to_num(x,nan=-1),K)
        if self.nrm['ok']:
            r=self.nrm;v=h@r['logp'].reshape(len(r['lw']),-1).T+r['lw'];out[:,1]=softmax(v,axis=1)@r['z1'];out[N<2,1]=np.nan
        y=hd(x,self.donors,ids,allowed);sel=np.flatnonzero(np.isfinite(y).all(1)&(N>=2))
        if len(sel) and self.ordered is not None:
            yy=y[sel].astype(int);s=yy.sum(1);rank,den,lc,mx,mn=self.ordered;ix=np.arange(j)
            def ratio(a,b):return np.divide(a,b,out=np.full(len(b),np.nan),where=b>1e-12)
            g=ratio(rank[ix,yy].sum(1)-s*(s+1)/2,den[s]);u=ratio(mx[s]-lc[ix,yy].sum(1),mx[s]-mn[s])
            # PerFit Gnormedpoly.R explicitly maps 0/0 to zero. U3poly.R
            # sets the two extreme-score denominators to one for complete rows.
            g[(den[s]==0)&((rank[ix,yy].sum(1)-s*(s+1)/2)==0)]=0.
            u[(s==0)|(s==j*(K-1))]=0.
            for col,arr in [(4,g),(6,u)]:
                if np.any((arr<-1e-8)|(arr>1+1e-8)):raise ValueError('PerFit statistic outside mathematical support')
                out[sel,col]=np.log(.1+np.clip(arr,0,1))
            if self.grm['ok']:
                r=self.grm;pat=onehot(yy,K);post=softmax(pat@r['logp'].reshape(len(r['lw']),-1).T+r['lw'],axis=1);theta=post@r['z0']
                v=r['theta'];b=np.c_[v[:,1],v[:,1:2]+np.cumsum(np.exp(v[:,2:]),axis=1)]
                ge=expit(np.exp(v[:,0])[None,:,None]*(theta[:,None,None]-b[None]))
                ps=np.concatenate([np.ones_like(ge[:,:,:1]),ge],2)-np.concatenate([ge,np.zeros_like(ge[:,:,:1])],2)
                lp=np.log(np.maximum(ps,1e-14));expect=(ps*lp).sum(2);var=(ps*lp**2).sum(2)-expect**2
                out[sel,5]=ratio(expect.sum(1)-np.take_along_axis(lp,yy[:,:,None],axis=2)[:,:,0].sum(1),np.sqrt(np.maximum(var.sum(1),0)))
        if np.isinf(out).any():raise ValueError('infinite LQR')
        return out,y
