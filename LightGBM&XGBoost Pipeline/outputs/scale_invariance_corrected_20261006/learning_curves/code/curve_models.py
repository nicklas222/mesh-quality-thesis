"""Numerical learning-curve functions; L = 1 - R2."""
import numpy as np
from scipy.optimize import least_squares, brentq
N=np.array([50,75,100,150,200,300,400,450],dtype=float)
KINDS=["Power","Exponential","Logarithmic","VAP3","Constant"]

def loss(kind,n,p):
    x=np.asarray(n,dtype=float)/50
    if kind=='Power': return p[0]+p[1]*x**(-p[2])
    if kind=='Exponential': return p[0]+p[1]*np.exp(-(x-1)/p[2])
    if kind=='Logarithmic': return p[0]+p[1]*np.log(x)
    if kind=='VAP3': return np.exp(np.clip(p[0]+p[1]/x+p[2]*np.log(x),-700,700))
    return np.full_like(x,p[0])

def fit(kind,n,y,training=False,start=None):
    n=np.asarray(n); y=np.asarray(y); x=n/50
    if kind=='Constant': return np.array([y.mean()])
    if kind=='Logarithmic':
        p=np.linalg.lstsq(np.c_[np.ones(len(n)),np.log(x)],y,rcond=None)[0]
        if not training and p[1]>0: p=np.array([y.mean(),0.])
        return p
    if kind=='VAP3':
        design=np.c_[np.ones(len(n)),1/x,np.log(x)]
        p=np.clip(np.linalg.lstsq(design,np.log(np.maximum(y,1e-12)),rcond=None)[0],[-19.9,-19.9,-4.9],[4.9,19.9,4.9])
        result=least_squares(lambda p:loss(kind,n,p)-y,p,jac=lambda p:loss(kind,n,p)[:,None]*design,
          bounds=([-20,-20,-5],[5,20,5]),max_nfev=700)
        return result.x
    lower=[0,-5 if training else 0,.02]
    upper=[5,5,5 if kind=='Power' else 200]
    def jac(p):
        if kind=='Power':
            z=x**(-p[2]); return np.c_[np.ones(len(n)),z,-p[1]*np.log(x)*z]
        z=np.exp(-(x-1)/p[2]); return np.c_[np.ones(len(n)),z,p[1]*z*(x-1)/p[2]**2]
    starts=[]
    if start is not None: starts.append(np.clip(start,np.array(lower)+1e-10,np.array(upper)-1e-10))
    else:
        for b in ([.2,1,2] if kind=='Power' else [.6,4,10]):
            c=y[-1] if not training else max(y)+.03
            starts.append([max(1e-8,c),np.clip(y[0]-c,lower[1]+1e-9,4.9),b])
    fits=[least_squares(lambda p:loss(kind,n,p)-y,p,jac=jac,bounds=(lower,upper),
             max_nfev=700,ftol=1e-9,xtol=1e-9,gtol=1e-9) for p in starts]
    return min(fits,key=lambda a:a.cost).x

def first_root(fn,lo=450.,hi=10000.):
    grid=np.geomspace(lo,hi,800); v=np.asarray(fn(grid))
    if abs(v[0])<1e-10: return lo
    ix=np.flatnonzero(v[:-1]*v[1:]<0)
    if len(ix): return float(brentq(lambda n:float(fn(n)),grid[ix[0]],grid[ix[0]+1]))
    return np.nan

def close_from(fn,threshold,lo=450.,hi=10000.):
    grid=np.geomspace(lo,hi,1000); v=np.abs(fn(grid))-threshold
    ids=np.flatnonzero(v<=0)
    if not len(ids): return np.nan
    k=ids[0]
    return lo if k==0 else float(brentq(lambda n:float(abs(fn(n))-threshold),grid[k-1],grid[k]))

def shared(n,p):
    c,a,s,bv,bt=p; x=np.asarray(n)/50
    return c+a*x**(-bv),c*(1-s*x**(-bt))

def fit_shared(y,yt):
    fits=[]
    for b in [.2,1.,2.]:
        c=(min(y)+max(yt))/2
        p=[c,max(1e-6,y[0]-c),np.clip(1-yt[0]/c,.001,.999),b,b]
        fits.append(least_squares(lambda p:np.r_[shared(N,p)[0]-y,shared(N,p)[1]-yt],p,
          bounds=([1e-8,0,0,.02,.02],[5,5,1,5,5]),max_nfev=1500))
    return min(fits,key=lambda a:a.cost).x

def boundary(kind,p):
    if kind not in KINDS[:2]: return ''
    hits=[]
    if p[0]<1e-5: hits.append('c at lower bound')
    if p[2]<.0201: hits.append('shape parameter at lower bound 0.02')
    if p[2]>(4.999 if kind=='Power' else 199.99): hits.append('shape parameter at upper bound')
    return '; '.join(hits)
