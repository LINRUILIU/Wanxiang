"""Daily random effects plus a time-dependent 2-channel Gaussian covariance.

A block is one site/day. Actual transmission is available only in the daylight
mask. The forecast uses all 96 times. All models use the same transformations,
so their Jacobian cancels in paired log scores. No cross-site forecasting.
"""
from base import *
from scipy.optimize import minimize
from scipy.linalg import cho_factor,cho_solve
from scipy.linalg.lapack import dpotri

DIRECTION=SLOT[:,None]-SLOT
CY, CZ = slice(0,N),slice(N,2*N)
TRANSITIONS=('smooth','free','fast','innovations','shared','no_path')
OFFSET=('general','independent','additive','no_actual','no_days')


@dataclass
class Block:
    ix:np.ndarray
    pos:np.ndarray
    x:np.ndarray
    sum:np.ndarray
    xx:np.ndarray


def blocks(y,z,h):
    assert np.isfinite(y).all() and np.isfinite(z).all() and h.shape==z.shape==y.shape
    result=[]
    unique,labels=np.unique(h,axis=0,return_inverse=True)
    for i,m in enumerate(unique):
        ix=np.flatnonzero(labels==i)
        pos=np.r_[np.flatnonzero(m),N+SLOT]
        x=np.column_stack([y[ix][:,m],z[ix]])
        result.append(Block(ix,pos,x,x.sum(0),x.T@x))
    return result


def decode(t,curve='smooth',offset='general'):
    """Values are variances, and zero-lag covariances, on the logit scale."""
    my,mz,ay,az,rd,sy,sz,ry,rz,b,w=t
    dy,dz,vy,vz=np.exp([ay,az,sy,sz])
    if offset=='additive':
        cd=dy
        dz=dy+dz
    elif offset=='general':
        cd=rd*np.sqrt(dy*dz)
    else:
        cd=0.
        if offset in ('no_actual','no_days'):dy=0.
        if offset=='no_days':dz=0.
    phi,psi,omega=np.exp(-np.exp([ry,rz,w]))
    if curve=='shared':
        q=b*vz
    elif curve=='no_path':
        q=0.
    else:
        q=b*np.sqrt(vy*vz)
    return dict(mu_y=my,mu_z=mz,dy=dy,dz=dz,cd=cd,vy=vy,vz=vz,phi=phi,psi=psi,q=q,omega=omega)


def sequences(t,curve,offset):
    """Lag-indexed rows yy, zz, yz (y later), yz (z later)."""
    p=decode(t,curve,offset)
    ry=p['phi']**SLOT
    rz=p['psi']**SLOT
    if curve=='fast':right=left=ry
    elif curve=='free':right=left=p['omega']**SLOT
    elif curve=='innovations':right,left=ry,rz
    else:right=left=rz
    yy=p['dy']+p['vy']*ry
    if curve=='shared':yy=yy+p['q']*rz
    return np.stack([yy,p['dz']+p['vz']*rz,p['cd']+p['q']*right,p['cd']+p['q']*left])


def kernel(t,curve='smooth',offset='general',jac=False):
    seq=sequences(t,curve,offset)
    K=np.empty((2*N,2*N))
    K[CY,CY]=seq[0,LAG]
    K[CZ,CZ]=seq[1,LAG]
    K[CY,CZ]=np.where(DIRECTION>=0,seq[2,LAG],seq[3,LAG])
    K[CZ,CY]=K[CY,CZ].T
    mu=np.repeat(t[:2],N)
    if not jac:return mu,K
    # All scalar covariance formulas are analytic; differentiate only lag values.
    step=1.e-20
    deriv=np.stack([sequences(t+1j*step*unit,curve,offset).imag/step
                    for unit in np.eye(len(t))[2:]])
    return mu,K,deriv


def lag_sums(g):
    def count(a):return np.bincount(LAG.ravel(),weights=a.ravel(),minlength=N)
    return np.stack([count(g[CY,CY]),count(g[CZ,CZ]),2*count(np.tril(g[CY,CZ])),
                     2*count(np.triu(g[CY,CZ],1))])


def inverse(S):
    ch=cho_factor(S,lower=True,check_finite=False)
    H,err=dpotri(ch[0],lower=True)
    assert err==0
    return np.tril(H)+np.tril(H,-1).T, np.log(np.diag(ch[0])).sum()


def likelihood(t,groups,curve='smooth',offset='general',per_day=False):
    """Sum of daily negative log likelihoods. Derivative uses sufficient statistics."""
    mu,K,deriv=kernel(t,curve,offset,True)
    g=np.zeros_like(K)
    dm=np.zeros(2*N)
    total=0.
    if per_day:
        n=sum(len(b.ix) for b in groups)
        scores=np.empty(n)
        grad=np.empty((n,len(t)))
    for b in groups:
        pos=b.pos
        m=mu[pos]
        select=np.ix_(pos,pos)
        H,logdiag=inverse(K[select])
        normalizer=logdiag+.5*len(pos)*np.log(2*np.pi)
        size=len(b.ix)
        if per_day:
            x=b.x-m
            v=x@H
            scores[b.ix]=normalizer+.5*(x*v).sum(1)
            grad[b.ix,:2]=np.column_stack([-v[:,:-N].sum(1),-v[:,-N:].sum(1)])
            d0=np.zeros_like(K)
            d0[select]=.5*H
            tr=deriv.reshape(len(t)-2,-1)@lag_sums(d0).ravel()
            for i,r in zip(b.ix,v):
                full=np.zeros(2*N)
                full[pos]=r
                value=lag_sums(np.outer(full,full))
                grad[i,2:]=tr-.5*deriv.reshape(len(t)-2,-1)@value.ravel()
        else:
            s=b.sum-size*m
            xx=b.xx-np.outer(b.sum,m)-np.outer(m,s)
            total+=size*normalizer+.5*(H*xx).sum()
            dm[pos]-=H@s
            g[select]+=.5*(size*H-H@xx@H)
    if per_day:return scores,grad
    du=deriv.reshape(len(t)-2,-1)@lag_sums(g).ravel()
    return total,np.r_[dm[CY].sum(),dm[CZ].sum(),du]


def spec(y,z,h,ty,tz,curve,offset):
    assert curve in TRANSITIONS and offset in OFFSET
    dy,dz,vy,vz=ty[1]**2,tz[1]**2,ty[2]**2,tz[2]**2
    first=mean(y,h)
    yz=((y-first[:,None])*(z-mean(z,h)[:,None])*h).sum()
    zz=(((z-mean(z,h)[:,None])**2)*h).sum()
    b=np.clip(yz/zz,.01,.93)
    if curve=='shared':
        vy=max(.2*vy,vy-b*vz)
    else:
        b=b*np.sqrt(vz/vy)
        if curve in ('innovations','fast'):b*=.42
    if offset=='additive':dz=max(.3,dz-dy)
    t=np.array([first.mean(),z.mean(),np.log(dy),np.log(dz),.4,np.log(vy),np.log(vz),
                np.log(-np.log(ty[3])),np.log(-np.log(tz[3])),b,np.log(-np.log(tz[3]))])
    bounds=[(-6.,6.)]*2+[(-10.,4.)]*2+[(-.995,.995)]+[(-6.,4.)]*2+[(-5.,-.05)]*2
    bounds+=[(.0001,.9999) if curve=='shared' else (-.95,.95),(-5.,-.05)]
    free=list(range(11))
    if offset!='general':free.remove(4)
    if offset in ('no_actual','no_days'):free.remove(2)
    if offset=='no_days':free.remove(3)
    if curve!='free':free.remove(10)
    if curve=='no_path':free.remove(9)
    return t,bounds,free


def fit(y,z,h,ty,tz,curve='smooth',offset='general',start=None):
    blocks0=blocks(y,z,h)
    t,bounds,free=spec(y,z,h,ty,tz,curve,offset)
    if start is not None:t[free]=start[free]
    def objective(r):
        t[free]=r
        try:
            obj,g=likelihood(t,blocks0,curve,offset)
        except np.linalg.LinAlgError:
            return 1e10,np.zeros_like(r)
        return obj/len(y),g[free]/len(y)
    res=minimize(objective,t[free],method='L-BFGS-B',jac=True,bounds=[bounds[j] for j in free],
                 options=dict(maxiter=160,ftol=1e-13,gtol=1e-7,maxls=60,maxcor=16))
    t[free]=res.x
    if res.fun>1.e8 or np.max(abs(res.jac))>2.e-3:raise RuntimeError((curve,offset,res))
    return t.copy(),res.fun*len(y),free,res.nfev


def evaluate(t,groups,curve='smooth',offset='general'):
    """Daily joint NLL and Y given all 96 Z points, with no daily refit."""
    mu,K=kernel(t,curve,offset)
    size=sum(len(b.ix) for b in groups)
    full=np.zeros(size)
    marginal=np.zeros(size)
    mean_y=np.zeros((size,N))
    Hz,lz=inverse(K[CZ,CZ])
    W=K[CY,CZ]@Hz
    for b in groups:
        pos=b.pos
        m=mu[pos]
        x=b.x-m
        z=x[:,-N:]
        H,ls=inverse(K[np.ix_(pos,pos)])
        full[b.ix]=ls+.5*len(pos)*np.log(2*np.pi)+.5*(x*(x@H)).sum(1)
        marginal[b.ix]=lz+.5*N*np.log(2*np.pi)+.5*(z*(z@Hz)).sum(1)
        mean_y[b.ix]=mu[CY]+z@W.T
    return full,full-marginal,mean_y
