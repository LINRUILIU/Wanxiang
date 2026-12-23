"""Offline empirical conditional distribution of tomorrow's irradiance.

No file access. All weather parameters and the analogue library are estimated
from fit(train). Weather states enter only through forward filtering and priors.
"""
import numpy as np

SLOTS=96
GRID=(np.arange(80)+.5)/80
TEMPLATE=np.sin(np.pi*GRID)**1.2

def norm(v):
    return v/np.maximum(v.sum(axis=-1,keepdims=True),1.e-280)

def solar(g):
    n=np.maximum((g>0).sum(-1),1)
    phase=(np.arange(SLOTS)-np.argmax(g>0,axis=-1)[...,None]+.5)/n[...,None]
    shape=np.sin(np.pi*np.clip(phase,0,1))**1.2*(g>0)
    scale=1000*(n/48.)**1.2
    level=g.sum(axis=-1)/(np.maximum(shape.sum(axis=-1),1)*scale)
    rough=np.diff(g,2,axis=-1).std(axis=-1)/np.maximum(g.mean(axis=-1),1)*np.sqrt(n/48.)
    return level,rough,phase,shape,scale

def obs(g):
    level,r,*_=solar(g)
    return np.stack((level,np.log(np.maximum(r,1e-6))),axis=-1)

def nwp(g):
    level,r,*_=solar(g)
    return np.stack((level,np.log(.025+r)),axis=-1)

def density(x,mu,cov):
    d=x[...,None,:]-mu
    a=-.5*(np.einsum('...ij,ijk,...ik->...i',d,np.linalg.inv(cov),d)+np.log(np.linalg.det(cov)))
    return np.exp(np.maximum(a-a.max(axis=-1,keepdims=True),-500))

def forward(em,A,pi):
    a=np.empty_like(em)
    a[:,0]=norm(pi*em[:,0])
    for j in range(1,em.shape[1]):
        a[:,j]=norm((a[:,j-1]@A)*em[:,j])
    return a

def learn_states(x,k=3):
    """Gaussian emissions and a shared transition matrix, one sequence per site."""
    center=x.mean((0,1))
    spread=np.maximum(x.std((0,1)),1e-6)
    z=(x-center)/spread
    dim=z.shape[-1]
    line=z.reshape(-1,dim)
    mu=np.stack([a.mean(0) for a in np.array_split(line[line[:,0].argsort()],k)])
    for _ in range(10):
        y=((line[:,None]-mu)**2).sum(-1).argmin(1)
        mu=np.array([line[y==j].mean(0) if (y==j).any() else mu[j] for j in range(k)])
    mu=mu[mu[:,0].argsort()]
    A=.5*np.eye(k)+.5/k
    pi=np.ones(k)/k
    cov=np.tile(.25*np.eye(dim),(k,1,1))
    # EM on complete training sequences. xi is never counted across a site boundary.
    for _ in range(24):
        e=density(z,mu,cov)
        a=forward(e,A,pi)
        b=np.ones_like(a)
        for j in range(z.shape[1]-2,-1,-1):
            b[:,j]=norm((b[:,j+1]*e[:,j+1])@A.T)
        p=norm(a*b)
        xi=a[:,:-1,:,None]*A*(b[:,1:]*e[:,1:])[:,:,None,:]
        xi/=np.maximum(xi.sum((-1,-2),keepdims=True),1e-280)
        count=xi.sum(1)
        nextA=norm(count.sum(0)+.2)
        pi=p.mean((0,1))
        mu2=np.einsum('ijk,ijh->kh',p,z)/np.maximum(p.sum((0,1))[:,None],1.e-8)
        centered=z[:,:,None]-mu2
        cov=np.einsum('ijk,ijkm,ijkn->kmn',p,centered,centered)/np.maximum(p.sum((0,1))[:,None,None],1e-8)
        cov+=.002*np.eye(dim)
        gap=max(np.max(abs(nextA-A)),np.max(abs(mu2-mu)))
        A,mu=nextA,mu2
        if gap<1e-5:
            break
    filtered=forward(density(z,mu,cov),A,pi).reshape(-1,k)
    return dict(center=center,spread=spread,mu=mu,cov=cov,A=A,pi=pi,
                local=norm(count+24*A),prob=filtered,mass=filtered.mean(0))

def response(g,t):
    x=g/1000.
    return np.stack([x,x*t,x*x],-1)

def profile(g):
    level,_,phase,_,scale=solar(g)
    return np.stack([np.interp(GRID,u[a>0],a[a>0]/s) if (a>0).any() else np.zeros(len(GRID))
                      for u,a,s in zip(phase,g,scale)])

def fit_variant(train,k=3):
    sites=[]
    fs,gs=[],[]
    co={}
    for s,d in train.groupby('site',sort=True):
        d=d.sort_values('time')
        sites.append(s)
        g=d.lmd_ghi.to_numpy(float)
        t=d.lmd_temp.to_numpy(float)
        y=(d.power_mw/d.capacity_mw).to_numpy(float)
        co[s]=np.linalg.lstsq(response(g,t),y,rcond=None)[0]
        fs.append(d.nwp_ghi.to_numpy(float).reshape(-1,SLOTS))
        gs.append(g.reshape(-1,SLOTS))
    # The course data have complete daily records on the same dates at every site.
    F,G=np.stack(fs),np.stack(gs)
    state=learn_states(obs(G),k)
    f,g=F.reshape(-1,SLOTS),G.reshape(-1,SLOTS)
    z=nwp(f)
    true=solar(g)[0]
    curves=profile(g)
    df=profile(f)-z[:,0,None]*TEMPLATE
    dg=curves-true[:,None]*TEMPLATE
    p=state['prob']
    # State-specific slopes for day level and within-day anomalies.
    frac=p/np.maximum(p.sum(0),1e-9)
    u=z[:,0,None]-frac.T.dot(z[:,0])
    v=true[:,None]-frac.T.dot(true)
    slopes=np.clip((p*u*v).sum(0)/np.maximum((p*u*u).sum(0),1e-6),0.,.75)
    local=np.clip(p.T@(df*dg).sum(1)/np.maximum(p.T@(df*df).sum(1),1e-6),0.,1.25)
    return dict(co=co,sites=sites,state=state,z=z,true=true,curves=curves,df=df,
                slope=p@slopes,local=p@local,slopes=slopes,gains=local)

def wmedian(a,w):
    # The number of columns is the number of daylight slots.
    idx=np.argsort(a,axis=0,kind='stable')
    acc=np.cumsum(w[idx],axis=0)
    mid=np.argmax(acc>=.5*acc[-1:],axis=0)
    j=np.arange(len(mid))
    return a[idx[mid,j],j]

def forecast_ghi(m,s,hg,f,*,memory='pooled',bw=(.072,.54),route='curve',
                 smooth_prior=1.,shape_share=1.,center_share=1.):
    out=np.zeros_like(f)
    active=f>0
    if not active.any():return out
    z,r,u,env,scale=solar(f)
    query=np.array([z,np.log(.025+r)])
    st=m['state']
    h=obs(hg[-1:] if memory=='one' else hg)
    e=density((h-st['center'])/st['spread'],st['mu'],st['cov'])
    a=forward(e[None],st['A'],st['pi'])[0,-1]
    prior=a@(st['local'][m['sites'].index(s)] if memory=='site' else st['A'])
    if memory=='iid':
        prior=st['mass']
    mass=prior/np.maximum(st['mass'],1e-10)
    d=((m['z']-query)/np.asarray(bw))**2
    d=.5*d.sum(1)
    w=norm(np.exp(d.min()-d)*np.maximum(st['prob']@mass,1.e-9)**smooth_prior)
    fd=np.interp(GRID,u[active],f[active]/scale)-z*TEMPLATE
    delta=(z-m['z'][:,0])*m['slope']
    adjusted=m['curves']+center_share*delta[:,None]*TEMPLATE
    adjusted=adjusted+shape_share*m['local'][:,None]*(fd-m['df'])
    if route=='curve':
        curve=wmedian(adjusted,w)
    elif route=='mean':
        curve=w@adjusted
    elif route=='scalar':
        value=wmedian((m['true']+center_share*delta)[:,None],w)[0]
        curve=value*TEMPLATE+shape_share*(w@m['local'])*fd
    elif route=='hard':
        w*=st['prob'][:,(w@st['prob']).argmax()]
        curve=wmedian(adjusted,w)
    else: raise ValueError(route)
    out[active]=np.interp(u[active],GRID,curve)*scale
    return np.maximum(out,0.)

def predict_variant(m,history,forecast,**kwargs):
    s=forecast.site.iloc[0]
    f=forecast.nwp_ghi.to_numpy(float)
    hg=history.lmd_ghi.to_numpy(float).reshape(-1,SLOTS)
    g=forecast_ghi(m,s,hg,f,**kwargs)
    ratio=response(g,forecast.nwp_temp.to_numpy(float))@m['co'][s]
    return np.clip(ratio,0,1)*forecast.capacity_mw.to_numpy(float)

def fit(train):
    return fit_variant(train)

def predict(models,history,forecast):
    return predict_variant(models,history,forecast)
