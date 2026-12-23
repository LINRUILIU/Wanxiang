"""How much of the residual could an oracle recover if day memory were missed?"""
from base import *
from day_memory import projections,parameters_for,pairs
import gaussian as gj
from filter_check import conditional_distribution


def memory_limit(d,key):
    models=parameters_for(key)
    P,M,_,_=projections(d,models)
    t,c,o=models[1]
    p=gj.decode(t,c,o)
    B=np.linalg.cholesky([[p['dy'],p['cd']],[p['cd'],p['dz']]])
    mu,K=gj.kernel(t,c,o)
    ix=np.flatnonzero((d.day>7)&(d.k==1))
    h=d.mask[ix]
    w=h/h.sum(1)[:,None]
    ids=ix[:,None]+np.arange(-7,0)
    assert np.all(d.site[ix,None]==d.site[ids])
    precision=np.linalg.inv(np.eye(2)-M[ids])-np.eye(2)
    H=np.linalg.inv(K[N:,N:])
    # Compress Y to the daily average. Unconditional uncertainty given this day's forecast.
    C=w@K[:N,N:]
    W=C@H
    r=W.sum(1)
    u=H.sum()
    v=(w*(w@K[:N,:N])).sum(1)-(W*C).sum(1)
    out=[]
    for channels in ('actual_day','nwp_extra','both'):
        for alpha in (0.,.05,.1,.2,.3,.4):
            rho=np.array([alpha if channels!='nwp_extra' else 0.,alpha if channels!='actual_day' else 0.])
            for size in [1,7]:
                V=np.tile(np.eye(2),(len(ix),1,1))
                for j in range(7-size,7):
                    post=np.linalg.inv(np.linalg.inv(V)+precision[:,j])
                    V=np.eye(2)+np.outer(rho,rho)*(post-np.eye(2))
                delta=B@(V-np.eye(2))@B.T
                a,b,e=delta[:,0,0],delta[:,0,1],delta[:,1,1]
                # Sherman-Morrison update of the scalar conditional variance.
                new=v+a-2*r*b+r*r*e-u*(b-e*r)**2/(1+u*e)
                assert np.min(new)>0 and np.max(new-v)<1.e-9
                for i in (0,len(ix)-1):
                    cc=C[i]+b[i]
                    zz=K[N:,N:]+e[i]
                    direct=w[i]@K[:N,:N]@w[i]+a[i]-cc@np.linalg.solve(zz,cc)
                    assert abs(new[i]-direct)<1.e-9
                out.append(dict(model=key,channel=channels,rho=alpha,history=size,n=len(ix),
                         forecast_only_var=v.mean(),with_past_var=new.mean(),
                         residual_reduction=1-new.sum()/v.sum()))
    return out


def reset(d):
    """Station boundaries and additional checks on cross-day continuation of NWP paths."""
    y=mean(d.a,d.mask)
    z=d.z
    tags=d.k
    u=np.zeros_like(z)
    actual=y.copy()
    for j in range(3):
        m=tags==j
        u[m]=(z[m]-z[m].mean())/z[m].std()
        actual[m]=(actual[m]-actual[m].mean())/actual[m].std()
    center=z-z.mean(1,keepdims=True)
    contrasts={
         'nwp_edge':(u[:,0],u[:,-1]),
         'nwp_edge_centered':(center[:,0],center[:,-1]),
         'nwp_edge_4':(center[:,:4].mean(1),center[:,-4:].mean(1)),
         'nwp_edge_delta':(z[:,1]-z[:,0],z[:,-1]-z[:,-2]),
         'previous_edge_to_actual':(actual,center[:,-4:].mean(1))}
    rng=np.random.default_rng(RNG_SEED+82)
    W=circular_weights(365,7,5000,rng)
    output=[]
    for scope in ['all','cloud','both']:
        i,j=pairs(d,1,scope)
        for label,(X,Y) in contrasts.items():
            x=X[i];t=Y[j]
            s=np.zeros((365,6))
            np.add.at(s,d.day[i]-1,np.stack([np.ones_like(x),x,t,x*t,x*x,t*t],axis=1))
            n,a,b,prod,a2,b2=(W@s).T
            r=(n*prod-a*b)/np.sqrt((n*a2-a*a)*(n*b2-b*b))
            l,h=interval(r)
            output.append(dict(scope=scope,label=label,n=len(x),r=corr(x,t),lo=l,hi=h))
    return output


def main():
    d=descriptive()
    result=[]
    for model in ('pooled_general','shared_general','pooled_additive','smooth_general'):
        result.extend(memory_limit(d,model))
    a=save(result,'memory_limit')
    b=save(reset(d),'boundary')
    subset=a[(a.model=='pooled_general')&(a.history==7)]
    print(subset.pivot(index='rho',columns='channel',values='residual_reduction').round(6))
    print(b.query("scope in ['all','cloud']").round(5).to_string(index=False))


if __name__=='__main__':main()
