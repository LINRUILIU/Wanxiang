"""An observational equivalence for logit weather paths, including the full day.

Y = D + U + V
Z = alpha D + U + W + lambda times the GLS average of V + xi
All terms on the RHS except the intentional re-use of D, U and V are independent.
State means omitted. The baseline is lambda=0. Alternative assignments of the
same covariance change the recoverability of D while keeping the law of Y,Z.
"""
from base import *
from day_memory import parameters_for
import gaussian as gj


def alternative(t,alpha,arithmetic=False):
    p=gj.decode(t,'shared','general')
    A,B,c=p['dy'],p['dz'],p['cd']
    V=p['vy']*p['phi']**LAG
    U=p['q']*p['psi']**LAG
    W=(p['vz']-p['q'])*p['psi']**LAG
    one=np.ones(N)
    w=np.linalg.solve(V,one)
    w/=w.sum()
    r=w@V@w
    np.testing.assert_allclose(V@w,r*one,rtol=0,atol=1.e-12)
    # alpha is chosen to illustrate non-identifiability, never fitted on later dates.
    if arithmetic:
        alpha=1.
        w=one/N
        weight=1.
    else:
        weight=(c-alpha*A)/r
    unobserved=B-alpha*alpha*A-weight*weight*(w@V@w)
    assert unobserved>-1.e-10
    yy=A+U+V
    zz=alpha**2*A+U+W+unobserved+weight**2*(w@V@w)
    yz=alpha*A+U+weight*(V@w)[:,None]
    K=np.block([[yy,yz],[yz.T,zz]])
    np.linalg.cholesky(K)
    iu=np.linalg.solve(zz,one).sum()
    result=dict(alpha=alpha,weight=weight,sd_extra=np.sqrt(max(0.,unobserved)),r_fast_gls=r,
             endpoint=w[0],interior=w[1],day_recovered=alpha**2*A*iu,
             day_remaining=1-alpha**2*A*iu,day_given_f_sd=np.sqrt(A*(1-alpha**2*A*iu)))
    return K,result


def one_case(t,h):
    p=gj.decode(t,'shared','general')
    A,B,c=p['dy'],p['dz'],p['cd']
    mu,K=gj.kernel(t,'shared','general')
    base,row=alternative(t,c/A)
    np.testing.assert_allclose(base,K,rtol=0,atol=1.e-12)
    r=row['r_fast_gls']
    center=c/(A+r)
    half=np.sqrt((B-c*c/(A+r))*r/(A*(r+A)))
    weights=h/h.sum(1)[:,None]
    ref=np.linalg.solve(K[N:,N:],K[N:,:N])
    results=[]
    for label,alpha in [('day_only',c/A),('same_day_plus_fast',1.),
                        ('no_direct_day',0.),('positive_limit',center+half),
                        ('ordinary_mean',1.)]:
        if not (center-half-1.e-9<=alpha<=center+half+1.e-9) and label!='ordinary_mean':continue
        G,a=alternative(t,alpha,label=='ordinary_mean')
        op=np.linalg.solve(G[N:,N:],G[N:,:N])
        residual=G[:N,:N]-G[:N,N:]@op
        exposure=lambda C:((weights@C)*weights).sum(1).mean()
        v=exposure(G[:N,:N])
        share=1-exposure(residual)/v
        if label!='ordinary_mean':
            np.testing.assert_allclose(G,K,rtol=0,atol=1.e-12)
            np.testing.assert_allclose(op,ref,rtol=0,atol=1.e-11)
        results.append(dict(variant=label,**a,max_cov_difference=np.max(abs(K-G)),
                            operator_difference=np.max(abs(ref-op)),level_explained=share,
                            max_admissible_alpha=center+half,min_admissible_alpha=center-half))
    return results


def later(d):
    """Compare a simple arithmetic fast mean to the exact mean, using first-205 fits."""
    idx=(d.day>START)&(d.k==1)
    a,z,h=d.a[idx],d.z[idx],d.mask[idx]
    m,K=gj.kernel(parameters_for('shared_general','fit')[1][0],'shared')
    literal,_=alternative(parameters_for('shared_general','fit')[1][0],1.,True)
    groups=gj.blocks(a,z,h)
    rows=[]
    for name,C in [('day_only',K),('ordinary_mean',literal)]:
        expected=m[:N]+(z-m[N:])@np.linalg.solve(C[N:,N:],C[N:,:N])
        nll=np.zeros(len(a))
        kl=np.zeros(len(a))
        for b in groups:
            sel=np.ix_(b.pos,b.pos)
            H,ld=gj.inverse(C[sel])
            xx=b.x-m[b.pos]
            nll[b.ix]=ld+.5*(xx*(xx@H)).sum(1)+.5*len(b.pos)*np.log(2*np.pi)
            l0=gj.inverse(K[sel])[1]
            kl[b.ix]=ld-l0+.5*((H*K[sel]).sum()-len(b.pos))
        if name=='day_only':reference=expected
        rows.append(dict(model=name,n=len(a),nll=nll.sum(),kl_total=kl.sum(),
          rmse=np.sqrt(np.mean(mean(a-expected,h)**2)),
          mean_abs_prediction_change=np.mean(abs(mean(expected-reference,h)))))
    return rows


def main():
    d=descriptive()
    table=[]
    for period,mask in group_masks(d.day):
        settings=parameters_for('shared_general',period)
        for j in range(3):
            ix=mask&(d.k==j)
            for row in one_case(settings[j][0],d.mask[ix]):
                table.append(dict(period=period,weather=NAMES[j],**row))
    a=save(table,'equivalents')
    b=save(later(d),'equivalence_check')
    print(a[(a.weather==NAMES[1])&(a.period=='all')].round(7).to_string(index=False))
    print(b.round(8).to_string(index=False))


if __name__=='__main__':main()
