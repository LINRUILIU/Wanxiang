"""Frozen model diagnostics and report plots. Writes only to this folder."""
import os
import sys
from pathlib import Path
W=Path(__file__).resolve().parent
R=W.parent
D=R/"交付/实验包"
sys.path[:0]=[str(W/"lib"),str(D)]
import numpy as np, pandas as pd
from q3 import solution as v
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import json
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
mpl.rcParams.update({"font.family":"Microsoft YaHei","font.size":9.6,"axes.unicode_minus":False,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#ADBAC6",
                     "text.color":"#172D42","xtick.color":"#364E60","ytick.color":"#364E60",
                     "axes.labelcolor":"#293E51","xtick.major.size":2,"ytick.major.size":2,
                     "legend.frameon":False,"axes.axisbelow":True})
ink,teal,rust,blue="#152E46","#00766C","#B65525","#2B5C9B"

def plot_cases():
    data=pd.read_csv(D/'results/q3/points.csv')
    fig,axs=plt.subplots(1,2,figsize=(7.15,2.43),sharey=True)
    fig.subplots_adjust(left=.077,right=.986,bottom=.16,top=.735,wspace=.12)
    for ax,dt,title in zip(axs,['2025-05-19','2025-09-02'],['5 月 19 日　历史先验降低误差','9 月 2 日　历史先验放大误差']):
        g=data[(data.site=='C')&(data.date==dt)]
        assert len(g)==96
        x=np.arange(96)/4
        ax.plot(x,g.NoHistory,lw=1.65,color=rust,ls=(0,(4,2)),label='去除历史先验')
        ax.plot(x,g.V2,lw=1.7,color=teal,label='保留历史先验')
        ax.plot(x,g.actual_mw,lw=1.35,color=ink,label='实测功率',zorder=4)
        ax.grid(axis='y',lw=.52,color='#D1DAE4')
        ax.set(xticks=[6,9,12,15,18],xticklabels=['06:00','09:00','12:00','15:00','18:00'],xlim=(4.5,20),ylim=(0,20),yticks=[0,5,10,15,20])
        ax.tick_params(axis='x',labelsize=8.5)
        ax.set_title(title,fontweight='bold',pad=5,fontsize=10.4)
        ax.spines['bottom'].set_position(('outward',2))
    axs[0].set_ylabel('功率（MW）',labelpad=4)
    hand,lab=axs[0].get_legend_handles_labels()
    fig.legend([hand[i] for i in [2,1,0]],[lab[i] for i in [2,1,0]],loc='upper center',
               bbox_to_anchor=(.52,1.024),ncols=3,columnspacing=1.9,handlelength=2.5,handletextpad=.64)
    fig.savefig(W/'prior.png',dpi=330);plt.close(fig)


def load():
    if (R/'Wanxiang_PV_Student/train.csv').exists():
        train=R/'Wanxiang_PV_Student/train.csv'
    else:
        train=D/'q3/train.csv'
    return pd.read_csv(train,parse_dates=['time']).sort_values(['site','time'],ignore_index=True)


def audit_model():
    df=load()
    phase=pd.read_csv(D/"results/q3/daily.csv")
    X=lambda d:v._weather(*[d[x].to_numpy().reshape(-1,96) for x in ('lmd_ghi','lmd_temp')])
    rows=[]
    for cut,g in phase.groupby("cut"):
        tr=df[df.time<df.time.min()+pd.Timedelta(days=int(cut))]
        co,(state,bd,m,c,be)=v.fit(tr)
        o,s,mu,cv,A,pi=state
        e=lambda x:v._likelihood((x-o)/s,mu,cv)
        u=v._filter(e(X(tr).reshape(3,-1,3)),A,pi).mean((0,1))
        for rec in g.itertuples():
            start=365*96*"ABC".index(rec.site)+(pd.Timestamp(rec.date)-df.time.min()).days*96
            h=df.iloc[start-7*96:start];f=df.iloc[start:start+96]
            assert h.time.min()>tr.time.max() and rec.site==f.site.iloc[0]
            p=v._filter(e(X(h))[None],A,pi)[0,-1];a=p@A
            cloud,_,_,err=v._cloud(f.nwp_ghi.to_numpy()[None],f.nwp_temp.to_numpy()[None])
            z=v._logit(cloud,*bd)
            assert err[0]<=.05
            lik=v._likelihood(v._describe(z)[0],m,c)
            cond=v._norm(lik*a)
            flat=v._norm(lik*u)
            assert bool((cond.argmax()!=flat.argmax()))==bool(abs(rec.NoHistory-rec.V2)>1e-7)
            rows.append(dict(cut=cut,site=rec.site,date=rec.date,previous=p.argmax(),state=cond.argmax(),
                             alt_state=flat.argmax(),base_error=rec.NoHistory,v2_error=rec.V2,
                             **{f"{k}_{j}":v0[j] for k,v0 in zip(("prior","frequency","evidence","filtered","independent"),
                             (a,u,lik,cond,flat)) for j in range(3)}))
    diag=pd.DataFrame(rows)
    print("changed",sum(diag.state!=diag.alt_state))
    print(diag.groupby("state").agg(n=("site","size"),error=("v2_error","mean"),total=("v2_error","sum")))
    print("cases",diag.groupby("site").apply(lambda x: int((x.alt_state!=x.state).sum())).to_dict())
    diag.to_csv(W/"posterior_check.csv",index=False)
    co,(state,bd,m,c,be)=v.fit(df)
    o,s,mu,cv,A,pi=state
    cloud,_,_,err=v._cloud(df.nwp_ghi.to_numpy().reshape(-1,96),df.nwp_temp.to_numpy().reshape(-1,96))
    z=v._logit(cloud,*bd)
    p=v._filter(e(X(df).reshape(3,-1,3)),A,pi).reshape(-1,3)
    lab=p.argmax(1)
    a=z.mean(1);b=np.diff(z,axis=1).std(1)
    print("full",A.round(5),"length",1/(1-A.diagonal()),"avg",np.array([[a[lab==j].mean(),b[lab==j].mean()] for j in range(3)]))
    detail=dict(A=A.tolist(),days=(1/(1-A.diagonal())).tolist(),betas=be.tolist(),bounds=list(bd),
                nwp_reconstruction=float(err.mean()),actual_ghi_mae=float(abs(df.lmd_ghi-df.nwp_ghi)[df.lmd_ghi>0].mean()))
    (W/"model.json").write_text(json.dumps(detail,indent=2),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(7.15,2.54))
    fig.subplots_adjust(left=.115,right=.984,bottom=.215,top=.846)
    for j,color,mk,name in zip(range(3),[blue,rust,teal],['o','^','s'],['阴雨','多云','晴天']):
        vj=lab==j
        ax.scatter(a[vj],b[vj],s=11 if j!=1 else 14,c=color,alpha=.61,marker=mk,edgecolors="none",label=name)
    ax.set_xlabel('共享信号的日均值',labelpad=3)
    ax.set_ylabel('相邻时刻差分标准差',labelpad=6)
    ax.set_xlim(min(-4,a.min()-.25),max(4,a.max()+.25))
    ax.set_ylim(.06,max(.32,b.max()+.01))
    ax.yaxis.set_major_locator(MultipleLocator(.05))
    ax.grid(lw=.55,color='#DFE5EB')
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.286),ncols=3,markerscale=1.6,handletextpad=.25)
    fig.savefig(W/'signals.png',dpi=330)
    plt.close(fig)


if __name__=='__main__':
    plot_cases()
    audit_model()
