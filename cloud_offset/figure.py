"""Static scientific figure for the experiment notes. Reads only aggregate outputs."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
INK='#162F43'
MUTED='#496175'
GRID='#DAE3E7'
GREEN='#007560'
RED='#AF4022'
BLUE='#215C91'


def font(size,bold=False):
    f=Path('C:/Windows/Fonts')/('msyhbd.ttc' if bold else 'msyh.ttc')
    return FontProperties(fname=str(f),size=size) if f.exists() else FontProperties(
        family=['Noto Sans CJK SC','Microsoft YaHei','sans-serif'],size=size,weight='bold' if bold else 'normal')


def render():
    s=pd.read_csv(OUT/'forward_scores.csv').query('group=="all"').set_index(['kind','method'])
    p=pd.read_csv(OUT/'power_scores.csv').query('group=="all" and unit=="capacity" and base=="mean"').set_index('method')
    f=pd.read_csv(OUT/'rolling_filter_scores.csv').query('group=="all"').set_index('history')
    assert set(s.n)=={231} and set(f.n)=={231}
    fig=plt.figure(figsize=(10.25,6.85),dpi=160,facecolor='white')
    def label(x,y,t,size,color=INK,bold=False,ha='left'):
        fig.text(x,y,t,fontproperties=font(size,bold),color=color,ha=ha,va='center')
    label(.044,.941,'多云天的日均发电功率能预测多少？',19,bold=True)
    label(.044,.881,'9 个滚动窗口  /  231 个多云站日  /  横线为按日期分块重采样的 95% 区间',10.4,MUTED)
    def panel(bottom,height,rows,lim,ticks,name,units):
        label(.044,bottom+height+.054,name,12.5,bold=True)
        label(.955,bottom+height+.054,units,10.1,MUTED,ha='right')
        ax=fig.add_axes([.298,bottom,.535,height])
        ax.set_xlim(lim)
        ax.set_ylim(-.5,len(rows)-.5)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.set_xticks(ticks,[str(x)+'%' for x in ticks],fontproperties=font(9.1),color=MUTED)
        ax.tick_params(length=0,pad=5)
        for tick in ticks:
            ax.axvline(tick,color=GRID if tick else '#768B9B',lw=.8 if tick else 1.15,zorder=0)
        for i,(key,r,emph) in enumerate(rows):
            y=len(rows)-1-i
            cy=bottom+height*(y+.5)/len(rows)
            mid,lo,hi=(100*r[v] for v in ['r2','lower','upper'])
            pen=GREEN if lo>0 else RED if hi<0 else BLUE
            label(.044,cy,key,10.5,INK,emph)
            label(.955,cy,f'{mid:+.2f}%',11,pen,True,'right')
            ax.plot([lo,hi],[y,y],color=pen,lw=2.1 if emph else 1.5,solid_capstyle='round')
            ax.plot(mid,y,marker='D' if emph else 'o',ms=6.7 if emph else 5.6,color=pen)
    upper=[('仅用前 7 天','history'),('仅用预报的日均值','daily_nwp'),
           ('当天预报的日均值和形状','forecast'),('同样的预报再加前 7 天','forecast_history'),('冻结的 v2','v2')]
    panel(.516,.257,[(a,p.loc[k],k=='v2') for a,k in upper],(-13,42),[-10,0,10,20,30,40],
            '① 预测日均发电功率','相对按日长调整的多云均值，均方误差降幅')
    lower=[('只用历史做回归',s.loc['power','history'],False),
           ('预报和历史一起回归',s.loc['power','forecast_history'],False)]
    for name,day in [('用昨天做滤波',1),('用前 7 天做滤波',7)]:
        r=f.loc['cloud_only_'+str(day)]
        lower.append((name,dict(r2=r.mse_reduction,lower=r.mse_lower,upper=r.mse_upper),day==7))
    panel(.164,.206,lower,(-22,5),[-20,-15,-10,-5,0,5],
          '② 修正 v2 的日均功率偏差','相对保持 v2 原值的均方误差降幅')
    label(.044,.052,'两图各用自己的基准。正值表示误差下降，负值表示误差上升。区间跨过零时，改善方向仍不确定。',9.7,MUTED)
    fig.savefig(HERE/'evidence.png')
    plt.close(fig)


if __name__=='__main__':render()
