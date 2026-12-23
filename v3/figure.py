"""Standalone scientific figure for the local experiment log. Uses frozen summaries only."""
from protocol import *
from freeze import ASSESS
from diagnose import DIAG
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm


def draw(dst):
    font = next((f for f in ['Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei', 'PingFang SC']
                 if f in fm.get_font_names()), 'sans-serif')
    plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'font.size':12})
    dark, ink, muted = '#142F43', '#1F4154', '#476273'
    mix, tail, rest = '#126D76', '#FFD196', '#DFE9F0'
    fig = plt.figure(figsize=(10,5.7), dpi=165, facecolor='white')
    primary = load('primary',ASSESS).set_index('group')
    data = load('tail_budget',DIAG).query("selection=='v2' and percent==5").set_index(['group','subset'])
    fig.text(.037,.92,'v2 总误差中，最差 5% 的站日占多少？',fontsize=17,weight='bold',color=dark)
    fig.text(.037,.852,'三站按装机容量归一化，全天 96 个时段等权。各组按 v2 误差从大到小取前 5%，数量向上取整。',
             fontsize=11,color=muted)
    bars = fig.add_axes([.176,.592,.79,.211])
    bars.set(xlim=(0,1),ylim=(-.5,1.5))
    bars.axis('off')
    pairs = [('old','已知 405 站日'),('new','新增 270 站日')]
    for i,(key,label) in enumerate(pairs):
        y = 1-i
        bars.text(-.021,y,label,ha='right',va='center',fontsize=11.2,color=ink)
        end = data.loc[(key,'tail'),'mass2']
        cloud = data.loc[(key,'outside'),'cloud_mass2']
        left = 0
        for share,name,bg,fg in [(end,'尾部',tail,dark),(cloud,'其余多云',mix,'white'),
                                  (1-end-cloud,'其余阴雨和晴天',rest,dark)]:
            bars.barh(y,share,height=.77,left=left,color=bg,linewidth=0)
            label = f'{name}\n{share:.1%}' if name=='尾部' else f'{name}  {share:.1%}'
            bars.text(left+share/2,y,label,ha='center',va='center',color=fg,fontsize=11,linespacing=1.13)
            left+=share
        assert np.isclose(left,1.)
    fig.text(.037,.486,'v3 对全天 nMAE 的改善',fontsize=16,weight='bold',color=dark)
    fig.text(.037,.423,'单位为百分点。正值表示 v3 误差更小，横线为配对分块重抽的 95% 区间。',fontsize=11,color=muted)
    ax = fig.add_axes([.176,.181,.79,.201])
    ax.set(xlim=(-.009,.031),ylim=(-.52,1.52),yticks=[])
    ax.set_xticks([-.005,0,.005,.010,.015,.020,.025,.030],
                  ['−0.005','0','+0.005','+0.010','+0.015','+0.020','+0.025','+0.030'])
    ax.tick_params(axis='x',length=0,colors=muted,pad=7,labelsize=10.4)
    ax.spines[:].set_visible(False)
    ax.grid(axis='x',color='#E3EAEE',linewidth=.9)
    ax.axvline(0,color=ink,linewidth=1.1,linestyle='--')
    for i,(key,label) in enumerate(pairs):
        y = 1-i
        row = primary.loc[key]
        pigment = mix if row.lower>0 else ink
        ax.text(-.00984,y,label,ha='right',va='center',fontsize=11.2,color=ink)
        ax.errorbar(row.gain,y,xerr=[[row.gain-row.lower],[row.upper-row.gain]],fmt='o',color=pigment,
                    markersize=8,elinewidth=2.6,capsize=5,capthick=1.7,zorder=5)
        ax.text(row.upper+.001,y,f'{row.gain:+.5f}',ha='left',va='center',fontsize=11.6,color=pigment)
    fig.text(.037,.04,'已知组含开发数据。新增组有 5 个训练截点，区间只作稳定性参考。天气类别由实测序列事后推断。',
             fontsize=10.5,color=muted)
    fig.savefig(dst,metadata={'Software':'PV v3 experiment'})
    plt.close(fig)


if __name__=='__main__':
    draw(HERE/'v3_compare.png')
