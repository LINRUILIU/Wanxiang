"""Fixed calendars and independent day-ahead inputs for v3. Positive gains favor v3."""
from pathlib import Path
import os,sys,json,hashlib
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
FIX=ROOT/'mechanism'
STUDY=ROOT/'research'
OUT=HERE/'results'
DIST=HERE/'candidate'
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(FIX))
import panel,lock
from panel import np,pd,N,DEV,CHECK,KEYS,SEED,load_data,prefix,arrays,sites,v2,forecast,loss,rows
from common import KNOWN
from design import make_input,Truth
from paired import circular_weights
NAMES=('阴雨','多云','晴天')

def save(table,name,folder=OUT):
    f=pd.DataFrame(table)
    folder.mkdir(parents=True,exist_ok=True)
    f.to_csv(folder/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.12g')
    return f

def dump(data,path):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')

def load(name,folder=OUT):
    return pd.read_csv(folder/(name+'.csv'))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def schedule(stage):
    if stage=='new':
        t=pd.read_csv(FIX/'results/next_windows.csv')
        assert len(t)==270 and t.date.nunique()==90
    else:
        assert stage in ('dev','review')
        t=pd.read_csv(STUDY/'results/paired_cases.csv',usecols=KEYS+['phase'])
        t=t[t.phase.eq('dev')==(stage=='dev')].copy()
        assert len(t)==(300 if stage=='dev' else 105)
        t['offset']=(pd.to_datetime(t.date)-pd.Timestamp('2025-01-01')).dt.days-t.cut
    assert set(t.cut)==set(DEV if stage=='dev' else CHECK)
    assert not t.duplicated(['site','date']).any()
    assert t.groupby(['cut','date']).size().eq(3).all()
    assert t.offset.between(7,31).all()
    return t.sort_values(KEYS,ignore_index=True)

def split(df,t):
    # No joined target-day weather or power columns are passed into prediction.
    table={s:b.reset_index(drop=True) for s,b in df.groupby('site',sort=True)}
    pairs=[];observed=[]
    for row in t.itertuples(index=False):
        i=(row.cut+row.offset)*N
        b=table[row.site]
        hist=b.iloc[i-7*N:i].copy()
        today=b.iloc[i:i+N].copy()
        assert str(today.time.iloc[0].date())==row.date
        assert len(hist)==7*N and len(today)==N
        assert hist.time.iloc[-1]+pd.Timedelta(minutes=15)==today.time.iloc[0]
        pairs.append((hist,today[KNOWN].copy()))
        observed.append(today)
    return pairs,observed

def targets(observed):
    return Truth(*arrays(pd.concat(observed,ignore_index=True))[2:])

def prepare(stage):
    cal=schedule(stage)
    d=load_data(205 if stage=='dev' else 365)
    for cut,t in cal.groupby('cut',sort=True):
        train=prefix(d,int(cut))
        pairs,observed=split(d,t)
        assert all(h.time.iloc[0]>train.time.max() and f.time.iloc[0]>h.time.max() for h,f in pairs)
        yield int(cut),train,pairs,observed,t.reset_index(drop=True)

def frozen(train,pairs):
    m=v2.fit(train)
    mass=panel.state_train(m,train).mean(0)
    x=make_input(pairs)
    return forecast(m,x,mass)

def verify_v2(frame):
    old=pd.read_csv(STUDY/'results/paired_cases.csv')
    m=frame.merge(old[KEYS+['Main']],on=KEYS,how='left',validate='1:1')
    new=frame.cut.isin(CHECK)&~frame.date.isin(old.date)
    if new.any():
        assert new.all() and m.Main.isna().all()
        assert set(frame.date).issubset(schedule('new').date)
    else:
        np.testing.assert_allclose(m.v2,m.Main,atol=1e-8,rtol=0)

def old_tail():
    t=pd.read_csv(FIX/'results/budget_days.csv')
    out=[]
    for group,u in [('all',t),('dev',t[t.phase=='dev']),('review',t[t.phase!='dev'])]:
        for frac in (.01,.05,.1,.25,1.):
            k=int(np.ceil(len(u)*frac));q=u.nlargest(k,'Main')
            out.append(dict(group=group,fraction=frac,n=k,mean=q.Main.mean(),mass=q.Main.sum()/u.Main.sum(),
                    disagreements=(q.pred!=q.process_ref).sum(),
                    **{name:(q.process_ref==j).sum() for j,name in enumerate(NAMES)}))
    return save(out,'v2_tail')

def verify_calendars():
    lock.verify()
    groups=[schedule(stage) for stage in ('dev','review','new')]
    assert pd.concat(groups).date.nunique()==225
    assert all(set(a.date).isdisjoint(set(b.date)) for i,a in enumerate(groups) for b in groups[i+1:])
    allkeys=pd.concat(groups)[KEYS+['offset']]
    assert len(allkeys)==675 and allkeys.groupby('cut').size().eq(75).all()
    print('v2 verified. Dates:',[g.date.nunique() for g in groups])

if __name__=='__main__':
    verify_calendars()
    print(old_tail().round(5).to_string(index=False))
