"""Compact 405-day replay dataset in 0.01 percent capacity units for inspection."""
from panel import *
import json

def main():
    labels=read('observed_states').set_index(['site','date']).process_ref
    traces={}
    for cut,train,p,y,frame in folds():
        post=posterior(p.ll,p.mass)
        scores=loss(p.powers,y.y[:,None,:])
        for i,case in frame.iterrows():
            allp=np.vstack([p.powers[i],y.y[i]])
            valid=np.flatnonzero(allp.max(0)>0)
            start,stop=valid[0],valid[-1]+1
            pack=np.rint(10000*allp[:,start:stop]).astype(int)
            key=case.date[5:]+' '+case.site
            assert key not in traces
            traces[key]=dict(s=int(start),v=pack.tolist(),
               e=scores[i].round(5).tolist(),a=int(labels.loc[case.site,case.date]),
               p=[p.q[i].round(7).tolist(),post[i].round(7).tolist()],
               i=[int(p.pick[i]),int(post[i].argmax())],y=int(p.p_last[i].argmax()),
               d=np.rint(1e4*(p.powers[i]-y.y[i]).mean(1)).astype(int).tolist())
            assert abs(scores[i,p.pick[i]]-case.Main)<1e-8
            assert abs(scores[i,post[i].argmax()]-case.NoHistory)<1e-8
    raw=json.dumps(dict(sorted(traces.items())),ensure_ascii=True,separators=(',',':'))
    assert len(traces)==405 and len(raw)<950000 and '<' not in raw
    (OUT/'curves.json').write_text(raw,encoding='utf-8')
    print(len(traces),'traces,',len(raw),'bytes')

if __name__=='__main__':main()
