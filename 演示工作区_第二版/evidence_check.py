"""Scope: items visible in the silent presentation. Compare them to the frozen inputs."""
from pathlib import Path
import json, time, numpy as np
W=Path(__file__).resolve().parent
read=lambda name:json.loads((W/name).read_text('utf-8-sig'))
data=read('src/data.json');q=data['q']
n=read('src/notes.json'); tm=read('src/timing.json')
assert len(n)==len(tm)==36 and sum(tm)==383
# Filter the two different datasets/units separately.
from math import isclose
z=np.array(q['SeasonalNaive']);pre=np.array(q['prev2']);y=np.array(q['y'])
assert abs(z[48]-4.359375)<1e-6 and abs(y[48]-1.680469)<1e-6
assert np.max(np.abs(q['w']*z+(1-q['w'])*pre-q['AutoRidge']))<5e-7
assert (np.array(q['gain'])>0).sum()==18 and len(q['D'])==32
assert (np.array(q['D'])<.169885).sum()==16
assert all(abs((np.array(q['D'])[np.argsort(q['order'])]-q['groupD']))<1e-6)
assert np.allclose(np.array(q['scenes']).mean(axis=1),q['scores'],atol=.0000002)
assert int(np.sum(np.array(q['revert'])>0))==26
assert np.argmin(data['bench'])==9 and np.argmax(data['order'])==2
p=np.array(data['A']);assert abs(1/(1-p[2,2])-4.54)<.005
assert np.allclose(p.sum(axis=1),1,atol=3e-7)
m=data['may']
assert len(data['dots'])==1095 and len(data['mapFit']['dot'])==327
# Spot-check the actual contour fit from the 109-day prefix, including the log axis.
H=np.array([m['mean'],np.log(m['sd'])])
likelihood=[]
for center,scale in zip(data['mapFit']['center'],data['mapFit']['transform']):
  d=np.linalg.solve(scale,H-center)
  likelihood.append(np.exp(-np.dot(d,d)/2)/np.linalg.det(scale))
assert np.allclose(np.array(likelihood)/max(likelihood),m['ell'],rtol=1e-4,atol=2e-6)
for ex in [m,data['sep']]:
    assert int(np.argmax(ex['posterior']))==0 and int(np.argmax(ex['flat']))==2
    for first,k in [('prior','posterior'),('freq','flat')]:
        post=np.array(ex[first])*np.array(ex['ell'])
        assert np.max(abs(post/post.sum()-ex[k]))<5e-6
    # Both examples are C (25 MW). Compare all 96 values to the observed absolute error.
    for j,subscript in enumerate([2,0]):
        p=np.array(ex['power'][subscript])
        assert abs(np.mean(abs(p-ex['actual']))/25*100-ex['err'][j])<.00001
assert len(data['decisions'])==675 and sum(len(g) for g in data['weaves'])==675
for name in ('rounds','siteMetrics'): assert np.max(abs(np.mean(data[name],axis=0)-np.array(data['overall'])))<1e-6
o=np.array(data['decisions'])
assert (int(sum(o[:,1]>0)),int(sum(o[:,1]<0)),int(sum(abs(o[:,3])==2)),int(sum(o[:68,1]!=0)))==(11,3,13,12)
assert (np.diff(o[:,0])>=0).all() and sorted(map(int,o[:,2]))==list(range(675))
k=np.array(data['share'])
assert np.allclose(k[:,1]+k[:,2],k[:,3]) and round(k[1,0]*k[1,3]/np.dot(k[:,0],k[:,3])*100,1)==58.1
s=np.array(data['sim']);assert s.shape==(2,64,3) and (s[:,:,2]<s[:,:,0]).sum()==127
# Count spoken CJK syllables, excluding pauses at punctuation.
han=lambda a:sum(0x3400<=ord(b)<0xa000 for b in a)
pace=[]
for i,row in enumerate(n):
    starts=[t for t,_ in row['parts']]+[tm[i]]
    assert all(t<end for t,end in zip(starts,starts[1:]))
    pace.extend([han(l)/(starts[j+1]-starts[j]) for j,(t,l) in enumerate(row['parts'])])
count=sum(han(l) for row in n for t,l in row['parts'])
out={'readings':len(n),'duration':sum(tm),'characters':count,'chars_per_min':count*60/sum(tm),'fastest_chars_per_second':max(pace),'conditions':'passed'}
(W/'qa'/'evidence-check.json').write_text(json.dumps(out,indent=2),'utf8')
print(out)
