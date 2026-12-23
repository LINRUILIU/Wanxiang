from pathlib import Path
import sys,re,io,json,base64,hashlib,time
W=Path(__file__).resolve().parent
S=W/'src'
P=W/'pack'
A=W/'art'
sys.path.insert(0,str(W/'lib'))
from fontTools import subset
from fontTools.ttLib import TTFont
P.mkdir(exist_ok=True)
def fontcss(content,ev='lecture'):
    # Preserve script-specific OpenType features and variable weights.
    license=Path("C:/texlive/2026/texmf-dist/doc/fonts/alegreya/OFL.txt").read_text(encoding="utf8").split('\n',1)[1]
    fnt=[]
    for name,fam in [('Folio','NotoSerifSC-VF'),('Beam','NotoSansSC-VF')]:
        f=Path('C:/Windows/Fonts/'+fam+'.ttf')
        chars=''.join(sorted(set(content+'气温上一时刻实际前天昨日今天晴雨判别乘积秒归一三高加权云端指数钟降点率光日影站址°%⁺⁻ΔσμδαβαρθελΣ×⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉ᵀ≃≈≠⇌≥≤→↓↑−…∑∣−·″⁄⊕÷0000 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz年月日天阴雨多云晴站功率实测预测气象辐照度天气前昨日三态光伏历史同刻误差次日均标准秒分个观测站次级照，。：（）％〔〕【】· ×÷−＋＝°→≈≥≤ΔαβπσχΣ∝²⁻¹′−±°∑ …–-:,.%/=()+<>[] ')))
        sig=hashlib.sha1(chars.encode()).hexdigest()[:14]
        store=W/'qa'/f'{ev}-{name}-{sig}.woff2'
        if not store.exists():
            ft=TTFont(f)
            opts=subset.Options()
            opts.name_IDs=[0,1,2,4,5,6,13,14,16,17]
            opts.layout_features=['kern','liga','calt','locl','tnum','pnum']
            opts.recalc_timestamp=False
            sub=subset.Subsetter(options=opts)
            sub.populate(text=chars)
            sub.subset(ft)
            ft.flavor='woff2'
            ft.save(store)
        woff=base64.b64encode(store.read_bytes()).decode()
        fnt.append('@font-face{font-family:'+name+';src:url("data:font/woff2;base64,'+woff+'") format("woff2");font-style:normal;font-weight:100 900;font-display:block}')
    return '/* Noto Sans SC © 2014-2021 Adobe (http://www.adobe.com/), with Reserved Font Name "Source".\nNoto Serif SC © 2017-2023 Adobe (http://www.adobe.com/).\n'+license+'*/\n'+'\n'.join(fnt)
def readfile(file):return (S/file).read_text(encoding="utf8")
def encode(file,mime):return 'data:'+mime+';base64,'+base64.b64encode(file.read_bytes()).decode()
def build():
    names=['draw.js','objects.js','history.js','choice.js','signals.js','bayes.js','evaluation.js','controls.js']
    code='\n'.join(readfile(f) for f in names if (S/f).exists())
    h=readfile('frame.html')
    films=['stormflight','overhead','sundown']
    photos=films+['sunny7','storm2','broken7','evening1']
    asjson=lambda d:json.dumps(d,separators=(',',':'),ensure_ascii=False)
    bits={'FONTS':fontcss(code),'TIMES':readfile('timing.json'),'DATA':readfile('data.json'),'CODE':code,
          'PHOTOS':asjson({k:encode(A/(k+'.webp'),'image/webp') for k in photos}),
          'MOVIES':asjson({k+s:encode(A/'live'/(k+s+'.mp4'),'video/mp4') for k in films for s in ('','-hold')})}
    for k,a in bits.items():h=h.replace('{{'+k+'}}',a)
    file=P/'lecture.html'
    file.write_text(h,encoding="utf8")
    print(file,round(file.stat().st_size/1e6,2),'MB', 'runtime',sum(json.loads(bits['TIMES'])))
if __name__=='__main__':build()
