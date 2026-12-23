from build import W,P,S,readfile,fontcss
from pathlib import Path
import json, base64,re,shutil,os
from io import BytesIO
from PIL import Image
def j(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))
def picture(i):
    a=Image.open(W/os.getenv('FRAME_DIR','frames')/f'{i:02d}.png').convert('RGB')
    a=a.resize((960,540),Image.Resampling.LANCZOS)
    io=BytesIO()
    a.save(io,format='webp',quality=86,method=5)
    return 'data:image/webp;base64,'+base64.b64encode(io.getvalue()).decode()
def create():
    slides=json.loads(readfile('notes.json'))
    times=json.loads(readfile('timing.json'))
    assert sum(times)==383 and len(slides)==len(times)==36
    for i,entry in enumerate(slides):
        assert entry['id']==i+1 and 0==entry['parts'][0][0]
        assert all(0<=item[0]<times[i] for item in entry['parts'])
    headings=['同一时刻，两次读数', '平均误差里的不同日子', '预报误差与历史信息', '三站评测与方法选择', '从状态数到转移概率', '由七日实测推到次日', '预报均值与短时波动', '从天气证据到辐照校正', '功率计算与两次改判', '全年滚动验证与消融', '历史发挥作用的条件', '多云误差与模拟复核']
    page=readfile('coach.html').replace('{{APP}}',readfile('coach.js')).replace('{{REFS}}',j(json.loads(readfile('refs.json')))).replace('{{TITLES}}',j(headings)).replace('{{NOTES}}',j(slides)).replace('{{TIMES}}',j(times))
    ff=fontcss(page+' ″／ 0123456789 · – ％ '+''.join(headings),'notes')
    page=page.replace('{{FONTS}}',ff).replace('{{STILLS}}',j([picture(i) for i in range(1,len(times)+1)]))
    (P/'逐幕讲稿.html').write_text(page,encoding='utf8')
    shutil.copyfile(P/'lecture.html',P/'光伏预测.html')
    spoken=''.join(s for n in slides for t,s in n['parts'])
    count=len(re.sub('[，。、“”、\\s]','',spoken))
    print('spoken',count,'elapsed',sum(times),'pace',round(count*60/sum(times),1))
    print('Script',len(page),'bytes')
if __name__=='__main__':create()
