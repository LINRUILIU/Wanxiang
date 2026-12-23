const $=s=>document.querySelector(s),el=document.createElement.bind(document);
const N=notes.length, prefix=[0];times.forEach(t=>prefix.push(prefix.at(-1)+t));
const total=prefix[N],num=x=>String(x).padStart(2,'0'),clock=x=>num(Math.floor(x/60))+':'+num(Math.floor(x)%60);
const span=i=>clock(prefix[i])+' – '+clock(prefix[i+1]);
const para=(tag,content,cls='')=>{let a=el(tag);a.textContent=content;a.className=cls;return a};
const meanNote=i=>notes[i].parts.map(([k,t])=>{let p=el('p');p.append(para('time',num(k)+'″'),para('span',t));return p});
let page=Math.max(0,Math.min(N-1,(parseInt(location.hash.slice(1),10)||1)-1)),remote=null,last={},linked=false,pending=false,init=0;
const openNow=()=>remote&&!remote.closed;
function cmd(what){
 if(!openNow())return;
 remote.postMessage({event:'pvkey',...what},'*')
}
function liveStatus(on){
 linked=on;$('#desk').classList.toggle('connected',on);
 $('#elapsed').classList.toggle('show',on);
 $('#pop').textContent=on?'定位投影窗':'打开投影窗';
 $('#timed').classList.toggle('live',!!last.auto&&on);
 $('#timed').textContent=last.auto&&on?'改为手动':'从头连播';
 $('#restart').textContent=on?'重播本幕':'回到开头';
}
function progress(t=0){
 const n=notes[page],full=times[page],s=Math.min(full,Math.max(0,t));
 const fraction=100*s/full;
 $('#progress span').style.width=100*(prefix[page]+s)/total+'%';
 $('.bar span').style.width=fraction+'%';
 let beat=0;for(const [i,[sec]] of n.parts.entries())if(sec<=s)beat=i;
 [...$('#script').children].forEach((p,j)=>p.classList.toggle('now',j===beat&&linked));
 $('#tick').textContent=linked?clock(s>full-.02?full:s)+' / '+clock(full):'全程 '+clock(total);
 if(linked){
   $('#wall').textContent=clock(Math.max(0,last.elapsed||0));
   $('#wall').style.color=last.elapsed>=420?'#ac3b25':last.elapsed>=total?'#8a551e':'';
   const slack=Math.round(420-(last.elapsed||0)-(total-prefix[page]-s));
   $('#allowance').textContent=(slack<0?'预计超时 ':'机动 ')+clock(Math.abs(slack));
   $('#allowance').style.color=slack<0?'#ab3725':slack<12?'#8b4b19':'';
   $('#liveText').textContent=last.hidden?'投影不可见':last.paused?'已暂停':last.done?'已结束':last.auto?'定时播放':'手动翻页';
   $('#stop').textContent=last.paused?'继续':'暂停';$('#stop').disabled=!!last.hidden;
   $('#tip').textContent=last.hidden?'请保持投影窗口可见':last.paused?'按 P 继续':last.done?'讲解结束，按 P 可暂停流云':s>=full-.02?'本幕结束，按 → 翻页':last.auto?'本幕结束后自动翻页':'本幕结束后停留，按 → 翻页';
 }else{
   $('#liveText').textContent=pending?'连接中':'独立阅读';
   $('#tip').textContent='绿字为本幕开口秒数。用 ← → 翻稿。';
 }
}
function refLink(ref){
 const link=para('a',ref.title);link.href=ref.url;link.rel="noopener noreferrer";link.target="_blank";return link;
}
for(const r of Object.values(refs)){
 const li=el('li');li.append(para('strong','第 '+r.pages.join('、')+' 幕'),document.createTextNode(r.author+'　'),refLink(r),document.createTextNode('　'+r.year));$('#refs').append(li);
}
function show(i){
 page=Math.max(0,Math.min(i,N-1));let n=notes[page];
 $('#slot').textContent=span(page);$('#position').textContent=num(page+1)+' / '+N;
 $('#len').textContent=times[page]+' 秒';$('#topic').textContent=n.name;
 $('#still').src=stills[page];$('#still').alt=n.name+' · 终帧';
 $('#script').replaceChildren(...meanNote(page));
 $('#cue').textContent=n.cue;$('#why').textContent=n.source;
 $('#method').replaceChildren(...Object.values(refs).filter(r=>r.pages.includes(page+1)).map(r=>refLink(r)));
 $('nav').querySelector('[aria-current]')?.removeAttribute('aria-current');
 $('nav').children[page].setAttribute('aria-current','step');
 $('#prev').disabled=page===0;$('#next').disabled=page===N-1;
 $('#carry').textContent=page===N-1?'结束':'下一幕';
 $('#nextname').textContent=page===N-1?'保留最后画面，准备答疑':notes[page+1].name;
 document.querySelectorAll('.bar i').forEach(e=>e.remove());
 n.parts.slice(1).forEach(([v])=>{const a=el('i');a.style.left=100*v/times[page]+'%';$('.bar').append(a)});
 progress(0);
}
function seek(i){
 const to=Math.min(N-1,Math.max(0,i));
 if(linked&&openNow())cmd({jump:to});else show(to);
}
function launch(startTimed=false){
 if(openNow()){
    if(linked&&startTimed){cmd({key:'begin'});return}
    remote.focus();return;
 }
 init=performance.now();pending=true;
 const i=startTimed?0:page;
 remote=window.open(encodeURI('光伏预测.html')+(startTimed?'?auto':'')+'#'+(i+1),'_blank','popup=yes,width=1280,height=780,resizable=yes');
 if(!openNow()){
    pending=false;$('#tip').textContent='浏览器未打开新窗口，请允许此文件弹出投影窗口。';return;
 }
 progress(0)
}
function timed(){if(linked)cmd({key:last.auto?'timed':'begin'});else launch(true)}
function step(key){
 if(linked&&openNow())cmd({key});
 else switch(key){case 'next':seek(page+1);break;case 'prev':seek(page-1);break;case 'again':case 'start':seek(0);break;case 'end':seek(N-1);break;case 'begin':case 'timed':launch(true);break}
}
notes.forEach((n,i)=>{let btn=para('button',num(i+1));btn.title=n.name;btn.setAttribute('aria-label',num(i+1)+' '+n.name);btn.onclick=()=>seek(i);$('nav').append(btn)});
$('#pop').onclick=()=>launch();$('#print').onclick=()=>window.print();$('#timed').onclick=timed;
$('#prev').onclick=()=>step('prev');$('#next').onclick=()=>step('next');
$('#restart').onclick=()=>step('again');$('#stop').onclick=()=>step('pause');
document.addEventListener('click',e=>{if(e.target.closest('button')&&e.detail>0)e.target.closest('button').blur()});
window.addEventListener('message',ev=>{
 if(!remote||ev.source!==remote||ev.data?.event!=='pvframe'||!Number.isInteger(ev.data.index)||ev.data.index<0||ev.data.index>=N)return;
 const first=!linked,changed=last.auto!==ev.data.auto;pending=false;last=ev.data;
 if(first||changed)liveStatus(true);
 if(page!==last.index)show(last.index);
 progress(last.t)
});
setInterval(()=>{
 if(remote&&remote.closed){linked=pending=false;remote=null;last={};liveStatus(false);progress()}
 if(pending&&performance.now()-init>6000){$('#tip').textContent='未连接。请确认《光伏预测.html》和讲稿放在同一文件夹。'}
},500);
const keys={Space:'next',Enter:'next',ArrowRight:'next',ArrowDown:'next',PageDown:'next',ArrowUp:'prev',ArrowLeft:'prev',PageUp:'prev',Backspace:'prev',KeyA:'timed',KeyR:'again',KeyP:'pause',KeyD:'finish',Home:'start',End:'end'};
window.addEventListener('keydown',e=>{
 if(e.ctrlKey||e.altKey||e.metaKey||!keys[e.code]||(['Space','Enter'].includes(e.code)&&['BUTTON','SUMMARY'].includes(e.target.tagName)))return;
 if(e.repeat)return;e.preventDefault();step(e.code==='KeyA'&&e.shiftKey?'begin':keys[e.code]);
});
function documentPages(){
 for(let k=0;k<titles.length;k++){
   let sheet=el('section');sheet.className='folio';let hd=el('div');hd.className='page-title';
   let head=el('div');head.append(para('h2',titles[k]),para('div','次日光伏功率预测　／　刘睿霖　2453712','meta'));
   hd.append(head,para('span',clock(prefix[k*3])+' – '+clock(prefix[k*3+3]),'budget num'));sheet.append(hd);
   for(let i=3*k;i<3*k+3;i++){
     let n=notes[i],a=el('article'),left=el('div'),still=el('img');still.alt=n.name;still.src=stills[i];
     let cue=el('p');cue.className='cue';cue.append(para('b','画面'),document.createTextNode(n.cue));left.append(still,cue);
     let right=el('div'),label=el('div'),h=el('h3');label.className='shot';
     h.append(para('i',num(i+1)),document.createTextNode(n.name));
     label.append(h,para('time',clock(prefix[i])+' · '+times[i]+'″','num'));
     right.className='mouth';right.append(label,...meanNote(i));a.append(left,right);sheet.append(a);
   }
   let foot=el('div');foot.className='foot';
   foot.append(para('span','绿色秒数从本幕开始算起。只读右栏正文，全程 6 分 23 秒。'),para('span',num(k+1)+' / '+num(titles.length),'num'));sheet.append(foot);
   $('#manuscript').append(sheet);
 }
}
liveStatus(false);show(page);documentPages();
