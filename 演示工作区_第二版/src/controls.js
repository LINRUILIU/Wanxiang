
// The projector has one visible control. Timing and rehearsal controls are keyboard-driven.
const wide=document.querySelector('#wide'),frames=[0,9,35],filmKeys=['stormflight','overhead','sundown'];
const seq=[0];for(const tm of dur)seq.push(seq.at(-1)+tm);
const hand=document.createElement('canvas');hand.width=W;hand.height=H;
const hc=hand.getContext('2d',{alpha:false});
let t0=0,canRun=false,auto=false,frozen=false,prevTime=0,startCross=-10000,hold=false,wasHidden=false,ready=false,ackId=null;
const budget=seq.at(-1), playRate=()=>1;
let sessionStart=0,completeAt=null;
const clampID=i=>Math.max(0,Math.min(dur.length-1,i));
const curClip=()=>vid[filmKeys[frames.indexOf(shot)]];
const curLoop=()=>ambient[filmKeys[frames.indexOf(shot)]];
const media=()=>[...Object.values(vid),...Object.values(ambient)];
// Only the weather clock may advance after a slide reaches its conclusion.
const weatherShots=new Set([...frames,12,13,14,22,25,32]);
let quietOff;
function rest(){document.body.classList.remove('quiet');clearTimeout(quietOff);quietOff=setTimeout(()=>{document.body.classList.add('quiet')},1150)}
document.addEventListener('pointermove',rest);
async function full(){try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen({navigationUI:'hide'})}catch(err){if(!document.fullscreenElement)document.documentElement.webkitRequestFullscreen?.()}rest()}
wide.addEventListener('click',e=>{e.stopPropagation();full();wide.blur()});
function drawFrame(i,v,mixIn=1){
  c.setTransform(1,0,0,1,0,0);c.globalAlpha=1;c.globalCompositeOperation="source-over";c.setLineDash([]);c.lineCap='round';
  captureLabels.length=0;c.save();(scenes[i]||function(){base();C(i+1,960,558,84,white)})(v);c.restore();
  if(mixIn<1)fade(1-mixIn,()=>c.drawImage(hand,0,0))
}
function syncMedia(reset=false){
  const live=curClip(),loop=curLoop(),settled=sec>=dur[shot];
  const active=settled?loop:live;
  for(const v of media())if(v!==active&&!v.paused)v.pause();
  if(live?.readyState>=1&&(reset||(!settled&&Math.abs(live.currentTime-sec)>.35))){
    const target=Math.max(0,Math.min(live.duration-.01,sec));
    if(Math.abs(live.currentTime-target)>.001)live.currentTime=target;
  }
  if(reset&&loop?.readyState>=1&&loop.currentTime>.001)loop.currentTime=0;
  if(!active)return;
  if(!testing&&!frozen&&!hold)active.play().catch(()=>{});
  else active.pause();
}
function snapshot(){hc.drawImage(screenCanvas,0,0);startCross=performance.now()}
function go(n,t=0,{dissolve=true}={}){
  if(!ready)return;
  if(dissolve)snapshot();else startCross=-10000;
  if(n===0&&t===0){sessionStart=performance.now();completeAt=null}
  else if(n!==dur.length-1||t<dur[n])completeAt=null;
  shot=clampID(n);sec=Math.max(0,Math.min(t,dur[shot]));lingerTime=0;
  frozen=testing=false;hold=document.hidden;prevTime=performance.now();syncMedia(true);
  drawFrame(shot,sec,dissolve?0:1);
  tell();
}
function act(key){
  if(!ready)return;
  switch(key){
   case 'next':if(shot<dur.length-1)go(shot+1);else if(sec<dur[shot])go(shot,dur[shot]);break;
   case 'prev':go(shot-1);break;
   case 'again':go(shot);break;
   case 'start':auto=false;go(0);break;
   case 'end':auto=false;go(dur.length-1);break;
   case 'timed':auto=!auto;if(auto)go(shot);break;
   case 'begin':auto=true;go(0);break;
   case 'pause':frozen=!frozen;prevTime=performance.now();syncMedia();break;
   case 'finish':auto=false;go(shot,dur[shot],{dissolve:false});break;
   case 'full':full();break;
  }
  tell()
}
const bindings={ArrowRight:'next',PageDown:'next',ArrowDown:'next',Enter:'next',Space:'next',ArrowLeft:'prev',ArrowUp:'prev',Backspace:'prev',PageUp:'prev',Home:'start',End:'end',KeyR:'again',KeyA:'timed',KeyP:'pause',KeyF:'full',KeyD:'finish'};
window.addEventListener('keydown',e=>{
 if(e.ctrlKey||e.altKey||e.metaKey||!bindings[e.code]||e.target===wide&&['Enter','Space'].includes(e.code))return;
 e.preventDefault();if(e.repeat)return;
 act(e.shiftKey&&e.code==='KeyA'?'begin':bindings[e.code]);
});
let touchX=0,touchY=0;
screenCanvas.addEventListener('pointerdown',event=>{if(event.button===0){touchX=event.clientX;touchY=event.clientY}});
screenCanvas.addEventListener('pointerup',event=>{
  if(event.button!==0)return;let dx=event.clientX-touchX,dy=event.clientY-touchY;if(Math.abs(dy)>80&&Math.abs(dy)>Math.abs(dx))return;
  if(Math.abs(dx)>48)act(dx<0?'next':'prev');else if(Math.abs(dy)<22)act(event.clientX<innerWidth*.18?'prev':'next');
});
function tell(){
  if(!ready)return;
  const done=shot===dur.length-1&&sec>=dur[shot];if(done&&completeAt===null)completeAt=performance.now();
  if(window.opener&&!window.opener.closed)window.opener.postMessage({event:'pvframe',index:shot,t:sec,auto,paused:frozen||hold,hidden:hold,done,elapsed:((completeAt??performance.now())-sessionStart)/1000},'*');
}
window.addEventListener('message',ev=>{
  if(!window.opener||ev.source!==window.opener||!ev.data||ev.data.event!=='pvkey')return;
  if(Number.isInteger(ev.data.jump)){auto=false;go(ev.data.jump)}else act(ev.data.key);
});
window.addEventListener('hashchange',()=>{const id=Number(location.hash.slice(1));if(Number.isInteger(id)&&id>0&&id<=dur.length){auto=false;go(id-1)}});
document.addEventListener('visibilitychange',()=>{if(testing||!ready)return;hold=document.hidden;prevTime=performance.now();syncMedia();tell()});
function tick(now){
  if(ready&&!testing&&!frozen&&!hold){
    const dt=Math.max(0,(now-prevTime)/1000);prevTime=now;
    if(sec<dur[shot]||auto){
       sec+=dt*playRate();
       if(sec>=dur[shot]){
         if(auto&&shot<dur.length-1){
           const r=Math.min(.5,sec-dur[shot]);go(shot+1,r);
         }else{sec=dur[shot];auto=false;syncMedia();tell()}
       }
       drawFrame(shot,sec,at(now-startCross,0,[5,20,22,24,25,26,31].includes(shot)?90:215));
    }else if(weatherShots.has(shot)||now-startCross<280){
       const prior=lingerTime;
       lingerTime+=dt;
       // Keep the static text and numerical results at the final story frame.
       // Use at most 30 redraws/s while a teacher is discussing the slide.
       if(now-startCross<280||Math.floor(prior*30)!==Math.floor(lingerTime*30))
         drawFrame(shot,sec,at(now-startCross,0,215));
    }
  }
  requestAnimationFrame(tick);
}
function loadPhoto(name){
 const a=im[name]=new Image();a.src=photos[name];return a.decode().catch(()=>{});
}
function loadFilm(name,loop=false){
 const key=loop?name+'-hold':name,bank=loop?ambient:vid;
 const v=bank[name]=document.createElement('video');v.muted=true;v.playsInline=true;v.preload='auto';v.autoplay=false;v.loop=loop;
 // Seek inside local files, with no dependence on a file server or CORS-enabled requests.
 const data=movies[key],bits=[];const start=data.indexOf(',')+1;
 for(let j=start;j<data.length;j+=131072){
   let chunk=atob(data.substring(j,j+131072)),b=new Uint8Array(chunk.length);
   for(let k=0;k<chunk.length;k++)b[k]=chunk.charCodeAt(k);bits.push(b)
 }
 const url=URL.createObjectURL(new Blob(bits,{type:'video/mp4'}));movies[key]=null;
 return new Promise(ok=>{
   v.onloadeddata=()=>{
     if(loop&&!v.still){
       const still=document.createElement('canvas');still.width=W;still.height=H;
       still.getContext('2d',{alpha:false}).drawImage(v,0,0,W,H);v.still=still;
     }
     ok(true)
   };
   v.onerror=()=>ok(false);v.src=url;v.load();setTimeout(()=>ok(false),4000);
 });
}
async function sample(i,t){
  testing=true;shot=clampID(i);sec=Math.min(dur[shot],Math.max(0,t));document.body.classList.add('quiet');clearTimeout(quietOff);
  lingerTime=0;
  for(const v of media())v.pause();
  let a=curClip();
  if(a&&a.readyState>=1&&a.duration>0){
    let pos=Math.min(sec,a.duration-.03);
    if(Math.abs(a.currentTime-pos)>.001||a.seeking)await new Promise(done=>{
      let tm=setTimeout(done,1600);a.onseeked=()=>{clearTimeout(tm);a.onseeked=null;done()};a.currentTime=pos
    })
  }
  drawFrame(shot,sec);return [...captureLabels];
}
const movieStats=bank=>Object.values(bank).map(f=>[f.readyState,f.duration,!!f.error]);
window.projection={get ready(){return ready},get meta(){return {index:shot,time:sec,auto,frozen,hold,durations:dur,seconds:budget,loaded:scenes.map((s,i)=>i),clips:movieStats(vid),loops:movieStats(ambient)}},sample,act,go};
const loadPair=name=>Promise.all([loadFilm(name),loadFilm(name,true)]);
async function boot(){
  base();
  let fs=[document.fonts.load('520 42px Beam','阴雨多云晴天96%'),document.fonts.load('550 72px Folio','05:45')];
  await loadPhoto('stormflight');texture('stormflight',0,0,W,H);
  const other=Object.keys(photos).filter(k=>k!=='stormflight').map(loadPhoto);
  await Promise.allSettled([...other,...fs,loadPair('stormflight')]);await document.fonts.ready;
  const qp=new URLSearchParams(location.search);auto=qp.has("auto");
  let index=parseInt(location.hash.slice(1)||qp.get('scene')||1,10)-1;
  shot=Number.isFinite(index)?clampID(index):0;sec=0;
  if(shot===9||shot===35)await loadPair(filmKeys[frames.indexOf(shot)]);
  ready=true;hold=document.hidden;
  sessionStart=prevTime=performance.now();syncMedia(true);rest();drawFrame(shot,0);requestAnimationFrame(tick);tell();ackId=setInterval(tell,330);
  for(const name of ['overhead','sundown'])if(!vid[name]){
    await loadPair(name);
    if(!testing&&curClip()===vid[name])syncMedia();
  }
}
boot();
