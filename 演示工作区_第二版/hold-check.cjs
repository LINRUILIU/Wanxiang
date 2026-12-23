// Test real native MP4 loops, rather than seeking repeatedly through a paused clip.
const {chromium}=require('playwright'),path=require('path'),fs=require('fs');
const {pathToFileURL}=require('url'),assert=require('node:assert/strict');
(async()=>{
 const exe=process.env.EXE||'C:/Program Files/Google/Chrome/Application/chrome.exe';
 const b=await chromium.launch({executablePath:exe,headless:true});
 const pg=await b.newPage({viewport:{width:1440,height:810},offline:true});
 const errors=[],external=[],results=[];
 pg.on('pageerror',e=>errors.push(String(e)));
 pg.on('request',r=>{if(/^https?:/.test(r.url()))external.push(r.url())});
 const wait=ms=>pg.waitForTimeout(ms);
 const frame=()=>pg.evaluate(()=>{
   const cv=document.querySelector('canvas');
   const a=window.mini??=Object.assign(document.createElement('canvas'),{width:480,height:270});
   let ctx=a.getContext('2d',{willReadFrequently:true});
   ctx.drawImage(cv,0,0,480,270);
   const bytes=ctx.getImageData(0,0,480,270).data;
   let delta=0,changed=0,hash=0;
   for(let i=1;i<bytes.length;i+=4){
     const d=Math.abs(bytes[i]-(window.lastBytes?.[i]??bytes[i]));
     delta+=d;changed+=+(d>1);hash=(Math.imul(hash,31)+bytes[i])|0;
   }
   window.lastBytes=bytes;
   return {slide:shot+1,time:sec,ambient:lingerTime,position:curLoop()?.currentTime,
           playing:media().filter(v=>!v.paused).length,hash,changed,delta};
 });
 await pg.goto(pathToFileURL(path.resolve(process.argv[2]||'pack/lecture.html')).href);
 await pg.waitForFunction(()=>projection.ready&&media().length===6&&media().every(v=>v.readyState>=2),null,{timeout:15000});
 assert.equal(await pg.evaluate(()=>projection.meta.seconds),383);
 for(const i of [0,9,35]){
   if(i===9)await pg.evaluate(()=>projection.go(9));
   if(i===35)await pg.keyboard.press('End');
   await pg.waitForFunction(i=>shot===i&&sec>=dur[i]&&!!curLoop()?.currentTime,i,{timeout:17000});
   const m=await pg.evaluate(()=>({duration:curLoop().duration,loop:curLoop().loop,active:curClip().paused}));
   assert(m.loop&&m.active);
   const a=await frame();
   await wait(820);
   const z=await frame();
   assert.equal(a.time,z.time);assert.equal(a.playing,1);assert(z.changed>300);
   await pg.keyboard.press('p');await wait(120);const stop=await frame();
   await wait(370);const still=await frame();
   assert.equal(still.playing,0);assert.equal(still.hash,stop.hash);
   await pg.keyboard.press('p');
   await pg.waitForFunction(()=>curLoop().currentTime>curLoop().duration-.36);
   await pg.waitForFunction(()=>curLoop().currentTime<.5&&curLoop().currentTime>.06);
   const wrap=await frame();
   assert.equal(wrap.playing,1);assert.equal(wrap.time,a.time);
   assert.equal(wrap.slide,i+1);assert(wrap.ambient>=m.duration);
   await wait(665);const later=await frame();assert(later.changed>250);
   results.push({i:i+1,m,a,z,wrap,later});
   console.log('Held through all '+m.duration+' seconds',i+1,z.changed,later.changed);
 }
 for(const i of [12,13,14,22,25,32]){
   await pg.evaluate(i=>projection.go(i,dur[i],{dissolve:false}),i);
   await wait(180);const a=await frame();await wait(750);const z=await frame();
   assert.equal(a.time,z.time);assert.equal(a.playing,0);assert.notEqual(a.hash,z.hash);
   results.push({i:i+1,a,z});
 }
 await pg.keyboard.press('Home');await pg.keyboard.press('d');await wait(350);
 const last=await frame();assert.equal(last.time,9);assert.equal(last.playing,1);
 await pg.keyboard.press('r');await wait(500);
 assert(await pg.evaluate(()=>sec<1.5&&curLoop().paused&&!curClip().paused&&curClip().currentTime>0));
 await pg.keyboard.press('ArrowRight');await wait(330);
 assert.equal((await frame()).playing,0);
 await pg.keyboard.press('Shift+A');
 await pg.waitForFunction(()=>shot===1&&auto,null,{timeout:13000});
 assert.equal((await frame()).playing,0);
 await pg.evaluate(()=>projection.go(35,9.6));await wait(800);
 assert(await pg.evaluate(()=>!auto&&sec===10&&completeAt!==null&&!curLoop().paused));
 assert.deepEqual(errors,[]);assert.deepEqual(external,[]);
 fs.writeFileSync('qa/html/hold-'+path.basename(exe)+'.json',JSON.stringify({results,errors,external},null,2));
 console.log('Nine weather scenes, D, R, P, manual and automatic exits verified offline.');
 await b.close();
})().catch(err=>{console.error(err);process.exit(1)});
