const {chromium}=require('playwright'),{pathToFileURL}=require('url'),path=require('path'),fs=require('fs');
const delay=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{
 const root=process.argv[2]||'pack',url=pathToFileURL(path.resolve(root,'光伏预测.html')).href;
 const b=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});
 let pg=await b.newPage({viewport:{width:1600,height:900},offline:true});
 let errors=[],external=[];
 pg.on('pageerror',e=>errors.push(String(e)));pg.on('request',r=>{if(/^http/i.test(r.url()))external.push(r.url())});
 await pg.goto(url);await pg.waitForFunction(()=>projection.ready&&projection.meta.clips.length===3&&projection.meta.clips.every(v=>v[0]>=2));
 await pg.keyboard.press('Shift+A');
 let t0=Date.now(),clock=()=>Math.round(Date.now()-t0)/1000;
 await pg.evaluate(()=>{window.stat={began:performance.now(),seen:[],perf:[],n:0,last:performance.now(),end:null,err:[],readyFrames:[],movies:[]};
   function watch(t){let st=window.stat, m=projection.meta,i=m.index;
      if(!st.seen[i]){st.seen[i]=(performance.now()-st.began)*.001;st.perf[i]=[0,0,0];}
      const dt=t-st.last;st.last=t;st.perf[i][0]++;st.perf[i][1]=Math.max(st.perf[i][1],dt);if(dt>100)st.perf[i][2]++;
      if(m.hold||m.frozen)st.err.push([t,i,'held']);
      if([0,9,35].includes(i)&&m.time>.75&&m.time<m.durations[i]-.25&&!(st.perf[i][0]%30)){
          const movie=curClip();st.movies.push([i,m.time,movie.currentTime,movie.readyState,movie.paused])
      }
      if(!m.auto&&i===35&&m.time>=m.durations[i]){st.end=(performance.now()-st.began)*.001;return}
      if(t-st.began<399000)requestAnimationFrame(watch)
   }requestAnimationFrame(watch)
 });
 let last=-1;
 while(clock()<401){
   let state=await pg.evaluate(()=>({i:projection.meta.index,t:projection.meta.time,done:!!stat.end,e:stat.err.length,hold:projection.meta.hold}));
   if(state.i!==last||state.done){last=state.i;console.log(clock(),state.i+1,state.t.toFixed(2),state.done?'done':'',state.e)}
   if(state.done||state.hold)break;
   await delay(780);
 }
 let stats=await pg.evaluate(()=>window.stat);stats.external=external;stats.errors=errors;stats.wall=clock();
 fs.writeFileSync('qa/full-run.json',JSON.stringify(stats,null,2));
 console.log({duration:stats.end,frames:stats.perf.reduce((a,q)=>a+q[0],0),external,errors,seconds:stats.seen.map(k=>Math.round(k))});
 await b.close();
 if(!stats.end||stats.end>=400||external.length||errors.length||stats.err.length||stats.seen.length!==36)process.exit(1);
})().catch(err=>{console.error(err);process.exit(1)})
