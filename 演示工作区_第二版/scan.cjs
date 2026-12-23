const {chromium}=require('playwright'),{pathToFileURL}=require('url'),path=require('path'),fs=require('fs');
(async()=>{
 const b=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});
 const p=await b.newPage({viewport:{width:1440,height:810},offline:true}),js=[];
 p.on('pageerror',e=>js.push(String(e)));
 await p.goto(pathToFileURL(path.resolve(process.argv[2]||'pack','光伏预测.html')).href);
 await p.waitForFunction(()=>projection.ready&&projection.meta.clips.length===3&&projection.meta.clips.every(v=>v[0]>=2));
 let stats=await p.evaluate(async()=>{
  const fps=12,st=projection.meta,notes=[],errors=[];
  for(let i=0;i<st.durations.length;i++){
    const shot={n:i+1,han:0,labels:0,minfont:500,samples:0,margin:250};
    const begin=performance.now();
    for(let k=0;k<=Math.ceil(st.durations[i]*fps);k++){
      const t=k/fps,items=await projection.sample(i,t);
      shot.samples++;
      const h=items.map(x=>x[0]).join('').match(/[\u3400-\u9fff]/g)?.length||0;
      shot.han=Math.max(shot.han,h);shot.labels+=items.length;
      for(const [j,a] of items.entries()){
        shot.minfont=Math.min(a[5],shot.minfont);
        shot.margin=Math.min(shot.margin,a[1],a[2],1920-a[3],1080-a[4]);
        if(a[1]<0||a[2]<0||a[3]>1920||a[4]>1080||a[5]<30)errors.push([i+1,t,'bounds',a]);
        for(let r=0;r<j;r++){
          let z=items[r],w=Math.min(a[3],z[3])-Math.max(a[1],z[1]),u=Math.min(a[4],z[4])-Math.max(a[2],z[2]);
          if(w>1&&u>1&&Math.min(a[6],z[6])>30)errors.push([i+1,t,w,u,a[0],z[0]])
        }
      }
    }
    notes.push(shot)
  }
  return {notes,errors};
 });
 stats.js=js;
 fs.writeFileSync('qa/scan.json',JSON.stringify(stats,null,2));
 console.log('samples',stats.notes.reduce((a,n)=>a+n.samples,0),'labels',stats.notes.reduce((a,n)=>a+n.labels,0),'Han',Math.max(...stats.notes.map(s=>s.han)),'min size',Math.min(...stats.notes.map(s=>s.minfont)),'errors',js,stats.errors.length,stats.errors.slice(0,6));
 await b.close();
 if(js.length||stats.errors.length)process.exit(1)
})().catch(e=>{console.error(e);process.exit(1)})
