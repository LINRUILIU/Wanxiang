const {chromium}=require("playwright"),path=require('path'), fs=require('fs'), {pathToFileURL}=require('url'),sharp=require('sharp');
const file=process.env.FILE||'pack/lecture.html';
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.EXE||'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--disable-extensions','--disable-background-timer-throttling']})
 const page=await browser.newPage({viewport:{width:1600,height:900}});
 let errors=[];page.on("pageerror",e=>{console.error(e);errors.push(String(e))});page.on('console',msg=>{if(!['debug','log'].includes(msg.type()))console.log(msg.type(),msg.text().substring(0,200))});
 let net=[];page.on("request",request=>{if(request.url().startsWith('http'))net.push(request.url())});
 await page.goto(pathToFileURL(path.resolve(file)).href);
 await page.waitForFunction(()=>window.projection?.ready&&window.projection.meta.clips.length===3&&window.projection.meta.clips.every(x=>x[0]>=2||x[2]),{},{timeout:12000});
 const meta=await page.evaluate(()=>window.projection.meta);
 console.log('loaded',meta.seconds,meta.loaded.length,'films',meta.clips);
 const lst=process.argv[2]?process.argv[2].split(',').map(Number):meta.loaded.filter(s=>s!==undefined&&s!==null).map(x=>x+1);
 const vals=process.argv[3]?process.argv[3].split(',').map(Number):[1];
 const root=process.argv[4]||'frames';
 fs.mkdirSync(root,{recursive:true});
 const report={};let bad=0;
 for(const j of lst){
  const idx=j-1;
  for(let val of vals){
    const t=val<=1?meta.durations[idx]*val:val;
    let {items,png}=await page.evaluate(async ([i,t])=>({items:await projection.sample(i,t),png:document.querySelector('canvas').toDataURL("image/png").split(',')[1]}),[idx,t]);
    let s=String(j).padStart(2,'0')+(vals.length>1?'_'+String(Math.round(val*100)).padStart(3,'0'):'');
    let name=path.join(root,s);
    let b=Buffer.from(png,"base64");
    fs.writeFileSync(name+'.png',b);
    await sharp(b).resize(960,540).png().toFile(name+'s.png');
    report[s]=items;
    let cut=items.filter(x=>x[1]<0||x[2]<0||x[3]>1920||x[4]>1080||x[5]<30);
    if(cut.length)console.log('CLIP',s,cut);
    for(let i=0;i<items.length;i++)for(let k=i+1;k<items.length;k++){
      let a=items[i],b=items[k];
      let ow=Math.min(a[3],b[3])-Math.max(a[1],b[1]),oh=Math.min(a[4],b[4])-Math.max(a[2],b[2]);
      if(ow>1&&oh>1&&Math.min(a[6],b[6])>30){bad++;console.log('OVERLAP',s,a[0],b[0],ow,oh)}}
    const zh=items.map(x=>x[0]).join('').match(/[\u4e00-\u9fa5]/g)?.length||0;
    if(zh>97)console.log('long:',s,zh)
  }
 }
 if(net.length||errors.length)throw Error(JSON.stringify({net,errors}));
 fs.writeFileSync(path.join(root,'inspect.json'),JSON.stringify(report));
 console.log('Frames',Object.keys(report).length,'collisions',bad);
 await browser.close();
})().catch(e=>{console.error(e);process.exit(1)})
