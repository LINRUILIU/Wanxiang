const {chromium}=require('playwright'),{pathToFileURL}=require('url'),sharp=require('sharp'),fs=require('fs'),path=require('path');
const num=n=>('0'+n).slice(-2);
const notes=JSON.parse(fs.readFileSync('src/notes.json','utf-8'));
const times=JSON.parse(fs.readFileSync('src/timing.json','utf-8'));
const fmt=t=>num(Math.floor(t/60))+':'+num(t%60);
(async()=>{
 const b=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});
 const page=await b.newPage({viewport:{width:2520,height:1200},offline:true});
 let total=0,html='<!doctype html><html lang=zh-CN><head><meta charset="UTF-8"><style>*{box-sizing:border-box}html,body,figure{margin:0}body{color:#edf0e8;background:#121e28;padding:36px;display:grid;width:2520px;grid-template-columns:repeat(3,800px);column-gap:24px;row-gap:18px;font:550 27px/1.5 "Noto Sans SC","Microsoft Yahei",sans-serif}figure{width:800px;display:block}img{display:block;width:800px;height:450px}figcaption{height:75px;display:flex;align-items:center;padding:0 4px;gap:23px;font-size:28px;}i{color:#7ce3c5;font-variant-numeric:tabular-nums;font-style:normal;font-weight:680}time{margin-left:auto;font-feature-settings:"tnum";font:520 27px "Noto Serif SC",Georgia,serif;color:#c8d8dc}</style></head><body>';
 for(const [i,n] of notes.entries()){
   let buf=await sharp(path.join(process.env.FRAME_DIR||'frames',num(i+1)+'.png')).resize(800,450,{kernel:'lanczos3'}).png().toBuffer();
   html+='<figure><img src="data:image/png;base64,'+buf.toString('base64')+'"><figcaption><i>'+num(i+1)+'</i>'+n.name+'<time>'+fmt(total)+' – '+fmt(total+times[i])+'</time></figcaption></figure>';total+=times[i];
 }
 await page.setContent(html+'</body></html>');
 const result=await page.evaluate(async()=>{await document.fonts.ready;await Promise.all([...document.images].map(i=>i.decode()));return [...document.querySelectorAll('figcaption')].map(v=>[v.offsetWidth,v.scrollWidth,v.children[1].offsetHeight])});
 if(result.some(r=>r[0]!=r[1]||r[2]>55))throw Error(JSON.stringify(result));
 await page.screenshot({path:'pack/分镜总览.png',fullPage:true});
 await sharp('pack/分镜总览.png').resize(1250).png().toFile('qa/board-review.png');
 await b.close();console.log('sheet',total,result.length);
})().catch(e=>{console.error(e);process.exit(1)})
