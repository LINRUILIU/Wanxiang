
// All geometry is in 1920 by 1080 projection space. Time is measured in seconds.
const W=1920,H=1080,TAU=Math.PI*2,PI=Math.PI;
const screenCanvas=document.querySelector("canvas");
let c=screenCanvas.getContext('2d',{alpha:false,desynchronized:false});
const paper="#f4f0e5",white="#fffaf0",ink="#10293b",navy="#091a27",deep="#071724",mute="#4e6874",slate="#b3c6cb",darkgrid="#344b59",grid="#c9d1ca",gold="#ffc45d",ochre="#a1530a",teal="#10796f",aqua="#62e2c6",blue="#64b6fb",cobalt="#245ab0",red="#cc533b",coral="#ff876a",WET=[blue,coral,gold],DRY=[cobalt,red,ochre],skyNames=['storm2','broken7','sunny7'],weather=['阴雨','多云','晴天'];
const im={},vid={},ambient={},scenes=[],captureLabels=[];
let testing=false,shot=0,sec=0,lingerTime=0;
const sat=x=>Math.max(0,Math.min(1,x)),lin=(v,a,b)=>sat((v-a)/(b-a)),ease=x=>x*x*(3-2*x),at=(v,a,b)=>ease(lin(v,a,b)),step=(v,a,b)=>{let x=lin(v,a,b);return x<.5?4*x*x*x:1-Math.pow(-2*x+2,3)*.5},mix=(a,b,t)=>a+(b-a)*t,fast=(v,a,b)=>1-Math.pow(1-lin(v,a,b),3),sweep=(a,b,t)=>a.map((x,i)=>mix(x,b[i],t)),fmt=(n,k=4)=>n.toFixed(k).replace('-','−'),pct=(n,k=2)=>fmt(n*100,k)+'%',num=(n)=>String(n).padStart(2,'0');
function rand(i){let x=Math.sin(i*12.913+85.21)*23771.87;return x-Math.floor(x)}
function fade(alpha,draw){if(alpha<=.0001)return;c.save();c.globalAlpha*=sat(alpha);draw();c.restore()}
function move(x,y,draw,rot=0,scale=1){c.save();c.translate(x,y);c.rotate(rot);c.scale(scale,scale);draw();c.restore()}
function rect(x,y,w,h,fill){c.fillStyle=fill;c.fillRect(x,y,w,h)}
function clip(x,y,w,h,draw){c.save();c.beginPath();c.rect(x,y,w,h);c.clip();draw();c.restore()}
function dot(x,y,r,col,stroke,lw=1){if(!(r>0))return;c.beginPath();c.arc(x,y,r,0,TAU);if(col){c.fillStyle=col;c.fill()}if(stroke){c.strokeStyle=stroke;c.lineWidth=lw;c.stroke()}}
function ring(x,y,r,f,col,w=4,s=-PI/2){if(f<=0||r<=0)return;c.beginPath();c.arc(x,y,r,s,s+f*TAU);stroke(col,w)}
function mark(x,y,R,i,col){if(R<=.05)return;if(i===0)dot(x,y,R,col);else if(i===1)poly([[x,y-R*1.24],[x+R*1.12,y+R*.81],[x-R*1.12,y+R*.81]],col);else rect(x-R*.86,y-R*.86,R*1.72,R*1.72,col)}
function stroke(col,lw=2,dash=[],cap='round'){c.lineWidth=lw;c.lineCap=cap;c.lineJoin="round";c.strokeStyle=col;c.setLineDash(dash);c.stroke();if(dash.length)c.setLineDash([])}
function poly(points,fill,col,w=2,dash=[]){if(!points.length)return;c.beginPath();c.moveTo(...points[0]);for(let i=1;i<points.length;i++)c.lineTo(...points[i]);if(fill){c.closePath();c.fillStyle=fill;c.fill()}if(col)stroke(col,w,dash)}
function line(x,y,xx,yy,col,lw=2,dash=[],cap='round'){c.beginPath();c.moveTo(x,y);c.lineTo(xx,yy);stroke(col,lw,dash,cap)}
function bend(x,y,xx,yy,col,width,dash=[],amt=.45){let d=(xx-x)*amt;c.beginPath();c.moveTo(x,y);c.bezierCurveTo(x+d,y,xx-d,yy,xx,yy);stroke(col,width,dash)}
function ls(x1,y1,x2,y2,stops){let g=c.createLinearGradient(x1,y1,x2,y2);for(let [pos,col]of stops)g.addColorStop(pos,col);return g}
function glow(x,y,r,col){let g=c.createRadialGradient(x,y,0,x,y,r);g.addColorStop(0,col);g.addColorStop(1,'transparent');rect(x-r,y-r,2*r,2*r,g)}
function T(s,x,y,size,col=ink,weight=500,align='left',serif=false,tracking=0){
  s=String(s);c.font=weight+' '+size+'px '+(serif?'Folio, "Noto Serif SC", "Songti SC", STSong, serif':'Beam, "Noto Sans SC", "Microsoft Yahei", "PingFang SC", sans-serif');
  c.textBaseline='alphabetic';c.textAlign=align;c.fillStyle=col;
  if(tracking)c.letterSpacing=tracking+'px';
  if(testing&&c.globalAlpha>.16){
    const m=c.measureText(s),tr=c.getTransform(),a=tr.transformPoint({x:x-m.actualBoundingBoxLeft,y:y-m.actualBoundingBoxAscent}),b=tr.transformPoint({x:x+m.actualBoundingBoxRight,y:y+m.actualBoundingBoxDescent});
    captureLabels.push([s,Math.round(a.x),Math.round(a.y),Math.round(b.x),Math.round(b.y),size,Math.round(c.globalAlpha*100)])
  }
  c.fillText(s,x,y);
  if(tracking)c.letterSpacing='0px';
}
function N(s,x,y,sz,col=ink,align='left',wt=550){T(s,x,y,sz,col,wt,align,true)}
function C(s,x,y,sz,col=ink,wt=500){T(s,x,y,sz,col,wt,'center')}
function R(s,x,y,sz,col=ink,wt=500){T(s,x,y,sz,col,wt,'right')}
function legend(s,x,y,col,txt,style=0,sz=36){
 if(style===2)dot(x+22,y-sz*.35,8,col);
 else line(x,y-sz*.35,x+54,y-sz*.35,col,5,style?[11,10]:[]);
 T(s,x+73,y,sz,txt,530);
}
function range(n,fn){return Array.from({length:n},(_,i)=>fn(i))}
function points(data,x,y,w,h,max,min=0,start=0,end=data.length-1){
 let r=[];for(let j=start;j<=end;j++)r.push([x+(j-start)*w/(end-start),y-h*(data[j]-min)/(max-min)]);return r
}
function pathSlice(arr,k=1,lo=0){
 let d=(arr.length-1),a=lo*d,b=k*d,q=[interp(arr,a)];
 for(let j=Math.floor(a)+1;j<b;j++)q.push(arr[j]);q.push(interp(arr,b));return q;
}
function interp(p,z){let m=Math.min(p.length-2,Math.max(0,Math.floor(z)));return sweep(p[m],p[m+1],z-m)}
function trace(p,col,width,k=1,sty=[],tip=0,lo=0){
 if(k<=lo)return;
 let a=(k===1&&lo===0)?p:pathSlice(p,k,lo);
 poly(a,null,col,width,sty);
 if(tip&&k<.999){let [x,y]=a[a.length-1];dot(x,y,tip,col);dot(x,y,tip+6,null,col,1.6)}
}
function area(p,col,y,k=1){
 if(k<=0)return;let a=pathSlice(p,k);poly([[a[0][0],y],...a,[a[a.length-1][0],y]],col)
}
function band(p,q,col,k=1,lo=0){
 if(k<=lo)return;let a=pathSlice(p,k,lo),b=pathSlice(q,k,lo);poly([...a,...b.reverse()],col)
}
function onDot(x,y,col,bg,r=10){dot(x,y,r,col,bg,3.5)}
function scaleX(x,w,y,max,ticks,col,sz=32,align=0){for(let [k,txt]of ticks){let l=x+w*k/max;line(l,y,l,y+10,col,2);T(txt,l,y+58,sz,col,460,align&&k==0?'left':align&&k==max?'right':'center')}}
function dashLabel(txt,x,y,strokeColor,txtColor,sty=0,sz=35){line(x,y-sz*.34,x+60,y-sz*.34,strokeColor,5,sty?[15,12]:[]);T(txt,x+79,y,sz,txtColor,540)}
function texture(key,x,y,w,h){let a=im[key];if(!a||!a.naturalWidth)return;let z=Math.max(w/a.width,h/a.height);let ww=w/z,hh=h/z;c.drawImage(a,(a.width-ww)/2,(a.height-hh)/2,ww,hh,x,y,w,h)}
function film(key){
 const a=vid[key],loop=ambient[key];
 const ready=v=>v&&v.readyState>=2&&!v.seeking;
 // While the browser seeks across a loop seam, never show the sunny opening
 // or a stray frame from the camera move underneath the weather.
 if(!testing&&sec>=dur[shot]&&loop?.still)c.drawImage(ready(loop)?loop:loop.still,0,0,W,H);
 else if(ready(a))c.drawImage(a,0,0,W,H);
 else texture(key,0,0,W,H);
}
function skyDisc(k,x,y,r,col){
  if(r<1)return;c.save();c.beginPath();c.arc(x,y,r,0,TAU);c.clip();texture(skyNames[k],x-r,y-r,2*r,2*r);
  if(k==0){let g=ls(0,y-r,0,y+r,[[0,'#001a3e55'],[1,'#37659214']]);rect(x-r,y-r,2*r,2*r,g)}
  c.restore();if(col)dot(x,y,r,null,col,3);
}
const fiber=document.createElement("canvas");fiber.width=384;fiber.height=384;
{let z=fiber.getContext('2d'),dat=z.createImageData(384,384);for(let j=0;j<dat.data.length;j+=4){let a=rand(j);dat.data[j]=dat.data[j+1]=dat.data[j+2]=a<.5?255:0;dat.data[j+3]=Math.floor(Math.abs(a-.5)*8)}z.putImageData(dat,0,0)}
const grain=c.createPattern(fiber,'repeat');
function base(col=navy){rect(0,0,W,H,col);rect(0,0,W,H,grain)}
function orbFlow(p1,p2,thick1,thick2,col,curv=.52){
 let [x,y]=p1,[u,v]=p2,r=(u-x)*curv;
 c.beginPath();c.moveTo(x,y-thick1/2);c.bezierCurveTo(x+r,y-thick1/2,u-r,v-thick2/2,u,v-thick2/2);
 c.lineTo(u,v+thick2/2);c.bezierCurveTo(u-r,v+thick2/2,x+r,y+thick1/2,x,y+thick1/2);c.closePath();c.fillStyle=col;c.fill()
}
function rain(x,y,w,h,t,opacity=1){
  t+=lingerTime;
  fade(opacity,()=>{clip(x,y,w,h,()=>{for(let i=0;i<230;i++){let k=rand(10*i+12),py=(rand(i*7+161)+t*(.33+.48*k))%1,px=(rand(i*13)+.13*(1-py))%1;line(x+px*w,y+py*h,x+px*w-3.5,y+py*h+12+17*k,'#b7ddff42',1.5*k+.35)}})})
}
function caption(who,val,x,y,col,s=78,a='left'){T(who,x,y,36,col,520,a);N(val,x,y+s+22,s,col,a)}
function segmentDate(index){return num(Math.floor(index/4))+':'+num((index%4)*15)}
function fig(x,y,w,h,low,high,maxy,miny=0){const fx=k=>x+w*(k-low)/(high-low),fy=v=>y-h*(v-miny)/(maxy-miny);return {x:fx,y:fy,P:d=>points(d,x,y,w,h,maxy,miny,low,high),g:(vals,col)=>{for(let v of vals)line(x,fy(v),x+w,fy(v),col,1.7)},axis:(ticks,col,sz=32)=>scaleX(x,w,y,high-low,ticks.map(z=>[z[0]-low,z[1]]),col,sz)}}
