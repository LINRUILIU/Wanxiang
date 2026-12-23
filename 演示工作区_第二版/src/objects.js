// A few shared materials. Every shot uses its own coordinates.
const forest='#073f39',jade='#07584c',cedar='#512319',warm='#f5e6cd',cream='#fff4d8',rust='#aa3521',rose='#ac3c2b',
  sea='#b9dfd1',pearl='#edf5ef',peach='#ffb08d',saffron='#ffcb62',atlantic='#183c72',night='#081a31',indigo='#18264a',
  skyblue='#7cc5ff',leaf='#57e1bc',honey='#f2b64c',umber='#783319',charcoal='#202b2a',plum='#4b192c',vin='#842b2f',plains='#e7eee2';
const DAY=D.may, ALT=D.sep, QB=D.q;
const FP=(n,k=2)=>fmt(n,k)+'%', ordinal=[0,1,2], cities=['A','B','C'];
const fixedCol=(temp,colA=gold,colB=teal)=>temp?colA:colB;
function textline(s,x,y,sz=61,col=ink,align='left',wt=690){T(s,x,y,sz,col,wt,align,true)}
function sceneLead(s,x,y,sz,col,align='left'){T(s,x,y,sz,col,670,align)}
function two(s,x,y,sz,col,h=1.32,align='left',weight=650){s.split('|').forEach((v,i)=>textline(v,x,y+sz*h*i,sz,col,align,weight))}
function when(t,t0,draw,len=.38){fade(at(t,t0,t0+len),draw)}
function rise(t,t0,draw,dy=16,len=.54){let k=fast(t,t0,t0+len);if(k>.002)fade(k,()=>move(0,(1-k)*dy,draw))}
function shadow(x,y,blur,color,cb){c.save();c.shadowBlur=blur;c.shadowOffsetX=x;c.shadowOffsetY=y;c.shadowColor=color;cb();c.restore()}
function oval(x,y,rx,ry,col,outline,lw=1,turn=0){if(rx<.01||ry<.01)return;c.beginPath();c.ellipse(x,y,rx,ry,turn,0,TAU);if(col){c.fillStyle=col;c.fill()}if(outline)stroke(outline,lw)}
function radial(x,y,r,stops){let g=c.createRadialGradient(x,y,0,x,y,r);for(let [p,b]of stops)g.addColorStop(p,b);return g}
function beam(x,y,u,v,clr,w=4,sz=19){
 let a=Math.atan2(v-y,u-x);line(x,y,u-.69*sz*Math.cos(a),v-.69*sz*Math.sin(a),clr,w);
 move(u,v,()=>poly([[0,0],[-sz,-.52*sz],[-sz,.52*sz]],clr),a)
}
function numeric(n,x,y,size,col,align='left',wt=630){T(n,x,y,size,col,wt,align,true)}
function arc0(x,y,r,lo,hi,col,w,cap='butt'){if(hi-lo<.0001)return;c.beginPath();c.arc(x,y,r,lo,hi);stroke(col,w,[],cap)}
function fromPolar(x,y,r,phi){return [x+r*Math.cos(phi),y+r*Math.sin(phi)]}
function maskDisc(x,y,r,draw){c.save();c.beginPath();c.arc(x,y,r,0,TAU);c.clip();draw();c.restore()}
function markLine(p0,p1,t,f,sz=6){if(t>.0)line(...p0,...sweep(p0,p1,t),f,sz)}
function flipText(a,b,x,y,sz,col,k,align='left'){
 const h=sz*1.14,dy=sz*.91;
 clip(x-(align==='right'?sz*10:sz*.08),y-dy,sz*10+.14*sz,h,()=>{
    N(a,x,y+h*k,sz,col,align,570);N(b,x,y-h*(1-k),sz,col,align,570);
 })
}
function mesh(x,y,w,h,size,col,major=false){
 clip(x,y,w,h,()=>{for(let n=0;n<=w/size;n++)line(x+n*size,y,x+n*size,y+h,col,major&&n%5===0?2:1);
 for(let n=0;n<=h/size;n++)line(x,y+n*size,x+w,y+n*size,col,major&&n%5===0?2:1)})
}
function coor(g,xR,vals,col,gridcol,sz=32){
 for(let val of vals){line(g.x(xR[0]),g.y(val),g.x(xR[1]),g.y(val),gridcol,1.8);R(val+'',g.x(xR[0])-19,g.y(val)+11,sz,col)}
}
function systemTime(g,col,sz=33){g.axis([[0,'00:00'],[24,'06:00'],[48,'12:00'],[72,'18:00'],[95,'23:45']],col,sz)}
function named(s,l,r,x,y,col,sz=37){T(s,x,y,sz,col);C(l,x+205,y,sz,col);R(r,x+480,y,sz,col)}
function cadence(t,start,duration=1.46){return ease(lin(t,start,start+duration))}
function keyframe(v){return Math.max(.001,Math.min(1,v))}
function keyband(x,y,w,h,m,clr){rect(x,y,w*m,h,clr)}
function curved(x1,y1,x2,y2,rad,color,width){
 let dy=y2-y1,dx=x2-x1,l=Math.hypot(dx,dy);if(l<.001)return;
 c.beginPath();c.moveTo(x1,y1);c.quadraticCurveTo((x1+x2)*.5-rad*dy/l,(y1+y2)*.5+rad*dx/l,x2,y2);stroke(color,width)
}
function sceneMask(x,y,w,h,g,fn){
 clip(x,y,w,h,()=>{rect(x,y,w,h,g);fn()})
}
function fadeInPlace(t,t0,cb){let k=at(t,t0,t0+.46);if(k>0)fade(k,cb)}
function skyGlass(i,x,y,r,t,glowColor,bezel=true){
 let skyTime=t+lingerTime;
 let img=skyNames[i],zo=(i===2?1.11:1.17),u=r*Math.min(zo-1,.103*Math.sin(.18*skyTime+i*2.12)+.02);
 shadow(1,.068*r,.17*r,'#010b2360',()=>dot(x,y,r,'#152f48'));
 maskDisc(x,y,r,()=>{
   texture(img,x-r*zo+u,y-r*zo+r*.04*Math.cos(skyTime*.38),2*r*zo,2*r*zo);
   if(i===0){rect(x-r,y-r,2*r,2*r,ls(0,y-r,0,y+r,[[0,'#102c4598'],[.7,'#18466d27'],[1,'#4275af00']]));rain(x-r,y-r,r*2,r*2,t,.54)}
   let ref=radial(x-r*.17,y-r*.20,r*1.25,[[0,'#00304000'],[.58,'#00222c00'],[.76,'#0c1c373d'],[.9,'#0112269c'],[.984,'#6c89a598'],[1,'#eefeffc5']]);dot(x,y,r,ref);
   oval(x-r*.27,y-r*.68,.47*r,.14*r,ls(x,y-r,x,y-.52*r,[[0,'#ffffffbf'],[1,'#ffffff00']]),null,0,-.354);
   arc0(x,y,r*.943,3.44,4.61,'#e3f6ff8e',r*.014,'round');arc0(x,y,r*.93,.46,1.57,glowColor+'a6',.019*r,'round');
 });
 if(bezel)dot(x,y,r,null,ls(x-r,y-r,x+r,y+r,[[0,'#fff4d8'],[.32,'#777361'],[.5,'#eed08a'],[.74,'#6a5541'],[1,'#e1f9fb']]),Math.max(2,r*.024));
}
function toneBG(col,light,x=960,y=460,r=1560){
 rect(0,0,W,H,radial(x,y,r,[[0,light],[1,col]]));rect(0,0,W,H,grain)
}
function sideShade(isLeft=true,alpha=.82){
 let g=ls(isLeft?0:W,0,isLeft?W:0,0,[[0,'#051325f0'],[.33,'#0615299d'],[.67,'#08162408'],[1,'#08162400']]);fade(alpha,()=>rect(0,0,W,H,g))
}
function sunDisc(x,y,r,clr=gold){
  dot(x,y,r,radial(x-.27*r,y-.28*r,1.35*r,[[0,'#fff6b5'],[.69,clr],[1,'#f09346']]))
}
function shadeGlass(x,y,w,h,degree){
 let g=ls(x+w*degree-w*.5,y,x+w*degree+w*.5,y+h*.5,[[0,'#ffffff00'],[.37,'#fffde41c'],[.45,'#fffde452'],[.48,'#efe7de00'],[.60,'#efe7de15'],[.7,'#fff8cf00']]);rect(x,y,w,h,g)
}

