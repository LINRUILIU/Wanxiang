
// III. The aligned lines are the two measured residuals, not the same array drawn twice.
scenes[17]=function(t){
 toneBG('#041621','#0c323d',1263,402,1602);
 let a=DAY,x=150,w=654;
 textline('两列预报里，藏着同一组短时起伏',87,116,63,white);
 R('C 站   5 月 19 日',1805,117,40,slate);
 const u=fig(x,485,w,207,0,95,31,18),v=fig(x,876,w,228,0,95,600);
 const z=fig(979,780,808,401,26,74,.83,-1);
 let day=fast(t,.04,1.19),q=at(t,.83,1.75),b=at(t,2.14,3.19),f=step(t,3.66,4.6);
 for(let j=0;j<2;j++){
   const g=j?v:u,COL=j?gold:aqua,r=g.P(j?a.f:a.t),p=g.P(j?a.irSmooth:a.tempc),yk=j?598:228;
   T(j?'辐照度预报   W/m²':'气温预报   °C',95,yk,39,COL,580);
   legend(j?'日照轮廓':'日周期',521,yk,slate,white,1,35);
   coor(g,[0,95],j?[0,250,500]:[20,25,30],slate,darkgrid);
   fade(q,()=>band(p,r,j?'#ffce7157':'#5dffe854'));
   trace(r,COL,5.4,.36+.64*day,[],7);trace(p,white,3.8,q,[12,8])
 }
 when(t,1.8,()=>{
   T('扣除平滑变化，再把白天的两条线调到同一尺度',960,239,37,white,510);
   mesh(976,306,822,500,46.4,'#87bab424',true);
   line(975,z.y(0),1793,z.y(0),'#70969b',2,[6,10]);
   z.axis([[26,'06:30'],[50,'12:30'],[74,'18:30']],slate,32);
 });
 const ir=z.P(a.detG.map(d=>d/a.signalFit[1])),te=z.P(a.detT);
 const curve=te.map(([x,y])=>[x,y-101*(1-f)]),curve2=ir.map(([x,y])=>[x,y+89*(1-f)]);
 if(b>0){
    clip(954,305,864,491,()=>{
       trace(curve,aqua,10,b,[],8);trace(curve2,gold,5.3,b,[12,12],8);
       let j=at(t,4.57,5.72);
       fade(4*j*(1-j),()=>{let [x,y]=interp(curve,j*47);line(x,306,x,792,white,2);onDot(x,y,white,night,10)});
    })
 }
 rise(t,4.67,()=>{T('两条曲线几乎完全重合。',92,1003,43,white,630);when(t,5.94,()=>R('白天用辐照预报校准气温残差，夜间沿用气温信号。',1809,999,40,aqua,550))});
};
scenes[18]=function(t){
 base('#f8f3e7');
 textline('用均值描述整体水平，用相邻差值衡量波动',83,121,61,ink);
 T('C 站   5 月 19 日      将共同信号归一化，再取对数几率，得到 z。',88,211,39,mute);
 let g=fig(108,590,1061,300,0,95,1.14,-1.25),q=g.P(DAY.z),k=at(t,.12,1.38);
 let mean=g.y(DAY.mean),az=q[38],bz=q[39],lens=fast(t,1.87,2.75);
 line(108,mean,g.x(95),mean,red,3,[12,8]);
 area(q,'#1779741a',mean,.28+.72*k);
 trace(q,teal,6,.28+.72*k,[],7);
 let x0=(az[0]+bz[0])/2,y0=(az[1]+bz[1])/2;
 let endpt=1437;
 fade(lens,()=>{
   let X=ag=>1498+(ag-38.5)*129,Y=u=>442-(u-.27)*451;
   let xx=(X(38)+X(39))*.5,ra=229;
   let g0=ls(x0,y0,endpt,577,[[0,'#266f6825'],[1,'#266f6807']]);
   poly([[x0-20,y0-38],[x0+20,y0+38],[1453,665],[1455,219]],g0);
   oval(x0,y0,26,52,null,rust,4,-.23);
   shadow(0,13,36,'#2037273d',()=>dot(xx,439,ra,white));
   maskDisc(xx,439,ra,()=>{
      mesh(xx-ra,439-ra,2*ra,2*ra,36,'#ddddd7');
      let qp=DAY.z.map((d,i)=>[X(i),Y(d)]);
      trace(qp,teal,9,1);line(...qp[38],...qp[39],rust,10);
      let rx=X(39)+33;
      for(let j of [38,39]){
        let [x,y]=qp[j];line(x,y,rx+18,y,rust,3,[8,6]);onDot(x,y,rust,paper,12)
      }
      line(rx,qp[38][1],rx,qp[39][1],rust,4);
      T('−0.374',xx-190,462,42,rust,630)
   });
   dot(xx,439,ra,null,jade,9);dot(xx,439,ra+9,null,'#ae925c',3);
   C('09:30 到 09:45',xx,742,40,ink,580);
   line(113,813,1164,813,'#869499',2)
 });
 when(t,2.21,()=>{onDot(...az,rust,paper,8);onDot(...bz,rust,paper,8)});
 when(t,.46,()=>{N('均值  '+fmt(DAY.mean,3),111,282,41,rust);g.axis([[0,'00:00'],[24,'06:00'],[48,'12:00'],[72,'18:00'],[95,'23:45']],mute,31)});
 const diff=DAY.z.slice(1).map((a,i)=>a-DAY.z[i]),h=at(t,3.47,4.69);
 diff.forEach((v,i)=>{
    let x=g.x(i+.5),p=fast(h*104,i,i+9);
    if(p>0)line(x,813,x,813-v*305*p,i===38?rust:v>=0?teal:'#647f8b',i===38?9:6,[],'butt')
 });
 rise(t,5.16,()=>{T('96 个点，取出 95 个相邻差值',98,1006,44,ink,560);
  T('差值的标准差',1309,876,41,ink,560);N(fmt(DAY.sd,3),1300,1002,113,jade,'left',650)});
};
function dayGlyph(r,j,x,y,w,h,k=1){
 let G=fig(x,y+h,w,h,0,95,1.22,-1.07),p=G.P(r.z),a=WET[j];
 line(x,G.y(r.mean),x+w,G.y(r.mean),'#cbdedd88',2,[7,7]);
 area(p,a+'28',G.y(r.mean),k);trace(p,a,6,k,[],6);
}
scenes[19]=function(t){
 toneBG('#0f152a','#25314e',964,330,1457);
 textline('均值相近，起伏仍能相差很大',85,129,62,white);
 T('每类取一个站日，预报信号的均值都接近零。',92,215,40,slate,510);
 let k=fast(t,.04,2.16);
 for(let j=0;j<3;j++){
    let r=D.twins[j],x=373+j*587,q=at(t,1.39,2.01),clr=WET[j];
    mark(x-64,318,19,j,clr);T(weather[j],x-21,338,51,clr,610);
    let n=r.day.split('.');
    C(r.site+' 站  '+Number(n[0])+' 月 '+Number(n[1])+' 日',x,412,35,slate);
    dayGlyph(r,j,x-246,433,492,236,.14+.86*k);
    C('均值  '+fmt(r.mean,3),x,741,40,white,510);
    rise(t,1.42+j*.13,()=>{C('波动',x,841,39,clr,550);N(fmt(r.sd,3),x,983,j===1?116:93,clr,'center',j===1?690:540)});
 }
 when(t,3.64,()=>{R('多云这天的起伏最大',1815,213,43,coral,600)});
};

// A single projection for both views. The first three shapes are the exact three station-days on the previous page.
const mapG=fig(173,837,1157,547,-5.3,5.3,.29,.10);
function dotfield(t,later=false){
 let g=mapG,riseAll=later?1:at(t,.39,1.02),fly=later?1:step(t,.03,.98),up=later?1:step(t,1.51,2.75),lo=later?1:at(t,2.86,3.59);
 let left=g.x(-.5),right=g.x(.5);
 const bg='#0f152a';
 for(let s of [-4,-2,0,2,4]){
    line(g.x(s),286,g.x(s),844,'#7ca5b231',1.6);C(s+'',g.x(s),896,34,slate)
 }
 C('信号均值',756,974,40,white);
 fade(up,()=>{
   coor(g,[-5.3,5.3],[.1,.15,.2,.25],slate,'#94b2b83a',32);
   T('波动',90,260,37,white,540)
 });
 line(173,844,1330,844,'#b7cace6e',2.3);
 if(!later)fade(lo,()=>{rect(left,277,right-left,562,'#f7eec920');for(let x of [left,right])line(x,277,x,837,'#f4eaca9e',2,[9,8])});
 let focus=later?at(t,.06,1.36):0;
 if(later){
   let mf=D.mapFit;
   // Draw contours on the original SD scale, transforming back from the log-SD used for the Gaussian.
   clip(172,281,1158,563,()=>{
     for(let j of ordinal){
       let mu=mf.center[j],L=mf.transform[j],clr=WET[j];
       for(let level of [2,1]){
          let pp=range(145,i=>{
            let phi=i*PI/72,c0=Math.cos(phi)*level,s0=Math.sin(phi)*level;
            let u=mu[0]+L[0][0]*c0,v=mu[1]+L[1][0]*c0+L[1][1]*s0;
            return [g.x(u),g.y(Math.exp(v))]
          });
          let k=at(t,.23+.26*j,1.02+.26*j);
          fade(k,()=>poly(pp,clr+'13',clr+(level===1?'da':'a4'),level===1?3.4:2.5,level===1?[]:[9,8]));
       }
     }
   })
 }
 let samples=later?D.mapFit.dot:D.dots;
 samples.forEach(([av,sd,j],i)=>{
   const x=g.x(av),a=up===1?1:at(t,1.25+rand(i)*.39,2.61+rand(i)*.31);
   let y=mix(773+rand(i*72+31)*45,g.y(sd),a);
   let h=.83-(Math.abs(av)>.5?.54:0)*lo;
   if(later)h=mix(.74,.45,focus);
   if(riseAll>.01){c.globalAlpha=h*riseAll;mark(x,y,5.7,j,WET[j]);c.globalAlpha=1}
 });
 if(!later){
   D.twins.forEach((d,j)=>{
     let x=mix(309+j*587,g.x(d.mean),fly),y=mix(318,mix(800-42*j,g.y(d.sd),up),fly),r=mix(19,10,fly);
     fade(1-at(t,3.27,4),()=>{dot(x,y,r+7,bg,white,2.5);mark(x,y,r,j,WET[j])})
   })
 }
}
scenes[20]=function(t){
 toneBG('#0f152a','#25314e',964,330,1457);
 textline('把全年 1,095 个站日放在一起',82,113,62,white);
 T('每个点代表一站一天，颜色区分实测记录推断的天气。',88,191,37,slate);
 dotfield(t);
 let i=at(t,1.3,2.9),mu=[.154,.224,.141];
 T('均值在 −0.5 到 0.5',1402,255,39,white,560);
 rise(t,2.1,()=>T('共 192 个站日',1402,321,40,white,580));
 when(t,2.29,()=>R('波动中位数',1818,416,34,slate));
 for(let j=0;j<3;j++){
   let y=495+j*122;
   mark(1419,y-11,15,j,WET[j]);T(weather[j],1463,y+3,40,WET[j],600);
   rise(t,2.56+j*.21,()=>N(fmt(mu[j],3),1817,y+6,62,WET[j],'right',j===1?720:500))
 }
 rise(t,5.04,()=>two('均值相近时，|多云的波动更大。',1388,882,51,cream,1.54));
};
scenes[21]=function(t){
 toneBG('#0f152a','#25314e',964,330,1457); let d=DAY,g=mapG;
 textline('回到 5 月 19 日，预报仍难分晴雨',84,114,62,white);
 T('用前 109 天的 327 个站日，为每类天气拟合均值与波动对数的二维高斯分布。',85,194,37,slate);
 dotfield(t,true);
 let x=g.x(d.mean),y=g.y(d.sd),p=fast(t,1.68,2.43);
 fade(p,()=>{
   line(173,y,x,y,white,2.7,[9,7]);line(x,y,x,844,white,2.7,[9,7]);
   dot(x,y,11,white,navy,4);dot(x,y,21+64*(1-p),null,cream,3.7);
   const a=205,b=342;
   T('C 站当日',a,b,37,white,600);
   shadow(0,1,9,navy,()=>N('(0.105, 0.148)',a,b+67,44,white));
   line(a+271,b+82,x-20,y-21,cream,2.6)
 });
 T('预报的相对似然',1413,287,40,white,570);
 for(let j=0;j<3;j++){
   let y=366+j*133,k=fast(t,2.11+.26*j,2.92+.26*j);
   mark(1426,y-15,14,j,WET[j]);T(weather[j],1463,y,37,WET[j],590);
   fade(k,()=>{N(fmt(d.ell[j]),1818,y+2,47,WET[j],'right');rect(1414,y+26,395,11,'#819dc053');rect(1414,y+26,Math.max(1,k*d.ell[j]*395),11,WET[j])})
 }
 rise(t,4.03,()=>{T('无七日历史时的后验',1408,795,37,white);
   T('晴天',1414,883,43,gold);N(pct(d.flat[2]),1814,888,61,gold,'right');
   T('阴雨',1414,970,43,blue);N(pct(d.flat[0]),1814,975,61,blue,'right')})
};
