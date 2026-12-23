// I. The two mornings and the 32 rolling windows.
scenes[0]=function(t){
 film('stormflight');sideShade(true,.96);
 // A fixed byline stays readable through both the golden and the wet exposure.
 rect(1090,440,830,640,radial(1730,1080,625,[[0,'#020e21bd'],[.44,'#0313266e'],[1,'#04142a00']]));
 shadow(0,3,10,'#021028cc',()=>{
   T('刘睿霖',1579,968,47,white,610,'right',false,3);
   N('2453712',1810,968,49,white,'right',540)
 });
 const q=at(t,2.28,5.46),[a,b]=D.reading,pc=1-b[0]/a[0];
 T('PVOD   同一座光伏电站',110,150,42,white,550);
 N('05:45',109,321,118,white,'left',590);
 const j=+(t>=4.67),v=j?fast(t,4.67,5.05):1-at(t,4.45,4.67),read=j?b:a,col=j?'#b4e5ff':'#ffdb87';
 T('实测功率',116,483,43,white);
 T('辐照度',119,825,42,white);T('W/m²',462,823,36,white);
 fade(v,()=>{
    let dy=(1-v)*(j?-1:1);
    T('5 月 '+(13+j)+' 日',526,313+dy*34,50,col,630);
    N(fmt(read[0],2),99,703+dy*47,225,col,'left',620);
    N(fmt(read[1],0),302,828+dy*24,64,white);
 });
 line(118,869,670,869,'#bbd8ee6e',5);line(118,869,118+552*mix(1,b[1]/a[1],q),869,col,7);
 rise(t,5.45,()=>{T('昨日 4.36，降幅',116,966,44,white);N(pct(pc,1),500,970,63,col)});
};
// An engraved one-day wheel. Tick 0 of the sample is 17:45. Wheel 00:00 starts at twelve.
function dayClock(x,y,r,t){
 let k=at(t,.13,2.65),v=at(t,1.04,3.32),phase=at(t,.05,3.29),a0=-PI/2;
 const brass=ls(x-r,y-r,x+r,y+r,[[0,'#f6f4d6'],[.15,'#cfbb81'],[.3,'#6e573f'],[.46,'#ffdc93'],[.61,'#9c7c4f'],[.84,'#fff0b1'],[1,'#8d5839']]);
 shadow(4,20,46,'#0000008d',()=>dot(x,y,r+15,'#081415',brass,9));
 dot(x,y,r,radial(x-r*.18,y-r*.22,1.25*r,[[0,'#32544e'],[.69,'#173833'],[1,'#051d21']]),'#b1a782',2);
 dot(x,y,r*.887,null,'#c1c6a676',2);
 for(let j=0;j<96;j++){
   let an=a0+TAU*j/96;
   line(...fromPolar(x,y,r*(j%4?.927:.894),an),...fromPolar(x,y,r*.975,an),j%4?'#f6e5be96':cream,j%4?1.7:4.5);
   if(j%12===0){let [u,w]=fromPolar(x,y,r*.812,an);N(num(j/4),u,w+15,45,cream,'center')}
 }
 for(let j=1;j<=4;j++){dot(x,y,r*(j*.124+.143),null,'#adc5b64d',1.7)}
 for(let j=0;j<4;j++){let a=a0+j*PI*.5;line(...fromPolar(x,y,24,a),...fromPolar(x,y,.708*r,a),'#e6e2b631',1.8,[8,6])}
 const pts=(h)=>range(97,j=>fromPolar(x,y,r*(.147+.114*h[(j+25)%96]),a0+j*TAU/96));
 const p=pts(QB.SeasonalNaive),q=pts(QB.y);
 const l=mix(.13,1,k);
 fade(.19,()=>band(p,q,saffron,l));trace(p,saffron,5,l,[12,8],6);trace(q,white,6,v,[],7);
 let a=mix(a0-1.23,a0+23*TAU/96,phase);
 shadow(3,4,8,'#012022b3',()=>poly([fromPolar(x,y,53,a+PI),fromPolar(x,y,13,a+PI*.5),fromPolar(x,y,r*.735,a),fromPolar(x,y,13,a-PI*.5)],brass));
 dot(x,y,23,brass);dot(x,y,12,'#9e422d',cream,2);
 for(let j=0;j<2;j++)fade(at(t,3.1,3.6),()=>onDot(...[p,q][j][23],j?white:gold,forest,12));
 fade(.42,()=>arc0(x,y,r-4,3.5,4.77,'#fffcd9',5,'round'));
}
scenes[1]=function(t){
 toneBG('#032827','#204e42',487,367,1520);
 let x=530,y=527;move(x,y,()=>dayClock(0,0,427,t),0,.945+.055*fast(t,0,2.4));
 legend('昨天',319,1032,saffron,cream,1,35);legend('今天',596,1032,white,white,0,35);
 T('次日光伏功率预测',1082,156,45,sea,540);T('15 分钟一点，全天 96 点',1082,503,35,sea,520);
 two('日照每天循环，|天气却会变。',1073,317,86,cream,1.23);
 const lines=['先把昨天的曲线向后移一天','按辐照变化大小，比较预测方法','结合七日历史和预报，判断天气'];
 lines.forEach((s,i)=>rise(t,.27+1.91*i,()=>{
    N(num(i+1),1081,595+139*i,46,saffron);
    T(s,1173,596+139*i,39,white,550);
    line(1083,640+139*i,1804,640+139*i,'#bacbb867',1.5)
 }));
};
// Unroll every quarter-hour by its angular distance from 05:45. The curvature tends to zero.
function unroll(data,target,s){
 if(s>.99998)return target;
 let turn=TAU*(1-s)/96,axis=mix(-PI/48,-PI/2,fast(s,0,1)),r=mix(427*.147*TAU/96,1158/95,s)/turn;
 let mid=fromPolar(530,527,427*.147,-PI/48),xo=mix(mid[0],target[48][0],s),yo=mix(mid[1],814,s);
 let gain=mix(427*.114,514/5,s);
 return data.map((v,i)=>{
   let phi=axis+(i-48)*turn;
   return [xo+r*(Math.cos(phi)-Math.cos(axis))+gain*v*Math.cos(phi),yo+r*(Math.sin(phi)-Math.sin(axis))+gain*v*Math.sin(phi)]
 })
}
scenes[2]=function(t){
 base(navy);let g=fig(147,814,1158,514,0,95,5);
 let p=g.P(QB.SeasonalNaive),q=g.P(QB.y),[x,yp]=p[48],yq=q[48][1];
 let k=step(t,0,1.26),v=at(t,.96,1.63),z=at(t,2.49,2.98);
 if(k<1)fade(1-at(t,0,.47),()=>{dayClock(530,527,427,9)});
 fade(at(t,.43,1.28),()=>{
 textline('沿用昨日功率，能画出一天的轮廓',102,131,65,white);
 T('5 月 13 日 17:30 起报，一次预测未来 24 小时',107,222,39,slate);
 coor(g,[0,95],[0,2,4],slate,darkgrid);
 when(t,1,()=>g.axis([[0,'17:45'],[25,'00:00'],[48,'05:45'],[73,'12:00'],[95,'17:30']],white,35));
 });
 fade(v,()=>area(p,ls(0,300,0,815,[[0,'#ffc45d37'],[1,'#ffc45d00']]),814));
 fade(z,()=>band(p,q,'#f9825957',.65,.321));
 trace(unroll(QB.SeasonalNaive,p,k),gold,6,1,[18,12]);
 trace(unroll(QB.y,q,k),white,7);

 when(t,.69,()=>{legend('昨日同刻',1421,312,gold,gold,1,40);N('4.36',1418,427,106,gold)});
 when(t,1.52,()=>{legend('当日实测',1421,540,white,white,0,40);N('1.68',1418,655,106,white)});
 fade(z,()=>{
   line(x,303,x,811,'#f2f0df97',2,[8,10]);line(x,yp,x,yq,coral,9);
   onDot(x,yp,gold,navy,13);onDot(x,yq,white,navy,13);
   T('05:45  高估了',1422,772,41,coral,620);N('2.68',1420,877,89,coral)
 });
 rise(t,4.25,()=>{T('训练段隔日相关系数',111,1001,40,white,550);N('0.9204',525,1007,60,gold);rise(t,6.22,()=>{T('减去平均日曲线之后仍有',997,1001,40,white,550);N('0.7254',1805,1007,60,gold,'right')})});
};
scenes[3]=function(t){
 base(paper);
 const x=105,y=734,w=1134,g=fig(x,y,w,490,0,95,5),old=g.P(QB.SeasonalNaive),older=g.P(QB.prev2),pred=g.P(QB.AutoRidge);
 let k=step(t,1.12,2.86),v=at(t,2.54,3.18),u=at(t,3.36,3.88),xx=g.x(48);
 textline('把昨天和前天的同一时刻加权平均',96,122,64,ink);
 T('AutoRidge 在 91 个窗口调参，验证段排名第一。在这些测试窗中，它等价于两日加权。',100,205,38,mute);
 for(let j=0;j<2;j++){
  let p=[old,older][j],a=j?cobalt:ochre,clr=j?'#225b9399':'#ab692099';
  let dy=0;
  fade(1-.46*k,()=>trace(p.map(z=>[z[0],z[1]+dy]),clr,4.3,1,[10,10]));
  let q=p.map((z,i)=>sweep([z[0],z[1]+dy],pred[i],k));
  fade(1-.8*k,()=>{trace(q,a,5.8);onDot(...q[48],a,paper,12)});
  const yy=282+163*j;
  T((j?'前天':'昨天')+'  05:45',1336,yy,35,a,580);
  N((j?'0.3832':'4.3594')+' × '+pct(j?1-QB.w:QB.w),1333,yy+79,50,a,'left',650);
 }
 fade(v,()=>{area(pred,ls(0,399,0,y,[[0,'#11897e55'],[1,'#10796f03']]),y);trace(pred,teal,8);onDot(...pred[48],teal,paper,13);
   line(1336,564,1800,564,grid,3);N('2.43',1330,704,119,teal);T('预测',1642,693,42,teal,620)
 });
 line(x,y,g.x(95),y,grid,2.7);g.axis([[0,'17:45'],[25,'00:00'],[48,'05:45'],[73,'12:00'],[95,'17:30']],mute,34);
 fade(u,()=>{let pt=g.P(QB.y)[48];line(xx,pred[48][1]+14,...pt,rust,4);onDot(...pt,rust,paper,11);
  T('实测 1.68',1336,796,44,rust,600)});
 rise(t,5.03,()=>{line(98,879,1803,879,'#9eaea6',2);T('这一次，绝对误差从',99,994,47,ink,550);
 N('2.68',590,997,76,rust);T('降至',802,989,47,ink,550);N('0.75',941,997,76,teal);when(t,6.81,()=>R('再看全部 32 个测试窗口',1803,991,38,mute))});
};

// The same 32 pieces of glass persist from chronological order to weather order.
const wX=i=>122+i*54.02;
function facet(x,y,w,h,color,side=6){
 if(Math.abs(h)<.08)return;
 let a=x-w/2,b=x+w/2,z=side,u=Math.min(y,y+h),v=Math.max(y,y+h);
 rect(a,u,w,v-u,ls(a,u,b,v,[[0,color],[1,color+'c9']]));
 poly([[b,u],[b+z,u-z],[b+z,v-z],[b,v]],'#0d292a69');
 poly([[a,u],[b,u],[b+z,u-z],[a+z,u-z]],color);
 line(a,u,b,u,'#fff7e9a9',1.8);
}
function glassSamples(t,again=false){
 let k=again?at(t,.08,1.72):0,d=again?at(t,.7,1.9):0;
 
 const y=mix(625,811,d);
 line(92,y,1828,y,'#3459559e',2.3);
 QB.gain.forEach((e,i)=>{
   let rank=QB.order[i],v=again?1:fast(t,i*.034,i*.034+.76);
   let x=mix(wX(i),wX(rank),k),yy=y-95*(i%2?1:-1)*Math.sin(k*PI)*(.19+rand(32*i)*.82);
   let h=mix(-e*762,-QB.D[i]*438,d)*v;
   if(Math.abs(h)<5)h=h<0?-5:5;
   facet(x,yy,31,h,d<.5?(e>0?teal:rust):(rank<16?'#b97a29':'#215c56'));
   if(!again)fade(v,()=>dot(x,yy,4.5,e>0?teal:rust));
 });

}
scenes[4]=function(t){
 base(plains);
 T('32 个测试窗口的平均绝对误差（MAE）',100,123,45,forest,550);
 N('0.3727',95,278,126,ink); beam(582,237,711,237,ink,6,23); N('0.3504',762,278,126,teal);
 T('昨日同刻',111,351,39,mute);T('两日加权',773,351,39,teal,570);
 rise(t,.85,()=>{R('平均降低',1804,121,44,jade,600);N('6.00%',1810,282,144,jade,'right',650)});
 glassSamples(t);
 when(t,1.68,()=>{T('误差减小',1540,470,39,jade,570);T('误差增大',105,792,39,rust,570)});
 rise(t,3.12,()=>{N('18',98,982,104,jade);T('窗改善',253,977,51,jade,600);N('14',546,982,104,rust);T('窗退步',697,977,51,rust,600)});
 rise(t,5.25,()=>R('把天气稳定和变化大的日子分开看。',1811,966,43,ink,570));
};
scenes[5]=function(t){
 base(plains);
 textline('用预报和昨日实测，估计明天的辐照变化',88,114,60,ink);
 glassSamples(t,true);
 let p=at(t,1.41,1.98);
 when(t,.1,()=>{legend('昨日实测',1114,206,ochre,ink,0,35);legend('次日预报',1472,206,teal,ink,1,35);
   T('差异指数 ＝ 逐点绝对差之和 ÷ 两条曲线的总量',94,206,38,ink,540)});
 QB.compare.forEach((r,j)=>{
   let x=116+886*j,b=521,clr=j?jade:ochre,I=at(t,1.31+1.48*j,2.56+1.48*j);
   let g=fig(x,b,788,221,15,84,1100),a=g.P(r.prev),v=g.P(r.fore);
   when(t,1.1+1.48*j,()=>{line(x,b,x+788,b,'#8ca29b',2);T(r.day.replace('.',' 月 ')+' 日',x+6,b-228,34,mute);band(a,v,'#c0482855',I);
     trace(a,ochre,5.4);trace(v,teal,6.4,I,[14,9],6)});
   rise(t,2.43+1.48*j,()=>{N(fmt(r.d),x+773,b-211,62,clr,'right');
      line(wX(r.index),811-r.d*438-10,wX(r.index),538,clr,2.8,[6,7]);dot(wX(r.index),811-r.d*438-10,9,clr,cream,2)})
 });
 fade(p,()=>{line(960,573,960,855,ink,3);dot(960,811,7,ink)});
 rise(t,5.15,()=>{N('0.1699',960,889,50,ink,'center');C('训练段中位数',960,948,33,mute);
  T('变化小',95,970,61,ochre,600);T('16 窗',355,969,44,ochre);
  R('变化大',1813,970,61,jade,600);R('16 窗',1561,969,44,jade)});
};
scenes[6]=function(t){
 base(paper);let a=QB.scenes,ys=[328,476,624,772],pal=[ochre,'#47697c','#705568',teal],names=['昨日同刻','两日加权','分步岭回归','极端随机树'];
 const x1=665,x2=1259;
 T('测试 MAE 越小，排名越高',954,104,39,mute,530,'center');C('分步岭回归和极端随机树都用预报',952,170,34,mute);
 T('变化小的 16 窗',110,144,57,ochre,640);R('变化大的 16 窗',1806,144,57,teal,640);
 line(109,209,1810,209,'#aea997',2);
 for(let i of [1,2,0,3]){
    let left=a.filter(r=>r[0]<a[i][0]).length,right=a.filter(r=>r[1]<a[i][1]).length,l=ys[left],r=ys[right],clr=pal[i],hi=[0,3].includes(i);
    let v=at(t,.69+i*.115,1.28+i*.115),m=at(t,3.08,3.55);
    fade(hi?1:.82,()=>{
      T(names[i],110,l+14,46,clr,hi?670:510);N(fmt(a[i][0]),609,l+15,53,clr,'right',i===0?730:540);dot(x1,l,10,clr);
      clip(x1-5,235,11+v*(x2-x1),621,()=>{
        bend(x1,l,x2,r,paper,hi?26:13,[],.43);bend(x1,l,x2,r,clr,hi?15:5.8,[],.43);
        if(hi)bend(x1,l-3,x2,r-3,'#ebf2c53d',3.3,[],.43)
      });
      when(t,1.17+i*.115,()=>{dot(x2,r,10,clr);N(fmt(a[i][1]),1314,r+15,53,clr,'left',i===3?730:540);R(names[i],1810,r+14,46,clr,hi?670:510)})
    });
    if(left===0||right===0)fade(m,()=>dot(left===0?x1:x2,ys[0],25,null,clr,4))
 }
 rise(t,4.45,()=>{rect(0,891,W,189,forest);C('预计变化大时，昨日同刻从第一落到末位。极端随机树在 16 窗中赢了它 13 次。',960,1005,44,cream,570)});
};

// Follow one timing error from the forecast to the output. The signs are forecast minus realized.
scenes[7]=function(t){
 base(night);let a=at(t,.05,1.28),b=at(t,.54,1.94),d=D.bad;
 textline('6 月 7 日，预报把强日照报晚了',91,110,60,white);
 T('极端随机树也跟着先低估、再高估',97,186,40,slate,520);
 legend('预报或预测',1132,128,gold,white,1,38);legend('实测',1569,128,white,white,0,38);
 let g=fig(367,465,1361,221,26,71,1000),h=fig(367,794,1361,232,26,71,5);
 const I=g.P(d.actual_ghi),F=g.P(d.forecast_ghi),P=h.P(d.ExtraTrees),Y=h.P(d.y);
 for(let [j,u] of [[0,g],[1,h]]){
   let s=j?740:386;
   T(j?'功率':'辐照度',95,s-54,48,white,590);if(!j)T('W/m²',98,s+9,36,slate);
   coor(u,[26,71],j?[0,2,4]:[0,500,1000],slate,darkgrid);
 }
 h.axis([[26,'00:15'],[35,'02:30'],[43,'04:30'],[55,'07:30'],[63,'09:30'],[71,'11:30']],slate,35);
 for(let [k,clr,t0] of [[43,skyblue,1.6],[55,coral,4.16]]){
   let x=g.x(k),p=at(t,t0,t0+.42);
   fade(.15*p,()=>rect(x-41,234,82,562,clr));
   fade(p,()=>line(x,235,x,795,clr,2,[7,9]))
 }
 for(let [f,v,k] of [[F,I,a],[P,Y,b]]){
   band(f,v,'#b4b4ff24',.25+.75*k);
   trace(f,gold,5.7,.25+.75*k,[15,10],6);trace(v,white,6.2,.25+.75*k,[],6)
 }
 for(let [k,clr,t0,sign] of [[43,skyblue,1.61,'−2.536'],[55,coral,4.19,'+2.431']]){
   let x=g.x(k),i=k-26;
   when(t,t0,()=>{
    for(let [p,q]of [[F,I],[P,Y]]){
     line(x,p[i][1],x,q[i][1],clr,6);onDot(...p[i],gold,night);onDot(...q[i],white,night)
    }
    let yy=sign.includes('−')?585:597;
    N(sign,x+(k===43?-38:48),yy,52,clr,k===43?'right':'left',680)
   })
 }
 rise(t,6.3,()=>{T('只看这两点',95,999,43,white);T('先平均再取绝对值',476,998,40,slate);
 N('0.05',852,1004,65,white);T('逐点取绝对值再平均',1164,998,40,slate);N('2.48',1813,1004,65,gold,'right')})
};
scenes[8]=function(t){
 base('#f4ead7');
 const r=QB.matched;
 textline('预报会错位，把昨日同刻的功率加回来',82,119,65,ink);
 T('固定训练样本和极端随机树（ExtraTrees），只换输入。',86,207,41,mute);
 let start=367,z=310,yy=i=>start+115*i,x=v=>575+(v-.218)*4680;
 R('测试 MAE',1081,z-32,36,mute);
 const rows=['五项气象预报','再加日内时刻','再加昨日同刻功率','换成两日同刻均值','换成七日同刻均值'];
 r.forEach((v,i)=>{
   let y=yy(i),k=fast(t,.10+i*.70,.72+i*.70),clr=[ink,ink,teal,'#824738','#824738'][i];
   if(i===2)fade(k,()=>rect(0,y-52,1155,102,'#0f6f6215'));
   fade(k,()=>{
    T(rows[i],88,y+14,42,clr,i===2?710:530);
    let xx=x(v);
    line(522,y,xx,y,clr,i===2?10:5.3);dot(xx,y,12,clr);
    N(fmt(v),1112,y+17,49,clr,'right',i===2?710:540)
   })
 });
 let p=at(t,1.32,2.11);
 rect(1185,252,2,615,'#9b957f7f');
 rise(t,2.24,()=>{T('在预报和时刻上加昨日功率',1257,319,38,jade,570);
   N('26',1263,493,158,jade);N('/ 32',1501,492,81,jade);T('窗改善',1662,488,40,jade,570)});
 for(let j of [0,1]){
    let y=661+146*j;
    when(t,2.91+j*.74,()=>{
      T('变化'+(j?'大':'小'),1277,y-39,39,ink,550);N((j?'10':'16')+' / 16',1800,y-37,48,ink,'right');
    });
    for(let i=0;i<16;i++){
      let e=QB.revert[i+16*j],a=fast(t,2.89+j*.74+i*.024,3.29+j*.74+i*.024);
      fade(a,()=>{facet(1291+i*32.78,y,21,41,e>0?teal:rust,4);if(e<0)line(1287+i*32.78,y+19,1298+i*32.78,y+19,white,3)})
    }
 }
 rise(t,5.51,()=>{rect(0,907,W,173,forest);C('在这 32 个测试窗口里，昨日同刻功率比两日、七日的同刻均值更有用。',958,1013,47,cream,580)});
};
