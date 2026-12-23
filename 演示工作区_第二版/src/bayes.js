
// IV. One numerical pass through Bayes, irradiance calibration and the site equation.
scenes[22]=function(t){
 base('#eff2e8');
 let data=DAY,k=at(t,.08,1.18),v=at(t,1.01,1.88),u=at(t,4.18,4.95);
 textline('加入七日历史，判断转向阴雨',87,128,69,forest);
 T('贝叶斯更新',94,221,43,mute,580);T('历史先验乘以预报似然，再除以三个乘积之和。',402,219,40,mute);
 let xs=[481,869,1223,1649],yr=[435,610,785];
 for(let i=0;i<4;i++){
   C(['七日先验','相对似然','乘积','后验概率'][i],xs[i],319,39,i===3?jade:ink,580);
 }
 line(101,351,1822,351,'#93aea6',2);
 for(let j=0;j<3;j++){
   let y=yr[j],d=DRY[j],p=data.prior[j],l=data.ell[j],w=data.u[j],z=data.posterior[j];
   let b=at(t,.07+j*.21,.73+j*.21);
   if(!j)fade(u,()=>rect(60,y-66,1801,143,'#2b64821e'));
   skyGlass(j,149,y,51,t,WET[j]);T(weather[j],235,y+15,42,d,590);
   N(pct(p),xs[0],y+16,54,d,'center',570);
   fade(b,()=>{C('×',684,y+14,51,mute);N(fmt(l,5),xs[1],y+16,49,d,'center')});
   when(t,1.91+j*.18,()=>{C('≈',1039,y+15,41,mute);N(fmt(w,5),xs[2],y+16,51,d,'center');rect(xs[2]-116,y+41,232*w,8,d)});
   fade(at(t,4.11+j*.16,4.77+j*.16),()=>{
     beam(1398,y,1454,y,mute,3.2,13);
     N(pct(z,j===1?3:2),xs[3],y+21,j===0?74:56,d,'center',j===0?700:570);
     rect(xs[3]-119,y+43,238,9,'#19363919');rect(xs[3]-119,y+43,238*u*z,9,d)
   })
 }
 rect(0,908,W,172,atlantic);rise(t,2.89,()=>{T('乘积之和',93,1009,40,white);N(fmt(data.Apost,5),348,1012,61,cream)});rise(t,5.97,()=>{
   R('后验最大的天气，决定采用哪条校正曲线。',1811,1007,46,white,590)})
};
function calendarPoint(g,x,y,markColor,txt,side=1,above=false,background=paper){
 let d=side,dY=above?-53:53;
 line(x,y,x+35*d,y+dY,markColor,2.7);onDot(x,y,markColor,background,10);T(txt,x+51*d,y+dY+13,36,markColor,590,d<0?'right':'left')
}
scenes[23]=function(t){
 base('#eceee4');let d=DAY;
 textline('同一份辐照预报，按三种天气分别校正',86,117,61,ink);
 T('均值调节全天高度，每一刻偏离均值的程度决定局部起伏。',90,209,40,mute,510);
 let g=fig(162,832,1089,476,0,95,920),x=g.x(48),raw=g.P(d.f);
 coor(g,[0,95],[0,200,400,600,800],mute,'#bac8c3');
 T('辐照度   W/m²',102,319,37,mute,550);
 systemTime(g,mute);
 let k=at(t,.01,.94),hi=at(t,4.2,4.97);
 line(x,345,x,831,'#536579b0',2.2,[5,7]);
 legend('原预报',684,320,ink,ink,1,35);legend('阴雨校正',985,320,cobalt,cobalt,0,35);
 trace(raw,ink,4.8,.32+.68*k,[14,11],5);
 for(let j of [2,1,0]){
    let a=step(t,.93+(2-j)*1.04,1.81+(2-j)*1.04),p=g.P(d.irrad[j]);
    let u=raw.map((v,i)=>sweep(v,p[i],a));
    let color=DRY[j];
    if(!j)fade(hi,()=>area(p,ls(0,592,0,819,[[0,'#4281ed59'],[1,'#4281ed13']]),832));
    fade(a*(j?1-.30*hi:1),()=>{trace(u,color,j?4.8:8);onDot(...u[48],color,paper,j?9:13)})
 }
 T('C 站  12:00',1371,327,41,ink,560);
 let arr=[0,2,1,0];
 for(let i=0;i<4;i++){
   let j=arr[i],y=450+i*124,cl=i===0?ink:DRY[j];
   if(i===3)fade(hi,()=>rect(1328,y-72,592,122,'#2c62b41e'));
   fade(i===0?1:at(t,.96+(i-1)*1.04,1.76+(i-1)*1.04),()=>{
     T(i===0?'预报':weather[j],1371,y,42,cl,600);
     N(fmt((i===0?d.f:d.irrad[j])[48],1),1805,y+3,i===3?72:54,cl,'right',i===3?720:550)
   })
 }
 rise(t,5.39,()=>{T('阴雨后验 96.21%，采用蓝线。',89,1015,47,cobalt,610);
   R('正午辐照度从 504.5 下调至 307.1 W/m²',1812,1013,42,ink,550)})
};

// A quarter-hour arriving at a warm, tilted solar panel. The three printed terms sum to the modeled fraction of capacity.
function converter(x,y,t){
 let dx=-82+115*fast(t,0,3.45),sx=x+dx,sy=y-303,sw=656,h=387;
 glow(sx,sy,229,'#ffdd6f45');sunDisc(sx,sy,68,saffron);
 let a=fast(t,.03,1.42);
 for(let i=0;i<7;i++){
    let start=[sx+(i-3)*20,sy+79],r=[x+(i-3)*84,y+84+(i-3)*15];
    fade(.23*a,()=>line(...start,...r,saffron,3));
    let z=lin(t,.12,.75);z=(z+.94*t+rand(i))%1;
    if(t<3)fade(a*Math.sin(z*PI),()=>line(...sweep(start,r,z-.08),...sweep(start,r,z),cream,6))
 }
 let p0=[x-sw*.5+91,y-93],pos=(i,j)=>[p0[0]+i*sw-j*174,p0[1]+i*131+j*203];
 let p=[pos(0,0),pos(1,0),pos(1,1),pos(0,1)];
 let lift=p.map(([x,y])=>[x,y+22]);
 shadow(12,30,48,'#01141d9f',()=>poly(lift,'#0b172b','#d6dabe',3.1));
 poly([p[3],p[2],lift[2],lift[3]],'#7b928c','#b7c5bb',2.4);
 poly([p[1],p[2],lift[2],lift[1]],'#293047','#7c9aac',2.4);
 poly(p,ls(x-180,y-80,x+40,y+222,[[0,'#467faf'],[.41,'#1d5683'],[1,'#08263e']]),'#e5f5e3',6);
 for(let i=1;i<12;i++)line(...pos(i/12,0),...pos(i/12,1),'#d2e7ebc7',i%3===0?2.5:1.5);
 for(let j=1;j<6;j++)line(...pos(0,j/6),...pos(1,j/6),'#cce3e2df',1.8);
 for(let j=0;j<6;j++)for(let i=0;i<12;i++){
    let q=(i+.5)/12,s=(j+.5)/6;
    let glowK=.23+.30*Math.exp(-Math.pow((q-.11-.61*fast(t,0,3.76))/.146,2));
    poly([pos(q-.034,s-.032),pos(q+.034,s-.032),pos(q+.034,s+.032),pos(q-.034,s+.032)],'rgba(182,216,254,'+glowK*.49+')')
 }
 c.save();poly(p,null,'#d4efea',2.1);c.clip();shadeGlass(x-575,y-115,1295,474,.2+fast(t,0,4.04)*.47);c.restore();
}
scenes[24]=function(t){
 toneBG('#061d26','#145058',1455,344,1333);
 T('C 站   5 月 19 日   12:00',89,113,42,sea,550);
 textline('把辐照度换算成功率',84,233,72,cream);
 let g=DAY.irrad[0][48]/1000,temp=DAY.t[48],beta=DAY.co;
 let q=[g*beta[0],g*temp*beta[1],g*g*beta[2]],p=q.reduce((a,b)=>a+b);
 N('g = 307.1 ÷ 1000',94,361,49,white);N('预报气温 T = 28.57 °C',571,361,41,white);
 converter(1439,512,t);
 let r=['辐照项','气温修正','温升近似'],coeff=['1.0052 g','−0.00352 gT','−0.0878 g²'];
 
 for(let i=0;i<3;i++){
    let y=490+i*103,j=i===0?leaf:peach;
    rise(t,1.04+1.03*i,()=>{
        T(r[i],94,y,40,white,530);N(coeff[i],320,y,38,sea);N((i===0?'+':'')+pct(q[i],2),831,y+3,60,j,'right',590)
    })
 }
 line(94,754,828,754,'#a9c8b396',1.9);
 rise(t,4.52,()=>{T('预测出力占装机容量的',94,843,43,cream,540);N(pct(p,2),847,848,67,leaf,'right',675)});
 rise(t,6.01,()=>{N('25 MW × '+pct(p,2),88,997,67,white);
  T('＝',734,991,64,sea);
  N('6.74 MW',873,997,115,leaf,'left',650);
  R('全天逐点计算 96 次',1824,984,39,white,570)})
};
// Repeat the camera, axes and colors on a wet May day and a clear September day.
function verification(t,d,sep){
 const dry=sep,sky=dry?'sunny7':'storm2',dark=dry?'#2a1617':'#071f34',ground=dry?'#301a17':'#092238';
 base(dark);texture(sky,0,-100,1920,1190);
 if(!dry)rain(0,0,1920,1080,t,.37);
 let shading=dry?'#1b1112':'#081829';
 rect(0,0,1920,1080,ls(0,0,1900,0,[[0,shading+'f8'],[.59,shading+'e8'],[1,shading+'99']]));
 rect(0,760,1920,320,ls(0,760,0,1060,[[0,shading+'00'],[1,shading+'ac']]));
 T(dry?'C 站   9 月 2 日':'C 站   5 月 19 日',85,113,42,cream,560);
 textline(dry?'同样从晴天改判阴雨，这次低估了':'从晴天改判阴雨，减轻了一次高估',83,219,64,white);
 let g=fig(149,855,1123,478,0,95,20),a=g.P(d.actual),b=g.P(d.power[2]),v=g.P(d.power[0]);
 let k=at(t,.32,1.61),k2=at(t,2.1,3.12),end=at(t,3.07,3.52),p=.45+.55*fast(t,0,.92);
 T('MW',86,313,37,slate,580);
 legend('无七日历史',264,315,gold,white,1,36);legend('完整 V2',666,315,blue,white,0,36);legend('实测',1045,315,white,white,0,36);
 coor(g,[0,95],[0,5,10,15,20],slate,'#c2d8ec35',31);
 systemTime(g,slate,33);
 fade(end*.8,()=>band(a,dry?v:b,dry?'#ff916436':'#5cadff2b',.81,.21));
 trace(b,gold,6,p,[16,10],7);trace(v,blue,7,k,[],10);trace(a,white,5.7,k2,[],8);
 let x=g.x(48);
 when(t,2.36,()=>{line(x,383,x,855,'#fce5b583',2,[8,10]);for(let [p,col]of [[b,gold],[v,blue],[a,white]])onDot(...p[48],col,shading,9.8)});
 let y=362;
 when(t,2.78,()=>T('全天 nMAE',1412,y,39,white,550));
 for(let j=0;j<2;j++){
    let yy=y+123+269*j,color=j?skyblue:gold;
    let pp=j?d.posterior[0]:d.flat[2];
    fade(j?k:1,()=>T((j?'阴雨概率  ':'晴天概率  ')+pct(pp),1413,yy,38,color,580));
    rise(t,3.09+.55*j,()=>N(FP(d.err[j]),1403,yy+120,dry===!!j?92:84,color,'left',660))
 }
 rise(t,4.84,()=>{T('正午实测 '+fmt(d.actual[48],2)+' MW',89,1023,43,white,550);
    R('加入历史，正午预测从 '+fmt(d.power[2][48],2)+' 降到 '+fmt(d.power[0][48],2)+' MW',1811,1021,43,white,540)})
}
scenes[25]=function(t){verification(t,DAY,false)};
scenes[26]=function(t){verification(t,ALT,true)};
