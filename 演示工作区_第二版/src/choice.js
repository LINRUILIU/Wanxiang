// II. Switch to the three simulated sites. The mock panels on the workbench are unit squares of capacity.
scenes[9]=function(t){
 film('overhead');sideShade(true,.96);
 rect(0,0,W,H,ls(0,350,0,H,[[0,'#04122500'],[.5,'#03192133'],[1,'#071726ae']]));
 T('从单站记录到三座模拟电站',112,134,44,white,530);
 two('让历史和预报|一起判断天气',104,325,98,cream,1.25);
 rise(t,.67,()=>T('每天零时，预测当日 96 点功率。',114,566,47,white,540));
 when(t,1.19,()=>{T('本站过去七天的实测记录',116,735,42,white);T('当天的辐照度与气温预报',116,814,42,white);
  line(96,700,96,825,saffron,7)});
 rise(t,2.21,()=>{T('A 站  8 MW',116,978,42,saffron,570);T('B 站  15 MW',469,978,42,saffron,570);T('C 站  25 MW',868,978,42,saffron,570)});
};
function blockPV(x,y,f,hue,z=15,lit=0){
 move(x,y,()=>{
    let a=45,b=22;
    poly([[-a,0],[0,b],[a,0],[a,z],[0,b+z],[-a,z]],'#172739');
    poly([[-a,0],[0,b],[0,b+z],[-a,z]],'#b9c8c6');
    poly([[-a,0],[0,-b],[a,0],[0,b]],hue,'#e3fff5bc',2);
    for(let i=1;i<=3;i++){
      let m=i/4;
      line(-a*(1-m),-b*m,a*m,b*(1-m),'#eeffff46',1.2);
      line(-a*(1-m),b*m,a*m,-b*(1-m),'#eeffff46',1.2)
    }
    fade(lit,()=>poly([[-a,0],[0,-b],[a,0],[0,b]],'#fff0ba83'))
 },0,f)
}
scenes[10]=function(t){
 base('#e0eadf');
 textline('同样差 1 MW，小站承受的相对误差更大',95,131,65,ink);
 const A=[8,15,25];
 for(let j=0;j<3;j++){
   let x=378+581*j,n=A[j],nx=[4,5,5][j],ny=n/nx,h=495-(nx+ny-2)*11.5;
   let k0=.12+j*.24,k=at(t,k0+.46,k0+1.63);
   let raise=at(t,1.61+j*.21,2.23+j*.21);
   C(cities[j]+' 站    '+n+' MW',x,261,43,ink,600);
   const X=(i,u)=>x+(i-u-(nx-ny)*.5)*48,Y=(i,u)=>h+(i+u)*23.5;
   const slabs=[[X(0,0),Y(0,0)-20],[X(nx-1,0)+48,Y(nx-1,0)],[X(nx-1,ny-1),Y(nx-1,ny-1)+24],[X(0,ny-1)-48,Y(0,ny-1)]];
   shadow(8,22,25,'#092a37bf',()=>poly(slabs.map(pt=>[pt[0],pt[1]+8]),'#26404e9d'));
   for(let u=0;u<ny;u++)for(let i=0;i<nx;i++){
     let a=fast(t,k0+.062*(i+u),k0+.062*(i+u)+.81),hi=i===nx-1&&u===0,dx=X(i,u),dy=Y(i,u);
     let rise=hi?raise*86:0;
     if(hi&&raise>0){
        poly([[dx-45,dy],[dx,dy+22],[dx+45,dy],[dx,dy-22]],'#24394b');
        for(let s of [-45,45])line(dx+s,dy,dx+s,dy-rise,red,2,[4,6])
     }
     fade(.35+.65*a,()=>blockPV(dx,dy-rise-(1-a)*96,1,hi?'#c44625':'#195080',12,.82*Math.exp(-Math.pow((i+u)*.47+j*.26-t*1.12+.86,2)*4)));
   }
   rise(t,1.89+.2*j,()=>N(FP(100/n,n===8?1:n===15?2:0),x,800,92,rust,'center',630));
 }
 rise(t,2.93,()=>{rect(0,867,W,213,forest);T('nMAE',97,1004,82,cream,610,'left',true);
 T('各站先把平均绝对误差除以装机容量，再将三站等权平均。',477,993,45,cream,510)});
};
scenes[11]=function(t){
 toneBG('#041928','#123b43',1378,570,1555);
 const choose=[0,1,2,3,4,5,6,7,9],names=['课程岭回归','卡尔曼滤波','SARIMAX','V1 相似日','XGBoost','小型卷积网络','LightGBM','HMM + LightGBM','V2 三态校正'];
 let X=v=>534+(v-2.15)*323, Y=i=>196+i*96.5;
 T('四轮各测 25 天',91,97,44,white,580);
 for(let i of [2.5,3,3.5,4]){let x=X(i);line(x,142,x,1001,'#86afb54d',2);C(fmt(i,1)+'%',x,99,33,slate)}
 R('nMAE',1442,99,40,white,550);
 let hi=at(t,5.53,5.99);
 fade(hi,()=>rect(0,Y(8)-46,1480,103,ls(70,0,1470,0,[[0,'#6ceecf43'],[1,'#52968820']])));
 choose.forEach((q,i)=>{
    let t0=[0,.22,.36,1.86,3.14,3.29,3.43,4.04,5.19][i],a=fast(t,t0,t0+.54),y=Y(i),pts=D.benchRaw[q],m=D.bench[q];
    let col=q===9?aqua:q===3?saffron:q===0?peach:white;
    fade(a,()=>{
      T(names[i],92,y+13,39,col,(q===9||q===3)?650:510);
      line(X(Math.min(...pts)),y,X(Math.max(...pts)),y,'#859ca4',3.2);
      pts.forEach((e,j)=>dot(X(e),y,7,night,slate,2.7));
      onDot(X(m),y,col,night,13);
      N(FP(m,3),1441,y+15,46,col,'right',i===8?740:530)
    })
 });
 line(1503,80,1503,1006,'#537775',1.8);
 let x=1697;
 N('300',x,207,87,white,'center');C('个开发站日',x,280,39,white,550);
 dot(1589,372,9,night,slate,3);T('单轮',1634,387,36,slate);
 dot(1589,458,12,white);T('四轮均值',1634,471,36,white);
 rise(t,1.92,()=>{C('V1 取 48 个',x,604,39,saffron,550);C('相似日校正',x,667,39,saffron,550)});
 rise(t,5.76,()=>{C('V2 三态校正',x,841,39,aqua,590);C('误差最低',x,925,56,aqua,680)});rise(t,7.68,()=>C('比 V1 低 '+pct(1-D.bench[9]/D.bench[3],1),x,1004,35,white,560));
};

// A small model on a drawing desk. The strips are today's actual model inputs.
function printLayer(x,y,w,h,tilt,a,curve,amplitude,pigment,paperCol,axis,scale=1){
 move(x,y,()=>{
   c.transform(1,0,-.20,.87,0,0);
   shadow(9,18,27,'#412e222f',()=>rect(-w*.5,-h*.5,w,h,paperCol));
   mesh(-w*.5,-h*.5,w,h,28,'#4d7c8c22');
   let zero=.38*h;line(-w*.45,zero,w*.45,zero,axis,2);
   let p=points(curve,-w*.45,zero,w*.9,h*.71,amplitude);
   area(p,pigment+'35',zero,a);trace(p,pigment,5,a,[],5)
 },tilt,scale)
}
scenes[12]=function(t){
 base('#eee4d1');
 textline('跟着 V2，预测 C 站 5 月 19 日的功率',82,126,67,forest);
 let x=344,y=536;
 for(let i=0;i<7;i++){
   let z=fast(t,.12+i*.062,.96+i*.062);
   printLayer(x+(i-3)*9,y+105-z*i*47,392,180,-.115,1,DAY.history[i],1050,i<4?rust:cobalt,'#fffdf3','#bdb19f')
 }
 let b=at(t,1.43,2.27);
 blockPV(967,612,5,'#0f5466',8,.07);
 for(let j of [0,2,1]){
    let xx=965+[-134,0,134][j],yy=545+[-49,64,-49][j]-(1-b)*93;
    skyGlass(j,xx,yy,[120,130,120][j],t,WET[j])
 }
 let a=fast(t,2.88,4.2);
 for(let i of [2,1,0]){
   let k=at(t,1.36+i*.09,2.3+i*.09);
   let yp=681-i*140*a;
   printLayer(1559+i*21,yp,418,200,-.048,.31+.69*a,DAY.power[i],23,DRY[i],i===0?'#fffdf5':'#fff8e6e8','#a2acac')
 }
 for(let j of [0,1,2]){
   let xx=[339,955,1567][j];
   rise(t,.28+j*1.53,()=>{
     let label=['七日实测','次日预报','功率曲线'][j];N('0'+(j+1),xx-181,870,53,rust);T(label,xx-78,870,53,ink,660);
     C(['估计三种天气的先验概率','根据均值和波动更新概率','选中一种天气，校正辐照度'][j],xx,969,38,ink,560)
   });
 }
};
scenes[13]=function(t){
 base('#fcf5e6');
 textline('根据次日预测得分选择天气状态数',90,115,62,ink);
 T('隐马尔可夫模型（HMM）把天气类型作为隐状态，用日照强度、辐照波动和气温波动识别它。',95,211,37,mute);
 const X=j=>175+181*j,Y=v=>787-(v+2.81)*200.2,q=D.order.map((v,i)=>[X(i),Y(v)]);
 let k=at(t,.36,2.02),b=at(t,1.85,2.4),u=at(t,3.37,3.88);
 let id=Y(D.iid);
 T('平均对数预测密度',88,305,34,ink,570);T('越高越好',88,353,34,mute);
 line(100,787,1169,787,'#aab1a3',2);
 fade(u,()=>{line(92,id,1161,id,rust,3,[12,10]);T('独立三类',103,id-25,35,rust,570);N('−1.082',104,id+55,43,rust)});
 area(q,ls(0,395,0,791,[[0,'#006c614e'],[1,'#006c6100']]),787,.08+.92*k);
 trace(q,jade,6,.08+.92*k,[],9);
 for(let i=0;i<6;i++){
   let [x,y]=q[i];let a=fast(t,.18+i*.244,.7+i*.244);
   C((i+1)+' 态',x,854,40,i===2?jade:ink,i===2?720:540);
   fade(a,()=>{onDot(x,y,i===2?jade:ink,white,i===2?15:9);
     N(fmt(D.order[i],3),x+(i===1?38:i===0?-34:0),y+(i===2?-50:i===1?78:-34),i===2?54:38,i===2?jade:ink,'center',i===2?740:510)})
 }
 fade(b,()=>dot(...q[2],27,null,jade,3));
 let x=1534;
 for(let j of [0,1,2]){
   let yy=396+188*j;
   rise(t,4.38+j*.38,()=>{skyGlass(j,x-139,yy,81,t,WET[j]);T(weather[j],x+14,yy+21,57,DRY[j],620)})
 }
 rise(t,5.96,()=>{C('三态链的对数得分最高，也超过了逐日独立的三类模型。',958,994,52,forest,630)})
};
scenes[14]=function(t){
 toneBG('#051729','#183750',448,504,1550);
 T('用全年实测拟合转移概率',99,118,42,slate,500);
 two('今天的天气，|往往延续到明天。',89,269,68,white,1.28);
 let y=681,k=at(t,2.76,4.01),r=220;
 skyGlass(2,365,y,r,t,gold);
 arc0(365,y,r+24,-PI/2,PI*1.5,'#c4bdaf3f',8);
 ring(365,y,r+24,k*D.A[2][2],gold,12);
 rise(t,4.44,()=>{T('晴天之后仍是晴天',96,1008,39,white,570);N(pct(D.A[2][2]),490,1012,66,gold)});
 const X=i=>1036+295*i,Y=j=>357+j*238;
 T('今天',789,210,37,slate);C('明天',X(1),106,39,slate);line(946,122,1751,122,'#648398',1.9);
 for(let j=0;j<3;j++){
    C(weather[j],X(j),211,43,WET[j],570);T(weather[j],772,Y(j)+19,43,WET[j],570);
 }
 for(let j=0;j<3;j++)for(let i=0;i<3;i++){
   let x=X(i),y=Y(j),d=D.A[j][i],v=fast(t,.21+.29*j+.112*i,.88+.29*j+.112*i),hi=j===i,rr=Math.sqrt(d)*124*v;
   fade(v,()=>{
     dot(x,y,110,null,'#5570844a',1.6);
     dot(x,y,rr,radial(x-34,y-55,245,[[0,WET[i]+(hi?'cf':'66')],[1,WET[i]+'0f']]),hi?WET[i]:'#6d8da4',hi?3:1.6);
     shadow(1,2,6,'#00000080',()=>N(pct(d,2),x,y+17,hi?47:42,white,'center',hi?710:490))
   })
 }
 fade(at(t,2.7,3.22),()=>{let u=Y(2);line(912,u-115,1761,u-115,gold,2.8);line(912,u+115,1761,u+115,gold,2.8)})
};

// An engraved illustration of a geometric run length, not observed episode counts.
function sunPaper(u,v,r,alpha,which){
 fade(alpha,()=>{
   dot(u,v,r,'#f8e7bf','#af3d2388',2);
   let rr=r*Math.sqrt(Math.pow(D.A[2][2],which));
   dot(u,v,rr,ls(u,v-r,u,v+r,[[0,'#f1903b'],[.53,'#d95324'],[1,'#992615']]));
   maskDisc(u,v,rr,()=>{
    let m=1;
    for(let y=-r;y<r;y+=7){line(u-r,v+y,u+r,v+y,'#6a211974',m);m+=.033}
    for(let i=0;i<23;i++){let y=v+18+rand(13*i+1)*116,x=u-r*1.45+rand(i*25)*1.4*r;
        line(x,y,x+rand(i*4)*91+20,y,'#ffda9e85',1+rand(i*4)*3)}
   });
 })
}
function hills(t){
 for(let j=0;j<3;j++){
   let h=range(202,i=>{let x=i*10-40,q=x+t*1.85*(1+j),y=732+j*58-79*Math.sin(q/277+1.2*j)-41*Math.cos(q/107+j)-33*Math.cos(q/68+.34*j)-9*Math.cos(q/16.5)-rand(i+j*17)*16;
      return [x,y]});
   let col=['#d98144','#a7361d','#59241b'][j];
   poly(h.concat([[2000,1155],[-100,1155]]),col);
   for(let i=0;i<h.length;i++){
     let [x,y]=h[i];line(x,y+12,x-65,y+87+71*rand(i),'#ffc77a28',1.75);
     if(i%2===0)line(x,y+5,x-50,y+57,'#ffe5b325',1.6)
   }
 }
 rect(0,774,W,306,ls(0,774,0,1033,[[0,'#51231900'],[.53,'#4d211be8'],[1,'#4d211b']]));
 rect(0,0,W,H,grain)
}
scenes[15]=function(t){
 base('#f9e6bf');
 let q=D.A[2][2];
 textline('从晴天开始，推算连续晴天的长度',84,126,68,cedar);
 T('每多晴一天，连续晴天的概率就再乘 77.98%。',90,216,42,umber,540);
 for(let j=0;j<5;j++){
    let x=236+361*j,k=fast(t,.37+j*.63,.96+j*.63);
    sunPaper(x,443,143,.2+.8*k,j);
    fade(k,()=>{
     C('至少 '+(j+1)+' 天',x,303-18,36,cedar,580);
     N(pct(Math.pow(q,j),j>0?1:0),x,469,51,cream,'center',730)
    });
 }
 hills(t);
 when(t,3.12,()=>{T('从一段晴天的第一天算起',92,765,41,cream,570);T('连续天数服从几何分布',93,847,49,cream,640)});
 rise(t,4.7,()=>{N('1 ÷ (1 − 0.7798)',87,992,83,cream,'left',540);
  T('平均',1168,959,52,cream,560);N(fmt(1/(1-q),2),1325,973,157,gold,'left',660);T('天',1762,960,58,cream,550)});
};
function slices(x,y,r,v,cols,strokeSize=14){
 let a=-PI*.5;
 for(let j=0;j<3;j++){let b=TAU*v[j];if(b>.00001)arc0(x,y,r,a,a+b,cols[j],strokeSize);a+=b}
}
scenes[16]=function(t){
 base('#e8eee9');const d=DAY;
 textline('C 站最近三天都判为阴雨',82,118,63,ink);
 T('用年初 109 天重估转移概率，再依次读入 5 月 12 至 18 日的实测记录。',89,198,39,mute);
 let t0=.28,dt=.76,xx=i=>164+i*181.5,prX=1601;
 const a1=at(t,4.03,4.67);
 T('实测辐照度',88,314,37,ink,560);T('先推算，再用实测更新天气概率',87,630,36,ink,580);
 for(let i=0;i<7;i++){
    let k=fast(t,t0+i*dt,t0+i*dt+.6),x=xx(i),s=d.filters[i],lab=s.indexOf(Math.max(...s)),p=points(d.history[i],x-75,493,150,141,950);
    const q=at(t,t0+i*dt+.16,t0+i*dt+.59),a=sweep(d.predHistory[i],s,q);
    line(x-77,493,x+77,493,'#93a9a1',2);
    C((12+i)+' 日',x,546,34,mute,500);
    area(p,DRY[lab]+'30',493,k);trace(p,DRY[lab],4.4,k,[],5);
    fade(k,()=>{slices(x,744,54,a,DRY,18);mark(x,744,16,lab,DRY[lab]);C(weather[lab],x,875,37,DRY[lab],600)});
    fade(3.9*k*(1-k),()=>{line(x,342,x,494,DRY[lab],3.6);dot(x,744,76,null,DRY[lab],3)})
 }
 let split=1351;
 line(split,275,split,901,'#7b988e8c',2.5);
 C('5 月 19 日的先验',prX,317,42,ink,600);
 for(let j=0;j<3;j++){
   let y=475+j*160,u=fast(t,5.87+j*.15,6.51+j*.15);
   fade(u,()=>{T(weather[j],1416,y,40,DRY[j],560);N(pct(d.prior[j]),1818,y+5,60,DRY[j],'right',670);
     rect(1417,y+35,401,17,'#1b486f16');rect(1417,y+35,401*d.prior[j]*u,17,DRY[j])})
 }
 rise(t,6.73,()=>{C('18 日几乎可以确定是阴雨。再推一天，19 日的阴雨概率为 82.24%。',947,1005,43,ink,590)})
};
