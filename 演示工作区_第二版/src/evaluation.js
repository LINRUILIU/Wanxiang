
// V. Nine true forward splits, each showing every calendar day in its actual position.
scenes[27]=function(t){
 base('#f5ecdb');let s=at(t,.31,2.31);
 textline('两次改判一得一失，把检验铺到全年',85,115,63,ink);
 T('逐轮增加训练天数，用随后 7 天作首段历史，再逐日滚动预测 25 天。',89,207,40,mute);
 let X=i=>301+i*2.91,Y=i=>329+60*i;
 for(let [n,txt,clr] of [[100,'训练长度',ink],[417,'前四轮用于开发',teal],[1063,'每轮向后移 32 天',rust]])T(txt,n,280,32,clr,575);
 for(let i=0;i<9;i++){
    let n=77+32*i,k=fast(t,.22*i,.22*i+.77),y=Y(i);
    R(n+' 天',249,y+10,37,i<4?jade:ink,570);
    rect(X(0),y-18,X(365)-X(0),34,'#22362a0e');
    fade(.18+.82*k,()=>clip(X(0)-1,y-19,(X(n+32)-X(0)+3)*k,42,()=>{
       rect(X(0),y-18,X(n)-X(0),34,i<4?'#2a7369':'#294457');
       rect(X(n),y-18,X(n+7)-X(n),34,'#e4a341');rect(X(n+7),y-18,X(n+32)-X(n+7),34,rust);
       for(let j=0;j<n+32;j++){
         if(j<n+7&&j%7)continue;
         line(X(j),y-18,X(j),y+15,'#f0e6c97b',j<n+7?1.5:1)
       }
    }));
 }
 for(let [x,n,k] of [[102,'拟合模型',ink],[497,'七天历史','#ac650c'],[915,'25 个目标日',rust]]){
    rect(x,906,32,32,k);T(n,x+59,937,38,ink,560)
 }
 let xx=1637;
 when(t,.79,()=>C('9 轮 × 3 站 × 25 天',xx,323,39,ink,540));
 rise(t,1.44,()=>{N('675',xx,513,144,forest,'center',660);C('个公开站日',xx,602,42,forest,550)});
 rise(t,4.35,()=>{N('64,800',xx,793,86,rust,'center',590);C('个功率预测值',xx,885,39,ink,520)});
};
scenes[28]=function(t){
 toneBG('#072e2d','#1c5b4d',1345,478,1280);
 let x0=101,x1=1142,names=['原版岭回归','V1 相似日','V2 三态校正'],colors=[saffron,white,leaf];
 textline('九轮合计，三座站的误差都下降',88,122,65,cream);
 T('675 个站日，三站等权 nMAE',95,218,42,sea);
 let Y=v=>812-v*131,X=i=>269+310*i;
 for(let k of [0,1,2,3,4]){
   let y=Y(k);
   line(133,y,1058,y,'#eaedd133',2);R(k+'%',106,y+12,31,sea);
 }
 for(let j=0;j<3;j++){
    let x=X(j);
    C(cities[j]+' 站',x,878,39,cream,540);
    for(let i=0;i<3;i++){
       let k=fast(t,.09+j*.14+i*.47,.85+j*.14+i*.47),y=Y(D.siteMetrics[j][i]*k),xx=x+(i-1)*79;
       let col=colors[i];
       if(k<.01)continue;
       rect(xx-28,y,59,812-y,ls(xx,y,xx,815,[[0,col+'ed'],[1,col+'55']]));
       poly([[xx-28,y],[xx+31,y],[xx+41,y-11],[xx-18,y-11]],col);
       poly([[xx+31,y],[xx+41,y-11],[xx+41,801],[xx+31,812]],col+'68');
    }
    let p=fast(t,.4+j*.36,1.23+j*.36),y=367+j*162;
    fade(p,()=>{rect(1157,y-26,33,33,colors[j]);T(names[j],1215,y+6,39,colors[j],580);N(FP(D.overall[j],3),1812,y+8,62,colors[j],'right',610)})
 }
 rise(t,2.07,()=>{T('V2 比原版低',1161,820,40,white,550);N(pct(1-D.overall[2]/D.overall[0]),1152,972,126,leaf,'left',650)});
 rise(t,4.91,()=>{T('其中预留 45 站日，原版到 V2',90,1007,35,sea,510);N('2.896% → 1.780%',644,1008,44,cream)});
};
scenes[29]=function(t){
 base('#f5f0e3');
 textline('去掉波动特征，九轮误差都上升',86,119,61,ink);
 T('同样的站日上，去掉波动带来的损失约为去掉七日历史的 6 倍。',90,207,40,mute);
 let g=fig(156,844,1084,491,0,8,4,1);
 let key=[2,3,4],colors=[teal,rust,cobalt],names=['完整 V2','去掉波动','去掉七日历史'];
 coor(g,[0,8],[1,2,3,4],mute,'#c5cfc8',32);
 g.axis(range(9,i=>[i,i+1]),ink,35);
 T('nMAE（%）',91,292,37,ink,550);C('验证轮次',698,986,39,mute,570);
 for(let j of [1,2,0]){
   let u=key[j],q=g.P(D.rounds.map(r=>r[u])),a=(j===0?1:j===1?at(t,1.29,2.53):at(t,4.26,5.5)),col=colors[j];
   let y=307+j*237;
   if(j===1)fade(a,()=>band(q,g.P(D.rounds.map(r=>r[2])),'#de3f1126',a));
   if(j!==0)for(let i=0;i<9;i++){
      fade(a,()=>line(...q[i],g.x(i),g.y(D.rounds[i][2]),col+'78',2))
   }
   trace(q,col,6.2,a,j===2?[14,10]:[],8);
   q.forEach(([x,y],i)=>{if(a>=i/8&&a>.02)onDot(x,y,col,paper,9)});
   fade(a,()=>{legend(names[j],1363,y,col,ink,j===2?1:0,40);N(FP(D.overall[u],3),1358,y+91,74,col,'left',630);
     if(j>0)T('增加 '+fmt(D.overall[u]-D.overall[2],3)+' 个百分点',1362,y+166,37,col,540)})
 }
 when(t,6.64,()=>{
   let a=g.x(2),b=g.x(8),y1=g.y(D.rounds[2][4]),y2=g.y(D.rounds[8][4]);
   dot(a,y1,23,null,cobalt,3);line(a-8,y1+22,351,740,cobalt,2.8);
   C('去掉历史后略好',345,789,37,cobalt,590);
   when(t,7.4,()=>{dot(b,y2,23,null,cobalt,3);line(b+8,y2-24,b-10,y2-144,cobalt,3);R('持平',1248,y2-170,36,cobalt,590)})
 })
};

// 675 individual footprints. Index j is site-day order, i is rank by the top two no-history probabilities.
function mosaic(t,sorted){
 let u=sorted?step(t,.13,2.34):0,sig=sorted?1:at(t,.4,1.93);
 const h=39.4,w=41.3,X=135,Y=292;
 let rel=(rank,right)=>[X+w*Math.floor(rank/17)+(right?34:0),Y+(rank%17)*h*.74];
 if(sorted)fade(at(t,1.69,2.55),()=>{
   rect(102,252,196,542,'#ffefa51c');
   line(318,252,318,795,'#ffdd86d9',3);
   line(104,257,290,257,gold,3);line(104,792,290,792,gold,3)
 });
 for(let j=0;j<2;j++)D.decisions.forEach(([gap,sign,orig,shift],i)=>{
   if(j!==+(sign!==0))return;
   let v=sorted?step(t,.1+rand(i)*.31,2.05+rand(i)*.31):0;
   let [x,y]=sweep(rel(orig,0),rel(i,i>=68),v);
   y-=Math.sin(v*PI)*55*(rand(i+733)-.5);
   let k=sorted?1:fast(t,.06+orig*.002,.53+orig*.002);
   let col=j?(sign>0?aqua:coral):'#3e606a';
   let p=j?k:sorted?1-.30*u:k;
   if(j===0){
     c.globalAlpha=.27+p*.64;
     let a=14.7,b=9.8;
     rect(x-a,y-b,a*2,b*2,col);
     line(x-a,y-b,x+a,y-b,'#83a9a4',1.8);line(x,y-b,x,y+b,'#a7bcb529',1.7);
     c.globalAlpha=1
   }else{
     fade(k,()=>{
       let rr=1+Math.sin(PI*k)*.48;
       if(!sorted&&Math.abs(shift)===2)fade(at(t,3.67,4.35),()=>dot(x,y,16.4,null,gold,2.4));
       if(sign>0){dot(x,y,12*rr,col,deep,1.8);line(x-5,y,x+5,y,deep,3.3)}
       else{mark(x,y,13*rr,1,col);line(x-4,y+2,x+4,y+2,deep,3);line(x,y-2,x,y+6,deep,3)}
     })
   }
 })
}
function benefitLegend(x,y){
 mark(x,y-14,13,0,aqua);T('误差下降',x+31,y,36,aqua,560);
 mark(x+243,y-14,14,1,coral);T('误差上升',x+276,y,36,coral,560)
}
scenes[30]=function(t){
 base('#071f2d');
 textline('七日历史只改动了 14 次天气判断',91,118,63,cream);
 fade(1-at(t,3.49,3.81),()=>T('一格代表一个站日，比较加入历史前后的天气判断。',95,202,39,slate));
 rise(t,3.81,()=>{dot(118,188,16,null,gold,3);T('其中 13 次改判发生在晴天和阴雨之间。',163,203,42,gold,560)});
 benefitLegend(1378,199);
 mosaic(t,false);
 for(let [i,x,q,s,col] of [[0,108,'661','次不变',white],[1,850,'11','次改善',aqua],[2,1400,'3','次变差',coral]]){
   rise(t,1.55+i*.5,()=>{N(q,x,985,119,col);T(s,x+[260,172,91][i],973,50,col,550)})
 }
};
scenes[31]=function(t){
 base('#071f2d');
 textline('预报越难区分两种天气，历史越可能改变选择',88,114,59,cream);
 T('按未用历史时前两名的概率差排序，从小到大。',94,201,39,slate);
 benefitLegend(1378,199);
 mosaic(t,true);
 rise(t,1.98,()=>{T('差距最小的 68 个站日',97,892,43,cream,550);
  T('集中了',99,998,43,cream,550);N('12 / 14',283,1006,85,gold);T('次改判',637,999,43,cream,550)});
 rise(t,4.01,()=>{R('其余 607 个站日',1813,894,43,slate);R('只发生 2 次改判',1813,995,55,white,610)});
};
const densityMaps=[];
function densityMap(j){
 if(densityMaps[j])return densityMaps[j];
 const layer=document.createElement('canvas');layer.width=672;layer.height=345;
 const d=layer.getContext('2d'),z=D.weaves[j],mid=Array(96).fill(0);
 d.strokeStyle=['#9bd2ff25','#ff966e1c','#ffdc831f'][j];d.lineWidth=1.65;
 for(let a of z){
   d.beginPath();for(let [i,q] of a.entries()){let x=8+6.9*i,y=326-q*379;if(i)d.lineTo(x,y);else d.moveTo(x,y);mid[i]+=q/z.length}
   d.stroke()
 }
 d.strokeStyle=WET[j];d.lineWidth=5.7;d.beginPath();mid.forEach((v,i)=>{let x=8+6.9*i,y=326-v*379;if(!i)d.moveTo(x,y);else d.lineTo(x,y)});d.stroke();
 return densityMaps[j]=layer
}
scenes[32]=function(t){
 base(night);
 for(let j of [0,1,2]){
   let x=j*640,cx=x+320,k=at(t,.21+.09*j,1.87+.09*j),color=WET[j];
   clip(x,0,641,1082,()=>{
     texture(skyNames[j],x-72+Math.cos((t+lingerTime)*.45+j)*42,-10,789,557);
     if(j===0)rain(x-20,0,680,433,t,.48);
     rect(x-1,0,644,1083,ls(0,0,0,550,[[0,'#081725a0'],[.41,'#0d182439'],[.68,'#081d2aba'],[1,night]]));
     shadow(0,3,15,'#040f25ef',()=>{textline(weather[j],cx,157,80,white,'center',710);C(D.share[j][0]+' 个站日',cx,235,42,white,570)});
     clip(x+4,246,619*(.09+.91*k),341,()=>c.drawImage(densityMap(j),x+6,261,623,314));
     rise(t,1.33+j*.28,()=>N(FP(D.stations[j]),cx,713,j===1?118:92,color,'center',620))
   });
 }
 C('按 V2 预测天气分组，叠加实测功率曲线，比较各组 nMAE。',960,843,43,slate,530);
 rise(t,4.79,()=>{C('多云占 34.2% 的站日，却贡献了 58.1% 的误差。',960,989,63,peach,650)})
};

// Immutable measured residuals on a representative cloudy day. Flip is the pointwise absolute-value operation.
scenes[33]=function(t){
 base('#f5e6cf');
 textline('多云天只看日均偏差，会漏掉约四成误差',81,123,61,cedar);
 const d=D.cloudResidual,g=fig(141,758,1010,432,24,72,24,-12),r=g.y(0),k=at(t,.21,1.42);
 T('B 站   10 月 12 日',88,231,41,ink,560);
 T('误差占装机容量的百分比',95,307,36,mute,540);
 coor(g,[24,72],[-10,0,10,20],mute,'#cbb6a8',32);
 g.axis([[24,'06:00'],[36,'09:00'],[48,'12:00'],[60,'15:00'],[72,'18:00']],mute,34);
 const flip=step(t,1.52,2.42)*(1-step(t,3.84,4.58));
 for(let j=24;j<=72;j++){
   let e=d.e[j],v=fast(t,.013*(j-24),.77+.013*(j-24));
   if(Math.abs(e)<.001)continue;
   let q=g.x(j),color=e>0?rust:cobalt;
   if(e<0&&flip>0)fade(.28*flip,()=>line(q,r,q,g.y(e),color,12,[],'butt'));
   line(q,r,q,g.y(v*mix(e,Math.abs(e),flip)),color,13.3,[],'butt')
 }
 line(135,r,1157,r,ink,2);
 legend('高估',707,229,rust,ink,0,36);legend('低估',968,229,cobalt,ink,0,36);
 when(t,.85,()=>{T('日均偏差的绝对值',92,916,37,ink,550);N(FP(d.net,3),90,1012,72,ink)});
 when(t,1.96,()=>{T('逐点绝对误差的均值',658,916,37,ink,550);N(FP(d.offset+d.net,3),654,1012,72,rust)});
 line(1219,243,1219,984,'#a3846d7c',2);
 T('全部 231 个多云站日',1302,286,43,ink,570);
 let [n,net,off,total]=D.share[1],i=fast(t,5.16,5.92);
 for(let [j,s1,q,col] of [[0,'日均偏差绝对值的均值',net,ink],[1,'正负抵消的部分',off,rust]]){
   let y=440+180*j;
   rise(t,3.94+.87*j,()=>{T(s1,1300,y-23,38,col,590);N(FP(q,2),1297,y+55,67,col,'left',600)})
 }
 fade(i,()=>{let w=494*net/total;rect(1302,749,w,40,ink);rect(1302+w,749,(494-w)*i,40,rust)});
 rise(t,6.24,()=>{T('合计 nMAE',1300,886,39,cedar,590);N(FP(total,2),1293,997,92,cedar,'left',680)})
};
scenes[34]=function(t){
 base('#ecf1e3');
 textline('冻结 V2 后，换一批模拟天气再检验',86,121,63,forest);
 T('每批 36 个站日，两种取样各 64 批，共 4,608 个目标站日。',91,208,39,mute,520);
 const g=fig(145,888,866,492,1.2,4.5,3,1.2),p=at(t,.06,2.57);
 T('V2 的 nMAE（%）',96,317,40,ink,580);
 legend('年初连续',555,313,jade,ink,2,34);legend('逐月取样',823,313,rust,ink,2,34);
 coor(g,[1.2,4.5],[1.5,2,2.5,3],mute,'#becbb9');
 g.axis([[1.5,'1.5'],[2,'2'],[2.5,'2.5'],[3,'3'],[3.5,'3.5'],[4,'4']],mute,34);
 C('原版岭回归的 nMAE（%）',583,1028,39,ink,530);
 let b=g.x(3);
 poly([[145,887],[b,396],[1011,396],[1011,887]],'#147a6a15');line(145,888,b,396,'#183d3f',3.6,[11,9]);
 T('等误差线',256,449,34,ink,540);line(401,438,515,503,ink,2.2);
 for(let j=0;j<=1;j++)D.sim[j].forEach(([x,v,y],i)=>{
    let xx=g.x(x),yy=g.y(y),f=fast(t,.02+i*.019+j*1.33,.59+i*.019+j*1.33);
    let clr=j===0?jade:rust;
    fade(f*.89,()=>dot(xx,yy,8.1*f,clr,cream,1.9));
    if(x<y)when(t,4.89,()=>{dot(xx,yy,17,null,ink,3);line(xx-19,yy,229,yy,ink,2.3);line(229,yy,229,632,ink,2.3);C('唯一例外',230,616,34,ink,600);T('另 1 批仅高出 0.005 个百分点',1128,750,34,mute,520)});
 });
 rise(t,3.87,()=>{N('127',1112,513,158,jade,'left',670);N('/ 128',1475,509,81,jade);
   T('批次落在斜线下方',1128,596,45,forest,580);T('V2 误差更小',1128,682,54,forest,640)});
 rise(t,6.48,()=>{T('逐月按模拟天气分组，多云最难预测',1127,833,37,ink,590);
  for(let j=0;j<3;j++){let x=1222+245*j;C(weather[j],x,915,37,DRY[j],550);N(FP(D.w[1][j],2),x,997,55,DRY[j],'center',620)}})
};
scenes[35]=function(t){
 film('sundown');sideShade(true,.98);
 rect(0,0,W,H,ls(0,650,0,1080,[[0,'#03162900'],[1,'#06151c92']]));
 T('次日光伏功率预测',103,126,43,white,520);
 textline('先判断天气，',92,301,87,cream);
 rise(t,.41,()=>textline('再校正辐照度。',92,418,87,cream));
 rise(t,1.41,()=>T('波动让多云更容易辨认。',101,588,47,white,590));
 rise(t,2.25,()=>T('晴雨难分时，历史更容易改变判断。',100,676,47,white,590));
 rise(t,2.89,()=>{T('675 个公开站日',104,825,39,white,520);N('nMAE  2.198%',462,829,57,saffron,'left',630)});
 when(t,3.34,()=>{T('刘睿霖    2453712',104,993,42,white,550);R('随机过程',1801,996,42,cream,540)})
};
