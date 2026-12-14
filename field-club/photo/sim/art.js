'use strict';
/* 原创分层取景插画。画面主体按横向视野近似缩放；色彩、虚化和拖影为教学示意。 */
const paint=(()=>{
 let c,seed;
 const rnd=()=>((seed=(seed*1664525+1013904223)>>>0)/4294967296);
 const rect=(x,y,w,h,f)=>{c.fillStyle=f;c.fillRect(x,y,w,h)};
 function grad(y1,y2,...cols){const g=c.createLinearGradient(0,y1,0,y2);cols.forEach((col,i)=>g.addColorStop(i/(cols.length-1),col));return g}
 function oval(x,y,w,h,f,t=0){c.beginPath();c.fillStyle=f;c.ellipse(x,y,w,h,t,0,Math.PI*2);c.fill()}
 function path(s,f,w=0){let p=new Path2D(s);if(w){c.strokeStyle=f;c.lineWidth=w;c.stroke(p)}else{c.fillStyle=f;c.fill(p)}}
 function line(x,y,a,b,color,width=1){c.beginPath();c.strokeStyle=color;c.lineWidth=width;c.moveTo(x,y);c.lineTo(a,b);c.stroke()}
 function glow(x,y,r,col){let g=c.createRadialGradient(x,y,0,x,y,r);g.addColorStop(0,col);g.addColorStop(1,'#ffffff00');rect(x-r,y-r,r*2,r*2,g)}
 function layer(x,y,s,fn){c.save();c.translate(x,y);c.scale(s,s);fn();c.restore()}
 function bird(x,y,s,col){layer(x,y,s,()=>path('M-23 -6 Q-5 -6 0 1 Q9 -12 25 -12 Q6 -6 0 6 Q-6 -1 -23 -6',col))}
 function lake(mode){
  const gold=mode===0,night=mode===6,navy=night?'#142239':'#254c54';
  rect(0,0,1200,800,gold?grad(0,490,'#526d80','#e5a381','#fed89a','#ffe5b0'):night?grad(0,460,'#11132c','#414977','#c16c7e'):grad(0,480,'#448398','#9bd2cf','#ffe9c0'));
  const sunX=gold?814:night?938:292;
  glow(sunX,225,250,gold?'#ffcd77ca':'#f8d69865');oval(sunX,225,night?30:57,night?30:57,'#fff4cc');
  for(let i=0;i<90;i++){let x=rnd()*1300,y=60+rnd()*310;oval(x,y,rnd()*110,1+rnd()*3,night?'#8299c51d':'#fff7db30',-.08)}
  for(let i=0;i<4;i++){
   let base=327+i*30;
   let p='M-12 460 ';
   for(let x=-12;x<1230;x+=6){let y=base-(.4+.6*Math.abs(x-630)/600)*(30*Math.sin(x/123+i*4)+12*Math.cos(x/40+i)+14*Math.sin(x/53-i*3)+28)+rnd()*5;p+='L'+x+' '+y}
   path(p+' L1220 460z',(gold?['#c18270','#98656a','#6e5662','#433f51']:night?['#644e6f','#46405f','#282d49','#1e223b']:['#79aaa9','#63959c','#4a767e','#355f6c'])[i]);
  }
  if(gold||mode===5){
   layer(238,317,1,()=>{
    for(let i=0;i<6;i++){
     const w=17+i*3,y=i*16;
     rect(-w,y,w*2,20,'#5e434d');
     path('M'+(-w-14)+' '+(y-1)+'Q0 '+(y+7)+' '+(w+14)+' '+(y-1)+'L0 '+(y-12)+'Z','#443749');
     for(let x=-w+5;x<w;x+=8)rect(x,y+5,3,6,'#fabf84');
    }
    line(0,-29,0,-5,'#473b4a',3);oval(0,-21,3,3,'#473b4a');
   });
  }
  if(night||mode===3)for(let i=0;i<75;i++){
   let x=i*17,w=14+rnd()*18,y=326+rnd()*112;
   rect(x,y,w,460-y,navy);
   for(let a=4;a<w-3;a+=7)for(let b=y+5;b<450;b+=9)if(rnd()>.57)rect(x+a,b,3,3,night?'#ffc66a':'#e7e4d77a');
  }
  rect(0,444,1200,360,gold?grad(444,800,'#e5a687','#886675','#344554'):night?grad(444,800,'#704864','#192846','#121727'):grad(444,800,'#73b1b5','#388394','#14465d'));
  for(let i=0;i<2100;i++){
   let y=445+rnd()*360,x=rnd()*1200,w=rnd()*(8+(y-444)*.12);
   let shine=Math.abs(x-sunX)<(y-360)*rnd()*.6;
   rect(x,y,w,1+rnd()*(y-365)*.005,shine?(night?'#f4a28b80':'#fff3baaa'):(rnd()<.46?'#142b451f':'#fff6df2c'));
  }
  if(!night){bird(522,194,.69,'#434052');bird(551,155,.41,'#514755');bird(463,209,.38,'#544456')}
 }
 function willow(){
  for(let i=0;i<46;i++){
   let x=rnd()*450-53,h=rnd()*(1-x/510)*345,cl=['#273639','#294346','#495044'][i%3];
   path('M'+x+' -10q-17 67 -36 '+h,cl,2);
   for(let y=0;y<h;y+=9){let u=x-37*y/h;oval(u,y,3+rnd()*3,14+rnd()*8,cl,.38+rnd()*.75)}
  }
  path('M0 4Q160 49 436 -12L384 -45H-9Z','#232e34');
 }
 function friend(x,y,s,n){
  const palettes=[['#175765','#102b37','#337f80'],['#ffc463','#a04e37','#ffe49b'],['#ce5b40','#662e3c','#f7965d'],['#87a5ad','#385061','#cad7c9']];
  const [mid,dark,light]=palettes[n];
  layer(x,y,s,()=>{
   oval(0,-28,76,101,'#312733');
   rect(-33,8,66,70,'#995441');
   path('M-39 26Q-49 43 -93 54Q-123 59 -124 125L-134 378L133 378L121 117Q120 67 91 54L41 25Z',grad(40,270,mid,dark));
   path('M-120 130L-105 81Q-96 64 -48 50Q-92 82 -86 201L-97 180L-100 321H-139Z',dark+'99');
   path('M42 33Q106 53 113 75L132 350L112 320L98 168L92 77Z',light+'a3');
   path('M-43 46L-61 55L-68 157M49 46L67 55L68 160','#232936',19);
   path('M-90 317L-85 152Q-78 96 0 100Q78 96 85 152L90 317Z',n===2?'#293b43':'#2c3440');
   path('M-81 179L-76 148Q-63 111 0 111Q65 111 76 148L81 179Z','#364657');
   rect(-51,194,102,81,'#242c36');line(-51,199,51,199,'#ad815c',4);rect(-16,134,32,18,'#a27c55');
   oval(0,-55,63,76,'#482d32');oval(-6,-55,65,75,'#2b2531');
   if(n===0||n===2){path('M-65 -68Q-69 22 -95 62Q-31 101 59 77L34 64L87 70Q65 35 63 -62Z','#28242e');path('M-64 -90Q-65 -11 -89 57Q-71 54 -64 28L-55 63Q-39 11 -41 -87Z','#453038')}
   if(n===0){oval(0,-72,109,22,'#b67645');path('M-71 -76Q-71 -150 -5 -141Q58 -144 71 -76Z',grad(-140,-70,'#ffe3a0','#d89953'));rect(-68,-97,135,15,'#68433a');oval(0,-79,109,15,'#edb868')}
   if(n===1){path('M-76 -49Q-79 -141 -6 -141Q74 -141 73 -56Z',grad(-142,-45,'#9b785d','#465962'));rect(-74,-69,146,20,'#394955');oval(0,-140,8,5,'#344553')}
   if(n===2){oval(13,-124,36,31,'#2b232c');oval(30,-103,18,10,'#f3b660',.4)}
   if(n===3){path('M-71 -50Q-87 -128 -6 -137Q76 -135 73 -64L51 -92L8 -85L-23 -100L-49 -82Z','#1f242e')}
  })
 }
 function group(){
  friend(-371,15,.95,0);friend(370,-6,1.02,3);friend(-128,-31,1.03,1);friend(125,20,.95,2);
 }
 function gallery(){
  rect(0,0,1200,800,grad(0,680,'#644e40','#dcc4aa','#e6d0ad','#947764'));
  rect(0,645,1200,165,grad(645,800,'#735845','#bc9470'));line(0,642,1200,642,'#513827',7);
  for(let i=-9;i<=9;i++)line(600+i*100,647,600+i*180,800,'#533e2f6b',2);
  for(let x=186;x<1200;x+=414){glow(x,320,324,'#fff6d7ed');rect(x-15,50,30,52,'#48433f');oval(x,102,15,5,'#fff1b5')}
  line(0,51,1200,51,'#514235',8);
 }
 function triptych(){
  for(let i=0;i<3;i++)layer((i-1)*344,0,1,()=>{
   rect(-146,-208,312,441,'#41312a55');rect(-156,-220,312,440,'#42362e');rect(-148,-212,296,424,'#ebdebd');
   c.save();c.beginPath();c.rect(-130,-188,260,376);c.clip();
   const col=['#225e61','#a13d31','#152f40'][i];
   rect(-130,-188,260,376,grad(-188,188,i===1?'#f1b66e':'#efdfa9',i===2?'#558a85':'#f8d79f'));
   oval(50-i*39,-80,55,55,i===1?'#fff6b3':'#dd5335');
   for(let j=0;j<6;j++){let y=-125+j*42;path('M-154 238L-154 '+y+' Q-58 '+(y+138)+' 0 '+(y+70)+'T154 '+(y+62)+'V238Z',j===5?col:col+'77')}
   for(let k=0;k<105;k++)rect(rnd()*280-140,rnd()*160+54,rnd()*16,1,'#fff2a851');
   bird(44,-6,.57,'#2c3230');bird(62,-24,.35,'#2c3230');c.restore()
  })
 }
 function garden(){
  rect(0,0,1200,800,grad(0,800,'#76a2af','#f8cbaf','#b96777'));
  path('M50 840Q220 380 72 -45L164 -58Q291 353 188 840M187 419Q244 189 685 -23L697 -6Q346 183 187 495','#543c44');
  path('M987 840Q903 168 1155 0L1199 2Q965 320 1110 810','#624744');
  for(let i=0;i<980;i++){let x=rnd()*1250-25,y=(rnd()-.1)*720-130*Math.sin(x/1200*3);let r=5+rnd()*25;oval(x,y,r,r,['#edb5b6','#ffcfc6','#ffddd1','#f1a8a7','#feeee2','#bb7179'][i%6])}
  for(let i=0;i<90;i++)oval(rnd()*1200,rnd()*800,8+rnd()*13,16,'#fff6d688');
  glow(887,239,442,'#ffe3b2bf');
 }
 function portrait(){
  layer(0,0,1,()=>{
   path('M-277 -29Q-334 -647 27 -643Q365 -612 271 -82L384 277H-395Z','#4c2f36');
   path('M-83 -18L-106 146L-242 213L0 406L207 211L108 139L74 -55Z','#cd7351');
   path('M-224 -408Q-233 -40 -14 9Q195 -24 229 -389L98 -550Z',grad(-480,-5,'#d87357','#f8bc89'));
   path('M-289 -280Q-328 -628 34 -640Q307 -608 280 -254Q118 -393 122 -517Q-18 -372 -289 -280','#422e34');
   path('M-298 -244Q-323 -620 41 -633Q-212 -568 -298 -244M265 -287Q272 -449 157 -527Q289 -502 265 -287','#92544b');
   for(let n of [-1,1]){
    let x=n*103;oval(x,-232,36,17,'#fff0cd');oval(x-6,-231,17,17,'#412e32');oval(x-10,-237,5,5,'#ffefde');
    path('M'+(x-40)+' -232q34 -37 80 -1','#513033',7);
    path('M'+(x-40)+' -283q32 -22 84 -6','#5e3731',10);
    oval(x*1.46,-176,39,18,'#ec825f9e');oval(n*224,-115,12,21,'#f5cd79');
   }
   path('M-8 -213L-25 -153L4 -151','#ae6045',5);path('M-49 -94Q-1 -48 46 -97Q2 -77 -49 -94','#a4443e');
   path('M-499 643L-485 302Q-473 207 -112 128L-39 240L109 128Q472 206 488 306L499 643Z',grad(120,590,'#fff0cf','#e2b38c'));
   path('M-162 127L-219 168L-120 363L-37 244L62 346L181 149L103 112L-37 234L-110 106Z','#faf0d9');
   for(let y=330;y<640;y+=102)oval(-40,y,12,12,'#af8565');
  })
 }
 function boat(){
  for(let i=0;i<160;i++){let x=rnd()*500-555,y=(x+55)*rnd()*.25+90;oval(x,y,5+rnd()*33,rnd()*8,'#f6f9e0bc',.12)}
  path('M-440 -61L-244 -57L-140 -176L151 -173L284 -61L500 -111Q413 123 130 120L-385 99Z','#fff3d3');
  path('M-434 -13Q80 41 484 -71L430 18Q206 174 -384 98Z','#cb562e');
  path('M-398 65Q132 139 442 4Q317 152 -386 110Z','#253f51');
  path('M-197 -67L-129 -149L-2 -149L-2 -70ZM24 -147L139 -147L241 -71L24 -71Z','#235260');
  line(-90,-216,-90,-172,'#3c5157',8);line(-101,-220,-49,-220,'#f8eed3',8);
  for(let i=0;i<232;i++){let x=rnd()*870-460;oval(x,100+rnd()*45-44*Math.pow(x/430,2),4+rnd()*45,1+rnd()*8,'#f8f9e8ab',-.14)}
 }
 function teaRoom(){
  rect(0,0,1200,800,grad(0,800,'#1c2328','#172b2a','#8e6340'));
  for(let x=0;x<1200;x+=142)rect(x,0,9,540,'#111a1c');
  for(let j=0;j<80;j++){let x=rnd()*1200,y=150+rnd()*390;oval(x,y,5+rnd()*15,12,['#eebb6d96','#cd6c3c99','#a8d3c291'][j%3])}
  glow(230,238,298,'#ffbd56ca');path('M143 96H303L368 316H74Z',grad(96,316,'#b87338','#ffe5a4'));rect(213,316,20,222,'#72492a');
  rect(0,526,1200,290,grad(527,800,'#855238','#573221','#271f21'));
  for(let j=0;j<130;j++)rect(rnd()*1200,535+rnd()*270,rnd()*360,1+rnd()*2,'#f6a96a27');
 }
 function cup(){
  oval(-15,301,534,106,'#140e1190');oval(-25,276,475,99,'#e2b779');oval(-25,260,476,89,'#fff1ba');
  path('M203 -83C553 -233 570 153 160 165','#cda276',64);
  path('M-371 -142Q-313 292 -26 278Q232 287 277 -142Z',grad(-140,281,'#ffe7b3','#6f997c','#25464b'));
  oval(-46,-147,324,90,'#ffe9ba');oval(-46,-143,293,69,'#885225');oval(-46,-132,257,52,'#b46f2e');
  oval(-121,-153,132,11,'#f7cd81aa',-.04);
  path('M-310 -69Q-252 131 -172 111Q-289 25 -310 -69','#ffefd56a');
 }
 function egret(){
  path('M-510 58L-84 19L-118 49L-502 73Z','#654847');
  path('M-344 66Q-239 -24 11 -50Q92 -52 166 -114Q259 -198 334 -102L190 -62Q189 92 -78 85Z','#fff3d7');
  path('M-117 13Q-431 -438 -253 -403Q-122 -370 61 -32Z','#c7d8d5');
  path('M-71 10Q-290 -261 -444 -321Q-369 -322 -300 -279L-424 -362Q-355 -355 -213 -251L-320 -371Q-239 -367 -141 -256L-217 -360Q-117 -350 30 1Z','#fff6dc');
  path('M-13 -29Q-61 251 -381 347L-272 265L-396 303Q-351 227 -250 213L-380 224Q-295 160 -215 153L-329 159Q-280 99 -13 -29Z','#ffefd4');
  oval(289,-108,11,11,'#373533');path('M315 -126L511 -91L321 -92Z','#d89635');
 }
 function bridge(p){
  path('M-485 188V-9H485V188H380Q337 -105 0 177Q-343 -105 -380 188Z','#151c2b');
  line(-493,-15,493,-15,'#cad1d0',9);
  for(let x=-460;x<=460;x+=115){line(x,-16,x,-114,'#222538',6);oval(x,-117,10,10,'#ffdb91');glow(x,-117,55,'#ffc15aca')}
  for(let n=0;n<7;n++){
   let x=-390+n*132,w=Math.min(470,275/p.s);
   line(x-w/2,-40,x+w/2,-40,'#fb7847',7);line(x-w/2+13,-30,x+w/2+13,-30,'#ffe6a9',4);
   oval(x,-40,11,6,'#fff4ea');glow(x,-40,24,'#ff7f31');
  }
 }
 function stadium(){
  rect(0,0,1200,800,grad(0,800,'#102a40','#2a7479','#235561'));
  for(let x=0;x<=1200;x+=143){rect(x,0,7,563,'#163747');rect(x+34,96,93,12,'#fdffe5');glow(x+80,103,125,'#fef7c984')}
  rect(0,540,1200,260,'#318773');line(0,697,1200,697,'#bee6c5',6);line(291,540,-125,800,'#c9e3d2',7);line(909,540,1325,800,'#c9e3d2',7);
  rect(0,326,1200,186,'#1c3f49a8');
  for(let i=0;i<1200;i+=17)line(i,326,i,512,'#162a3570',2);
  for(let i=326;i<515;i+=17)line(0,i,1200,i,'#162a3570',2);rect(0,319,1200,9,'#f6f7e9');
 }
 function smash(){
  oval(0,293,130,21,'#12363982');
  path('M-12 42L-79 162L-181 178M23 32L54 109L176 215','#d5854f',39);
  path('M-190 165L-213 189L-189 220M160 215L182 231L237 225','#fff9d5',28);
  path('M-74 -99L-195 -52L-293 -98M45 -107L138 -140L177 -205','#eeaa72',30);
  path('M171 -201L274 -276','#e3edcf',7);oval(312,-308,62,39,'#e8efdf6a',-.62);c.strokeStyle='#eef3c6';c.lineWidth=7;c.stroke();
  path('M373 -326L411 -359L443 -331L389 -316Z','#fffbe7');oval(380,-319,9,9,'#fff7e2');
  oval(-23,-165,36,43,'#e69b62');path('M-57 -154Q-86 -203 -35 -218Q2 -228 24 -183L-7 -189L-20 -176L-48 -175Z','#1d2833');
  path('M-80 6L-87 87L-16 109L5 60L39 97L102 66L58 -23Z','#1a2d43');
  path('M-12 -130L78 -164L107 -107L52 -72L75 3L-74 32L-93 -69L-134 -57L-147 -113L-62 -142Z','#ff8644');
  path('M-80 -49L53 -112L50 -97L-79 -24Z','#ffeda7');
 }
 const backgrounds={}, subjects=[group,triptych,portrait,boat,cup,egret,bridge,smash],heights=[441,363,435,477,424,385,455,395];
 function artwork(canvas,index,p){
  const l=scenarios[index],result=judge(l,p),{coverage:k,delta}=result;
  c=canvas.getContext('2d');c.save();c.scale(canvas.width/1200,canvas.height/800);c.lineCap='round';c.lineJoin='round';
  if(!backgrounds[index]){
   let out=c,b=document.createElement('canvas');b.width=1200;b.height=800;c=b.getContext('2d');seed=249+index;
   if(index===1)gallery();else if(index===2)garden();else if(index===4)teaRoom();else if(index===7)stadium();else lake(index);
   if(index===0)willow();backgrounds[index]=b;c=out;
  }
  c.save();let blur=index===2?Math.min(14,Math.max(1,48/p.a*p.f/50*2/p.d)):(index===4?5:0);
  if(blur&&'filter' in c)c.filter='blur('+blur*canvas.width/1200+'px)';
  const bgZoom=1+Math.min(.72,Math.max(0,(p.f-l.solution[0])/l.solution[0]*.36));
  c.translate(600,400);c.scale(bgZoom,bgZoom);c.drawImage(backgrounds[index],-620,-414,1240,828);c.restore();
  seed=index*3+8;
  const trace=index===4&&!p.x && p.s<p.f ? Math.min(42,p.f/p.s*3) :l.motion && p.s<l.motion?Math.min(136,22*(l.motion/p.s-1)):0;
  if(trace>0){c.save();c.globalAlpha=.1;for(let j=1;j<=10;j++)layer(600-j*trace/10,heights[index],k*1.2,()=>subjects[index](p));c.restore()}
  layer(600,heights[index],k*1.2,()=>subjects[index](p));
  if(Math.abs(delta)>.04)rect(0,0,1200,800,delta<0?'rgba(7,10,15,'+Math.min(.92,1-2**(delta*.57))+')':'rgba(255,247,224,'+Math.min(.89,1-2**(-delta*.47))+')');
  const grain=Math.max(0,Math.log2(p.iso/400));
  for(let j=0;j<6500+grain*1250;j++)rect(rnd()*1200,rnd()*800,1+grain*.25,1+grain*.22,rnd()>.5?'rgba(255,255,235,'+(.04+grain*.02)+')':'rgba(13,8,11,'+(.04+grain*.02)+')');
  c.restore();
 }
 return artwork;
})();
