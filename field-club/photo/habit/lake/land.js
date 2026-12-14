'use strict';
// 原创的分层水面与山林。镜头档位只表示取景宽窄，不是光学标定。
function landscape(canvas){
 const screen=canvas.getContext('2d',{alpha:false}),layer=()=>document.createElement('canvas'),sky=layer(),frame=layer(),front=layer();
 let W=0,H=0,U=0,D=1,C=screen,seed=13,weather=0,portrait=false,sunX=0,sunY=0,waterY=0,skylineY=0,palette,iSeed,fieldLength=0;
 const TAU=2*Math.PI,rand=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296);
 const palettes=[
 ['#0d2837','#375061','#90645b','#ee9460','#ffd993','#ddb58e','#b47b63','#21434e','#132c36','#071a25','#fff0ac','#ff9980'],
 ['#020d26','#10284a','#3a476c','#b96c79','#ffc18d','#99718b','#62567a','#273e62','#182648','#071326','#ffdcab','#dda0ff'],
 ['#0a2b40','#1b5b6d','#53999e','#f1b583','#fff0aa','#b2b4a3','#648888','#295362','#142f3b','#061b2b','#ffecab','#ffa179']
 ];
 const grad=(y1,y2,cols)=>{const paint=C.createLinearGradient(0,y1,0,y2);cols.forEach((c,j)=>paint.addColorStop(j/(cols.length-1),c));return paint};
 const line=(x,y,X,Y,color,w=1)=>{C.beginPath();C.strokeStyle=color;C.lineWidth=w;C.moveTo(x,y);C.lineTo(X,Y);C.stroke()};
 const ellipse=(x,y,w,h,color,a=0)=>{C.beginPath();C.fillStyle=color;C.ellipse(x,y,Math.max(.05,w),Math.max(.05,h),a,0,TAU);C.fill()};
 const fill=(x,y,w,h,col)=>{C.fillStyle=col;C.fillRect(x,y,w,h)};
 const path=(str,col,width=0)=>{const p=new Path2D(str);if(width){C.strokeStyle=col;C.lineWidth=width;C.stroke(p)}else{C.fillStyle=col;C.fill(p)}};
 function glow(x,y,r,rgb){const g=C.createRadialGradient(x,y,0,x,y,r);g.addColorStop(0,rgb);g.addColorStop(1,'transparent');fill(x-r,y-r,r*2,r*2,g)}
 function place(x,y,k,fn){C.save();C.translate(x,y);C.scale(k,k);fn();C.restore()}
 function pagoda(x,y,size){
  place(x,y,size,()=>{
   fill(-36,-3,72,4,'#272127');fill(-28,-7,56,5,'#31252a');
   for(let i=0;i<6;i++){
    const py=-i*15-6,w=23-i*1.8;
    fill(-w,py-14,w*2,14,'#512a2b');fill(-w+3,py-12,w*2-6,10,'#ad563b');
    for(let j=0;j<8;j++){const xb=-w+2+j*(w*2-4)/7;fill(xb,py-12,2.1,9,'#3a2329');if(j<7)fill(xb+2.1,py-10,2.15,6,rand()>.19?'#ffc477':'#502d31')}
    fill(-w-4,py-4,w*2+8,3,'#3a2329');line(-w-2,py-1,w+2,py-1,'#b26442',1.15);
    C.beginPath();C.moveTo(-w-13,py-21);C.quadraticCurveTo(-w-10,py-11,-w/2,py-17);C.lineTo(0,py-(i<5?23:38));C.lineTo(w/2,py-17);C.quadraticCurveTo(w+10,py-11,w+13,py-21);C.lineTo(w+8,py-13);C.lineTo(-w-8,py-13);C.closePath();C.fillStyle='#20242a';C.fill();
    line(-w-8,py-13,w+8,py-13,'#e79e5a',1.05);
   }
   fill(-1,-137,2,20,'#34252a');for(let i=0;i<4;i++)ellipse(0,-131+i*4,2+i*.3,1.35,'#2c252d');
   glow(0,-50,49,'#ff904d35');
  })
 }
 function tree(x,y,s,col){
  line(x,y,x+s*.1,y-s,col,Math.max(.7,s*.063));
  for(let i=0;i<8;i++){
    const r=(.33-.026*i)*s*(.6+rand()*.74),h=y-s*(.24+i*.097);ellipse(x+s*.06+(rand()-.5)*s*.21,h,r,r*(.23+rand()*.29),col,-.12+rand()*.17);
  }
 }
 function build(){
  C=sky.getContext('2d');seed=50916+weather*823;const p=palette=palettes[weather];
  waterY=H*.548;sunX=W*(weather===1?.45:.585);sunY=H*(portrait?.404:.367);const sunR=Math.min(H*.077,W*.084);
  fill(0,0,W,H,grad(0,waterY,[p[0],p[1],p[2],p[3],p[4]]));
  for(let j=0;j<W*1.1;j++){const x=rand()*W,y=rand()*sunY*.97,r=rand()*.93;ellipse(x,y,r,r,weather===1?'#ffe8af82':'#fff5dd50')}
  glow(sunX,sunY,sunR*5.7,weather===1?'#eeadd741':'#ffb44f8f');
  glow(sunX,sunY,sunR*2.24,'#ffd0827a');
  ellipse(sunX,sunY,sunR,sunR,grad(sunY-sunR,sunY+sunR,['#fffde5',p[10],'#ffde9c']));
  if(weather===1){ellipse(sunX+sunR*.3,sunY-sunR*.21,sunR*.81,sunR*.81,'#bb7380')}
  for(let l=0;l<38;l++){
   const cx=rand()*W,cy=H*(.045+rand()*.402),width=W*(.025+.15*rand()),height=H*(.003+rand()*.021),side=rand()>.5?1:-1;
   for(let j=0;j<34;j++){const u=rand()*2-1,off=height*(rand()-.4)*1.2,xx=cx+u*width,yy=cy+off+u*height*side*.41;
    ellipse(xx,yy,rand()*width*.43,height*rand()*.51,cy>H*.24?'#ffd7b515':'#eddac008',-.03+side*.013);
    if(j<15)ellipse(xx,yy+height*.44,width*rand()*.18,.5+rand()*.5,cy>H*.24?'#fff7d11c':'#f8e3c90b')
   }
  }
  for(let i=0;i<39;i++)ellipse(rand()*W,H*(.285+rand()*.17),rand()*W*.14,.25+rand()*.95,'#ffe0ba46',-.02);
  const mountain=(layer)=>{
   const points=[],step=Math.max(1,W/850),height=[.142,.109,.075,.044][layer],tint=[p[5],p[6],p[7],p[8]][layer];
   let jitter=0;
   for(let x=-4;x<W+5;x+=step){
    const t=x/W,d=Math.abs(t-.54),f=t*5.3+layer*1.3+weather*.28;
    jitter=(jitter+(rand()-.5)*.006)*.84;
    const y=waterY-H*(.93+Math.cos(f*1.9)*.14+Math.sin(f*5.8)*.073+Math.sin(f*9.8)*.032+Math.cos(f*19)*.015)*height*(.13+d*2.5)+jitter*H+H*layer*.002;
    points.push([x,y]);
   }
   C.beginPath();C.moveTo(-2,waterY);for(const [x,y] of points)C.lineTo(x,y);C.lineTo(W+2,waterY);C.closePath();C.fillStyle=tint;C.fill();
   for(let j=0;j<points.length;j+=2){let [x,y]=points[j];if(y>waterY-4)continue;
    if(layer>1&&rand()>.38)tree(x,y+4,(3+rand()*H*.016),tint);
    if(layer<3)line(x,y,x+H*.055,waterY,rand()>.5?'#fcdfab0a':'#202f380b',1.1);
   }
  };
  for(let l=0;l<4;l++){mountain(l);fill(0,waterY-H*.12,W,H*.12,grad(waterY-H*.12,waterY,['#ffe9cf00',l===3?'#ffe6b721':'#fff0b833']))}
  const px=W*(portrait?.821:.783),py=waterY-H*.048;
  for(let j=0;j<90;j++){const x=px+(rand()-.5)*W*.225,y=py+Math.pow((px-x)/(.109*W),2)*H*.06+rand()*H*.015;
   if(y<waterY)tree(x,y+8,5+rand()*H*.025,p[8]);
  }
  pagoda(px,py,Math.min(W/850,H/1000)*.88);
  for(let j=0;j<190;j++){const x=rand()*W,y=waterY-H*(.004+rand()*.014);if(Math.abs(x-W*.52)<W*.11)continue;const col=rand()>.2?'#ffd68a':'#f78862';glow(x,y,4+rand()*4,col+'45');ellipse(x,y,.55+rand()*.9,.69,col)}
  fill(0,waterY-1,W,3,p[8]);
  C.save();C.beginPath();C.rect(0,waterY,W,H-waterY+1);C.clip();
  fill(0,waterY,W,H,grad(waterY,H,[p[6],p[7],p[8],p[9]]));
  C.globalAlpha=.39;C.translate(0,waterY*2);C.scale(1,-1);C.drawImage(sky,0,0,W,H);C.restore();
  const reflection=C.createLinearGradient(0,waterY,0,H);reflection.addColorStop(0,'#fde0991c');reflection.addColorStop(.6,p[8]+'88');reflection.addColorStop(1,p[9]+'ed');fill(0,waterY,W,H-waterY,reflection);
  const waves=Math.min(23500,Math.max(6700,W*H/62));
  for(let j=0;j<waves;j++){
   const frac=Math.pow(rand(),1.5),y=waterY+(H-waterY)*frac,x=rand()*W;
   const hot=Math.abs(x-sunX)<sunR*(.25+rand()*2.2)*(1+frac*.8);
   const w=(.5+rand()*2)*(2+frac*29)*(.45+rand()*.85);
   const col=hot&&rand()>.48?['#ffd68c9a','#eb915764','#fff2b5b8','#f5a97798'][Math.floor(rand()*4)]:rand()>.45?'#bed4cc24':'#06192729';
   ellipse(x,y,w*.5,.25+rand()*(.3+frac*1.2),col,(rand()-.5)*.066)
  }
  for(let k=0;k<23;k++){
   const y=waterY+H*.005+rand()*H*.094,w=rand()*W*.15;ellipse(rand()*W,y,w,.37+rand()*.8,'#ffe9cd42',-.013)
  }
  for(let j=0;j<10;j++){let x=W*(.28+rand()*.129),y=H*(.286+rand()*.09),r=2+rand()*4;C.beginPath();C.moveTo(x-r,y);C.quadraticCurveTo(x-r*.13,y-r*.44,x,y+r*.36);C.quadraticCurveTo(x+r*.2,y-r*.58,x+r,y-r*.66);C.strokeStyle='#332d34b4';C.lineWidth=.5+rand()*.7;C.stroke()}
  C=front.getContext('2d');seed=238912+weather;
  function willow(side){
   C.save();C.translate(side===1?0:W,0);C.scale(side,1);
   const limit=side===1?.235:.103;
   for(let j=0;j<42;j++){
    const start=rand()*W*limit,x=start-H*.084,y=rand()*H*.09;
    const len=H*(.075+.28*rand())*(1-start/W/limit*.55);
    const vx=H*(.012+.032*rand());let px=x,py=y;
    for(let i=0;i<21;i++){const t=i/20,bx=x+Math.sin(t*4+j)*vx*.2+t*H*.03,by=y+t*len;line(px,py,bx,by,'#16272a95',.65+rand()*.65);px=bx;py=by;
     const r=(1-t*.58)*H*(.007+rand()*.011),green=rand()>.89?'#555541ba':'#0d2526ce';
     ellipse(bx+r*.2,by+r*.75,r*.17,r,green,.66+rand()*.4);ellipse(bx-r*.21,by+r*.67,r*.12,r,green,-.33+rand()*.27)
    }
   }
   C.restore()
  }
  willow(1);willow(-1);
  const bank=(side)=>{
   C.save();C.translate(side===1?0:W,H);C.scale(side,1);
   const area=W*(side===1?.34:.26);
   for(let j=0;j<69;j++){const x=rand()*area,y=-H*(.04+.132*Math.pow(1-x/area,1.55))*rand();ellipse(x,y,rand()*H*.05+13,16+rand()*12,p[9],-.05+rand()*.39)}
   for(let j=0;j<114;j++){
    const x=rand()*area*.9,y=-H*(.03+rand()*.076),h=H*(.066+rand()*.247)*Math.pow(1-x/area,.89);
    const lean=(rand()-.4)*.53*h;
    C.beginPath();C.moveTo(x,y);C.quadraticCurveTo(x+lean*.08,y-h*.62,x+lean,y-h);C.lineTo(x+lean+1.5,y-h+3);C.quadraticCurveTo(x+lean*.16,y-h*.52,x+3,y);C.fillStyle=rand()>.3?p[9]:'#132a31';C.fill();
    if(rand()>.72){ellipse(x+lean,y-h,2.8,8+rand()*10,'#0a1720',lean/h*.87);line(x+lean+1,y-h-5,x+lean+2,y-h+5,'#e8b68053',.85)}
   }C.restore()
  };bank(1);bank(-1);
  for(let k=0;k<180;k++){
   const left=rand()>.5,xx=left?rand()*W*.19:W-rand()*W*.19,yy=H*(.75+rand()*.24);ellipse(xx,yy,rand()*2.2+.8,rand()*1.9+1,rand()>.5?'#edd36f40':'#dd66513b')
  }
  C=frame.getContext('2d')
 }
 function drawBoat(x,y,w,t,dir,offset){
  const wave=2*Math.sin(t*2.3);
  place(x+offset,y+wave,w/230,()=>{
   C.scale(dir,1);C.translate(0,42);
   const orange=grad(-110,0,['#ffb95e','#df5436','#792638']);
   for(let k=0;k<12;k++){const a=t*.95+k*.83,xx=Math.sin(a)*15;ellipse(xx,12+4*k,(112-k*7)*(.6+.24*Math.cos(a)),.6+k*.09,k%3===0?'#ffa95a88':'#0d252987')}
   path('M-113 -15Q-77 1-20 -5L52 -2Q84 -3 114 -27L103 -8Q75 14 25 15H-68Q-103 11-113 -15','#101d25');
   path('M-112 -15Q-67 0 29 -5Q77 0 114 -27','#ffd197',2.8);
   path('M-88 1Q-25 12 81 0','#bd653a',2.4);
   line(-8,-9,-8,-118,'#201e22',3.7);line(-8,-112,86,-8,'#643c2c',1.1);
   path('M-3 -112Q47 -80 64 -32Q29 -22-2 -27Z',orange);
   path('M-13 -94Q-52 -66-58 -28L-12 -24Z',grad(-100,-19,['#ffdc9c','#d47245','#943b2e']));
   for(let i=0;i<6;i++){line(-3,-98+i*13,10+i*10,-92+i*12.4,'#8c382f',1.7);line(-12,-83+i*10,-24-i*6,-78+i*10,'#873c31',1.4)}
   path('M-4 -114Q16 -124 37 -108Q14 -112-4 -106Z','#bb4433');
   path('M-99 -12Q-88 -37-52 -37L-37 -31L-27 -8L-80 -8Z','#1c272b');line(-91,-22,-46,-32,'#be7941',3);line(-71,-33,-70,-7,'#714736',2.9);
   fill(-69,-25,26,12,'#c4743d');for(let i=0;i<5;i++)fill(-68+i*5,-23,3.5,9,'#ffd894');
   glow(-52,-19,33,'#fc874760');
   line(74,-5,74,-23,'#1c1716',4.7);ellipse(74,-28,5,5,'#272220');line(66,-29,82,-29,'#24201e',2.6);
   line(74,-19,88,-14,'#30221f',3);line(88,-17,105,13,'#201912',2);line(-92,-18,-92,-45,'#372221',2.3);
   glow(-92,-40,24,'#ff893c7b');ellipse(-92,-40,4.8,6.5,'#ffad55');ellipse(-92,-40,2.8,4.6,'#fff7a6');
  })
 }
 function drawBird(x,y,w,t,dir,offset){
  place(x+offset,y,w/169,()=>{
   C.scale(dir,1);const wing=Math.sin(t*6.8),far=wing*43,near=wing*64;
   C.beginPath();C.moveTo(-12,3);C.bezierCurveTo(-39,-13,-45,-16+far,-65,-21+far);C.quadraticCurveTo(-23,-18+far,20,-7);C.closePath();C.fillStyle='#baada1';C.fill();
   path('M-75 15L-54 8Q-28-11 5-8L17-11Q27-33 56-25L62-20Q24-20 27-4Q8 15-23 8Z',grad(-18,13,['#fff7da','#f8ebd4','#c5b8b0']));
   line(-52,8,-83,16,'#2c333b',1.7);line(-43,6,-80,11,'#202533',1.2);
   ellipse(54,-23,9,5,'#fff5dc');ellipse(56,-24,1.8,1.8,'#172838');path('M62-25L90-24L62-21Z','#f39c41');
   C.beginPath();C.moveTo(-18,1);C.quadraticCurveTo(-24,-19+near*.38,-46,-27+near);C.quadraticCurveTo(-5,-23+near,21,-4);C.quadraticCurveTo(4,4,-18,1);C.fillStyle=grad(-65,38,['#fff7df','#e9d7b7','#fdeac1']);C.fill();
   for(let i=0;i<8;i++){const endX=-45+i*7,endY=-24+near*(1-i/9);line(8-i*3,-1,endX,endY,'#a9826b68',1.1)}
  })
 }
 function configure(w,h,light){
  W=Math.round(w);H=Math.round(h);portrait=W/H<1;weather=light;D=Math.min(2,window.devicePixelRatio||1,Math.sqrt(2900000/(W*H)));U=Math.min(W,H);
  for(const cv of [canvas,sky,frame,front]){cv.width=Math.max(1,Math.round(W*D));cv.height=Math.max(1,Math.round(H*D));cv.getContext('2d').setTransform(D,0,0,D,0,0)}
  build();
 }
 function render(state,saveShot=false){
  const now=state.t,s=state.type,dir=state.dir,p=palette;
  const z=[1,1.4,1.98][state.lens],centery=H*.53;
  const zoomX=W*.5*(1-z),zoomY=centery*(1-z);
  C=frame.getContext('2d');C.drawImage(sky,zoomX,zoomY,W*z,H*z);
  const v=waterY*z+zoomY;
  const sx=sunX*z+zoomX;
  for(let j=1;j<91;j++){
   const depth=((j*17.21)%97)/97,yy=v+H*(.012+depth*.34),xx=sx+(Math.cos(j*4.8+now*.78)*.042+Math.sin(j*.2+now*.2)*.019)*(1+depth)*W,ww=W*(.008+.016*depth)*(.65+.4*Math.sin(j*9+now*2.7));
   ellipse(xx,yy,ww/2,.45+depth*.6,'#ffe2a380');
  }
  const x=W*state.x,y=s==='boat'?H*(.595+state.lens*.008):H*(.474+Math.sin(now*1.62)*.035);
  const rawWidth=s==='boat'?Math.min(W*(portrait?.333:.181),H*.35):Math.min(W*(portrait?.218:.107),H*.225);
  const w=rawWidth*z,blur=saveShot?Math.max(state.tracked?0:8,state.speed>0?0:s==='bird'?22:3):0;
  if(s==='boat'){
   for(let j=0;j<26;j++){
    const yy=y+w*(.217+j*.0014)+3*Math.sin(now*2+j),xx=x-dir*(.48+.023*j)*w;
    ellipse(xx,yy,w*.046,Math.max(.6,w*.003),'#ffd5916a')
   }
  }
  const paint=s==='boat'?drawBoat:drawBird;
  if(blur){C.save();C.globalAlpha=.18;for(let m=0;m<7;m++)paint(x,y,w,now,dir,-dir*blur*m/6);C.restore()}
  C.save();if(saveShot&&!state.tracked&&'filter' in C)C.filter='blur(4px)';if(blur&&state.tracked)C.globalAlpha=.42;
  paint(x,y,w,now,dir,0);C.restore();
  C.drawImage(front,0,0,W,H);
  if(state.ev>0)fill(0,0,W,H,'rgba(255,224,190,'+Math.min(.55,(state.ev*.16))+')');
  if(state.ev<0)fill(0,0,W,H,'rgba(2,11,23,'+Math.min(.6,-state.ev*.22)+')');
  if(!saveShot&&state.ev>.5){
   C.save();C.beginPath();C.ellipse(sx,sunY*z+zoomY,Math.min(H*.077,W*.084)*z,Math.min(H*.077,W*.084)*z,0,0,TAU);C.clip();
   for(let k=-H;k<W+H;k+=10)line(k,0,k+H,H,'#21263185',4);C.restore()
  }
  for(let i=0;i<30;i++){const xx=(.5+.5*Math.sin(i*19.532+now*.09))*W,yy=H*(.48+Math.sin(23.43*i+now*.08)*.47),fade=Math.abs(Math.cos(now*.45+i));ellipse(xx,yy,.3+fade,.31+fade,'#ffe5ae8f')}
  screen.drawImage(frame,0,0,W,H);
  return {x,y,w,h:s==='boat'?w*.59:w*.58,v:state.x};
 }
 return {configure,render}
}
