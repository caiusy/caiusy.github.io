'use strict';
const stageArt=(()=>{
 const cv=document.querySelector('#night'),ctx=cv.getContext('2d'),bg=document.createElement('canvas');
 let C=ctx,W,H,s,dpr,top,far,near,half,ratio,moon,seed=5291,small,portrait;
 const tau=Math.PI*2,rand=()=>((seed=seed*48271%2147483647)/2147483647),mix=(a,b,t)=>a+(b-a)*t,soft=v=>Math.max(0,Math.min(1,v));
 function shade(y,z,...cs){let g=C.createLinearGradient(0,y,0,z);cs.forEach((c,i)=>g.addColorStop(i/(cs.length-1),c));return g}
 function box(x,y,w,h,c){C.fillStyle=c;C.fillRect(x,y,w,h)}
 function point(x,y,w,h,c,a=0){C.beginPath();C.ellipse(x,y,w,h,a,0,tau);C.fillStyle=c;C.fill()}
 function halo(x,y,r,c){let g=C.createRadialGradient(x,y,0,x,y,r);g.addColorStop(0,c);g.addColorStop(1,'transparent');box(x-r,y-r,2*r,2*r,g)}
 function poly(pts,c){C.beginPath();pts.forEach(([x,y],i)=>i?C.lineTo(x,y):C.moveTo(x,y));C.closePath();C.fillStyle=c;C.fill()}
 function line(x1,y1,x2,y2,c,w=1){C.beginPath();C.moveTo(x1,y1);C.lineTo(x2,y2);C.strokeStyle=c;C.lineWidth=w;C.stroke()}
 function trace(pts,c,w){C.beginPath();pts.forEach(([a,b],i)=>i?C.lineTo(a,b):C.moveTo(a,b));C.strokeStyle=c;C.lineWidth=w;C.stroke()}
 function mat(x,y,z=0){const u=(y+1)/2,k=ratio/(1-(1-ratio)*u);return {x:W/2+x*half*k,y:far+(near-far)*k*u-H*k*z,k}}
 function pos(x,y,z=0){let p=mat(x,y,z);return [p.x,p.y]}
 function courtline(x,y,X,Y,c,w=1,z=0,Z=z){line(...pos(x,y,z),...pos(X,Y,Z),c,w)}
 function court(x,y,X,Y,c){poly([pos(x,y),pos(X,y),pos(X,Y),pos(x,Y)],c)}
 function label(txt,x,y,size,c,weight=750){C.font=weight+' '+size+'px -apple-system,"PingFang SC",sans-serif';C.textAlign='center';C.textBaseline='middle';C.fillStyle=c;C.fillText(txt,x,y)}
 function pine(x,y,h,c){const w=.24*h;line(x,y,x,y-h,c,1.8);for(let j=0;j<8;j++){const t=j/8,a=w*(.28+t*.77),b=y-h+j*h*.096;poly([[x,b],[x+a*.62,b+h*.15],[x+a*.24,b+h*.14],[x+a,b+h*.24],[x,b+h*.205],[x-a,b+h*.24],[x-a*.29,b+h*.13],[x-a*.72,b+h*.15]],c)}}
 function mountains(depth){
  const a=depth,co=['#375275','#263f5b','#142b40','#081b2b'][a],inc=Math.max(2,W/340),Y=top*(.68+a*.076),amplitude=top*(.34-.049*a);
  const wave=u=>.44+.25*Math.cos(u*21+a*2.3)+.17*Math.sin(u*56+1.8*a)+.08*Math.sin(u*94-a*4)+.055*Math.sin(u*200+a);
  const shape=x=>Y-amplitude*wave(x/W)*(.3+Math.abs(x/W-.5)*1.95);
  let pts=[];
  for(let x=-5;x<W+8;x+=inc)pts.push([x,shape(x)+rand()*3]);
  poly([...pts,[W,top],[-4,top]],shade(Y-amplitude,Y+20,co,['#6b8798','#456981','#214059','#10273c'][a]));
  for(let i=2;i<pts.length-3;i++){
   let [x,y]=pts[i],dy=pts[i+1][1]-y;
   if(dy<0)poly([pts[i-1],[x,y],[x+inc,y+dy],[x-inc*mix(1,6,rand()),y+rand()*amplitude*.42]],['#b1c4c850','#a2bec537','#95afb820','#a3ccda08'][a]);
   if(a===3&&rand()<.63)pine(x,y+3,(.007+rand()*.04)*H,'#0b2032');
  }
 }
 function background(){
  C=bg.getContext('2d');seed=679851;
  box(0,0,W,H,'#061324');box(0,0,W,top,shade(0,top,'#070c1e','#15233d','#25465d','#62677c','#f4a975'));
  moon={x:W*(portrait?.82:.73),y:top*(portrait?.43:.39),r:Math.min(top*.12,W*.062)};
  for(let i=0;i<W*1.08;i++){const x=rand()*W,y=rand()*top*.71;const r=rand()>.93?rand()*1.25:.22+rand()*.54;point(x,y,r,r,rand()>.18?'#dbebff85':'#ffd8a9a2');if(r>.99)halo(x,y,8,'#b7fff261')}
  for(let j=0;j<2;j++){
   for(let x=0;x<W;x+=1.6){
    const u=x/W,wave=(.7+.12*Math.sin(u*10+1.6*j)+.17*Math.sin(u*19+j)+.05*Math.sin(u*34+j*2)),y=top*wave*(j?.43:.62),len=(.25+rand()*.18)*top;
    const alpha=(.06+rand()*.1)*(1-Math.exp(-Math.abs(u-.6)*8))*(j?.67:1);
    C.globalAlpha=alpha;
    line(x,y,x+W*.08,y-len,shade(y-len,y,'#2b798000',j?'#6357be99':'#1bfae999',j?'#b5aeff6b':'#9effdfcc'),2);
   }
  }C.globalAlpha=1;
  const {x:mx,y:my,r:mr}=moon;
  halo(mx,my,mr*4.1,'#ffd7ad91');halo(mx,my,mr*2.7,'#ffe6d66e');point(mx,my,mr,mr,shade(my-mr,my+mr,'#fff8db','#ffd095'));
  C.save();C.beginPath();C.arc(mx,my,mr,0,tau);C.clip();
  for(let j=0;j<150;j++)point(mx+(rand()-.5)*mr*2,my+(rand()-.5)*mr*2,mr*rand()*.22,mr*rand()*.1,'#b9846c15',rand()*1.4);
  C.restore();
  for(let i=0;i<130;i++){let x=W*rand(),y=top*(.39+rand()*.33);point(x,y,rand()*W*.15,.15+rand()*1.65,rand()>.5?'#ffe6bb14':'#261a4112',-.026)}
  for(let d=0;d<4;d++){mountains(d);if(d<3)box(0,top*(.42+d*.115),W,top*.27,shade(top*(.42+d*.115),top*(.69+d*.115),'#ffdcc500','#ffb88a44'))}
  let a=top*.903;box(0,a,W,H-a,shade(a,H,'#1c4356','#10283c','#07192b','#081323'));
  for(let i=0;i<Math.min(H-a,a*.7);i++)C.drawImage(bg,0,Math.round(dpr*(a-i)),bg.width,dpr,rand()*3-2,a+i,W,1.1);
  box(0,a,W,H-a,shade(a,a*1.7,'#20445f2f','#07233ca4','#071a2dde'));
  for(let i=0;i<W*1.35;i++){const y=a+rand()*H*.46,x=rand()*W;line(x,y,x+rand()*W*.057,y,rand()>.63?'#c4e5fa16':'#06132524',rand()*1.75)}
  for(let i=0;i<225;i++){let z=rand(),y=a+z*H*.24;let x=mx+(rand()-.5)*mr*(1.3+z*4);line(x,y,x+rand()*mr*.92,y,'#ffda9f45',rand()*1.9)}
  for(const side of [-1,1]){
   const baseX=side<0?0:W;
   for(let i=0;i<48;i++){const t=rand(),x=baseX-side*W*t*.21,y=a+H*(.033-t*.067);pine(x,y,H*(.013+.06*rand())*(1.4-t),'#071522')}
   for(let i=0;i<9;i++){const t=rand(),x=baseX-side*W*t*.105,y=a+H*.04;pine(x,y,H*(.065+.18*rand())*(1-.7*t),'#061321')}
  }
  court(-1.38,-1.113,1.38,1.25,shade(far,near,'#143347','#122c42','#081e30'));
  for(let i=-12;i<=12;i++)courtline(i*.11,-1.09,i*.11,1.22,'#9cc4d40d',.8);
  for(let i=-12;i<=12;i++)courtline(-1.35,i*.089,1.35,i*.089,'#bee8eb12',.85);
  court(-1.075,-1.04,1.075,1.04,'#000f1e');
  court(-1.04,-1.02,1.04,1.02,shade(far,near,'#1d696c','#145863','#0e4252','#0a283d'));
  for(let i=0;i<24;i+=2) court(-1.03,-1+i/12,1.03,-1+(i+1)/12,'#82d6d607');
  for(let i=0;i<Math.min(26000,W*H/35);i++){const p=mat(rand()*2.1-1.05,rand()*2.08-1.04);box(p.x,p.y,1,1,rand()>.5?'#9bc7c416':'#06162f19')}
  const lw=Math.max(1,H*.0022),ink='#d9f5e8a1';
  for(let k of [-1,1]){
   for(const x of [1,.9])courtline(k*x,-1,k*x,1,ink,lw);
   for(const y of [1,.884,.294])courtline(-1,y*k,1,y*k,ink,lw);
   courtline(0,k*.294,0,k,ink,lw);
   for(const [x,c] of [[1.05,'#a9fbe0'],[1.37,'#7ebed3']]){
     C.shadowBlur=9;C.shadowColor=c;courtline(x*k,-1.09,x*k,1.2,c,1.7);C.shadowBlur=0;
   }
   const post=mat(k*1.31,-.9);
   const ht=H*.095;
   line(post.x,post.y,post.x,post.y-ht,'#111f2b',4);
   line(post.x,post.y-ht,post.x-k*19,post.y-ht,'#dbf6ff',4);
   halo(post.x-k*9,post.y-ht,55,'#bcf7ff6b');
   poly([[post.x-8,post.y-ht],[post.x+8,post.y-ht],[W/2+half*k*.36,far+H*.16],[W/2+half*k*.05,far+H*.17]],'#c8faff12');
   for(let i=0;i<7;i++){let p=mat(k*1.37,-1.07+i*.34);point(p.x,p.y,3,1.2,'#c0ebfc');halo(p.x,p.y,24,'#81f0fc88')}
  }
  courtline(-1.37,-1.10,1.37,-1.10,'#7dd8d4',1);
  const vign=shade(near-10,H,'#03152100','#031222ee');box(0,near-10,W,H-near+10,vign);
  C=ctx;
 }
 function net(){
  const a=mat(-1.04,0),b=mat(1.04,0),dh=Math.min(50,H*.066)*a.k,l=b.x-a.x;
  box(a.x,a.y-dh,l,dh,'#070e1b68');
  for(let x=a.x;x<b.x;x+=5)line(x,a.y-dh,x,a.y,'#1224319e',.7);
  for(let i=0;i<6;i++)line(a.x,a.y-dh/6*i,b.x,b.y-dh/6*i,'#051623c7',.75);
  line(a.x,a.y-dh,b.x,b.y-dh,'#d6f8ec',2.4);
  for(const p of [a,b]){line(p.x,p.y,p.x,p.y-dh,'#091827',7);line(p.x,p.y,p.x,p.y-dh,'#6fb3bc',2);halo(p.x,p.y-dh,18,'#ffa66873');point(p.x,p.y-dh,4,3,'#ffe6b2')}
 }
 function ring(p,r,c,w=2){const a=mat(p.x,p.y);C.strokeStyle=c;C.lineWidth=w;C.beginPath();C.ellipse(a.x,a.y,r*a.k,r*a.k*.38,0,0,tau);C.stroke()}
 function runner(p,away,t){
  const q=mat(p.x,p.y),k=q.k*Math.min(H/770,W/450)*(portrait?1.19:1.04);
  const foot=p.walk?Math.sin(t*23):0,sw=Math.sin(Math.PI*soft(p.sw||0)),st=p.split||0,lean=p.walk?p.dir*.13:0,reach=p.reach||0;
  C.save();C.translate(q.x,q.y);C.scale(k,k);
  point(0,0,48,9,'#02122498');point(0,1,29,6,'#020a138c');
  C.scale(p.face||1,1);
  C.lineCap='round';C.lineJoin='round';
  const team=away?'#ffb580':'#a2ffe3',rim=away?'#ea7657':'#64dfcc';
  const skin=away?'#dc9c7c':'#bc8874',shadow='#082138',hi='#e3e7d4';
  const base=-47+st*9+reach*6,hip=[0,base],neck=[lean*44+sw*10+reach*5,base-36+sw*4];
  function limb(pts,color,w){trace(pts,shadow,w+3);trace(pts,color,w);trace(pts.map(([x,y])=>[x+.9,y-.85]),'#fff4dc33',w*.25)}
  for(const sign of [-1,1]){
    const fx=sign*(16+st*10+reach*(sign>0?17:8))+foot*7,fy=-3+(sign*foot<0?sign*foot*13:0);
    const knee=[fx*.81+sign*4+foot*7,base*.48+1]; const sock=[fx+(knee[0]-fx)*.32,fy+(knee[1]-fy)*.46];
    limb([[5*sign,base+5],knee,[fx,fy]],skin,7.75);limb([sock,[fx,fy]],'#bbdce0',8);
    limb([[fx-2*sign,fy],[fx+9*sign,fy-1]],'#e8e8da',7);
    line(fx,fy-3,fx+6*sign,fy-4,rim,2.2);
    line(fx-3*sign,fy+2,fx+12*sign,fy+1,team,1.5);
  }
  const [nx,ny]=neck;
  const cross=p.back?Math.min(1,reach*1.3):0,high=p.over?Math.min(1,reach*4):0;
  const hand=[nx+33+12*sw+reach*6-cross*(54+17*sw)-high*(14+17*sw),ny-9+sw*11-reach*6+cross*13-high*(14+10*sw)];
  limb([[nx-12,ny+4],[nx-24-sw*4,ny+19],[nx-33-sw*12,ny+3-sw*3]],skin,7);
  poly([[-15,base-6],[15,base-6],[19,base+10],[3,base+14],[0,base+5],[-6,base+14],[-20,base+10]],'#061327');
  line(-16,base-4,-19,base+8,rim,2);
  poly([[nx-7,ny-2],[nx-16,ny+1],[nx-25,ny+12],[nx-16,ny+19],[nx-13,ny+13],[-14,base+1],[14,base+1],[nx+14,ny+10],[nx+19,ny+16],[nx+26,ny+9],[nx+17,ny+1],[nx+6,ny-2]],away?'#732f35':'#0d3d51');
  poly([[nx-4,ny+1],[nx-16,ny],[nx-24,ny+11],[nx-16,ny+15],[nx-12,ny+10],[-13,base-3],[13,base-11],[nx+15,ny+6],[nx+22,ny+11],[nx+25,ny+7],[nx+17,ny+1],[nx+6,ny]],away?'#c84b3e':'#0c827d');
  trace([[nx-22,ny+8],[nx-14,ny+1],[nx-6,ny],[nx+11,ny+2],[nx+23,ny+8]],team,2.2);
  poly([[nx-13,ny+11],[nx-6,ny+21],[nx+13,ny+3],[nx+10,ny+18],[-12,base-8]],away?'#ffb5837f':'#6dfec6ad');
  line(-13,base-3,13,base-11,team,1.25);
  line(nx,ny,nx,ny-8,skin,9);point(nx,ny-12,9.8,12,away?'#d5a088':'#222234');
  poly([[nx-10,ny-14],[nx-12,ny-21],[nx-8,ny-20],[nx-10,ny-26],[nx-3,ny-24],[nx+3,ny-27],[nx+4,ny-24],[nx+10,ny-24],[nx+10,ny-15],[nx+6,ny-12],[nx-3,ny-17]],'#09131e');
  line(nx-9,ny-16,nx+9,ny-16,team,2.8);if(away)line(nx-5,ny-12,nx+5,ny-12,'#332e3b',1.2);
  limb([[nx+21,ny+12],[nx+27-cross*25,ny+18-high*26],hand],skin,7);
  C.save();C.translate(...hand);C.rotate(.16+sw*1.73-cross*(1.18+1.95*sw)-high*(.08+2.04*sw)+.035*Math.sin(t*3));
  line(0,4,0,-28,'#062741',4);line(0,-6,0,-28,hi,1.85);
  const r=C.createLinearGradient(-10,-40,10,-40);r.addColorStop(0,team);r.addColorStop(1,hi);
  C.beginPath();C.ellipse(0,-40,9.5,13,0,0,tau);C.fillStyle='#9be0d13d';C.strokeStyle=r;C.fill();C.lineWidth=1.85;C.stroke();
  for(let n=-6;n<=6;n+=3.6){line(n,-50,n,-30,'#defbff8e',.65);line(-8,n-40,8,n-40,'#defbff94',.65)}
  C.restore();point(...hand,4,4,skin);
  C.restore();
 }
 function resize(){
  W=cv.clientWidth;H=cv.clientHeight;dpr=Math.min(2,window.devicePixelRatio||1);portrait=W/H<.9;small=H<630&&W/H>1.2;
  for(const c of [cv,bg]){c.width=W*dpr;c.height=H*dpr;c.getContext('2d').setTransform(dpr,0,0,dpr,0,0)}
  top=small?H*.35:Math.max(portrait?168:135,H*.36);far=top+H*.012;
  near=H-(small?69:Math.max(112,H*(W<=1040?.19:.155)));half=Math.min(W*.443,H*.57);ratio=portrait?.72:.54;
  background()
 }
 function begin(t,calm){
  C.drawImage(bg,0,0,W,H);
  if(!calm){for(let i=0;i<32;i++){const p=i*49.387;const x=((Math.cos(p)+1)*.5*W+Math.sin(t*.34+p)*27+W)%W,y=(mix(.42,.95,(Math.sin(p*.8)+1)/2)*H+Math.sin(t*.7+p*12)*7);if(Math.abs(x-W/2)<half*.85)continue;point(x,y,.6+.5*Math.sin(t+p),1,'#fce5ae9c')}}
 }
 function bird(from,to,frac,arc,colour,calm){
  function sample(a){let u=soft(a);return mat(mix(from.x,to.x,u),mix(from.y,to.y,u),.11+arc*Math.sin(u*Math.PI))}
  let q=sample(frac),prev=sample(frac-.05);
  if(!calm)for(let i=0;i<14;i++){
   let a=sample(frac-i*.011),b=sample(frac-(i+1)*.011);
   C.globalAlpha=(14-i)/20;line(a.x,a.y,b.x,b.y,colour,Math.max(.2,(14-i)*.42*q.k))
  }C.globalAlpha=1;
  const a=mat(mix(from.x,to.x,frac),mix(from.y,to.y,frac));point(a.x,a.y,8*a.k,3*a.k,'#07162196');
  halo(q.x,q.y,20*q.k,colour+'af');
  C.save();C.translate(q.x,q.y);C.rotate(Math.atan2(q.y-prev.y,q.x-prev.x)-Math.PI/2);C.scale(.7+q.k*.47,.7+q.k*.47);
  poly([[-3,0],[-7,-12],[-2,-11],[0,-13],[2,-11],[7,-12],[3,0]],'#fff7df');line(-5,-7,5,-7,'#fe9b55',2);point(0,.8,3.6,3.6,colour);C.restore()
 }
 return {begin,net,runner,bird,ring,resize,halo,label,point,trace,line,mat,pos,court,cv,ctx,unit:()=>Math.min(W/390,H/740),size:()=>({W,H,portrait,small,half,far,near})};
})();
