"use strict";
(()=>{
/* A self-contained star atlas. Classic script; requires the original game.js.
   Sky, spiral arms, stellar coronas and terrain are generated locally. */
const core=render,baseHeader=header,baseFinish=finish;
const PI=Math.PI,TAU=PI*2,cos=Math.cos,sin=Math.sin,clamp=(x,a,b)=>Math.min(b,Math.max(a,x)),lerp=(a,b,t)=>a+(b-a)*t;
const rm=window.matchMedia('(prefers-reduced-motion: reduce)');
const skyNames=['苍蓝星河','烬火星河','幻紫星河','碧海星河'],english=['CAELUM','EMBER','LYRA','PELAGOS'];
const hue=[[77,173,255],[252,142,75],[187,118,255],[69,247,208]];
const rocks=[
 [[9,29,80],[27,119,218],[73,207,235],[251,255,252]],
 [[85,28,20],[180,70,34],[238,151,80],[255,235,173]],
 [[42,30,90],[106,65,170],[177,148,247],[253,218,248]],
 [[8,45,74],[23,141,138],[94,195,151],[225,251,219]],
 [[48,40,80],[144,101,105],[245,200,130],[255,248,215]],
 [[17,22,48],[100,130,166],[157,214,252],[245,255,255]],
 [[60,18,70],[186,45,111],[248,130,145],[255,212,160]],
 [[22,28,44],[43,50,68],[143,75,61],[255,143,48]]
];
const lc=(i)=>BOOK[i], d2=(i)=>String(i).padStart(2,'0');
const rgba=(rgb,a)=>`rgba(${rgb.join(',')},${clamp(a,0,1)})`;
const overlap=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);
const freshCanvas=(w,h=w)=>{const e=document.createElement('canvas');e.width=Math.max(1,Math.round(w));e.height=Math.max(1,Math.round(h));return e};
const tex=Uint8Array.from({length:65536},(()=>{const r=die(18073);return ()=>r()*256})());
function noise(x,y){
 const i=Math.floor(x),j=Math.floor(y),p=(i&255)+((j&255)<<8),v=(i+1)&255,w=((j+1)&255)<<8;
 x-=i;y-=j;x*=x*(3-2*x);y*=y*(3-2*y);
 return lerp(lerp(tex[p],tex[v+(p&65280)],x),lerp(tex[(i&255)+w],tex[v+w],x),y)/255
}
function fb(x,y){
 return noise(x,y)*.53+noise(x*2.2,y*2.2)*.25+noise(x*4.8,y*4.8)*.13+noise(x*10.1,y*10.1)*.06+noise(x*28,y*28)*.03
}
function aura(c,x,y,r,power,color,yscale=1){
 if(!(r>0))return;
 c.save();c.translate(x,y);c.scale(1,yscale);
 const g=c.createRadialGradient(0,0,0,0,0,r);
 for(const [d,a] of [[0,1],[.12,.72],[.37,.29],[.7,.065],[1,0]])g.addColorStop(d,rgba(color,power*a));
 c.fillStyle=g;c.fillRect(-r,-r,r*2,r*2);c.restore()
}
function spark(c,x,y,r,color,angle=0){
 c.save();c.translate(x,y);c.rotate(angle);
 aura(c,0,0,r*3,.44,color);aura(c,0,0,r*4,.85,color,.036);c.rotate(PI/2);aura(c,0,0,r*2.2,.67,color,.064);aura(c,0,0,r*.64,1,[255,255,255]);c.restore()
}
let fogCache;
function backdrop(c,w,h,idx){
 // A low-resolution multiscale dust sheet behind the deep star field.
 const k=idx+3,rng=die(313897*k);
 if(!fogCache||fogCache.id!==idx){
   const bg=freshCanvas(480,320),bgc=bg.getContext('2d'),surface=bgc.createImageData(bg.width,bg.height);
   let n=0;
   for(let j=0;j<bg.height;j++)for(let i=0;i<bg.width;i++){
     let u=i/bg.width,v=j/bg.height,x=u*4+k*13.7,y=v*3+17*k;
     let m=fb(x,y),a=fb(x*1.7+m*2.35,y*1.7+m*2.6),b=fb(x*4+m*3,y*4-a*4);
     let den=Math.max(0,.7*m+.35*a+.15*b-.42),t=den*den*3*(.47+.53*sin((u*.75+v*.95+m*.49)*6+3.8)**2),amount=idx===-1?.33:.4;
     const base=idx===-1?[23,59,132]:hue[idx],warm=u>.5||idx===1;
     surface.data[n++]=3+t*(base[0]*amount+(warm?48:24)*b);
     surface.data[n++]=7+t*(base[1]*amount+12*b);
     surface.data[n++]=17+t*(base[2]*amount+43*a);
     surface.data[n++]=255
   }
   bgc.putImageData(surface,0,0);fogCache={id:idx,bg}
 }
 c.drawImage(fogCache.bg,0,0,w,h);
 c.save();c.globalCompositeOperation='lighter';
 const count=Math.min(5600,Math.round(w*h/230));
 for(let i=0;i<count;i++){
   const x=rng()*w,y=rng()*h,l=rng()**5,r=.33+l*1.14;
   c.fillStyle=rgba(i%4?[148,187,251]:[255,203,160],.14+l*.8);
   c.fillRect(x,y,r,r);if(l>.96)aura(c,x,y,r*4,.21,[95,165,255]);
   if(i%227===0)spark(c,x,y,1.3+rng()*3,[132,192,255],.14)
 }
 c.restore()
}
function spiral(c,x,y,r,idx){
 const color=hue[idx],rng=die((idx+1)*67343),arms=[3,2,5,3][idx],tilt=[-.35,.32,.24,-.37][idx],flat=[.55,.45,.65,.43][idx];
 c.save();c.translate(x,y);c.rotate(tilt);
 c.globalCompositeOperation='lighter';
 aura(c,0,0,r*1.6,.51,color,.72);
 c.scale(1,flat);
 aura(c,0,0,r*1.12,.66,color);
 const density=clamp(Math.floor(r*118),6000,23000);
 for(let i=0;i<density;i++){
   const rad=(.03+.98*rng()**1.5),curve=rad*6.7+i%arms*(TAU/arms)+idx,puff=(.2+rad*.62)*(rng()+rng()+rng()-1.5),a=curve+puff;
   const spread=.08*rad+.018,px=r*(rad*cos(a)+(rng()-.5)*spread),py=r*(rad*sin(a)+(rng()-.5)*spread);
   let z=rng()**5,o=(1-rad)*(.105+.72*z);
   const lum=i%13===0?[255,192,155]:i%7===0?[243,247,255]:color;
   c.fillStyle=rgba(lum,o);
   const sz=clamp(r/130,.75,1.65)*(.78+z*1.7);
   c.fillRect(px,py,sz,sz);
   if(i%29===0)aura(c,px,py,.057*r,.3*(1-rad),color)
 }
 aura(c,0,0,r*.33,.97,[229,190,144]);
 c.restore();c.save();c.globalCompositeOperation='lighter';
 aura(c,x,y,r*.23,.84,[255,207,175]);spark(c,x,y,r*.093,color,-.06);c.restore()
}
function starfield(c,x,y,r,color,idx,minor=false){
 const rand=die((idx+91)*6567);c.save();c.translate(x,y);
 c.globalCompositeOperation='lighter';aura(c,0,0,r*4.4,.42,color);
 if(minor){
   c.save();c.rotate((idx%3-1)*.32-.09);
   for(let j=0;j<3;j++){
     const axis=r*(1.77+j*.83);c.beginPath();c.ellipse(0,0,axis,axis*.52,0,0,TAU);c.strokeStyle=rgba(color,.5-j*.085);c.lineWidth=1.2;c.stroke();
     let ang=rand()*TAU,px=cos(ang)*axis,py=sin(ang)*axis*.52;
     aura(c,px,py,r*.53,.93,color);c.fillStyle='#dbecff';c.beginPath();c.arc(px,py,Math.max(1,r*.115),0,TAU);c.fill()
   }
   c.restore()
 }
 aura(c,0,0,r*2.75,.75,color);aura(c,0,0,r*6,.51,color,.02);
 for(let i=0;i<720;i++){
   const angle=rand()*TAU,len=r*(.96+rand()**4*.58);
   c.fillStyle=rgba(color,rand()*.72);c.fillRect(cos(angle)*len,sin(angle)*len,1+rand(),1+rand())
 }
 const grad=c.createRadialGradient(-.22*r,-.28*r,0,0,0,r);
 grad.addColorStop(0,'#fffef0');grad.addColorStop(.57,rgba(color,.9));grad.addColorStop(.98,rgba(color,.7));grad.addColorStop(1,'#fff');
 c.globalCompositeOperation='source-over';c.fillStyle=grad;c.beginPath();c.arc(0,0,r,0,TAU);c.fill();c.clip();
 for(let i=0;i<r*57;i++){let d=rand()*TAU,l=r*Math.sqrt(rand());c.fillStyle=i%4?'rgba(255,252,220,.18)':'rgba(87,29,12,.12)';c.fillRect(cos(d)*l,sin(d)*l,1.6,1.6)}
 c.restore()
}
const worldCache=new Map();
function sphere(id,kind,sunAngle){
 const key=id+'-'+kind+'-'+sunAngle.toFixed(2);
 if(worldCache.has(key))return worldCache.get(key);
 const size=170,body=freshCanvas(size),c=body.getContext('2d'),pix=c.createImageData(size,size),pal=rocks[kind],rand=die(id*32014+53);
 const angle=rand()*1.32-.66,ax=cos(angle),ay=sin(angle),sx=cos(sunAngle)*.92,sy=sin(sunAngle)*.92;
 let p=0;
 for(let iy=0;iy<size;iy++)for(let ix=0;ix<size;ix++,p+=4){
   const x=(ix+.5)*2/size-1,y=(iy+.5)*2/size-1,r2=x*x+y*y;
   if(r2>1)continue;
   const z=Math.sqrt(1-r2),u=ax*x+ay*y,v=ax*y-ay*x;
   const lon=(Math.atan2(u,z)+2)*1.6+id*.71,lat=Math.asin(clamp(v,-1,1))*2+id*1.536;
   const a=fb(lon,lat),b=fb(lon*3.1+a*.7,lat*3.1+a*1.1);
   let d=1.5+(a-.5)*6+(b-.5)*2;
   if(kind===1||kind===4||kind===6){
     const zone=sin(v*18+a*3.4+b*.86);
     d=1.55+zone*.49+sin(v*58+a*4.1)*.31+(a-.5)*2.3+(b-.5)*.66
   }else if(kind===7)d=1.03+Math.max(0,1-Math.abs(.55-a)*38)*2.34+b*.55;
   else if(kind===0||kind===3)d=a<.53?.18+b*1.7:1.7+(a-.53)*2.7;
   d=clamp(d,0,2.9999);
   const k=Math.floor(d),dot=sx*x+sy*y+z*.37,light=.071+Math.max(0,dot+.035)**.74*1.02;
   const rim=(1-z)**2.6,cloud=kind===0||kind===3||kind===5?clamp((b-.53)*6,0,.88):0;
   for(let channel=0;channel<3;channel++){
     const rock=lerp(pal[k][channel],pal[k+1][channel],d-k),diff=lerp(rock,248,cloud)*light;
     pix.data[p+channel]=diff+pal[2][channel]*(rim*(.44+.58*Math.max(0,dot)))+[3,6,14][channel]
   }
   pix.data[p+3]=clamp((1-r2)*size,0,1)*255
 }
 c.putImageData(pix,0,0);if(worldCache.size>32)worldCache.clear();worldCache.set(key,body);return body
}
function globe(c,obj,cx,cy){
 const {x,y,r,kind,ring,id}=obj,col=rocks[kind][2];
 c.save();c.translate(x,y);aura(c,0,0,r*2.5,.3,col);
 function band(front){
   c.save();c.rotate(id%2?-.3:.24);
   for(let n=0;n<15;n++){
     const ar=r*(1.26+n*.038);
     c.lineWidth=Math.max(.55,r*.036);
     c.strokeStyle=rgba(n%5?[249,221,182]:col,n===9?.02:n%4===0?.85:.47);
     c.beginPath();c.ellipse(0,0,ar,ar*.27,0,front?0:PI,front?PI:TAU);c.stroke()
   }
   c.restore()
 }
 if(ring)band(false);
 c.drawImage(sphere(id,kind,Math.atan2(cy-y,cx-x)),-r,-r,2*r,2*r);
 if(ring)band(true);c.restore()
}
const shipSVG=`<svg viewBox="-58 -38 120 76" aria-hidden="true">
<defs>
<linearGradient id="gSteel" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#fff5df"/><stop offset=".45" stop-color="#bdd1dd"/><stop offset=".55" stop-color="#ddebf2"/><stop offset=".91" stop-color="#495970"/></linearGradient>
<linearGradient id="gFire"><stop stop-color="#22baff" stop-opacity="0"/><stop offset=".72" stop-color="#5effff"/><stop offset="1" stop-color="#ffffff"/></linearGradient>
<linearGradient id="gGlass"><stop stop-color="#131f36"/><stop offset=".6" stop-color="#1568a2"/><stop offset="1" stop-color="#bbfcff"/></linearGradient></defs>
<g class="gExhaust" fill="url(#gFire)"><path d="M-55 -12L-18 -16V-8Z M-55 12L-18 8V16Z M-58 0L-16 -6V6Z"/></g>
<g stroke="#14223c" stroke-width="1.2" stroke-linejoin="round">
<path fill="url(#gSteel)" d="M-21 -32L12 -12L22 -7L22 7L12 12L-21 32L-14 16L-25 11V-11L-14 -16Z"/>
<path fill="#ff8140" d="M-21 -32L4 -16L-5 -15L-17 -22Z M-21 32L4 16L-5 15L-17 22Z"/>
<path fill="#293553" d="M-24 -15H-6L3 -10L-2 10L-8 16H-24V7L-20 5V-5L-24 -7Z"/>
<path fill="url(#gSteel)" d="M-13 -8L10 -12L52 0L10 12L-13 8L-22 0Z"/>
<path fill="#f99238" d="M1 -10L23 -8L49 0L23 8L1 10L14 4L35 0L14 -4Z"/>
<path fill="url(#gGlass)" d="M0 -4Q12 -9 25 0Q12 9 0 4Z"/>
<path fill="#98b8cc" d="M-21 -14H-6L2 -10L-14 -9H-21Z M-21 14H-6L2 10L-14 9H-21Z"/>
</g><path d="M-24 -14V-8M-24 14V8M-21 -3V3" stroke="#96ffff" stroke-width="3"/></svg>`;
const svgIcon=(path)=>`<svg viewBox="0 0 24 24" width="20" height="20" fill="none" aria-hidden="true" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">${path}</svg>`;
const aim=svgIcon('<circle cx="12" cy="12" r="7"/><circle cx="12" cy="12" r="2"/><path d="M12 1v5M12 18v5M1 12h5M18 12h5"/>');
const prev=svgIcon('<path d="M20 12H4m6-6-6 6 6 6"/>');
const maxIcon=svgIcon('<path d="M3 9V3h6M15 3h6v6M21 15v6h-6M9 21H3v-6"/>');
const dice=svgIcon('<rect x="3" y="3" width="18" height="18" rx="4"/><path d="M8 8h.1M16 8h.1M12 12h.1M8 16h.1M16 16h.1" stroke-width="3"/>');
const pin=svgIcon('<path d="M4 17L12 3l8 14-8-4Z"/><path d="M9 21h6"/>');
const gbtn=(act,inside,label='',cls='')=>`<button type="button" class="${cls}" data-gcmd="${act}" ${label?`aria-label="${esc(label)}" title="${esc(label)}"`:''}>${inside}</button>`;
let level=0,gal=Math.floor(sector/5),sys=sector,pickIndex=gal,docked=false,travel=null,epoch=0;
let map=null,pane=null,craft=null,objects=[],shipPos={x:0,y:0,angle:-.6},size={w:0,h:0},lightCanvas=null,particles=[],pixelRatio=1;
let frame,resizeFrame,zooming=false,drawTime=0,offsetX=0,offsetY=0,manual=false,advanceLock=false;
const flightKeys=new Set(),origin={x:0,y:0},vel={x:0,y:0};
const clock=()=>performance.now();
const keyName=()=>['galaxy','system','planet'][level];
const units=()=>['星河','星系','星球'][level];
function destination(){
  if(store.active)return byId.get(store.active.id);
  const prev=byId.get(store.last);
  return (!done(prev)&&prev)||BOOK.slice(prev.i+1).find(q=>!done(q))||BOOK.find(q=>!done(q))||BOOK.find(urgent)||prev
}
function astro(type,ident){
 const q=lc(ident);
 if(type===2)return {id:q.id,q,due:+!!urgent(q),name:q.title,sub:'#'+q.id,color:rocks[(q.i*3+Math.floor(q.i/10))%8][2],n:+done(q),total:1};
 const count=type===0?50:10,pack=BOOK.slice(ident*count,(ident+1)*count);
 return {id:ident,pack,...orbitStats(pack),name:type===0?skyNames[ident]:route[ident],sub:type===0?english[ident]:'SYS '+d2(ident+1),color:type===0?hue[ident]:hue[(ident+gal)%4],n:cleared(pack),total:count}
}
function points(w,h){
 const narrow=w/h<1.06,small=w<620,unit=Math.min(w,h),coords=[];
 function at(i,u,v,r,extra={}){
   const i0=level===0?i:level===1?gal*5+i:sys*10+i;
   const base=astro(level,i0);
   coords.push({...base,x:u*w,y:v*h,r,...extra})
 }
 if(level===0){
   const loc=narrow?[[.24,.18],[.742,.28],[.29,.58],[.715,.735]]:[[.21,.31],[.688,.21],[.389,.73],[.825,.684]];
   loc.forEach(([u,v],i)=>at(i,u,v,Math.min((narrow?.229:.184)*unit,w*(narrow?.235:.154),h*(narrow?.196:.205))*[1.13,1,.94,1.08][i]))
 }else if(level===1){
   const loc=narrow?[[.23,.16],[.736,.173],[.479,.443],[.18,.729],[.802,.756]]:[[.135,.482],[.354,.19],[.49,.671],[.673,.354],[.872,.61]];
   loc.forEach(([u,v],i)=>at(i,u,v,clamp(unit*(narrow?.037:.043)*[1,.77,1.1,.83,.92][i],10,34)))
 }else{
   const radii=[1.08,.84,.91,.79,1.14,.92,.88,1.09,.95,.86];
   const wide=[[.31,.445],[.493,.233],[.667,.426],[.53,.681],[.086,.469],[.241,.148],[.703,.125],[.905,.392],[.789,.765],[.26,.781]];
   const tall=[[.35,.33],[.646,.287],[.665,.6],[.382,.638],[.123,.427],[.239,.104],[.753,.115],[.87,.433],[.754,.83],[.21,.816]];
   const base=Math.min(w*(narrow?.054:.033),h*(narrow?.054:.069),52);
   (narrow?tall:wide).forEach(([u,v],i)=>at(i,u,v,Math.max(10,base*radii[i]),{kind:((sys*10+i)*3+sys)%8,ring:i===0||i===8||i===6,small}))
 }
 return coords
}
function context(el,w,h){
 el.width=Math.max(1,Math.round(w*pixelRatio));el.height=Math.max(1,Math.round(h*pixelRatio));
 const c=el.getContext('2d');c.setTransform(pixelRatio,0,0,pixelRatio,0,0);return c
}
function drawLinks(c,w,h){
 // Follow the two orbital arcs in mission order; never connect across a gap.
 c.save();c.lineCap='round';c.globalCompositeOperation='lighter';
 for(let i=1;i<objects.length;i++){
   const a=objects[i-1],b=objects[i];
   if(!a.n||!b.n)continue;
   const mx=(a.x+b.x)/2,my=(a.y+b.y)/2;
   c.beginPath();c.moveTo(a.x,a.y);
   c.quadraticCurveTo(mx+.23*(mx-.5*w),my+.23*(my-.465*h),b.x,b.y);
   for(const [weight,opacity] of [[18,.06],[8,.12],[2,.86]]){
     c.lineWidth=weight;c.strokeStyle=rgba([65,250,207],opacity);c.stroke()
   }
 }
 c.restore()
}
function paintWorld(){
 const {w,h}=size,cx=w*.5,cy=h*.465,sw=map.clientWidth,sh=map.clientHeight,rand=die(40520+level*5+sys);
 const c=context($('#gSky'),sw,sh);
 backdrop(c,sw,sh,level?gal:-1);
 c.save();c.translate(pane.offsetLeft,pane.offsetTop);
 if(level===0){
   for(const it of objects)spiral(c,it.x,it.y,it.r,it.id)
 }else if(level===1){
   c.globalAlpha=.26;spiral(c,cx,cy,Math.min(w,h)*.84,gal);c.globalAlpha=1;
   c.beginPath();
   for(const [a,b] of [[0,1],[1,2],[2,3],[3,4],[0,2],[1,3]]){
     const start=objects[a],end=objects[b];c.moveTo(start.x,start.y);c.quadraticCurveTo((start.x+end.x)*.5,(start.y+end.y)*.5-.04*h,end.x,end.y)
   }
   c.strokeStyle=rgba(hue[gal],.38);c.setLineDash([3,7]);c.stroke();c.setLineDash([]);
   for(const it of objects)starfield(c,it.x,it.y,it.r,it.color,it.id,true)
 }else{
   const tone=hue[gal],probe=Math.min(w,h);
   c.save();c.translate(cx,cy);c.scale(w,h);
   const rings=objects.map(obj=>{
     const u=(obj.x-cx)/w,v=(obj.y-cy)/h;
     return Math.hypot(u,v*1.07)
   });
   c.restore();
   const bands=[];
   for(let r of [...rings].sort((a,b)=>a-b)){
     if(bands.some(v=>Math.abs(v-r)<.011))continue;
     bands.push(r);c.beginPath();c.ellipse(cx,cy,r*w,r*h/1.07,0,0,TAU);c.strokeStyle=rgba([142,193,242],.255);c.lineWidth=1;c.stroke()
   }
   c.save();c.globalCompositeOperation='lighter';
   for(let i=0;i<1250;i++){
     const a=rand()*TAU,r=.296+(rand()+rand()-1)*.035,t=rand()**3;
     c.fillStyle=rgba(i%4?[146,174,215]:[252,193,143],.14+t*.46);
     c.fillRect(cx+cos(a)*r*w,cy+sin(a)*r*h/1.07,.55+t*1.7,.55+t*1.3)
   }
   c.restore();
   starfield(c,cx,cy,clamp(probe*.068,13,58),[ [255,185,95], [107,182,255], [255,127,77], [148,231,255] ][sys%4],sys);
   drawLinks(c,w,h);
   for(const it of objects){
     if(it.n)aura(c,it.x,it.y,it.r*2.3,.62,[26,240,193]);
     globe(c,it,cx,cy);
     if(it.n){
       c.beginPath();c.arc(it.x,it.y,it.r+3,0,TAU);
       c.lineWidth=1.6;c.strokeStyle='#79ffe3';c.stroke()
     }
   }
 }
 c.restore();
 const a=context($('#gMotion'),w,h);lightCanvas=a;
 particles=range(clamp(Math.ceil(w*h/6400),40,200)).map(i=>({x:rand()*w,y:rand()*h,v:rand(),t:rand()*TAU}));
}
function control(it,i){
 const [w,h]=[size.w,size.h],tiny=w<620||h<270,short=h<375,category=keyName();
 const reach=level===0?it.r*.65:level===1?it.r*1.9:it.r;
 const hit=clamp(reach*1.9,40,Math.min(154,w*.27)),halo=reach*(level===0?1.24:1.25)+6;
 const titleOffset=level===0?it.r*.55+5:level===1?it.r*1.83+6:it.r+9;
 const label=level===2?(it.n?'✓ ':'')+it.sub+(tiny||short?'':` <b>${esc(it.name)}</b>`):`<b>${esc(it.name)}</b><small>${it.n} / ${it.total}${short?'':level===0&&it.longest>1?' · '+it.longest+' 连':level===0?' 星球':' 已探索'}</small>`;
 const mini=level===1&&(it.n||it.due)?orbitStrip(it.pack):'';
 const brief=it.due?` · ${it.due} 题待复习`:'';
 const isTop=it.y+titleOffset+(level===2?22:mini?57:42)>h+6;
 const labelWidth=level===2?(tiny||short?62:clamp(w*.16,100,194)):clamp(w*.29,91,180);
 const shift=clamp(it.x,labelWidth/2+3,w-labelWidth/2-3)-it.x;
 return `<button type="button" class="gTarget ${it.n===it.total?'gDone':''} ${it.due?'gDue':''}" aria-label="${units()} ${esc(it.name)} · ${it.sub}${brief}" title="${esc(it.name)} · ${it.sub}${brief}" data-${category}="${it.id}" data-idx="${i}" aria-pressed="false" style="left:${it.x}px;top:${it.y}px;--hit:${hit}px;--halo:${halo*2}px;--tint:${it.color.join(',')};--dy:${titleOffset}px;--dx:${shift}px;--lw:${labelWidth}px"><span class="gRet" aria-hidden="true"></span><span class="gName ${isTop?'above':''}">${label}${mini}</span></button>`
}
function dock(it){
 const {w,h}=size;
 const r=(level===0?it.r*.87:level===1?it.r*2.6:it.r*1.26)+clamp(w*.023,19,34);
 const a=it.x>w*.49?-2.71:-.42;
 const x=clamp(it.x+cos(a)*r,22,w-22),y=clamp(it.y+sin(a)*r,12,h-12);
 return {x,y,angle:Math.atan2(it.y-y,it.x-x)}
}
function place(){
 if(!craft)return;
 craft.style.transform=`translate3d(${shipPos.x.toFixed(1)}px,${shipPos.y.toFixed(1)}px,0) rotate(${shipPos.angle}rad)`
}
function approachIndex(){
 const q=destination();
 return level===0?Math.floor(q.i/50):level===1?(Math.floor(q.i/50)===gal?Math.floor(q.i%50/10):Math.max(0,objects.findIndex(o=>o.n<o.total))):(Math.floor(q.i/10)===sys?q.i%10:Math.max(0,objects.findIndex(o=>o.n<o.total)))
}
function dockText(){
 const obj=objects[pickIndex];if(!map||!obj)return;
 const q=obj.q,occupied=!!travel,motion=manual||occupied;
 map.dataset.mode=occupied?'flying':manual?'manual':docked?'docked':'idle';map.dataset.target=obj.id;
 for(const b of pane.querySelectorAll('[data-idx]'))b.setAttribute('aria-pressed',String(+b.dataset.idx===pickIndex));
 const status=occupied?'自动巡航':manual?'手动驾驶':docked?'已抵达':'推荐航向';
 const status2=level===0?'星河':level===1?'星系':obj.sub;
 const detail=q?(store.active?.id===q.id?'挑战进行中':urgent(q)?(rec(q).retry?'待订正':'复习到期'):rec(q).stars?`${rec(q).stars} 星 · 已完成`:'未探索'):`${obj.n} / ${obj.total} 已探索${obj.due?' · <em class="gold">'+obj.due+' 待复习</em>':''}`;
 const action=occupied?'航行中…':!docked?'飞往目标':level===0?'跃迁至星河':level===1?'进入星系':store.active?.id===q.id?'着陆 · 继续挑战':urgent(q)?'着陆 · 复习':done(q)?'着陆 · 重访任务':'着陆 · 接任务';
 $('#gIntel').innerHTML=`<div class="gStatus"><i></i>${status} <em>/</em> ${status2}</div><div class="gTitle"><strong title="${esc(obj.name)}">${esc(obj.name)}</strong>${q?tag(q):''}</div><div class="gDetail">${!q?'':LABEL[q.key]+' · '}${detail}</div>`;
 $('#gAction').disabled=occupied||zooming;
 $('#gAction').innerHTML=pin+`<span>${action}</span>`;
 $('#gAction').setAttribute('aria-label',action);
 $('#gHint').textContent=motion?(occupied?'自动导航中，可点选其他目标':'松开方向键，选择最近目标'):docked?'再次点选当前目标，或按回车确认':'点选'+units()+'，飞船将自动前往';
 if(motion||!docked)$('#gMeter').textContent=occupied?'00%':manual?'MANUAL':'STANDBY';
 else $('#gMeter').textContent='DOCKED'
}
function layout(enter=false){
 if(!map||!map.isConnected||page!=='home')return;
 pixelRatio=clamp(window.devicePixelRatio||1,1,1.8);
 const dims={w:pane.clientWidth,h:pane.clientHeight};
 if(dims.w<10||dims.h<10)return;
 const old=size;size=dims;
 objects=points(size.w,size.h);
 const keep=travel!==null;
 if(enter&&pickIndex<0)pickIndex=approachIndex();
 pickIndex=clamp(pickIndex,0,objects.length-1);
 $('#gTargets').innerHTML=objects.map(control).join('');
 if(docked&&!keep)shipPos=dock(objects[pickIndex]);
 else if(enter||!old.w)shipPos={x:size.w*(level===0?.494:.49),y:size.h*(level===2?.56:.47),angle:-.5};
 else shipPos={x:shipPos.x*size.w/old.w,y:shipPos.y*size.h/old.h,angle:shipPos.angle};
 origin.x=shipPos.x;origin.y=shipPos.y;
 paintWorld();place();dockText();
 if(keep)launch(pickIndex,false);
 drawTime=0;animateOnce()
}
function arrive(){
 const it=objects[pickIndex];
 if(!it||!map)return;
 shipPos=dock(it);travel=null;manual=false;docked=true;
 place();dockText();tone();animateOnce()
}
function launch(i,jump=true){
 if(!map||!objects[i]||zooming)return;
 if(docked&&i===pickIndex&&jump)return activate();
 flightKeys.clear();manual=false;vel.x=vel.y=0;
 pickIndex=i;docked=false;
 const target=dock(objects[i]),len=overlap(target,shipPos);
 if(rm.matches||len<4)return arrive();
 const dx=target.x-shipPos.x,dy=target.y-shipPos.y,k=Math.min(len*.18,size.h*.118);
 let ctrl={x:(target.x+shipPos.x)*.5-dy/len*k,y:(target.y+shipPos.y)*.5+dx/len*k};
 travel={a:{...shipPos},b:target,c:ctrl,t:clock(),dur:clamp(360+len*.86,430,1180)};
 dockText();animateOnce()
}
function drawMotion(t){
 const c=lightCanvas;if(!c)return;
 const {w,h}=size;
 c.clearRect(0,0,w,h);
 if(!rm.matches){
   for(let p of particles){
     const v=p.v*1.7+.35,x=(p.x+t*.001*v+offsetX*v+w)%w,y=(p.y+offsetY*v+h)%h;
     c.fillStyle=rgba([190,222,255],.5+.36*sin(t*.0015+p.t));c.fillRect(x,y,v,v)
   }
 }
 if(travel){
   const {a,b,c:k}=travel;
   c.save();c.beginPath();c.moveTo(a.x,a.y);c.quadraticCurveTo(k.x,k.y,b.x,b.y);
   c.setLineDash([5,7]);c.lineDashOffset=-t/38;c.lineWidth=1.5;c.strokeStyle='rgba(136,247,255,.65)';c.stroke();c.restore()
 }
 if(travel||manual){
   c.save();c.translate(shipPos.x,shipPos.y);c.rotate(shipPos.angle);
   const trail=c.createLinearGradient(-110,0,-14,0);trail.addColorStop(0,'rgba(42,115,255,0)');trail.addColorStop(.8,'rgba(24,212,255,.72)');trail.addColorStop(1,'#e0fff7');
   c.fillStyle=trail;c.beginPath();c.moveTo(-122,0);c.lineTo(-19,4);c.lineTo(-19,-4);c.closePath();c.fill();c.restore()
 }
}
function tick(t){
 frame=0;
 if(!map||page!=='home'||document.hidden||!map.isConnected)return;
 if(!travel&&!manual&&t-drawTime<42&&!rm.matches){animateOnce();return}
 const dt=clamp(t-drawTime,1,42)/1000;drawTime=t;
 if(travel){
   const f=travel,{a,b,c}=f,u=clamp((t-f.t)/f.dur,0,1),v=u*u*(3-2*u),w=1-v;
   if(u>=1||rm.matches)arrive();
   else{
     shipPos.x=w*w*a.x+2*v*w*c.x+v*v*b.x;
     shipPos.y=w*w*a.y+2*v*w*c.y+v*v*b.y;
     shipPos.angle=Math.atan2((c.y-a.y)*w+(b.y-c.y)*v,(c.x-a.x)*w+(b.x-c.x)*v);
     $('#gMeter').textContent=d2(Math.min(99,Math.round(v*100)))+'%';place()
   }
 }else if(manual)steer(dt);
 drawMotion(t);
 if(!rm.matches||travel||manual)animateOnce()
}
function animateOnce(){if(!frame&&map&&!document.hidden)frame=requestAnimationFrame(tick)}
function steer(dt){
 let x=+flightKeys.has('right')-flightKeys.has('left'),y=+flightKeys.has('down')-flightKeys.has('up');
 const speed=clamp(size.w*.32,180,525),ratio=speed/Math.max(Math.hypot(x,y),1);
 vel.x=lerp(vel.x,x*ratio,1-Math.exp(-dt*13));vel.y=lerp(vel.y,y*ratio,1-Math.exp(-dt*13));
 shipPos.x=clamp(shipPos.x+vel.x*dt,15,size.w-15);shipPos.y=clamp(shipPos.y+vel.y*dt,14,size.h-14);
 if(Math.hypot(vel.x,vel.y)>1)shipPos.angle=Math.atan2(vel.y,vel.x);
 const winner=objects.reduce((best,o,i)=>overlap(o,shipPos)<overlap(objects[best],shipPos)?i:best,0);
 if(winner!==pickIndex){pickIndex=winner;dockText()}
 place();
 if(!flightKeys.size&&Math.hypot(vel.x,vel.y)<11){
   manual=false;vel.x=vel.y=0;
   if(overlap(objects[winner],shipPos)<Math.max(42,objects[winner].r*1.24))launch(winner,false);
   else dockText()
 }
}
function leave(){
 if(frame)cancelAnimationFrame(frame);if(resizeFrame)cancelAnimationFrame(resizeFrame);
 frame=resizeFrame=0;map=pane=craft=lightCanvas=null;
 flightKeys.clear();vel.x=vel.y=0;travel=null;manual=false;zooming=false;epoch++
}
function jump(next,to,index=-1,ready=false,fly=false){
 if(!map||zooming)return;
 const at=objects[pickIndex],token=epoch;
 const enter=()=>{
   if(token!==epoch||page!=='home')return;
   if(next===1)gal=to;
   if(next===2){sys=to;gal=Math.floor(sys/5);sector=sys}
   level=next;pickIndex=index;docked=ready;render(true);
   if(fly)launch(index,false)
 };
 if(rm.matches)return enter();
 zooming=true;$('#gAction').disabled=true;
 map.style.setProperty('--zx',(at.x+pane.offsetLeft)+'px');map.style.setProperty('--zy',(at.y+pane.offsetTop)+'px');
 map.classList.add(next>level?'gZoom':'gPull');
 setTimeout(enter,275)
}
function activate(){
 if(!map||zooming||travel)return;
 if(!docked)return launch(pickIndex,false);
 const it=objects[pickIndex];
 if(level<2)return jump(level+1,it.id);
 begin(it.q)
}
function back(n=level-1){
 if(n===0&&level!==0)jump(0,0,gal,true);
 if(n===1&&level===2)jump(1,gal,sys%5,true)
}
function locate(q){
 if(!q)return;
 const s=Math.floor(q.i/10);
 if(level===2&&sys===s)return launch(q.i%10,false);
 jump(2,s,q.i%10,false,true)
}
function jumpControls(){
 const count=cleared(BOOK),here=level===0?'星河全图':level===1?skyNames[gal]:route[sys]+'星系';
 const pack=level===0?BOOK:level===1?BOOK.slice(gal*50,gal*50+50):BOOK.slice(sys*10,sys*10+10);
 const {longest,links}=orbitStats(pack);
 const chain=longest>=2?`最长连片 ${longest} 颗`:'相邻通关可连线';
 return `<div class="gHud">
 <div class="gPath">
 ${level?gbtn('back',prev,'返回上一级','gBack'):''}
 <div><div class="gBread">${level?gbtn('root','星河全图')+' <i> / </i> ':''}${level===2?gbtn('parent',skyNames[gal])+' <i> / </i> ':''}<span>${['GALACTIC ATLAS','SECTOR '+d2(gal+1),'SYSTEM '+d2(sys+1)][level]}</span></div>
 <h1>${esc(here)}<small>${level===0?'4 星河 · 20 星系':level===1?'5 星系 · 50 星球':'10 星球'}</small></h1></div>
 </div>
 <div class="gQuick">${gbtn('locate',aim+`<span>${store.active?'定位未完成任务':'定位下一关'}</span>`,'定位下一关','gLocate')}${gbtn('random',dice,'随机跃迁')}${document.fullscreenEnabled||document.documentElement.webkitRequestFullscreen?gbtn('screen',maxIcon,'切换全屏'):''}</div></div>
 <div class="gCockpit">
 <div id="gIntel" aria-live="polite"></div>
 <div class="gDash"><span id="gHint"></span><div class="gKbd"><b>W A S D</b> 驾驶 <b>Enter</b> 确认 <b>Esc</b> 返回</div></div>
 <div class="gGo"><span id="gMeter"></span><button id="gAction" type="button" data-gcmd="action"></button></div>
 </div>
 <div class="gRail"><span class="gChain">${chain}</span><i></i><span><span class="gLinkCount">${links} 条航线 · </span><em class="gold">●</em> 待复习</span><div class="gJourney"><span>全图进度</span><progress max="200" value="${count}" aria-label="全图通关进度"></progress><strong>${count} / 200</strong></div></div>`
}
header=function(){
 baseHeader();
 const mapLink=$('#nav nav [data-act="home"]');
 if(mapLink)mapLink.textContent='星图'
};
home=function(){
 return `<section id="galaxy" data-level="${level}" aria-label="算法星航交互星图">
 <canvas id="gSky" aria-hidden="true"></canvas>
 <div id="gSpace"><canvas id="gMotion" aria-hidden="true"></canvas><div id="gTargets" role="group" aria-label="可飞往的${units()}"></div>
 <div id="gShip" aria-hidden="true">${shipSVG}<i></i></div></div>
 ${jumpControls()}</section>`
};
render=function(top){
 const wasMap=!!map;
 leave();
 const prevScene=document.body.dataset.gScene;
 if(page==='home'&&(prevScene==='play'||prevScene==='finish')&&!wasMap){
   const q=byId.get(store.last);
   level=2;sys=sector=Math.floor(q.i/10);gal=Math.floor(sys/5);pickIndex=q.i%10;docked=true
 }
 document.body.dataset.gScene=page;
 core(top);
 if(page==='home'){
   map=$('#galaxy');pane=$('#gSpace');craft=$('#gShip');
   layout(true)
 }else if(page==='play'||page==='finish'){
   const q=page==='play'?byId.get(store.active.id):result.q;
   const banner=document.createElement('div');banner.className='gMission';
   const s=Math.floor(q.i/10),g=Math.floor(s/5);
   banner.innerHTML=`${gbtn('chart',prev+'返回星图','返回星图')}<span>${skyNames[g]}　/　${route[s]}星系　/　${d2(q.i%10+1)} 号星球</span>`;
   $('.stage')?.prepend(banner)
 }
};
function release(){flightKeys.clear()}
function resize(){
 if(page!=='home'||!map||resizeFrame)return;
 resizeFrame=requestAnimationFrame(()=>{resizeFrame=0;layout()})
}
async function full(){
 try{
   const root=document.documentElement;
   if(document.fullscreenElement||document.webkitFullscreenElement)await(document.exitFullscreen||document.webkitExitFullscreen).call(document);
   else await(root.requestFullscreen||root.webkitRequestFullscreen).call(root)
 }catch{toast('当前浏览器不支持全屏，仍可正常飞行。')}
}
document.addEventListener('click',e=>{
 const b=e.target.closest('button[data-gcmd],button[data-idx]');if(!b||b.disabled)return;
 const cmd=b.dataset.gcmd;
 if(cmd==='chart')return command('home');
 if(page!=='home'||!map||!map.contains(b)||zooming)return;
 if(b.dataset.idx!==undefined)return launch(+b.dataset.idx);
 if(cmd==='action')activate();
 else if(cmd==='back')back();
 else if(cmd==='root')back(0);
 else if(cmd==='parent')back(1);
 else if(cmd==='locate')locate(destination());
 else if(cmd==='screen')full();
 else if(cmd==='random'){
   const pool=BOOK.filter(q=>!done(q));locate(shuffle(pool.length?pool:BOOK)[0])
 }
});
const directions={w:'up',s:'down',a:'left',d:'right',arrowleft:'left',arrowright:'right',arrowup:'up',arrowdown:'down'};
document.addEventListener('keydown',e=>{
 if(page!=='home'||!map||zooming||e.ctrlKey||e.metaKey||e.altKey||e.isComposing||e.target.closest('textarea,input,select'))return;
 const k=e.key.toLowerCase(),direction=directions[k];
 if(k==='escape'&&!e.repeat){if(level)back();return}
 if(k==='enter'&&!e.repeat){
   if(!e.target.closest('button')||e.target.closest('[data-idx]')?.getAttribute('aria-pressed')==='true'){
     e.preventDefault();activate()
   }
   return
 }
 if(!direction)return;
 e.preventDefault();
 if(rm.matches){
   if(!e.repeat)launch((pickIndex+objects.length+(['left','up'].includes(direction)?-1:1))%objects.length,false);
   return
 }
 if(e.target.closest('button'))e.target.closest('button').blur();
 flightKeys.add(direction);
 if(!manual){manual=true;travel=null;docked=false;dockText()}
 animateOnce()
});
document.addEventListener('keyup',e=>{const k=directions[e.key.toLowerCase()];if(k)flightKeys.delete(k)});
document.addEventListener('visibilitychange',()=>{release();if(!document.hidden)animateOnce()});
document.addEventListener('pointermove',e=>{
 if(!map||rm.matches||e.pointerType==='touch')return;
 offsetX=clamp((e.clientX/window.innerWidth-.5)*13,-7,7);offsetY=clamp((e.clientY/window.innerHeight-.5)*13,-7,7)
},{passive:true});
window.addEventListener('blur',release);
window.addEventListener('resize',resize);
document.addEventListener('orbit-due',()=>{
 if(!map||page!=='home')return;
 for(const it of objects)it.due=it.q?+!!urgent(it.q):it.pack.filter(urgent).length;
 const active=document.activeElement?.dataset.idx;
 $('#gTargets').innerHTML=objects.map(control).join('');
 if(active!==undefined)pane.querySelector('[data-idx="'+active+'"]')?.focus({preventScroll:true});
 dockText()
});
rm.addEventListener?.('change',()=>{release();animateOnce()});
render()
})();
