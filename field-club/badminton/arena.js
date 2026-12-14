(() => {
'use strict';
const $=s=>document.getElementById(s),cv=$('court'),ctx=cv.getContext('2d'),dlg=document.querySelector('dialog');
const KEY='caius.rally.v2',levels=[
 ['拍点热身','接回 3 球','等光圈收拢，再点球场挥拍。','和球友轻松对拉，听一听击中甜区时的声音。'],
 ['左右开弓','命中 4 次亮区','点球场的左侧或右侧，打进发光区。','留意对手站位，尝试让球落在他身旁的空当。'],
 ['深浅变化','命中 4 次亮区','看亮区的远近，切换下方球种。','对拉时尝试从长球切换到短球，观察对方的启动。'],
 ['连续回合','连续接回 5 球','漏接会断连击。先稳住节奏，再求速度。','用自己舒服的节奏保持回合，观察击球后有没有重新准备。'],
 ['空当对决','对战 · 抢 2 分','试试用平抽快速换边，让小川来不及回球。','观察对手在哪个位置来不及转身，和球友交换发现。'],
 ['天台决赛','对战 · 抢 3 分','澈会追球也会回中。把他调开，再打空当。','和球友打一小段自由回合，结束后各分享一拍好球。']
], goals=[3,4,4,5,2,3],shots=['高远','平抽','轻吊'],depth=[.83,.5,.16];
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v)),lerp=(a,b,t)=>a+(b-a)*t,dist=(a,b)=>Math.hypot(a.x-b.x,(a.y-b.y)*1.4),pad=n=>String(n).padStart(2,'0'),pi=Math.PI,TAU=2*pi;
let data={};try{data=JSON.parse(localStorage.getItem(KEY))||{}}catch{}
const valid=n=>Number.isSafeInteger(n)&&n>=0?n:0;
const store={stars:levels.map((_,i)=>Math.min(3,valid(data.stars?.[i]))),quests:levels.map((_,i)=>!!data.quests?.[i]),best:valid(data.best),wins:valid(data.wins),stage:Math.min(5,valid(data.stage)),sound:data.sound!==false,manual:!!data.manual,fast:!!data.fast};
function save(){try{localStorage.setItem(KEY,JSON.stringify(store))}catch{$('select').title='当前浏览器无法保存'}}
let W,H,dpr,fg,ng,hw,ratio,C=ctx,back=document.createElement('canvas'),seed=48807;
const rand=()=>((seed=seed*16807%2147483647)-1)/2147483646;
let L=store.stage,phase='ready',now=0,elapsed=0,flight=null,us,ai,run=0,pts=0,rival=0,lost=0,perfect=0,shotsHit=0,shot=0,aim=.65,manualTarget=null,stars=0,sparks=[],flash=0,toast='',last=0,gesture=null,keys=new Set(),paused=false,relax=matchMedia('(prefers-reduced-motion: reduce)').matches;
const portrait=()=>W/H<.86;
const project=(x,y,z=0)=>{
 const u=(y+1)/2,sc=ratio/(1-(1-ratio)*u);
 return {x:W/2+hw*sc*x,y:fg+(ng-fg)*u*sc-z*sc*H,s:sc}
};
function inverse(x,y){
 const v=clamp((y-fg)/(ng-fg),0,1),u=v/(ratio+(1-ratio)*v),sc=ratio/(1-(1-ratio)*u);
 return {x:clamp((x-W/2)/(hw*sc),-.95,.95),y:clamp(u*2-1,.09,.94)};
}
function grad(y1,y2,...colors){const g=C.createLinearGradient(0,y1,0,y2);colors.forEach((v,i)=>g.addColorStop(i/(colors.length-1),v));return g}
function fill(x,y,w,h,color){C.fillStyle=color;C.fillRect(x,y,w,h)}
function line(x,y,X,Y,c,w=1){C.strokeStyle=c;C.lineWidth=w;C.beginPath();C.moveTo(x,y);C.lineTo(X,Y);C.stroke()}
function ellipse(x,y,w,h,c,outline=0){C.beginPath();C.ellipse(x,y,Math.max(0,w),Math.max(0,h),0,0,TAU);if(outline){C.strokeStyle=c;C.lineWidth=outline;C.stroke()}else{C.fillStyle=c;C.fill()}}
function glow(x,y,size,c){const g=C.createRadialGradient(x,y,0,x,y,size);g.addColorStop(0,c);g.addColorStop(1,'transparent');fill(x-size,y-size,2*size,2*size,g)}
function poly(points,c){C.beginPath();points.forEach(([x,y],i)=>i?C.lineTo(x,y):C.moveTo(x,y));C.closePath();C.fillStyle=c;C.fill()}
function label(txt,x,y,size,c,style='900'){C.font=style+' '+size+'px -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif';C.fillStyle=c;C.textAlign='center';C.textBaseline='middle';C.fillText(txt,x,y)}
function rect(x1,y1,x2,y2,c){poly([[x1,y1],[x2,y1],[x2,y2],[x1,y2]].map(p=>{const v=project(...p);return[v.x,v.y]}),c)}
function edge(x,y,X,Y,c,w=1,z=0,Z=z){const a=project(x,y,z),b=project(X,Y,Z);line(a.x,a.y,b.x,b.y,c,w)}
function resize(){
 W=cv.clientWidth;H=cv.clientHeight;dpr=Math.min(window.devicePixelRatio||1,2);
 for(const el of [cv,back]){el.width=Math.floor(W*dpr);el.height=Math.floor(H*dpr);el.getContext('2d').setTransform(dpr,0,0,dpr,0,0)}
 const small=H<630&&W>H;
 fg=small?H*.27:Math.max(H*.326,174);ng=H-(small?66:Math.max(113,H*.15));hw=Math.min(W*.448,H*.54);ratio=portrait() ? .68 : .48;
 skyline()
}
function skyline(){
 C=back.getContext('2d');seed=19301;
 const night=L>=4,twilight=L>=2,sky=night?['#0b1040','#262259','#754b9b','#ec7894']:twilight?['#151852','#463c89','#ba6caa','#ffb07f']:['#121b47','#4a448e','#d17a9d','#ffd593'];
 const far=fg-H*.026;
 fill(0,0,W,fg,grad(0,far,...sky));
 const sunX=W*(portrait()?.82:.71),sunY=far*(portrait()?.72:.62),sunR=Math.min(H*.053,W*.075);
 glow(sunX,sunY,sunR*4.7,night?'#899eff9c':'#ffb26bda');
 ellipse(sunX,sunY,sunR,sunR,grad(sunY-sunR,sunY+sunR,'#fff9cd',night?'#b8c7ff':'#ffd68c'));
 if(!night)for(let i=0;i<5;i++)fill(sunX-sunR,sunY+i*sunR/5,sunR*2,1+i*.4,'#f799805e');
 for(let i=0;i<W*.17;i++){const x=rand()*W,y=rand()*far*.7;ellipse(x,y,rand()*1.2,1,rand()>.65?'#fffad7c4':'#f2efff50')}
 for(let i=0;i<21;i++){const x=rand()*W,y=far*(.35+.51*rand());poly([[x-W*.12,y+4],[x,y],[x+W*.06,y+3],[x+W*.09,y+7]],rand()<.65?'#ffdec636':'#ffbea325')}
 for(let b=0;b<3;b++){
   let pts=[[0,far+40]];for(let x=0;x<W+100;x+=30+rand()*50)pts.push([x,far*(.62+b*.086+rand()*.11)+19*Math.sin(x*.011+b)]);
   pts.push([W,far+40]);poly(pts,['#785f9f73','#6d5890bd','#4e467b'][b]);
 }
 const city=(layer)=>{
 let x=-5;
 while(x<W){
 const w=H*(.015+rand()*.032)*(1+.32*layer),centre=Math.abs(.5-x/W);
 const h=far*(.06+rand()*(.1+centre*.57)+(layer===0?.02:0)),y=far-h;
 const wall=['#624c7b','#3a3565','#212651'][layer];
 fill(x,y,w,h+4,wall);fill(x,y,w*.21,h,'#100e2a27');fill(x,y,w,1,'#ffceae64');
 if(rand()>.72){fill(x+w*.28,y-4,w*.33,5,wall);line(x+w*.43,y-3,x+w*.43,y-15,wall,1);ellipse(x+w*.43,y-15,1,1,'#ff9890')}
 if(rand()>.65)fill(x+w-3,y+4,1.7,h-7,rand()>.5?'#fd9abcac':'#7afaffae');
 for(let i=x+3;i<x+w-4;i+=5)for(let j=y+4;j<far;j+=7)if(rand()>.68)fill(i,j,2,2,rand()>.4?'#ffca9b99':'#acc7ff55');
 x+=w+rand()*3;
 }
 };
 city(0);city(1);city(2);
 fill(0,far-2,W,H-far+3,grad(far,H,'#373c68','#1e395d','#09233b','#06142f'));
 for(let x=0;x<W;x+=18)line(x,far-25,x,far,'#132344',1.2);
 for(let y=far-25;y<far;y+=7)line(0,y,W,y,'#14213b7c',.7);
 fill(0,far-3,W,5,'#15284a');fill(0,far-4,W,1.6,'#f9baae');
 for(const side of [-1,1]){
 const x=W*(.5+side*(portrait()?.434:.365));
 const y=far-H*(portrait()?.066:.119);
 line(x,far,x,y,'#131f3c',5);line(x+side*3,far,x+side*3,y,'#8190ad',1.5);
 C.save();C.translate(x,y);C.rotate(side*.12);
 const a=portrait()?.61:1;C.scale(a,a);fill(-27,-13,54,23,'#172341');
 for(let i=-22;i<25;i+=8)for(let j=-8;j<6;j+=8)fill(i,j,6,6,'#f4fffa');
 glow(0,0,75,'#c9fffe9c');C.restore();
 poly([[x-12,y],[x+17,y],[W/2+side*hw*.59,fg+42],[W/2+side*hw*.1,fg+42]],'#bdedff0c');
 glow(x,far+8,60,'#a8e1ff39');
 }
 for(let x=-6;x<=6;x+=.3)edge(x,-1.1,x,1.22,'#46658a59',1);
 for(let y=-1;y<1.28;y+=.15)edge(-6,y,6,y,'#46658a59',1);
 for(let side of [-1,1]){
 edge(side*1.28,-1,side*1.28,1,'#182946',7);edge(side*1.28,-1,side*1.28,1,'#3bccf1',2.5);
 for(let i=0;i<6;i++){let a=project(side*1.28,-.93+i*.38);glow(a.x,a.y,25,'#74e4ff72')}
 }
 rect(-1.13,-1.05,1.13,1.04,'#06253998');
 rect(-1.093,-1.03,1.093,1.03,grad(fg,ng,'#168294','#078588','#117676','#085160'));
 for(let j=0;j<10;j++)if(j%2)rect(-1.09,-1+j*.2,1.09,-.8+j*.2,'#6ef8dc0a');
 for(let i=0;i<Math.min(27000,W*H/20);i++){const p=project(rand()*2.17-1.085,rand()*2.05-1.025);fill(p.x,p.y,1,1,'#e2fff315')}
 const ink='#d0fff0cc',lw=clamp(H/310,1.45,3);
 for(const side of [-1,1]){
 for(const x of [1,.9])edge(x*side,-1,x*side,1,ink,lw);
 for(const y of [1,.883,.295])edge(-1,y*side,1,y*side,ink,lw*(side<0?.75:1));
 edge(0,side*.295,0,side,ink,lw);
 }
 if(!portrait()){
 for(let side of [-1,1]){const point=project(side*1.25,.26);C.save();C.translate(point.x,point.y);C.rotate(side*1.16);label('R A L L Y   /   C L U B',0,0,Math.max(10,H*.018),'#b0cfff7d','italic 900');C.restore()}
 }
 fill(0,ng,W,H-ng,grad(ng,H,'#061b3020','#050e23c9'));
 C=ctx;
}
function net(){
 const a=project(-1.07,0),b=project(1.07,0),dh=H*.082*a.s,w=b.x-a.x;
 fill(a.x,a.y-dh,w,dh,'#06233d64');
 for(let x=a.x;x<b.x;x+=6)line(x,a.y-dh,x,a.y,'#081f37a3',.8);
 for(let i=0;i<6;i++)line(a.x,a.y-i*dh/6,b.x,b.y-i*dh/6,'#091e379c',.8);
 line(a.x,a.y-dh,b.x,b.y-dh,'#eefffe',3);
 for(const p of [a,b]){line(p.x,p.y+3,p.x,p.y-dh-4,'#0a132b',7);line(p.x,p.y+1,p.x,p.y-dh-3,'#517290',3);glow(p.x,p.y-dh,10,'#f7c7ac');fill(p.x-4,p.y-dh-6,8,6,'#ffba86')}
}
function player(p,enemy){
 const pos=project(p.x,p.y),scale=Math.min(H/770,W/475)*pos.s*(portrait()?1.25:1);
 const team=enemy?'#ff8871':'#74ffdf',deep=enemy?'#cb3f58':'#049789';
 C.save();C.translate(pos.x,pos.y);C.scale(scale,scale);
 ellipse(3,0,45,10,'#031b36a1');ellipse(0,0,39,8,enemy?'#ff856699':'#8affe666',2);
 const walk=Math.sin(now*21)*p.move,arm=Math.max(0,1-(now-p.swing)/.32),sw=Math.sin(arm*pi);
 C.scale(enemy?-1:1,1);C.translate(0,Math.sin(now*4)*1.3-Math.abs(walk)*4-sw*8);C.rotate(clamp(p.vx,-1,1)*.12*(enemy?-1:1));
 C.lineCap='round';
 const limb=(x,y,X,Y,c,w)=>{line(x,y,X,Y,'#15223f',w+3);line(x,y,X,Y,c,w)};
 for(const q of [-1,1]){
 let x=q*19+walk*9,y=-6-Math.max(0,walk*q)*9;
 limb(9*q,-38,x,y,'#d68863',9);limb(x,y-8,x,y-4,'#e4f7ff',10);
 limb(x-2*q,y,x+8*q,y-2,'#f4f9ff',9);line(x-3*q,y+1,x+9*q,y,deep,3)
 }
 limb(-12,-59,-27-walk*4,-48,'#efa57a',9);limb(-27-walk*4,-48,-36-walk*5,-56-sw*14,'#ffc298',8);
 const handX=32-50*sw,handY=-66-23*sw;
 limb(13,-60,26,-51-18*sw,'#eba37c',10);
 limb(26,-51-18*sw,handX,handY,'#ffbc90',9);
 C.save();C.translate(handX,handY);C.rotate(.39+Math.sin(now*3)*.09-sw*1.58);
 line(0,4,0,-33,'#153045',5);line(0,-4,0,-33,'#c6f7fe',2);
 ellipse(0,-43,11,15,'#d6fbff39');ellipse(0,-43,11,15,team,2.5);
 for(let i=-7;i<=8;i+=4){line(i,-54,i,-32,'#eeffffa1',.9);line(-9,i-43,9,i-43,'#eeffffa1',.9)}
 C.restore();ellipse(handX,handY,4,5,'#ffc495');
 poly([[-15,-44],[15,-44],[21,-30],[5,-27],[0,-32],[-5,-27],[-21,-30]],'#0c1934');
 poly([[-9,-72],[-26,-66],[-21,-54],[-16,-55],[-15,-39],[15,-39],[16,-55],[22,-54],[26,-67],[9,-72]],deep);
 poly([[-9,-72],[-25,-66],[-23,-60],[-14,-61],[-12,-46],[13,-51],[15,-64],[24,-62],[25,-66],[9,-72]],team);
 line(-15,-43,14,-43,'#142341',2);C.save();if(enemy)C.scale(-1,1);label(enemy?'02':'01',0,-56,14,'#13203c','italic 900');C.restore();
 ellipse(0,-86,21,22,'#101b34');ellipse(-20,-82,4,6,'#edab81');ellipse(20,-82,4,6,'#edab81');
 ellipse(0,-84,19,19,enemy?'#ffbd8d':'#20213b');
 poly([[-20,-92],[-22,-102],[-17,-99],[-12,-109],[-6,-105],[2,-111],[4,-106],[13,-109],[11,-104],[20,-101],[20,-90]],'#101b34');
 poly([[-16,-100],[-7,-104],[-10,-101],[3,-104],[11,-101],[-2,-96]],'#3b4064');
 line(-19,-92,19,-92,'#f5f6ff',5);line(-19,-94,19,-94,team,2);
 if(enemy){ellipse(-7,-83,2,3,'#112133');ellipse(7,-83,2,3,'#112133');line(-3,-76,3,-77,'#9f574e',1.7)}
 else{poly([[-15,-91],[-22,-86],[-31,-88],[-24,-93],[-29,-98]],team);line(-15,-75,14,-76,'#151a34',6)}
 C.restore()
}
const auto=()=>!store.manual, battle=()=>L>=4;
const timingOpen=()=>flight?.incoming&&elapsed>=.61&&elapsed<=1.075;
const readyPlayer=(side)=>({x:0,y:side*.51,vx:0,move:0,swing:-8});
let seq=0,missMsg='',sticky=false,canSwing=false,lateLock=0,won=false;
function target(){
 if(L===1)return pts%2?1:-1;
 if(L===2)return [0,2,1,2][pts%4];
 return null;
}
let audio;
function tone(freq=.5,dur=.14,gain=.06,noise=false){
 if(!store.sound)return;
 try{audio??=new (window.AudioContext||window.webkitAudioContext)();
 if(audio.state==='suspended')audio.resume().catch(()=>{});
 const osc=audio.createOscillator(),vol=audio.createGain(),at=audio.currentTime;
 osc.type=noise?'triangle':'sine';osc.frequency.setValueAtTime(freq,at);osc.frequency.exponentialRampToValueAtTime(noise?80:freq*1.15,at+dur);
 vol.gain.setValueAtTime(gain,at);vol.gain.exponentialRampToValueAtTime(.0001,at+dur);
 osc.connect(vol);vol.connect(audio.destination);osc.start(at);osc.stop(at+dur);
 }catch{}
}
function selectShot(n){
 shot=n;
 document.querySelectorAll('[data-shot]').forEach((e,i)=>e.setAttribute('aria-pressed',String(i===shot)));
}
function score(){
 $('tag').textContent=battle()?'我  /  '+(L===4?'小川':'澈'):'目标进度';
 $('score').innerHTML=battle()?'<b>'+pts+'</b> : <em>'+rival+'</em>':(L===3?run:pts)+'<i> / '+goals[L]+'</i>';
 $('count').textContent=pad(run);
 $('name').textContent=pad(L+1)+'  '+levels[L][0];
 $('mission').textContent=levels[L][1];
 $('assist').textContent=auto()?'自动跑位':'手动跑位';
 $('audio').setAttribute('aria-pressed',String(store.sound));
 $('wav').setAttribute('d',store.sound?'M16 8Q20 12 16 16 M19 5Q25 12 19 19':'m16 9 5 6m0-6-5 6');
 $('guide').textContent=auto()?(portrait()?'点左打左 · 点右打右':'点击左右控制方向    /    ← → 瞄准 · 空格挥拍'):(portrait()?'点下方跑位 · 点上方回球':'点下半场移动 · 点上半场回球    /    WASD 跑位');
}
function cue(call,tip,action,active=true){
 $('call').textContent=call;$('tip').textContent=tip;
 $('action').textContent=action;$('hit').classList.toggle('soon',!active);
 $('hint').classList.remove('flash');void $('hint').offsetWidth;$('hint').classList.add('flash');
}
function startLevel(i){
 L=i;store.stage=i;save();seq=0;pts=0;rival=0;lost=0;perfect=0;shotsHit=0;run=0;stars=0;
 us=readyPlayer(1);ai=readyPlayer(-1);manualTarget=null;phase='ready';flight=null;sticky=false;won=false;
 toast='';flash=0;gesture=null;keys.clear();sparks=[];aim=L===1?-.65:.61;selectShot(0);skyline();score();
 $('timing').style.display='none';
 cue(L===0?'接住第一球':levels[L][0],store.manual?'点下半场跑位，点上半场回球':L===0?'来球时，等光圈变绿再挥拍':levels[L][2],battle()?'开始对战':'开始接球')
}
function send(incoming,dest,type,duration){
 const p=incoming?ai:us;
 p.swing=now;elapsed=0;
 flight={incoming,from:{x:p.x,y:p.y},dest,type,duration,trail:[]};
 phase=incoming?'receive':'return';canSwing=false;sticky=false;
 $('timing').style.display=incoming?'block':'none';
 if(incoming){
  seq++;$('tick').style.left='0%';
  if(auto())manualTarget=null;
  cue(auto()?'看球，等绿圈':'移到落点',auto()?'等球接近你，再点一下':'点下半场光圈跑位，绿圈时点上半场','等来球',false)
 }
 tone(incoming?490:720,.13,.065,true);
}
function incoming(){
 const seqX=[.26,-.58,.54,-.25,.71,-.67,.05,-.45];
 let x=seqX[seq%8],y=[.52,.66,.46,.38,.75,.27][seq%6];
 if(L===0){x=[.13,-.27,.37][pts%3];y=.56}
 if(battle()){
  const bias=us.x>0?-1:1;
  x=(.51+.29*Math.random())*(Math.random()<.77?bias:-bias);
  y=Math.random()>.43?.66+Math.random()*.16:.2+Math.random()*.21;
 }
 const type=y<.42?2:y>.63?0:1;
 let duration= L===0?2.02:L<3?1.76:L===3?1.49:L===4?1.42:1.23;
 if(!auto())duration+=.23;
 send(true,{x,y},type,duration+(type===0?.11:0));
}
function serve(){
 if(now<lateLock)return;
 if(phase==='end'){startLevel(won&&L<5?L+1:L);return}
 if(!['ready','point'].includes(phase))return;
 manualTarget=null;flash=0;us=readyPlayer(1);ai=readyPlayer(-1);incoming()
}
function splash(p,color,n=13){
 if(relax)return;
 const q=project(p.x,p.y,.097);
 for(let i=0;i<n;i++){let a=i/n*TAU;let speed=55+Math.random()*110;sparks.push({x:q.x,y:q.y,dx:Math.cos(a)*speed,dy:Math.sin(a)*speed,l:.36,c:color})}
}
function finish(victory){
 phase='end';won=victory;lateLock=now+.32;$('timing').style.display='none';
 if(victory){
  stars=1+Number(lost===0)+Number(perfect>=Math.ceil(shotsHit/2));
  store.stars[L]=Math.max(store.stars[L],stars);
  if(L===5)store.wins++;save();
  tone(810,.35);cue(L===5?'赢下天台决赛！':'挑战完成！','★'.repeat(stars)+'☆'.repeat(3-stars)+'　精准 '+perfect+' / '+shotsHit+' 拍',L===5?'再来一局':'进入下一站')
 }else{tone(170,.36);cue('这一局失利',missMsg||'换个方向，试试把对手调开。','重新挑战')}
}
function point(win,msg){
 missMsg=msg;flight=null;phase='point';lateLock=now+.29;sticky=false;$('timing').style.display='none';
 if(battle()){if(win)pts++;else rival++}
 if(!win)lost++;
 run=0;score();tone(win?860:170,.25);
 if(battle()&&Math.max(pts,rival)>=goals[L]){finish(pts>rival);return}
 cue(win?'拿下一分！':battle()?'对手得分':'漏接了',msg,'下一球')
}
function miss(){
 const d=dist(us,flight.dest);point(false,d>.43?'没跑到落点。试试提前移动或开启自动跑位。':'球落地了。绿圈出现后，轻点一次即可。')
}
function strike(){
 if(paused||dlg.open)return;
 if(['ready','point','end'].includes(phase)){serve();return}
 if(phase!=='receive')return;
 if(!timingOpen()){
  if(elapsed<.61){cue('还早一点','等落点圈变绿，再点一次。','等来球',false);us.swing=now;tone(190,.065)}
  return
 }
 if(dist(us,flight.dest)>.43){cue('再靠近光圈','点脚下的亮圈移动，到了再挥拍。','跑向球',false);return}
 let grade=Math.abs(elapsed-.842)<.117;
 if(grade)perfect++;shotsHit++;run++;store.best=Math.max(store.best,run);
 let aimX=clamp(aim,-.84,.84);
 if(!grade)aimX*=.83;
 const dest={x:aimX,y:-depth[shot]};
 const success=L===1?aimX*target()>.23:L===2?shot===target():true;
 if(success&&!battle()&&L<3)pts++;
 if(!success)lost++;
 save();score();splash(us,grade?'#d7ff72':'#85fffd');
 const why=L===1?(target()<0?'瞄向左边的亮区':'瞄向右边的亮区'):L===2?'切换到「'+shots[target()]+'」再回球':'';
 const message=success?(grade?'精准回击！':'接住了！'):'球打回了，没进亮区';
 const tip=success?(battle()?shots[shot]+' · 观察对手能否追上':L===3?'连续回击 '+run+' / 5':why||shots[shot]+' · 准备下一球'):why;
 cue(message,tip,'回球中',false);
 const duration=[1.26,.66,.85][shot]*(grade?1:1.11);
 send(false,dest,shot,duration);
 flash=.42;toast=grade?'PERFECT':'HIT';
 manualTarget=null;
}
function move(p,dest,speed,dt){
 const d=dist(p,dest),k=d?Math.min(1,speed*dt/d):0,dx=(dest.x-p.x)*k;
 p.x+=dx;p.y+=(dest.y-p.y)*k;
 p.move=lerp(p.move,d>.06?1:0,Math.min(1,dt*14));
 p.vx=lerp(p.vx,dx/Math.max(dt,.001),Math.min(1,dt*14));
}
function nextBall(){
 const f=flight;
 if(f.incoming){miss();return}
 if(battle()){
   if(dist(ai,f.dest)>.29){point(true,'对手没追上你这拍'+shots[f.type]+'。');return}
 }else if((L===3?run:pts)>=goals[L]){finish(true);return}
 incoming()
}
function tick(dt){
 now+=dt;flash-=dt;
 for(const p of sparks){p.l-=dt;p.x+=p.dx*dt;p.y+=p.dy*dt;p.dy+=dt*200}
 sparks=sparks.filter(p=>p.l>0);
 if(!flight||!['receive','return'].includes(phase))return;
 const f=flight;
 const scale=store.fast?1.28:1;
 if(!sticky)elapsed+=dt*scale/f.duration;
 if(f.incoming){
   if(L===0&&pts===0&&elapsed>=.842){elapsed=.842;sticky=true}
   if(auto())move(us,f.dest,2.75*scale,dt);
   move(ai,{x:0,y:-.5},battle()?(L===4?.28:.43):.8,dt);
   if(elapsed>=.61&&!canSwing){
    canSwing=true;tone(620,.08,.035);
    const tip=L===1?target()<0?'点左边，打进亮区':'点右边，打进亮区':L===2?'用「'+shots[target()]+'」击中亮区':auto()?'点球场，或按下方挥拍键':'点上半场瞄准并回击';
    cue('现在挥拍！',tip,'挥拍！')
   }
   $('tick').style.left=(Math.min(.99,elapsed)*100)+'%';
   if(elapsed>1.075)nextBall()
 }else{
   if(auto())move(us,{x:0,y:.54},1.43*scale,dt);
   let speed=(L===4?.99:1.43)*Math.max(.62,1-run*.048);
   if(!battle()||elapsed>.135)move(ai,f.dest,(battle()?speed:3.4)*scale,dt);
   if(elapsed>=1)nextBall()
 }
 if(!auto()){
  const dx=Number(keys.has('d'))-Number(keys.has('a')),dy=Number(keys.has('s'))-Number(keys.has('w'));
  if(dx||dy)manualTarget={x:clamp(us.x+dx*.35,-.93,.93),y:clamp(us.y+dy*.35,.07,.96)};
  if(manualTarget)move(us,manualTarget,2.6*scale,dt)
 }
}
function ring(x,y,r,c,stroke=2.3,alpha=1){
 const p=project(x,y);C.save();C.globalAlpha=alpha;ellipse(p.x,p.y,r*p.s,r*p.s*.42,c,stroke);C.restore()
}
function drawBird(){
 const f=flight;if(!f||!['receive','return'].includes(phase))return;
 let u=clamp(elapsed,0,1),k=f.incoming?Math.min(1,u/.89):u;
 const height=lerp(.106,f.incoming&&u>.9?.027:.095,k)+[.154,.042,.072][f.type]*4*k*(1-k);
 const x=lerp(f.from.x,f.dest.x,k),y=lerp(f.from.y,f.dest.y,k),q=project(x,y,height);
 const g=project(x,y);ellipse(g.x,g.y,10*g.s,4*g.s,'#011a3c6e');
 let trail=f.trail;
 if(!relax){trail.push(q);if(trail.length>14)trail.shift();for(let i=1;i<trail.length;i++){const a=trail[i-1],b=trail[i];line(a.x,a.y,b.x,b.y,'rgba(255,250,157,'+(i/trail.length*.76)+')',i*.51*q.s)}}
 glow(q.x,q.y,26*q.s,'#eaff93dd');C.save();C.translate(q.x,q.y);
 C.rotate(Math.atan2(f.dest.y-f.from.y,f.dest.x-f.from.x)-pi/2);C.scale(.65+q.s*.55,.65+q.s*.55);
 poly([[-3,0],[-8,-13],[8,-13],[3,0]],'#fffce1');line(-5,-6,5,-6,'#ff995f',2);ellipse(0,1,4,4,'#f4ffad');
 C.restore()
}
function render(){
 C.drawImage(back,0,0,W,H);
 const guideTarget=target();
 if(guideTarget!==null&&phase!=='end'){
  let [x1,y1,x2,y2]=L===1?(guideTarget===1?[.23,-1,.9,-.02]:[-.9,-1,-.23,-.02]):[-.9,-depth[guideTarget]-.142,.9,-depth[guideTarget]+.142];
  rect(x1,y1,x2,y2,'#ddff602e');
  for(const seg of [[x1,y1,x2,y1],[x1,y2,x2,y2],[x1,y1,x1,y2],[x2,y1,x2,y2]])edge(...seg,'#daff7b',2)
 }
 if(phase==='receive'||phase==='ready'){
  const p=project(aim,-depth[shot]);
  ring(aim,-depth[shot],Math.min(43,hw*.16),'#ffeb91',2);ring(aim,-depth[shot],Math.min(26,hw*.1),'#ffffcc',2);
  ellipse(p.x,p.y,4,3,'#fff7c5');
  if(phase==='receive'&&flight){
    const a=project(us.x,us.y,.09);
    C.setLineDash([5,8]);C.beginPath();C.moveTo(a.x,a.y);C.quadraticCurveTo((a.x+p.x)/2,Math.min(a.y,p.y)-H*[.13,.02,.05][shot],p.x,p.y);C.strokeStyle='#fffcbe70';C.lineWidth=1.8;C.stroke();C.setLineDash([])
  }
 }
 player(ai,true);net();
 if(phase==='receive'){
   const f=flight,r=Math.min(58,hw*.28),green=timingOpen(),color=green?'#9fffa8':'#ffeba2';
   ring(f.dest.x,f.dest.y,r,color,3);
   ring(f.dest.x,f.dest.y,r*(1+Math.max(0,.84-elapsed)*1.55),color,green?4:2,.85);
   if(green){const p=project(f.dest.x,f.dest.y);glow(p.x,p.y,r*1.75,'#adff9754')}
   if(manualTarget)ring(manualTarget.x,manualTarget.y,24,'#93ccff',2)
 }
 player(us,false);drawBird();
 if(phase==='ready'){
   const a=project(us.x,us.y,.176),b=project(ai.x,ai.y,.18);
   label('▼  你',a.x,a.y,14,'#d4fff1');
   if(battle())label(L===4?'小川':'澈',b.x,b.y,14,'#ffd4c0')
 }
 for(const p of sparks){C.globalAlpha=p.l/.36;ellipse(p.x,p.y,3,3,p.c)}C.globalAlpha=1;
 if(flash>0&&!relax){const q=project(us.x,us.y,.16);C.globalAlpha=Math.min(1,flash*5);label(toast,q.x,q.y-18*(1-flash),20,'#e6ff93','italic 900');C.globalAlpha=1}
}
function frame(ms){
 const dt=Math.min(.055,(ms-last)/1000||0);last=ms;
 if(!paused){tick(dt);render()}
 requestAnimationFrame(frame)
}
function show(mode){
 paused=true;keys.clear();gesture=null;
 const menu=mode==='route';$('modalTitle').textContent=menu?'天台巡回赛':'暂停休息';
 const rows=levels.map((l,i)=>'<button class="choice '+(L===i?'now':'')+'" data-level="'+i+'"><b>'+pad(i+1)+'</b><span><strong>'+l[0]+'</strong><small>'+l[1]+'</small></span><span>'+'★'.repeat(store.stars[i])+'☆'.repeat(3-store.stars[i])+'</span></button>').join('');
 $('content').innerHTML=menu?'<p>最佳连拍 '+store.best+'　·　决赛胜场 '+store.wins+'　·　任选一站重新开始</p>'+rows:
 '<p>自动跑位时，点左边打左、点右边打右。手动时，点或拖动下半场跑位，点上半场回球。</p><p>光圈变绿后挥拍，圈重合时更准。高远拉深，轻吊放短，平抽压缩对手的追球时间。</p><div class="row"><button data-toggle="manual">'+(auto()?'自动跑位':'手动跑位')+' ⇄</button><button data-toggle="fast">'+(store.fast?'加速 1.28×':'标准速度')+' ⇄</button></div><p>键盘：← → 瞄准，空格挥拍，1 / 2 / 3 换球，WASD 手动跑位，P 暂停。</p><h3>下次上场 · 选做</h3><p>'+levels[L][3]+'</p><div class="row"><button data-toggle="quest">'+(store.quests[L]?'✓ 已试过':'记为试过')+'</button><button data-level="'+L+'">重新开始</button><button class="primary" id="continue">继续</button></div><p>游戏采用简化的短局规则与球路。按关卡目标过关得一星，无失误与至少半数精准各加一星。成绩不代表真实球技。</p>';
 if(!dlg.open)dlg.showModal()
}
dlg.onclose=()=>{paused=false;keys.clear();last=performance.now()};
$('content').onclick=e=>{
 const b=e.target.closest('button');if(!b)return;
 if(b.id==='continue')dlg.close();
 if(b.hasAttribute('data-level')){dlg.close();startLevel(+b.dataset.level)}
 if(b.dataset.toggle){let k=b.dataset.toggle;if(k==='quest')store.quests[L]=!store.quests[L];else store[k]=!store[k];manualTarget=null;save();score();show()}
};
$('close').onclick=()=>dlg.close();
$('settings').onclick=()=>show();$('select').onclick=()=>show('route');
$('assist').onclick=()=>{store.manual=!store.manual;manualTarget=null;save();score();if(phase==='ready')cue(levels[L][0],auto()?levels[L][2]:'点下半场跑位，点上半场回球',battle()?'开始对战':'开始接球')};
$('audio').onclick=()=>{store.sound=!store.sound;save();score();tone(720)};
$('ballbar').onclick=e=>{const b=e.target.closest('button');if(b){selectShot(+b.dataset.shot);tone(420+shot*90,.05)}};
$('hit').onclick=strike;
function handle(e,first){
 const b=cv.getBoundingClientRect(),x=e.clientX-b.left,y=e.clientY-b.top;
 if(!auto()&&(gesture?.move||(first&&y>=project(0,0).y))){if(first)gesture.move=true;manualTarget=inverse(x,y);return}
 if(!auto())aim=clamp(inverse(x,y).x,-.84,.84);
 else aim=clamp((x-W/2)/Math.min(.42*W,hw),-.84,.84);
}
cv.onpointerdown=e=>{
 if(gesture!==null||paused||e.button!==0)return;
 gesture={id:e.pointerId,move:false};cv.setPointerCapture(e.pointerId);handle(e,true)
};
cv.onpointermove=e=>{if(gesture?.id===e.pointerId||(!gesture&&e.pointerType==='mouse'&&auto()))handle(e,false)};
cv.onpointerup=e=>{if(e.pointerId!==gesture?.id)return;handle(e,false);if(!gesture.move)strike();gesture=null};
cv.onpointercancel=()=>{gesture=null};
document.addEventListener('keydown',e=>{
 if(dlg.open||e.altKey||e.ctrlKey||e.metaKey)return;
 const k=e.key.toLowerCase();
 if([' ','arrowleft','arrowright','1','2','3','p','a','w','s','d'].includes(k))e.preventDefault();
 if(e.repeat)return;
 keys.add(k);
 if(k==='p'||k==='escape')show();
 if(k===' ')strike();
 if('123'.includes(k)&&k.length===1)selectShot(+k-1);
 if(k==='arrowleft')aim=-.74;
 if(k==='arrowright')aim=.74;
 if(k==='arrowup')aim=0;
});
document.addEventListener('keyup',e=>keys.delete(e.key.toLowerCase()));
document.addEventListener('visibilitychange',()=>{if(document.hidden&&!paused&&['receive','return'].includes(phase))show()});
window.addEventListener('resize',()=>{resize();score();render()});
resize();startLevel(L);render();requestAnimationFrame(frame);
})();
