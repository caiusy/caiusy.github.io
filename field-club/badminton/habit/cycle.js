'use strict';
(()=>{
const $=x=>document.getElementById(x),art=stageArt,cv=art.cv,d=$('dock'),dialog=document.querySelector('dialog'),panel=dialog.querySelector('article');
const reduce=matchMedia('(prefers-reduced-motion:reduce)').matches;
const K='caius.rally.habit.1',nms=['左前','右前','左中','右中','左后','右后'],keys=['q','e','a','d','z','c'];
const zones=nms.map((name,i)=>({name,x:(i%2?1:-1)*.69,y:[.145,.50,.848][i>>1],key:keys[i]}));
const base={x:0,y:.52},floors=[{x:0,y:.32},{x:0,y:.52},{x:0,y:.74}],bases=['偏前','中区','偏后'],coach={x:0,y:-.58};
const plans=[
 {name:'分解 · 定点',brief:'每次等你到位，先记住动作顺序。',zone:[1,0,3,2,5,4]},
 {name:'串联 · 变向',brief:'随机六点，后三球撤去方向与拍面提示。',zone:[1,0,3,2,5,4]},
 {name:'迁移 · 读球路',brief:'无方向与拍面提示，保留时机提示，六点随机。',zone:[1,0,3,2,5,4]}
];
const cl=(v,a=0,b=1)=>Math.min(b,Math.max(a,v)),ease=t=>{t=cl(t);return t*t*(3-2*t)},mix=(a,b,t)=>a+(b-a)*t,blend=(a,b,t)=>({x:mix(a.x,b.x,t),y:mix(a.y,b.y,t)}),pad=n=>String(n).padStart(2,'0');
const labels=['启动','到位','挥拍','回位'];
const prefs={level:0,sound:true,left:false,best:[0,0,0],practice:0,slow:false,history:[]};
let state={...prefs};try{
 const o=JSON.parse(localStorage.getItem(K));if(o){for(const k of ['left','sound','slow'])if(typeof o[k]==='boolean')state[k]=o[k];if(Number.isInteger(o.level)&&plans[o.level])state.level=o.level;
 state.best=plans.map((_,i)=>Number.isInteger(o.best?.[i])?cl(o.best[i],0,6):0);
 state.history=(Array.isArray(o.history)?o.history:[]).filter(x=>Number.isInteger(x)&&x>=0&&x<4).slice(-12);
 state.practice=Number.isSafeInteger(o.practice)?cl(o.practice,0,10000):0;}
}catch{}
let saved=true;const persist=()=>{try{localStorage.setItem(K,JSON.stringify(state))}catch{saved=false}};
let step='home',time=0,stamp=0,t=0,last=0,alertTo=0,course=[],n=0,errors=[],grade=[],firstFault=null,old=null,track=[],log=[],hitAt=0,landed=0,flash=0,baseFrom=base;
let zone=zones[1],startWait=1,origin=base,baseGoal=floors[1],inLen=2,moveAt=0,hitSide='fore',hitType='',readyAt=0,swAt=0,splitAt=0,defense=0,goAt=0,leg=0,firstTry=true,homeNow=1,acquired=0;
let audio,muted=false,speech,voice,live=false,drillCount=0,drillT=0,drillIndex=-1,drillSeq=[],exerciseStage=-1;
const realOK=()=>state.sound&&voice&&'speechSynthesis'in window;
function findVoice(){if(!('speechSynthesis'in window))return;voice=window.speechSynthesis.getVoices().find(v=>v.localService&&/^zh([_-](CN|Hans))?$/i.test(v.lang))||window.speechSynthesis.getVoices().find(v=>v.localService&&v.lang.startsWith('zh'));}
findVoice();if('speechSynthesis'in window)window.speechSynthesis.addEventListener('voiceschanged',findVoice);
function talk(str){if(!realOK())return;speechSynthesis.cancel();speech=new SpeechSynthesisUtterance(str);speech.voice=voice;speech.lang=voice.lang;speech.rate=1.02;speechSynthesis.speak(speech)}
function quiet(){if(speech&&'speechSynthesis'in window)speechSynthesis.cancel();speech=null;}
function tone(f=600,len=.08,vol=.044){
 if(!state.sound||muted)return;
 try{audio??=new (window.AudioContext||window.webkitAudioContext)();if(audio.state==='suspended')audio.resume().catch(()=>{});const t=audio.currentTime,osc=audio.createOscillator(),g=audio.createGain();osc.frequency.setValueAtTime(f,t);osc.frequency.exponentialRampToValueAtTime(f*.77,t+len);g.gain.setValueAtTime(vol,t);g.gain.exponentialRampToValueAtTime(.0001,t+len);osc.connect(g);g.connect(audio.destination);osc.start(t);osc.stop(t+len)}catch{}
}
const guid=()=>state.level===0||state.level===1&&n<3;
const slow=()=>state.level===0;
const btn=(a,text,key='',cls='')=>'<button class="'+cls+'" data-go="'+a+'">'+text+(key?'<kbd>'+key+'</kbd>':'')+'</button>';
const primary=(a,caption,key='空格')=>btn(a,caption,key,'primary');
function cue(title,sub,actions='',idx=0){
 $('mode').textContent=plans[state.level].name;$('counter').textContent=pad(Math.min(6,n+1))+' / 06';
 $('brief').classList.toggle('intro',step==='home');$('cue').textContent=title;$('instruction').textContent=sub;
 $('buttons').innerHTML=actions;[...$('steps').children].forEach((el,i)=>el.className=i<idx?'done':i===idx?'on':'');
 $('pace').className='';$('strip').hidden=step==='follow'||step==='demo';$('notice').textContent='';alertTo=0;
}
function gauge(t,lo,hi){
 const pace=$('pace');pace.className='live';pace.children[0].style.transform='scaleX('+cl(t)+')';pace.children[1].style.left=100*lo+'%';pace.children[1].style.width=100*(hi-lo)+'%';pace.children[2].style.left=100*cl(t)+'%';
}
const hint=msg=>{$('notice').textContent=msg;alertTo=time+1.45};
function setStep(name){step=name;stamp=t;}
function init(){
 quiet();live=false;setStep('home');n=0;grade=[];errors=[];old=null;track=[];origin=base;firstTry=true;firstFault=null;log=[];flash=0;
 cue('先动脚，再出拍','看对方触球，启动、移到球后，再挥拍回位。',primary('start','开始六球')+btn('guide','看一次示范'),0);
 $('counter').textContent='最佳 '+state.best[state.level]+'/6';
}
function sequence(){
 let arr=plans[state.level].zone.slice();if(!slow()){
  for(let i=5;i>=1;i--){const j=Math.floor(Math.random()*(i+1));[arr[i],arr[j]]=[arr[j],arr[i]]}
 }
 return arr
}
function begin(){n=0;course=sequence();grade=[];errors=[];baseFrom=base;firstTry=true;feed()}
function feed(){
 zone=zones[course[n]];origin=baseFrom;old=null;track=[];log=[];firstFault=null;splitAt=moveAt=swAt=readyAt=goAt=0;
 startWait=.84+Math.random()*.67;inLen=state.level===0?2.75:state.level===1?2.54:2.05;
 hitSide=zone.y>.70||((zone.x>0)!==state.left)?'fore':'back';
 hitType=zone.y>.7?'头顶高球':zone.y<.25?'网前轻挡':'中场平挡';
 homeNow=zone.y<.25?0:zone.y>.7?2:1;
 baseGoal=floors[homeNow];defense=[-.22,-.48,-.83][homeNow];
 setStep('wind');
 cue(guid()?'看对方举拍':'盯住对方','对方触球时，轻点启动。',btn('split','准备启动','空格'),0);tone(300,.07,.022);
}
function signal(){
 setStep('split');tone(836,.16,.082);flash=time;
 cue('启动！',guid()?'轻分腿，先稳住，再向来球移动。':'看球路，轻点启动。',primary('split','分腿启动'),0);
}
function error(i,why,how,freeze=false){
 if(firstFault===null){firstFault={i,why,how};if(firstTry)errors.push(i)}
 tone(138,.13,.044);if(freeze&&!slow()){finish(false);return}
 hint(why+' · '+how);
}
function routeText(){
 const head=guid()?zone.name+' · 抢到位':'判断来球方向';
 const sub=guid()?'点场上亮区，或按 '+zone.key.toUpperCase()+' 到位。':'点前、中、后场对应位置。';
 return [head,sub]
}
function split(){
 if(step==='wind'){error(0,'预判太早','看到对方击球再启动');return}
 if(step!=='split')return;
 splitAt=t;log.push(['启动',t]);setStep('approach');const [h,k]=routeText();
 cue(h,k,'<div class="txt">点球场移动　<span class="hi">前 Q / E　中 A / D　后 Z / C</span></div>',1);
 tone(409)
}
function go(i){
 if(step!=='approach')return;
 if(zones[i]!==zone){old=zones[i];error(1,'第一步方向不对','先看球往哪边、飞多深',true);return}
 acquired=cl(.14+(t-stamp)*.56,.14,.8);log.push(['到位',t]);moveAt=t;setStep('move');old=null;
 const delta=Math.hypot(zone.x-origin.x,(zone.y-origin.y)*1.45);
 leg=cl(.32+delta*.16,.36,.56);
 readyAt=t+leg;
 hitAt=slow()?readyAt+.31:Math.max(readyAt+.14,splitAt+inLen*.66);
 const fh=hitSide==='fore';
 const caption=guid()?(zone.y>.7?'侧身到球后':zone.y<.25?'前场 · 稳住重心':'身前准备'):'先到位，再挥拍';
 cue(caption,guid()?'等击球窗亮起 · '+hitType:'看球靠近出拍。',btn('back','反手','J',guid()&&!fh?'lit':'')+btn('fore','正手','K',guid()&&fh?'lit':''),2);
 tone(519)
}
function windowOn(){
 setStep('swing');
 $('cue').textContent=guid()?(hitSide==='fore'?'正手 · 现在挥拍':'反手 · 现在挥拍'):'现在挥拍';
 $('instruction').textContent=guid()?(zone.y>.7?'本球练正手过顶，早转身，别硬仰。':'身前触球，短随挥后把拍举起来。'):'判断拍面，短随挥。';
 tone(650,.085,.035)
}
function swing(side){
 if(step==='move'){error(2,'抢拍了','等脚下到位、球入窗再出拍');return}
 if(step!=='swing')return;
 if(side!==hitSide){error(2,'拍面不符本轮目标',zone.y>.7?'后场本轮练正手过顶':hitSide==='fore'?'本球练正手':'本球练反手',true);return}
 log.push(['挥拍',t]);swAt=t;setStep('return');const aim=['贴网短回','中场平回','挑向后场'][homeNow];
 cue(guid()?'回位 · '+bases[homeNow]:'回到准备位',guid()?aim+'，点亮区或下方按钮回位。':aim+'。选一个准备位置。',bases.map((b,i)=>btn('b'+i,b,''+(i+1),guid()&&i===homeNow?'primary':'')).join(''),3);
 tone(1025,.14,.089);
}
function recover(i){
 if(step!=='return')return;
 if(i!==homeNow){error(3,'回位方向不匹配',homeNow===0?'短回后先覆盖前场':homeNow===1?'平回后先保护中区':'深回后先稳住后半区',true);return}
 log.push(['回位',t]);goAt=t;setStep('recover');cue('举拍，准备下一球','脚下站稳，再看对方。','<span class="txt hi">✓　这次动作完成</span>',4);
 tone(783,.12);
}
function finish(ok){
 const clean=ok&&firstFault===null;if(firstTry){grade[n]=clean;roundFault[n]=firstFault?.i??-1}
 const report=firstFault??{i:-1,why:'顺序正确',how:zone.y>.7?'先侧身，再到球后。':'短随挥，拍头及时回到身前。'};
 if(firstTry&&report.i>=0)state.history.push(report.i);state.history=state.history.slice(-12);persist();
 const hash=Object.values(grade).filter(Boolean).length;
 if(ok)baseFrom=baseGoal;else baseFrom=base;
 setStep('result');cue(clean?'完整一拍':'先修「'+labels[report.i]+'」',clean?report.how:report.why+'，'+report.how+'。',primary('next',n===5?'回看本组':'下一球')+btn('replay','示范')+btn('retry','重练','R'),ok?4:report.i);
 if(!clean)$('steps').children[report.i].className='miss';
 $('counter').textContent=pad(n+1)+' / 06 · 首次正确 '+hash;
 tone(clean?897:169,.2);
}
function next(){
 if(step!=='result')return;
 if(n===5){const score=grade.filter(Boolean).length;state.best[state.level]=Math.max(score,state.best[state.level]);persist();setStep('end');const rank=[0,1,2,3].map(i=>errors.filter(j=>j===i).length),idx=rank.indexOf(Math.max(...rank));
 cue('首次正确 '+score+' / 6',score===6?(state.level===2?'撤掉方向提示也能接住，去球场验证。':'把提示减少一档，再做一组。'):'本组先修「'+labels[idx]+'」，不要同时改四件事。',primary('again',score>=5&&state.level<2?'减少提示':'再练六球')+btn('report','回看本组'),4);return}
 n++;firstTry=true;feed()
}
function retry(){if(step!=='result')return;firstTry=false;feed()}
function frameState(){
 const age=t-stamp;
 if(step==='wind'&&age>=startWait)signal();
 else if(step==='split'){
  if(!slow()&&age>(state.level===1?1.17:.87))error(0,'没跟上对方触球','下次先看对方拍头',true)
 }else if(step==='approach'){
  const out=state.level===1?1.62:1.19;
  if(!slow()&&age>out)error(1,'第一步没出去','对方触球后先看飞行方向',true)
 }else if(step==='move'&&t>=hitAt)windowOn();
 else if(step==='swing'&&!slow()&&age>(state.level===1?.96:.68))error(2,'出拍晚了','脚下移动时先准备好拍面',true);
 else if(step==='return'&&!slow()&&age>(state.level===1?1.65:1.22))error(3,'只顾看球，没有回位','短随挥后立刻启动恢复',true);
 else if(step==='recover'&&age>.52)finish(true);
 else if(step==='demo')progressReplay(age);
 else if(step==='follow')tickFollow(age);
}
let demoOrigin='home',demoPart=-1,backup;
function demo(){
 demoOrigin=step;backup={zone,origin,hitSide,baseGoal};
 if(step==='home'){zone=zones[1];origin=base;baseGoal=floors[0];hitSide=state.left?'back':'fore'}
 setStep('demo');demoPart=-1;progressReplay(0)
}
function endDemo(){
 setStep(demoOrigin);
 if(demoOrigin==='home'){init();return}
 if(demoOrigin==='result'){const e=firstFault;cue(e?'先修「'+labels[e.i]+'」':'完整一拍',e?e.how:'再来一球，换个方向试。',primary('next',n===5?'回看本组':'下一球')+btn('replay','示范')+btn('retry','重练','R'),4);$('counter').textContent=pad(n+1)+' / 06 · 首次正确 '+grade.filter(Boolean).length;if(e)$('steps').children[e.i].className='miss'}
}
function progressReplay(age){
 const i=Math.floor(age/1.25);if(i>3){endDemo();return}
 if(i===demoPart)return;demoPart=i;
 const tips=['看对方触球，轻分腿启动。','第一步指向'+zone.name+'，先到合适距离。','本球练'+(hitSide==='fore'?'正手':'反手')+'，短随挥后还原。','本轮回到'+bases[floors.indexOf(baseGoal)]+'，举拍看对方。'];
 cue('0'+(i+1)+'　'+labels[i],(firstFault?.i===i?'这次先修：'+firstFault.how:tips[i]),btn('stopDemo','结束示范','空格'),i);$('mode').textContent='教练慢放';$('counter').textContent=demoOrigin==='home'?'示范线路':'本球标准线路';tone(400+i*100,.07,.023)
}
function positionButton(i,p,text,active=false,warning=false){
 let v=art.mat(p.x,p.y),unit=art.unit(),r=cl(unit*31,21,35),c=warning?'#ffad83':active?'#9bffe0':'#c0dfed';const C=art.ctx;
 C.save();C.globalAlpha=active?1:.82;C.beginPath();C.roundRect(v.x-r,v.y-18,2*r,36,10);C.fillStyle=warning?'#4b2923':active?'#143f39':'#0c2231cd';C.fill();C.strokeStyle=active?c:'#c8e4ee65';C.lineWidth=active?2:1;C.stroke();art.label(text,v.x,v.y,cl(12*unit,11,14),c);C.restore()
}
function pose(origin,zone,elapsed,ft){
 let q=blend(origin,zone,ease(elapsed));return {...q,dir:Math.sign(zone.x-origin.x),walk:elapsed>0&&elapsed<1,face:ft};
}
function draw(){
 const {W,H,small,portrait,half,near}=art.size(),age=t-stamp,u=art.unit(),side=state.left?-1:1;
 art.begin(time,reduce);let them={...coach,face:-1},me={...origin,face:side},bird=null,marker=null,guidePath=false;
 if(step==='home'||step==='end'){me={...base,face:side};them.x=.16;them.sw=0;const v=art.mat(0,.52);art.ring(base,Math.min(70,half*.31),'#97ffe09e',1.6);art.ring(base,Math.min(58,half*.23),'#97ffe053');}
 else if(step==='wind'){them.sw=cl((age-startWait+.35)/.7);const q=art.mat(them.x,them.y,.18);if(guid())art.label('看对方',q.x,q.y-(H*.026),12,'#ffdcad');}
 else if(step==='split'){them.sw=.5+cl(age/.3)*.5;const q=art.mat(them.x,them.y,.12);art.halo(q.x,q.y,60,'#ffe29b88');art.ring(origin,Math.min(63,half*.32),'#ffc485',2);bird=[coach,zone,cl(age*.45,0,.16)]}
 else if(step==='demo'){
  const v=(age%1.25)/1.25;if(demoPart===0){me.split=Math.sin(v*Math.PI);them.sw=v;bird=[coach,zone,v*.12]}
  else if(demoPart===1){me=pose(origin,zone,v,side);bird=[coach,zone,.12+v*.68];guidePath=true;marker=zone;}
  else if(demoPart===2){me={...zone,face:side,reach:1,sw:cl((v-.13)*1.45)};bird=v<.43?[coach,zone,.8+v*.46]:[zone,{x:zone.x*.45,y:-.4},(v-.43)*.85]}
  else{me=pose(zone,baseGoal,v,side);marker=baseGoal;guidePath=true}
 }else if(step==='approach'||step==='move'||step==='swing'){
  const mv=step==='approach'?0:cl((t-moveAt)/leg);me=pose(origin,zone,mv,side);me.split=cl(1-(t-splitAt)/.28);me.reach=mv*(zone.y>.7?.18:.8);
  const k=step==='approach'?cl(.14+age*.56,.14,.8):step==='move'?mix(acquired,.95,cl((t-moveAt)/(hitAt-moveAt))):.98;
  bird=[coach,zone,k];if(step==='approach'){guidePath=guid();marker=guid()?zone:null}
  if(step==='move'||step==='swing'){
    const r=cl(half*.21,38,72);
    art.ring(zone,r,step==='move'?'#ffd297':'#9bffce',2.5);art.ring(zone,r*(1+cl((hitAt-t)*1.5)),step==='move'?'#ffe9be':'#9bffce',1.3);
    gauge((t-moveAt)/(hitAt-moveAt+(slow()?1:state.level===1?.96:.68)),(hitAt-moveAt)/(hitAt-moveAt+(slow()?1:state.level===1?.96:.68)),1)
  }
 }else if(step==='return'||step==='recover'){
  me=step==='return'?{...zone,face:side}:pose(zone,baseGoal,cl((t-goAt)/.43),side);me.sw=cl((t-swAt)/.38);me.reach=cl(1-(t-swAt)/.45);
  if(t-swAt<1.08)bird=[zone,{x:zone.x*.35,y:defense},cl((t-swAt)/1.08)];
  if(step==='return'&&guid()){guidePath=true;marker=baseGoal}
 }else if(step==='result'){
  me={...baseFrom,face:side};art.ring(zone,cl(half*.16,20,42),'#fde1b691',1.5);
  if(old){art.ring(old,cl(half*.16,20,42),'#ff8e65',2.2)}
 }else if(step==='follow'){me={...base,face:side};if(drillIndex>=0&&drillIndex<6){const p=zones[drillSeq[drillIndex]],v=(age-5)%6;me=pose(base,p,v<2?v/2:v<3.5?1:1-cl((v-3.5)/1.9),side);me.sw=cl((v-2.35)/.65);marker=p;guidePath=true;}}
 if(guidePath&&marker){const a=step==='return'||step==='demo'&&demoPart===3?zone:origin,C=art.ctx;C.save();C.setLineDash([5,8]);art.line(...art.pos(a.x,a.y),...art.pos(marker.x,marker.y),'#ceffe598',2);C.restore();art.ring(marker,cl(half*.2,22,52),'#95ffe5',2)}
 if(step==='follow'&&drillIndex>=0&&drillIndex<6){const z=zones[drillSeq[drillIndex]],v=(age-5)%6;me.reach=cl((v-1.7)*2)*cl((3.7-v)*2);me.back=(z.x>0)===state.left}
 else if(['move','swing','return','recover','demo'].includes(step)){me.back=hitSide==='back';me.over=zone.y>.7}
 art.runner(them,true,t);art.net();art.runner(me,false,t);
 if(bird)art.bird(...bird,.092,'#ffdf98',reduce);
 if(step==='approach')zones.forEach((z,i)=>positionButton(i,z,z.name+(portrait?'':' '+z.key.toUpperCase()),guid()&&zone===z,old===z));
 if(step==='return')floors.forEach((p,i)=>positionButton(i,p,bases[i],guid()&&homeNow===i));
 if(!reduce&&time-flash<.24&&flash>.01){let q=art.mat(coach.x,coach.y,.14);art.halo(q.x,q.y,80,'#ffcb8450')}
}
const ask=(name,txt,sel='')=>'<button class="action '+sel+'" data-go="'+name+'">'+txt+'</button>';
function menu(which){
 muted=true;quiet();
 const links='<p class="muted">基于 BWF 移动循环简化：启动、接近、击球、恢复。此处的落点、时间和三档基位是游戏练习，不是唯一战术。键鼠或点按只能练判断与顺序，不能测出真实握拍、挥拍动作和场上能力。</p><p class="muted"><a href="../">天台对战</a>　·　<a href="https://www.badminton.org.au/wp-content/uploads/2022/11/1.-BWF-ST-Teachers-Manual_Inclusivity_ENGLISH.pdf" target="_blank" rel="noopener noreferrer">BWF 教师手册 ↗</a></p>';
 if(which==='courses'){
  $('title').textContent='选一个训练节奏';
  panel.innerHTML='<p>一次只练六球。目标不是抢着点，而是把移动和回位也做完。</p>'+plans.map((x,i)=>'<button class="option '+(state.level===i?'on':'')+'" data-go="m'+i+'"><b>'+pad(i+1)+'</b><span><strong>'+x.name+'</strong><small>'+x.brief+'</small></span><i>'+state.best[i]+'/6</i></button>').join('')+'<p class="muted">切换训练会重开本组。每球只计第一次尝试；后续重练不改首测。最佳纪录只按整组统计。</p><div class="row">'+ask('details','走位和挥拍要领')+ask('resume','继续当前训练','primary')+'</div>';
 }else if(which==='details'){
  $('title').textContent='先把这四件事连起来';
  panel.innerHTML='<h3>01　启动</h3><p>对方准备击球时保持轻松，触球前后做小幅分腿垫步。屏幕用一次「启动」代表这个时机，不是让你实战等球落地。</p><h3>02　到位</h3><p>先判断方向和深度。前场练小步接近、受控跨步，后场练转身和侧移；不要一边抬头一边盲退。屏幕点六区，键盘左/右是 Q/E、A/D、Z/C。</p><h3>03　挥拍</h3><p>前中场这组用身体两侧的正反手挡球。拍头在身前，握拍放松，触球时短暂收紧，随挥后还原。后场两角本组限定练正手过顶，先转身再击球；不是说反手不允许。可在设置改持拍手。</p><h3>04　回位</h3><p>练习规定短回优先覆盖前区，平回守中，深回准备后场；实战基位会随回球质量、对手的机会和下一拍变化。击球后及时还原，不要站在原地欣赏这一拍。</p><div class="row">'+ask('resume','回训练','primary')+ask('field','去空场跟练')+'</div>'+links;
 }else if(which==='field'){
  $('title').textContent='空场跟练 · 41 秒';
  panel.innerHTML='<p>先找一块平整、防滑、没有人和障碍物的空场。把设备立稳放在场外，双手空着练，<b>不要拿着手机挥拍。</b></p><p>准备 5 秒，再做 6 轮，每轮 6 秒。听到「左前 / 右前 / 左中 / 右中」先小幅分腿，再轻移一步；「挥」时在身前做小幅影子挥拍；「回」时回到原位举拍。初次不练后退、不跳、不追速度，随时停下。</p><p class="warn">'+(realOK()?'已找到本机中文语音。开练前先试听；听不清时只做原地示范。':'未启用本机中文语音。请原地看示范，或让伙伴念口令；不要边移动边看屏幕。')+'</p><div class="row">'+(realOK()?ask('tryVoice','试听口令'):'')+ask('run','开始示范','primary')+ask('resume','返回')+'</div><p class="muted">已自行确认 '+state.practice+' 组。不会打开摄像头或麦克风，不给身体动作自动打分。开始跟练后会退出当前游戏回合。</p>';
 }else if(which==='report'){
  $('title').textContent='本组回看';
  panel.innerHTML='<p>亮点是第一次顺序正确，错了也只保留最先出现的问题。</p>'+course.map((z,i)=>'<div class="option"><b>'+pad(i+1)+'</b><span>'+nms[z]+'</span><i>'+(grade[i]?'✓ 首次正确':'先修 '+labels[roundFault[i]])+'</i></div>').join('')+'<div class="row">'+ask('resume','返回','primary')+ask('field','带去空场')+'</div>';
 }else{
  $('title').textContent='暂停 · 训练设置';
  panel.innerHTML='<p>等对方击球 → 启动 → 点场地到位 → 选择正反手时机 → 选回位区。</p><p>键盘：空格开始或启动；Q/E 前场、A/D 中场、Z/C 后场；J 反手、K 正手；1/2/3 前中后回位。P 暂停。点按与按键都有效。</p><div class="row">'+ask('sound',state.sound?'音效 · 开':'音效 · 关')+ask('slow',state.slow?'节奏 · 放慢':'节奏 · 标准')+ask('left',state.left?'左手持拍':'右手持拍')+'</div><p class="muted">切换持拍手将从本组首球重新开始。'+(saved?'记录仅存当前浏览器。':'存储不可用，本次暂存。')+'</p><div class="row">'+ask('resume','继续','primary')+ask('reset','重开本组')+ask('details','看动作要领')+'</div>'+links;
 }
 if(!dialog.open)dialog.showModal();dialog.scrollTop=0;
}
const roundFault=[];
function fieldStart(){
 begin();quiet();live=true;drillIndex=-1;exerciseStage=-1;drillSeq=[];for(let i=0;i<6;i++){const choices=[0,1,2,3].filter(v=>v!==drillSeq[i-1]);drillSeq.push(choices[Math.floor(Math.random()*choices.length)])}
 setStep('follow');cue('设备放稳，准备','先空手，小幅度。方向 → 挥 → 回。',btn('doneField','结束跟练'),0);$('mode').textContent='空场 · 轻动作';$('counter').textContent='5 秒后开始';talk('设备放稳，原地准备')
}
function tickFollow(age){
 if(age<5)return;
 if(age>=41){quiet();live=false;setStep('fieldDone');cue('回想刚才的一步','有没有还没到位就挥拍？挥完有没有回位？',primary('confirm','我练完了','空格')+btn('reset','仅看示范'),4);$('mode').textContent='实练 · 自评';$('counter').textContent='06 / 06';return}
 const i=Math.floor((age-5)/6),r=(age-5)%6,j=r<2.2?0:r<3.7?1:2,idx=i*3+j;
 if(exerciseStage===idx)return;
 drillIndex=i;exerciseStage=idx;const name=nms[drillSeq[i]];
 const text=[name,'挥','回'][j];$('cue').textContent=text;$('counter').textContent=pad(i+1)+' / 06';
 $('instruction').textContent=['小幅分腿，再向这个方向迈一步','空手短挥，身体稳住','回到原位，重新准备'][j];if(realOK())talk(text);else tone([600,800,400][j],.14)
}
function act(a){
 if(dialog.open){
  if(a==='tryVoice'){talk('左前，挥，回');return}
  if(['sound','slow'].includes(a)){state[a]=!state[a];persist();menu('settings');return}
  if(a==='left'){state.left=!state.left;persist();init();menu('settings');return}
  if(a==='field'||a==='details'){menu(a);return}
  if(/^m[0-2]$/.test(a)){state.level=+a[1];persist();init();dialog.close();return}
  dialog.close();if(a==='reset'){init();return}if(a==='run'){fieldStart();return}return;
 }
 if(a==='start'&&step==='home'){begin();return}
 if(a==='again'&&step==='end'){if(grade.filter(Boolean).length>=5&&state.level<2)state.level++;persist();begin();return}
 if(a==='split')split();if(a==='fore'||a==='back')swing(a);if(/^b[0-2]$/.test(a))recover(+a[1]);if(a==='next')next();if(a==='retry')retry();if(a==='report')menu('report');if(a==='guide'||a==='replay')demo();if(a==='stopDemo')endDemo();if(a==='doneField'||(a==='reset'&&step==='fieldDone'))init();if(a==='confirm'&&step==='fieldDone'){state.practice++;persist();init();hint('本次已自评记录，不代表动作已达标。')}
}
function touch(x,y){
 if(dialog.open)return;
 let array=step==='approach'?zones:step==='return'?floors:null;
 if(!array)return;
 let best=1e9,index=0;
 array.forEach((z,i)=>{let v=art.mat(z.x,z.y),d=Math.hypot(v.x-x,v.y-y);if(d<best){best=d;index=i}});
 const {W,H}=art.size();if(best>cl(Math.min(W*.2,H*.118),32,90))return;
 if(step==='approach')go(index);else recover(index)
}
function key(e){
 if(e.altKey||e.ctrlKey||e.metaKey||dialog.open||e.repeat)return;
 const k=e.key.toLowerCase();
 if(![' ','p','escape','j','k','1','2','3','r',...keys].includes(k))return;
 if(k===' '&&e.target.matches('header button,header a'))return;
 e.preventDefault();
 if(k==='escape'||k==='p'){menu('settings');return}
 if(k===' '){const t={home:'start',wind:'split',split:'split',demo:'stopDemo',result:'next',end:'again',fieldDone:'confirm',follow:'doneField'}[step];if(t)act(t);return}
 if(keys.includes(k))go(keys.indexOf(k));if(k==='j'||k==='k')act(k==='j'?'back':'fore');if(k==='r')act('retry');if(['1','2','3'].includes(k))recover(+k-1)
}
$('settings').onclick=()=>menu('settings');$('routes').onclick=()=>menu('courses');$('real').onclick=()=>menu('field');
$('close').onclick=()=>dialog.close();
dialog.onclose=()=>{muted=false;if(!live)quiet();last=performance.now();if(document.activeElement?.matches('header button'))document.activeElement.blur()};
document.addEventListener('click',e=>{const b=e.target.closest('[data-go]');if(b)act(b.dataset.go)});
cv.addEventListener('pointerdown',e=>{if(e.button||!e.isPrimary)return;const r=cv.getBoundingClientRect();touch(e.clientX-r.left,e.clientY-r.top)});
document.addEventListener('keydown',key);
window.addEventListener('resize',()=>{art.resize();draw()});
document.addEventListener('visibilitychange',()=>{if(document.hidden&&step!=='home'&&!dialog.open)menu('settings')});
function render(ms){
 const dt=cl((ms-last)/1000,0,.09);last=ms;
 if(!dialog.open){
  time+=dt;t+=dt*((state.slow&&!['follow','demo'].includes(step))?.75:1);
  if(alertTo&&time>=alertTo){alertTo=0;$('notice').textContent=''}
  frameState();draw();
 }
 requestAnimationFrame(render)
}
art.resize();init();draw();requestAnimationFrame(render)
})();
