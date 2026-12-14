'use strict';
(()=>{
const $=id=>document.getElementById(id),stage=$('stage'),cv=$('world'),art=landscape(cv),dialog=$('panel'),key='caius.photo.reflex.v1';
const stages=[
 ['日落有帆','船身清楚，帆尖和船尾都在画面里。','boat',0,0,0,0,[0,1],0,'先点红帆，确认绿框跟着它，再按快门。'],
 ['白鹭过湖','看清翅尖，不留拖影。','bird',2,1,0,0,[1,2],0,'飞鸟要先顾速度。试试 1/1000 或更快，再点白鹭跟焦。'],
 ['一舟一塔','整条帆船和远塔要同时入镜。','boat',0,2,1,0,[0],0,'退无可退就换广角。切到 20 mm 让两边都入画。'],
 ['留住晚霞','晚霞要有层次，别把亮部冲白。','boat',0,1,1,1,[0,1],0,'亮部有斜纹。把「明暗」减一档，再拍船。'],
 ['向前的风','白鹭向哪飞，哪边就多留点空。','bird',2,1,2,0,[1,2],1,'鸟向右飞就留右边；向左飞就留左边。在偏后半幅时抓拍。'],
 ['蓝调归航','暮色里拍近一点，保住船帆的颜色。','boat',1,0,1,-1,[1,2],0,'暗部没细节，试着加一档；用 50 或 100 mm 把红帆拉近。'],
 ['逆光的翅膀','保留晚霞，也要拍清飞羽。','bird',0,0,0,1,[1,2],0,'先决定飞鸟在画面里的大小，再用高速快门，压一点亮部，点鸟追焦。'],
 ['月下出发','让帆船走入夜色，交代岸边和去向。','boat',1,2,1,-1,[0],1,'广角留住环境，提亮一档。船向右行时，等它在左半幅；反之亦然。'],
 ['最后一束光','拍一张有去向的白鹭特写，保住羽毛与天空。','bird',2,0,0,1,[2],1,'用 100 mm 靠近，试高速快门，压住高光。点鸟跟焦，让飞行方向有空位。']
];
const drills=[
 ['先看边界','站在同一个位置，先 28 mm 再 16 mm 拍同一排物体。抬机时用眼扫过四角，留下一张边缘干净的。'],
 ['先看运动','不用等到有鸟，找一辆远处安全通过的自行车；分别用 1/250 和 1/1000 秒拍摄，回看哪张还能认清动作。'],
 ['先看亮部','拍有亮窗的静物，观察亮部警告或直方图，试减一档；保留两张解释哪种亮度更符合想法。'],
 ['最后看焦点','选运动主体，试 AF-C 和合适区域。按快门前确认焦点属于它，回看放大时检查细节与背景。'],
 ['给它留去向','站在安全位置，拍一个经过的行人或交通工具，分别留前方和后方空间，选一张更有行进感的。']
];
const stats=['边界','速度','光线','焦点','时机'],choices={lens:[20,50,100],time:[250,500,1000,2000],ev:[-1,0,1]},levels=['带提示','少提示','独立拍摄'];
const storage={stage:0,best:stages.map(()=>0),runs:stages.map(()=>0),chain:stages.map(()=>0),assisted:stages.map(()=>false),weak:stats.map(()=>0),field:drills.map(()=>false),sound:false,clear:0};
try{const d=JSON.parse(localStorage.getItem(key)||'null');if(d){
 for(const k of ['best','runs','weak','field','chain','assisted'])if(Array.isArray(d[k]))storage[k]=storage[k].map((v,i)=>(k==='field'||k==='assisted')?!!d[k][i]:Number.isSafeInteger(d[k][i])&&d[k][i]>=0?Math.min(d[k][i],k==='best'?3:99999):0);
 if(stages[d.stage]&&Number.isInteger(d.stage))storage.stage=d.stage;
 if(Number.isSafeInteger(d.clear)&&d.clear>=0)storage.clear=d.clear;
 storage.sound=!!d.sound;
}}catch{}
let idx=storage.stage,state,box,choice='',last=0,notesTimer=0,hinted=false,freeze=false,audio,retry=0,screenType='',cue='',hitId=0;
const pref=matchMedia('(prefers-reduced-motion:reduce)').matches;
const save=()=>{try{localStorage.setItem(key,JSON.stringify(storage))}catch{}};
const m=()=>stages[idx], phase=()=>Math.floor(idx/3), track=()=>state.tracked;
const pad=n=>String(n).padStart(2,'0');
const f=(k,n)=>k==='lens'?choices.lens[n]+' mm':k==='time'?'1/'+choices.time[n]:['−1.0','0.0','+1.0'][n]+' EV';
function tone(n,d=.1){
 if(!storage.sound)return;
 try{audio??=new(window.AudioContext||window.webkitAudioContext)();audio.resume().catch(()=>{});let a=audio.createOscillator(),g=audio.createGain(),t=audio.currentTime;
 a.type='sine';a.frequency.setValueAtTime(n,t);a.frequency.exponentialRampToValueAtTime(n*.74,t+d);g.gain.setValueAtTime(.055,t);g.gain.exponentialRampToValueAtTime(.0001,t+d);a.connect(g);g.connect(audio.destination);a.start(t);a.stop(t+d)}catch{}
}
function note(str,ms=2700){
 clearTimeout(notesTimer);$('note').textContent=str;notesTimer=setTimeout(()=>$('note').textContent='',ms)
}
function guidance(){
 const s=m(),need=s[2]==='bird'?'白鹭':'帆船';
 if(!s[7].includes(state.lens))return s[7][0]===0?'先换 20 mm，让环境也入画。':s[7][0]===2?'用 100 mm，让白鹭成为主角。':'先用 50 或 100 mm 拉近主体。';
 if(s[2]==='bird'&&state.time<2)return '动作太快，把快门调到 1/1000 秒或更快。';
 if(state.ev!==0)return state.ev>0?'注意亮部斜纹，把明暗往负方向调。':'暗部不够清楚，把明暗往正方向调。';
 if(!track())return '点一下'+need+'，看到绿框再拍。';
 if(s[8]&&!lead())return '在它前面留出空间，等它转向后再拍。';
 return '绿框已跟上，抓住这一刻，按下快门。'
}
function update(){
 const s=m();
 for(const k of Object.keys(choices)){
  const n=state[k==='ev'?'dial':k];$(k+'v').textContent=f(k,n);
  document.querySelector('[data-for="'+k+'"] .ticks').style.setProperty('--pos',(n/(choices[k].length-1)*95)+'%');
  document.querySelector('[data-key="'+k+'"]').setAttribute('aria-expanded',String(choice===k));
 }
 $('lensname').textContent=state.lens===0?'16–25 mm':'28–200 mm';
 $('focus').textContent=track()?'AF-C · 已锁定':'AF-C · 待对焦';
 $('focus').classList.toggle('lock',track());$('light').textContent=phase()===2?'S · AUTO ISO':state.ev===0?'亮度 ✓':state.ev>0?'⚠ 高光':'⚠ 偏暗';
 $('light').classList.toggle('warn',phase()!==2&&state.ev!==0);
 $('objective').textContent=s[0];$('directive').textContent=phase()===0?guidance():s[1];$('phase').textContent=levels[phase()];
 $('num').textContent=pad(idx+1)+' / 09';$('condition').textContent=['晚霞   ·   17:48','月出   ·   18:36','晨雾   ·   06:14'][s[3]];
 $('routeDots').innerHTML=stages.map((_,i)=>'<i class="'+(i===idx?'next':storage.best[i]?'done':'')+'"></i>').join('');
 $('sound').setAttribute('aria-pressed',storage.sound+'');$('wave').setAttribute('d',storage.sound?'M16 9Q20 12 16 15M18 6Q25 12 18 18':'m17 10 4 4m0-4-4 4');
 $('keys').textContent=matchMedia('(pointer:coarse)').matches?'点主体对焦  ·  点参数切档  ·  点击拍摄':'点主体对焦（F 辅助）  ·  1 / 2 / 3 切档  ·  空格拍摄';
 const rect=$('reticle');rect.classList.toggle('show',phase()===0||hinted||track());rect.classList.toggle('tracked',track());
 $('aflabel').textContent=track()?'AF-C':phase()===0||hinted?'点我对焦':'';
}
function position(){
 const r=$('reticle');r.style.left=box.x+'px';r.style.top=box.y+'px';r.style.width=Math.max(62,box.w*1.085)+'px';r.style.height=Math.max(50,box.h*1.13)+'px'
}
function draw(){box=art.render(state);position()}
function resize(){if(!state)return;art.configure(stage.clientWidth,stage.clientHeight,m()[3]);draw()}
function reset(i,keep=false){
 if(!stages[i])return;
 if(dialog.open)dialog.close();freeze=false;idx=i;const s=m();choice='';$('choices').hidden=true;note('');hinted=storage.assisted[idx];
 const prior=keep?state:null;
 state={type:s[2],t:0,lens:prior?.lens??s[4],time:prior?.time??s[5],speed:0,bias:s[6],ev:0,dial:prior?.dial??1,tracked:false,dir:(storage.runs[i]+idx)%2===0?1:-1,x:.433};
 state.bias=s[6];state.ev=state.bias+choices.ev[state.dial];
 if(state.dir===-1)state.x=.567;storage.stage=idx;save();update();resize();last=performance.now();
}
function choose(k,n){
 if(k==='ev'){state.dial=n;state.ev=state.bias+choices.ev[n]}else state[k]=n;
 if(k==='lens')state.tracked=false;
 choice='';$('choices').hidden=true;note('');update();draw();tone(460,.05)
}
function options(k){
 if(choice===k){choice='';$('choices').hidden=true;update();return}
 choice=k;note('');const curr=state[k==='ev'?'dial':k];
 $('choices').innerHTML=choices[k].map((_,i)=>'<button data-pick="'+i+'" aria-pressed="'+(curr===i)+'">'+f(k,i)+'</button>').join('');
 $('choices').hidden=false;update()
}
function lock(ok,x,y){
 const prior=track();state.tracked=ok;choice='';$('choices').hidden=true;
 if(ok){tone(880);note('');}
 else{
 const r=$('hit');r.style.left=x+'px';r.style.top=y+'px';r.classList.remove('on');void r.offsetWidth;r.classList.add('on');
 note('对到了背景。点'+(m()[2]==='bird'?'白鹭':'红帆')+'让绿框跟住主体。');tone(220)
 }
 update()
}
function lead(){return state.dir>0?state.x<=.49:state.x>=.51}
function results(){
 const s=m();const visible=box.x-box.w*.5>=cv.clientWidth*.025&&box.x+box.w*.5<=cv.clientWidth*.975;
 const ok=[s[7].includes(state.lens)&&visible,s[2]!=='bird'||state.time>=2,state.ev===0,track(),(!s[8]||lead())&&visible];
 const why=[
  !visible?'画面边缘切到了主体。等它走入画面，或把焦段调短。':s[7][0]===0?'船或塔没入画。把镜头切到 20 mm，再扫一遍四边。':s[7][0]===2?'白鹭太小。换到 100 mm 让飞羽成为主角。':'主体太小。试 50 或 100 mm，先把它和远景分开。',
  '翅膀留下了拖影。对焦和快门是两件事；这次试 1/1000 秒或更快。',
  state.ev>0?'天空亮部丢了层次。看斜纹，把明暗往负方向拨一档。':'暮色里的细节太暗，把明暗往正方向拨一档。',
  '焦点留在景色上了。直接点船或白鹭，确认绿框跟住再拍。',
  '主体正撞向画边。让它前面有更大的空白：向右时放左边，向左时放右边。'
 ];
 return {ok,why,miss:ok.findIndex(x=>!x),pass:ok.every(Boolean)}
}
function modal(type,title,tag,html){
 screenType=type;freeze=true;choice='';$('choices').hidden=true;update();$('title').textContent=title;$('tag').textContent=tag;$('inside').innerHTML=html;
 if(!dialog.open)dialog.showModal();dialog.scrollTop=0
}
function snap(){
 if(dialog.open||freeze)return;
 if(choice){choice='';$('choices').hidden=true;update();}
 const s=m(),r=results();
 state.speed=state.time>=2?1:0;
 art.render(state,true);
 const still=cv.toDataURL('image/jpeg',.88);freeze=true;
 $('flash').classList.remove('on');void $('flash').offsetWidth;$('flash').classList.add('on');tone(500,.051);setTimeout(()=>tone(170,.042),81);
 const first=storage.runs[idx]===0, clean=r.pass&&!hinted;
 storage.chain[idx]=clean?storage.chain[idx]+1:0;
 const stars=r.pass?1+Number(!hinted)+Number(clean&&(first||storage.chain[idx]>=2)):0;
 storage.assisted[idx]=false;
 storage.runs[idx]++;storage.best[idx]=Math.max(storage.best[idx],stars);
 if(!r.pass){storage.weak[r.miss]++;retry++}else storage.clear++;
 save();
 const title=r.pass?'定格成功':'再看一下'+stats[r.miss];
 const badge=r.pass?'★'.repeat(stars)+'☆'.repeat(3-stars)+'  ·  '+(first&&clean?'首次独立拍成':storage.chain[idx]>=2?'连续独立拍成':hinted?'辅助练习':'独立拍成')+'  /  '+pad(idx+1)+' · '+s[0]:'REVIEW  /  '+pad(idx+1)+' · '+s[0];
 const phrase=r.pass?['点对主体，跟住，再拍。真正的相机上，要学会在半按时确认焦点。','追焦告诉相机该对准谁，快门决定翅膀清不清楚。','先把四边交代清楚，再决定画面要多满。','明暗不一定非要归零；关键是保住你想要的细节。','方向会变，先看它正往哪儿去，再给前方留白。','光线越暗，越要先判断哪些细节值得保住。','你同时检查了运动和天空。下次试拍一张，放大验证。','环境和去向都留住了。广角别忘了再看画面四角。','这次没有分步提示。下次拿起相机，先默念：边、动、光、焦、拍。'][idx]:r.why[r.miss];
 const summary=r.ok.map((ok,i)=>'<i class="'+(ok?'passed':'')+'">'+(ok?'✓ ':'△ ')+stats[i]+'</i>').join('');
 const actions='<button class="btn" data-action="again">再拍一次</button>'+(r.pass?'<button class="btn primary" data-action="'+(idx===8?'archive':'next')+'">'+(idx===8?'查看实拍任务':'下一幅 →')+'</button>':'<button class="btn primary" data-action="retry">保留参数重试</button>');
 modal('result',title,badge,'<div class="shot"><img alt="本次模拟拍摄" src="'+still+'"></div><div class="scores">'+summary+'</div><p class="dim">'+f('lens',state.lens)+'　·　'+f('time',state.time)+' s　·　'+f('ev',state.dial)+'</p><p>'+phrase+'</p><div class="actions">'+actions+'</div>');
}
function route(){
 const items=stages.map(([name],i)=>'<button class="'+(i===idx?'current':'')+'" data-stage="'+i+'"><small>'+pad(i+1)+' / '+levels[Math.floor(i/3)]+'</small><strong>'+name+'</strong><span class="star">'+(storage.best[i]?'★'.repeat(storage.best[i])+'☆'.repeat(3-storage.best[i]):'未完成')+'</span></button>').join('');
 modal('route','九次快门','训练路线  /  '+storage.best.filter(Boolean).length+' 次完成','<div class="list">'+items+'</div><p>前三幅跟着提示做；中间三幅只保留拍摄意图；最后三幅自行判断。任意一幅都能重练。</p><div class="actions"><a class="btn" href="../../">相机全景图 ↗</a><button class="btn primary" data-action="archive">实拍任务</button></div>')
}
function archive(){
 const weak=storage.weak.indexOf(Math.max(...storage.weak)), focus=storage.weak[weak]?stats[weak]:'观察与对焦';
 const list=drills.map(([n,v],i)=>'<button data-field="'+i+'" aria-pressed="'+storage.field[i]+'"><strong>'+(storage.field[i]?'✓ ':'○ ')+n+'</strong><span>'+v+'</span></button>').join('');
 modal('archive','离开屏幕，再做一次','实拍自评  /  '+storage.field.filter(Boolean).length+' / 5','<p>游戏已完成 '+storage.best.filter(Boolean).length+' / 9 幅，累计成功 '+storage.clear+' 次。'+(storage.weak[weak]?'目前最常首先遗漏的是「'+focus+'」，可以优先重练。':'')+'</p><div class="archive">'+list+'</div><p class="dim">实拍后点选对应一项即可，和模拟成绩分开。不会调用相机或上传底片。</p><div class="actions"><button data-action="route" class="btn">选一幅</button><button class="btn primary" data-action="practice">再练薄弱项</button></div>')
}
function help(){
 modal('help','把五眼变成本能','α7C II  /  16–25 + 28–200','<div class="truth">扫一眼边界，看动作快慢，查亮部，锁定主体，等对的时机。</div><div class="shortcut"><b>边界</b><span>20 mm 看环境；50、100 mm 看主体。换焦段后重新确认焦点。</span></div><div class="shortcut"><b>速度 / 光线</b><span>点快门档和明暗档，再点数值。飞鸟先试高速；天空斜纹是模拟高光警告。</span></div><div class="shortcut"><b>对焦 / 拍摄</b><span>点画中的船或鸟，绿框表示已跟住。看好前方留白再按圆形拍摄键。</span></div><p class="dim">键盘：1 / 2 / 3 循环调整焦段、快门、明暗，F 辅助跟焦，空格拍摄。拍成得一星，不点提示、不用 F 辅助再加一星。首次独立拍成或连续两次独立拍成，得三星。末三幅不再显示亮暗文字提示，请看实际画面。</p><p class="dim">这是取景与判断练习，非实机标定。画幅、曝光、对焦与拖影为示意，不模拟自动测光、景深、噪声或 ISO 极限。实拍要按场景观察回放。</p><div class="actions"><a class="btn" href="../../">相机全景图 ↗</a><button class="btn primary" data-action="close">回到取景器</button></div>')
}
function tick(t){
 requestAnimationFrame(tick);
 if(freeze||dialog.open||document.hidden||!state){last=t;return}
 if(t-last<1000/(pref?16:30))return;
 const dt=Math.min(.115,(t-last)/1000);last=t;
 state.t+=dt;
 let speed=(state.type==='boat'?.041:.069)*(pref?.68:1);
 state.x+=dt*speed*state.dir;if(state.x>=.718){state.x=.718;state.dir=-1}else if(state.x<=.282){state.x=.282;state.dir=1}
 draw()
}
cv.addEventListener('pointerdown',e=>{
 if(freeze||!box)return;
 const r=cv.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;
 lock(Math.abs(x-box.x)<=Math.max(34,box.w*.55)&&Math.abs(y-box.y)<=Math.max(32,box.h*.62),x,y);
});
$('nudge').onclick=()=>{hinted=true;storage.assisted[idx]=true;save();choice='';$('choices').hidden=true;note(guidance(),5000);update()};
$('snap').onclick=snap;$('roll').onclick=archive;$('help').onclick=help;$('route').onclick=route;
$('sound').onclick=()=>{storage.sound=!storage.sound;save();update();tone(600);note(storage.sound?'音效已开启':'音效已关闭')};
$('close').onclick=()=>dialog.close();
dialog.addEventListener('close',()=>{const res=screenType==='result';freeze=false;screenType='';last=performance.now();if(res){hinted=false;state.tracked=false}draw();update()});
dialog.addEventListener('click',e=>{
 const b=e.target.closest('button');if(!b)return;const d=b.dataset;
 if(d.stage!==undefined){retry=0;reset(+d.stage);return}
 if(d.field!==undefined){const i=+d.field;storage.field[i]=!storage.field[i];save();archive();$('inside').querySelector('[data-field="'+i+'"]').focus({preventScroll:true});return}
 switch(d.action){
 case 'next':retry=0;reset((idx+1)%9);break;
 case 'again':reset(idx);break;
 case 'retry':reset(idx,true);break;
 case 'archive':archive();break;
 case 'route':route();break;
 case 'practice':retry=0;reset([2,1,3,0,4][storage.weak.indexOf(Math.max(...storage.weak))]);break;
 case 'close':dialog.close();break;
 }
});
$('choices').onclick=e=>{let b=e.target.closest('button');if(b&&choice)choose(choice,+b.dataset.pick)};
document.querySelectorAll('[data-key]').forEach(b=>b.onclick=()=>options(b.dataset.key));
window.addEventListener('keydown',e=>{
 if(e.repeat||dialog.open||e.altKey||e.ctrlKey||e.metaKey)return;
 if(e.code==='Escape'&&choice){choice='';$('choices').hidden=true;update();return}
 if(e.code==='Space'){e.preventDefault();snap();return}
 if(e.code==='KeyF'){hinted=true;storage.assisted[idx]=true;save();lock(true);return}
 if(/^[123]$/.test(e.key)){const k=['lens','time','ev'][+e.key-1];choose(k,(state[k==='ev'?'dial':k]+1)%choices[k].length)}
});
let timer;window.addEventListener('resize',()=>{clearTimeout(timer);timer=setTimeout(resize,125)});
reset(idx);requestAnimationFrame(tick)
})();
