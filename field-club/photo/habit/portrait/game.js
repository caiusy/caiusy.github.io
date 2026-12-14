'use strict';
(() => {
const $=id=>document.getElementById(id), cv=$('view'), modal=$('modal'), art=window.PortraitArt;
const scenes=[
 {name:'窗边的她',kind:'窗边侧光',intent:'把窗光留在她的视线前方。',target:1,ev:0,min:125,start:[0,0,250],lens:'50 mm',tip:'让人物靠右，把左边的窗光留给她。',win:'眼神前有了留白，窗框也离开了头顶。',field:'腾龙 28–200 调到约 50 mm。请朋友侧对窗，自己横移小半步，让窗框离开头顶。'},
 {name:'风把光吹过来',kind:'逆光人像',intent:'拍一张看得清五官的逆光照。',target:-1,ev:1,min:125,start:[0,0,250],lens:'85 mm',tip:'让人物靠左，别让亮处从头顶冒出。',win:'保住了发丝的光，也看得见她的眼睛。',field:'腾龙 28–200 可试 85 mm。先按脸定明暗，再回看高光；反差太大就换角度或给脸补光。'},
 {name:'路口，向右',kind:'街头跟拍',intent:'留出前进方向，抓住轻快的一步。',target:-1,ev:0,min:500,start:[0,0,125],lens:'70 mm',timed:true,tip:'人物往右走，放到左侧，前面留出空间。',win:'步子展开，去向清楚，眼神也没丢。',field:'腾龙 28–200 试 70 mm。在安全空地请朋友自然走过，用连续 AF，先试 1/500 秒。'},
 {name:'街角那家店',kind:'环境人像',intent:'留住左边的花店，让她成为主角。',target:1,ev:0,min:125,start:[-1,-1,250],lens:'24 mm',tip:'让人物靠右，给左侧的花店留位置。',win:'人物很清楚，身后的花店也有了位置。',field:'16–25 试 24 mm。拉开与人的距离，保留店铺，别让脸靠近超广角画面边缘。'},
 {name:'并肩这一天',kind:'双人合照',intent:'她是主角，两人都要入镜、睁眼。',target:0,ev:0,min:250,start:[1,1,125],lens:'35 mm',tip:'让两人回到中间，检查两端的肩膀。',win:'你跟住了她，两人的表情也都在。',field:'腾龙 28–200 试 35 mm。请两人尽量站在同一距离，必要时收小光圈，拍后分别放大两双眼。'},
 {name:'霓虹下回眸',kind:'夜色抓拍',intent:'留住霓虹的颜色，拍她回头的瞬间。',target:-1,ev:-1,min:250,start:[0,0,125],lens:'50 mm',timed:true,tip:'让人物靠左，右侧留给灯光。',win:'霓虹没冲白，回眸的眼神也留了下来。',field:'腾龙 28–200 可试 50 mm。让朋友靠近柔和的光源，先保动作清楚；感光度太高就多找一点光。'}
];
const key='caius.photo.portrait.v1', speeds=[125,250,500], levels=['跟着练','看意图','独立拍'], skills=['人眼','背景','速度','明暗','时机'];
const valid=n=>Number.isSafeInteger(n)&&n>=0?Math.min(n,999999):0, clamp=(n,a,b)=>Math.min(b,Math.max(a,n));
const pad=n=>('0'+n).slice(-2), evText=n=>['−1','0','+1'][n+1];
function restore(){
 let raw={};
 try{raw=JSON.parse(localStorage.getItem(key)||'{}')||{}}catch{}
 return {idx:clamp(valid(raw.idx),0,5),real:[0,1].map(i=>Number.isInteger(raw.real?.[i])?clamp(raw.real[i],-1,5):-1),
  scenes:scenes.map((_,i)=>{
   const r=raw.scenes?.[i]||{}, f=r.first;
   return {first:typeof f?.ok==='boolean'?{ok:f.ok,hint:!!f.hint,error:f.ok?null:valid(f.error)}:null,
    attempts:valid(r.attempts),passed:Math.min(valid(r.attempts),valid(r.passed)),hinted:!!r.hinted,
    misses:skills.map((_,k)=>valid(r.misses?.[k])),streak:valid(r.streak),best:valid(r.best)};
  })};
}
const data=restore();
let idx=data.idx, scene=scenes[idx], st, meta, frozen=false, comparison=false, assisted=false, reduced=matchMedia('(prefers-reduced-motion:reduce)').matches;
let timer=0,lastTick=0, drag=null, focusId=0, otherPoint=null, paused=false, returnFocus=null, storageOK=true;
const record=()=>data.scenes[idx];
function persist(){
 try{localStorage.setItem(key,JSON.stringify(data))}catch{storageOK=false}
}
function toast(msg,ms=1900){
 clearTimeout(timer);$('status').textContent=msg;
 if(msg) timer=setTimeout(()=>$('status').textContent='',ms);
}
function begin(i,retry=false){
 idx=data.idx=i;scene=scenes[i];const rec=record();$('stage').dataset.scene=i;
 const [frame,ev,speed]=retry?[st.frame,st.ev,st.speed]:scene.start;
 st={scene:i,t:0,phase:Math.random(),frame,ev,speed,focus:'ready',shot:false,slow:speed<scene.min};
 otherPoint=null;focusId=0;frozen=false;comparison=false;assisted=rec.hinted;lastTick=0;
 $('app').classList.remove('saved');$('review').hidden=true;$('deck').hidden=false;$('keyboard').hidden=false;
 $('hint').hidden=false;$('compare').hidden=true;
 $('title').textContent=scene.name;$('category').textContent=scene.kind;
 $('number').textContent=pad(i+1)+' / 06';$('progress').innerHTML=data.scenes.map((r,j)=>'<i class="'+(i===j?'current':r.passed?'passed':'')+'"></i>').join('');
 $('lens').textContent=scene.lens;toast('');render();persist();
 if(retry) toast('参数已保留，重新点眼睛跟焦。',1600);
}
function issue(p=st,g=meta){
 if(p.focus!=='eye')return [0,p.focus==='other'?'对焦给了同伴':otherPoint?'焦点没落在眼睛上':'还没有对焦',idx===4?'点左侧女生的眼睛，确认绿框跟着她。':'点一下她的眼睛，确认绿框跟着人走。'];
 if(!g.headsClear||!g.edgesClear||p.frame!==scene.target)return [1,idx===4?'两人没有完整入镜':!g.headsClear?'头顶撞上了背景线':'留白放错了方向',scene.tip];
 if(p.speed<scene.min)return [2,'快门没跟上动作','把快门调到 1/'+scene.min+' 秒或更快，看眼睛还有没有拖影。'];
 if(p.ev!==scene.ev)return [3,p.ev<scene.ev?'脸上少了光':idx===5?'霓虹的颜色冲掉了':'亮部丢了层次',p.ev<scene.ev?'把明暗往「+」调，先看清眼窝里的细节。':'把明暗往「−」调，找回亮处的颜色。'];
 if(g.blink)return [4,idx===4?'有人眨眼了':'刚好眨眼了',idx===4?'等两人都睁眼，停稳再拍。':'别急着连按，等她重新睁眼。'];
 if(scene.timed&&(p.phase<.30||p.phase>.70))return [4,idx===2?'步子还没展开':'错过了回眸',idx===2?'看她走到一步中间，步幅最大时按下。':'等她转向你，目光停下来再拍。'];
 return null;
}
function guide(){
 const trouble=issue();
 if(trouble){
  if(trouble[0]===0)return idx===4?'先点左侧女生的眼睛，别跟到同伴。':'点一下她的眼睛，让绿框跟住她。';
  if(trouble[0]===4)return scene.timed?(idx===2?'等她迈开步子再拍。':'等她回头看你再拍。'):'等她睁眼再拍。';
  return trouble[2];
 }
 return idx===2?'就这一步，按快门。':idx===5?'目光停住了，按快门。':'眼睛亮起来了，按快门。';
}
function controls(){
 $('stage').dataset.frame=st.frame;
 const available=idx<2||assisted;
 $('level').textContent=assisted?'已用提示':levels[Math.floor(idx/2)];
 $('brief').textContent=available?guide():scene.intent;
 $('hint').classList.toggle('active',assisted);
 $('hint').setAttribute('aria-pressed',String(assisted));
 $('left').disabled=st.frame===-1;$('right').disabled=st.frame===1;
 $('minus').disabled=st.ev===-1;$('plus').disabled=st.ev===1;
 $('place').textContent=['靠左','居中','靠右'][st.frame+1];$('ev').textContent=evText(st.ev);
 $('speedVal').textContent='1/'+st.speed;
 $('speed').setAttribute('aria-label','快门 1/'+st.speed+' 秒，点按切换');
 $('notches').innerHTML=speeds.map(s=>'<b class="'+(s===st.speed?'on':'')+'"></b>').join('');
 $('af').textContent='AF-C · '+(st.focus==='eye'?'人眼':st.focus==='other'?'同伴':otherPoint?'背景':'点眼睛');
 $('af').classList.toggle('ok',st.focus==='eye');
}
function box(node,point,cls){
 node.className=cls;
 if(cls){node.style.left=point.x+'px';node.style.top=point.y+'px'}
}
function render(tick=false){
 if(frozen){
  const shown=comparison?{...st,frame:scene.target,ev:scene.ev,focus:'eye',speed:Math.max(st.speed,scene.min),slow:false,phase:.50}:st;
  art.draw(cv,shown);
  $('compare').textContent=comparison?'看原片':'看修正';
  $('compare').setAttribute('aria-pressed',String(comparison));
  $('af').classList.toggle('ok',comparison);
  $('af').textContent=(comparison?'修正示意':'原片')+' · 1/'+shown.speed+' · '+evText(shown.ev)+' EV';
  return;
 }
 meta=art.draw(cv,st);cv.dataset.phase=st.phase.toFixed(3);
 const tracked=st.focus==='eye';
 box($('reticle'),meta.eyes[tracked?focusId:0],tracked?'locked':(idx<2||assisted)&&!otherPoint?'on':'');
 box($('miss'),st.focus==='other'?meta.eyes[focusId]:otherPoint,otherPoint?'on':'');
 if(!tick)controls();
 else if(idx<2||assisted){
  const cue=guide();
  if(cue!==$('brief').textContent)$('brief').textContent=cue;
 }
}
function loop(now){
 if(!paused&&!frozen&&!document.hidden){
  const elapsed=lastTick?Math.min(110,now-lastTick):0;
  if(!lastTick||elapsed>=32){
   lastTick=now;
   const dt=elapsed/1000*(reduced?.56:1);
   st.t+=dt;st.phase=(st.phase+dt/(idx===2?4:4.8))%1;
   render(true);
  }
 }else lastTick=0;
 requestAnimationFrame(loop);
}
function shift(delta){
 st.frame=clamp(st.frame+delta,-1,1);
 if(st.focus!=='eye'){otherPoint=null;st.focus='ready'}
 toast('');render();
}
function adjust(delta){st.ev=clamp(st.ev+delta,-1,1);toast('');render()}
function speed(){st.speed=speeds[(speeds.indexOf(st.speed)+1)%speeds.length];st.slow=st.speed<scene.min;toast('');render()}
function lock(id){
 focusId=id;st.focus=id<2?'eye':'other';otherPoint=id<2?null:meta.eyes[id];
 toast(id<2?'':'跟到了同伴，试试左侧女生的眼睛。');
 render();
}
function focusAt(x,y){
 const picks=meta.eyes.map((p,id)=>({id,d:Math.hypot(p.x-x,p.y-y),r:Math.max(22,Math.min(44,p.r*1.8))})).sort((a,b)=>a.d-b.d);
 if(picks[0].d<=picks[0].r){lock(picks[0].id);return}
 st.focus='bg';otherPoint={x,y};toast('焦点落在别处，重新点眼睛。');
 render();
}
function hint(){
 if(assisted){toast(guide());return}
 assisted=record().hinted=true;persist();render();toast('本次按辅助练习记录。',1400);
}
function snap(){
 if(frozen||paused)return;
 frozen=true;comparison=false;st.shot=true;if(st.focus==='ready')st.focus='bg';
 const fail=issue(),ok=!fail, rec=record(), first=rec.first===null, prime=st.phase>=.44&&st.phase<=.56;
 if(first)rec.first={ok,hint:assisted,error:fail?.[0]??null};
 rec.attempts++;if(ok)rec.passed++;else rec.misses[fail[0]]++;
 rec.streak=ok&&!assisted?rec.streak+1:0;rec.best=Math.max(rec.best,rec.streak);
 rec.hinted=false;persist();toast('');
 $('app').classList.add('saved');$('deck').hidden=true;$('keyboard').hidden=true;$('review').hidden=false;
 $('hint').hidden=true;$('compare').hidden=false;
 $('take').textContent=scene.name+' · '+(first?'首拍':'复拍')+(assisted?' / 辅助':'');
 $('rating').className=ok?'good':'';
 $('rating').textContent=ok?(prime?'最佳瞬间':'入选'):'再试一次';
 $('outcome').textContent=ok?(prime?'这一刻，刚刚好':'这张留在胶卷里'):fail[1];
 $('advice').textContent=ok?scene.win:fail[2];
 $('again').textContent=ok?'再拍一张':'保留参数重拍';$('again').className=ok?'':'main';
 $('next').textContent=idx===5?'查看胶卷':ok?'下一幕 →':'先跳过';
 $('next').className=ok?'main':'';
 render();$('outcome').focus({preventScroll:true});
 if(!reduced&&$('flash').animate)$('flash').animate([{opacity:.55},{opacity:0}],{duration:175,easing:'ease-out'});
}
function retry(){begin(idx,true);cv.focus({preventScroll:true})}
function advance(){if(idx===5)return album();begin(idx+1);cv.focus({preventScroll:true})}
function toggle(){comparison=!comparison;render()}
function show(title,html){
 $('modalTitle').textContent=title;$('content').innerHTML=html;
 if(!modal.open){returnFocus=document.activeElement;paused=true;modal.showModal()}
 modal.scrollTop=0;$('close').focus({preventScroll:true});
}
function list(){
 const html=scenes.map((s,i)=>{
  const r=data.scenes[i];
  return '<button class="row '+(i===idx?'current ':'')+(r.passed?'done':'')+'" data-scene="'+i+'"><span>'+pad(i+1)+'</span><b>'+s.name+'</b><div class="flex"></div><small>'+(r.passed?'✓ 已入选':r.attempts?'待重拍':levels[Math.floor(i/2)])+'</small></button>';
 }).join('');
 show('换一幕','<p>前两幕跟着练，中间两幕只给意图，最后两幕独立抓拍。每幕都能直接进入。</p><div class="list">'+html+'</div><button class="secondary" data-report>打开胶卷与实拍</button>');
}
function album(){
 const seen=data.scenes.filter(r=>r.first), good=seen.filter(r=>r.first.ok&&!r.first.hint).length;
 const weakest=data.scenes.map((r,i)=>({i,score:r.misses.reduce((a,b)=>a+b,0)/Math.max(1,r.attempts)+(r.passed?0:2)+(r.attempts?0:-1)})).sort((a,b)=>b.score-a.score)[0].i;
 const count=skills.map((_,k)=>data.scenes.reduce((n,r)=>n+r.misses[k],0)), most=count.indexOf(Math.max(...count));
 const rows=scenes.map((s,i)=>{
  const r=data.scenes[i], first=r.first;
  return '<button data-scene="'+i+'" class="row '+(r.passed?'done':'')+'"><b>'+s.name+'</b><div class="flex"></div><small>'+(first?(first.hint?'辅助':'首拍')+(first.ok?'成功':'失手'):'尚未拍摄')+'</small><span>'+r.passed+' / '+r.attempts+'</span></button>';
 }).join('');
 show('我的胶卷','<div class="facts"><span><b>'+data.scenes.filter(r=>r.passed).length+'/6</b>已入选场景</span><span><b>'+good+'/'+seen.length+'</b>首拍未求助成功</span><span><b>'+data.scenes.reduce((n,r)=>n+r.attempts,0)+'</b>总快门数</span></div>'+
 '<h3>再练一幕</h3><p>'+(count[most]?'最常失手的是<em>「'+skills[most]+'」</em>，共 '+count[most]+' 次。':'每次按下快门，只先改一个动作。')+' 首拍单独保留，重拍不会改写。</p>'+
 '<button class="primary" data-scene="'+weakest+'">重新取景 · '+scenes[weakest].name+'</button><button class="secondary" data-field>拿起 α7C II，记录两组实拍</button>'+
 '<h3>拍摄记录 · 入选 / 总数</h3><div class="list">'+rows+'</div><p>'+(storageOK?'只保存在这个浏览器，不读取或上传相片。':'浏览器储存不可用，本次记录仅在当前页面保留。')+'</p>');
}
function field(){
 show(scene.name+' · 实拍','<h3>从这张开始</h3><p>'+scene.field+'</p><h3>先征得同意，再拍两组</h3><p>请朋友在同一处光线下先站定、再走近。各拍 5 张，放大检查目标眼睛，下面只记真正清楚的张数。</p><p>α7C II 可以从连续 AF、识别目标「人」和开启「AF 中的被摄体识别」开始。识别框不保证合焦，逆光、眨眼或头发遮挡时尤其要回看。</p>'+
 ['站定 · 清晰张数','走近 · 清晰张数'].map((label,i)=>'<div class="tally">'+label+'<div class="flex"></div><button data-real="'+i+'" data-delta="-1" aria-label="'+label+'减一">−</button><strong id="tally'+i+'"></strong><button data-real="'+i+'" data-delta="1" aria-label="'+label+'加一">+</button></div>').join('')+
 '<p id="practiceTip" aria-live="polite"></p><button class="secondary" data-report>回到胶卷</button>');
 updateField();
}
function updateField(){
 data.real.forEach((n,i)=>{
  $('tally'+i).textContent=(n<0?'—':n)+'/5';
  $('content').querySelector('[data-real="'+i+'"][data-delta="-1"]').disabled=n===-1;
  $('content').querySelector('[data-real="'+i+'"][data-delta="1"]').disabled=n===5;
 });
 const [a,b]=data.real;
 $('practiceTip').textContent=Math.min(a,b)<0?'「—」代表还没记录，从 0 开始输入。':b<a?'走近时更容易丢眼。下轮先看快门速度，再看跟焦有没有换人。':a<5?'先检查静止照片：焦点落在哪，眼前有没有头发遮挡？':'两组都看清了眼睛。换到光线复杂一点的地方，再做同一组。';
}
function help(){
 show('从眼睛开始','<p>点画面里的眼睛，把绿框交给你想拍的人。拖动画面或点左右箭头调整人物位置，让背景线离开头顶。</p><h3>看光，再等表情</h3><p>按明暗的 + / − 模拟曝光补偿。点快门数值，循环切换 1/125、1/250、1/500 秒。动作越快，越要留意拖影。</p><p>按「拍摄」冻结这一刻；点「看修正」对照，再点就能切回原片。求助和重拍不会覆盖首拍结果。</p>'+
 '<h3>键盘操作</h3><p>F 跟焦主角眼睛 · ← → 移位 · ↑ ↓ 明暗 · S 快门 · H 提示 · 空格拍摄。拍后 C 对比、R 重拍、N 继续。Esc 关闭。</p>'+
 '<h3>关于这台模拟相机</h3><p>画面按固定焦段示意，移位代表调整拍摄位置与取景。补偿、动作阈值和虚实只服务本幕意图，并非真实测光或唯一拍法。</p><button class="primary" data-field>试试真机练习</button>');
}
$('close').onclick=()=>modal.close();
modal.addEventListener('close',()=>{
 paused=false;lastTick=0;
 (returnFocus&&returnFocus.isConnected&&!returnFocus.closest('[hidden]')?returnFocus:cv).focus({preventScroll:true});
});
$('content').onclick=e=>{
 const btn=e.target.closest('button');
 if(!btn)return;
 if(btn.hasAttribute('data-scene')){returnFocus=cv;begin(+btn.dataset.scene);modal.close()}
 else if(btn.hasAttribute('data-field'))field();
 else if(btn.hasAttribute('data-report'))album();
 else if(btn.hasAttribute('data-real')){
  const i=+btn.dataset.real;
  data.real[i]=clamp(data.real[i]+Number(btn.dataset.delta),-1,5);persist();updateField();
 }
};
$('report').onclick=album;$('help').onclick=help;$('chapters').onclick=list;
$('again').onclick=retry;$('next').onclick=advance;$('compare').onclick=toggle;
const actions={left:()=>shift(-1),right:()=>shift(1),plus:()=>adjust(1),minus:()=>adjust(-1),speed,hint,capture:snap};
for(const [id,run]of Object.entries(actions))$(id).onclick=e=>{
 if(!paused&&!frozen){run();if(e.detail&&!frozen)cv.focus({preventScroll:true})}
};
cv.addEventListener('pointerdown',e=>{
 if(frozen||paused||!e.isPrimary||e.button!==0)return;
 drag={x:e.clientX,y:e.clientY,id:e.pointerId};cv.setPointerCapture(e.pointerId);
});
cv.addEventListener('pointercancel',()=>{drag=null});
cv.addEventListener('pointerup',e=>{
 if(!drag||drag.id!==e.pointerId||frozen||paused)return;
 const dx=e.clientX-drag.x,dy=e.clientY-drag.y;drag=null;
 if(Math.abs(dx)>=27&&Math.abs(dx)>Math.abs(dy))shift(Math.sign(dx));
 else if(Math.hypot(dx,dy)<23){const r=cv.getBoundingClientRect();focusAt(e.clientX-r.left,e.clientY-r.top)}
});
document.addEventListener('keydown',e=>{
 if(e.altKey||e.metaKey||e.ctrlKey||e.repeat||modal.open)return;
 if((e.code==='Space'||e.code==='Enter')&&e.target.closest('button,a'))return;
 const k=e.code;
 const run=frozen?({KeyC:toggle,KeyR:retry,KeyN:advance})[k]:
  ({ArrowLeft:actions.left,ArrowRight:actions.right,ArrowUp:actions.plus,ArrowDown:actions.minus,KeyS:speed,KeyF:()=>lock(0),KeyH:hint,Space:snap})[k];
 if(run){e.preventDefault();if(!frozen)cv.focus({preventScroll:true});run()}
});
if(!art||!art.draw){
 $('title').textContent='取景器未加载';$('brief').textContent='请刷新后重试。';
 $('deck').hidden=true;$('hint').hidden=true;return;
}
begin(idx);
new ResizeObserver(()=>render()).observe(cv);
requestAnimationFrame(loop);
})();
