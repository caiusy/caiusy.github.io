(() => {
'use strict';
const $ = id => document.getElementById(id);
const key='caius.rally.v1', N=8, zero=()=>Array(N).fill(0);
const bases=[
 ['偏前','对手在网前低点击球，前几次多放短。','稍向前照顾短球，别贴死球网，还得留出转身接挑球的空间。'],
 ['均衡','对手已站稳，长短球都能打，暂无明显偏好。','先兼顾前后场，等对手出手再调整。回位点会随球路改变。'],
 ['偏后','对手习惯回深球，这次引拍也像要打长。','按这条线索略顾后场，不要一路退到底线，也要防短球。']
];
const shotInfo={
 '高远球':'从后场越过头顶，飞向后场。','挑球':'在网前向上挑，越过你飞向后场。','吊球':'从后场轻落，过网不久就下坠。','放网':'球擦着网带上方飞过，很快下坠。','平抽':'球贴着较平的线路，正向中场飞来。','挡网':'对方卸力，球刚过网就往下落。'
};
// Grid indices always follow screen order, top-left to bottom-right within each half.
const R=(a,b,shot,to,move,goal,why,base)=>({a,b,shot,to,move,goal,why,base});
const levels=[
 ['长短判断','判断落点','热身时和球友轮流打长球、短球。出拍前先说出对面哪一块空着。','我有没有先看对面站位，再选长短？',[
  R(2,9,'高远球',[7,8,9],'吊球','你有时间到位。对手还在底线，试着让他往前跑。','吊到前场可以把对手从后场引出来。左、中、右都符合这次的长短目标。',0),
  R(7,1,'放网',[1,2,3],'挑球','对手守在网前，球已经低于网带。给自己多争取一点回位时间。','向上挑高、送深，有机会越过对手，也能给自己留出调整时间。',1)
 ]],
 ['直线走廊','判断落点','只用半边场地和球友慢慢对拉，试着让球沿同一侧飞，不追求压线。','球离开球拍后，是走直线还是飘到了中路？',[
  R(1,7,'高远球',[1],'高远球','你在左后场，练一拍不换边的长球。','直线高远球从这一侧后场送到对面同侧后场，不需要瞄准边线。',2),
  R(3,3,'吊球',[9],'放网','你提前赶到右侧网前。试着把球沿原来的边路轻送回去。','同侧前场是这次直线放网的目标。换成斜线也能调人，但不属于这个练习。',0)
 ]],
 ['网前脱困','控制长短','请球友轻轻送到网前，轮流尝试放短和挑深。只选能从容接到的球。','球已经落低时，我有没有给过网留余量？',[
  R(9,1,'放网',[1],'挑球','球已经很低，对手守在右前方。选一个离他最远的后场角。','左后角既越过网前的对手，又让他横向移动。打不到角落时，实战可先求稳。',1),
  R(8,3,'放网',[7,9],'放网','球还在网带附近，对手守住网前中路。保持短球，避开中间。','前场两侧都能避开对手当前位置。选直线还是斜线，还要看击球点和把握。',0)
 ]],
 ['后场调动','控制长短','和球友约定先打高远球。对方留在后场时，尝试改打一拍短球。','换成短球后，对手是否真的往前移动了？',[
  R(1,9,'高远球',[9],'吊球','对手还在左后角。你已在右侧站稳，试着用直线短球拉开距离。','右前场与对手所在的左后角形成对角，同时你可以沿自己的右侧直线吊球。',0),
  R(7,7,'挑球',[1,2,3],'高远球','你赶到后场时有些被动。用更高的弧线给自己争取时间。','回一拍够高够深的球，可以把节奏放慢。此时先求深度，不必追边。',2)
 ]],
 ['换边空当','寻找空间','和球友用舒服的节奏对打。看到对方明显偏向一侧时，再试着变一次方向。','这次换边是我看到了空当，还是提前猜好了？',[
  R(4,4,'平抽',[6],'平抽','对手靠左，来球高度适合平抽。保持在中场，打向另一边。','变线到右侧中场，可以把球送离对手当前站位。斜线也可能被提前拦截。',1),
  R(6,6,'平抽',[4],'平抽','对手压在右侧。你想保持平快节奏，又要让他横移到另一边。','中场左侧能让对手横向移动。若击球点过低，实战可改成向上过渡。',1)
 ]],
 ['节奏开关','寻找空间','和球友慢速平抽几拍。来球舒服时，试一拍轻挡，看看对手是否改变了站位。','我能根据来球高度和自己是否站稳来决定快慢吗？',[
  R(5,4,'平抽',[7],'挡网','连续平抽后改成轻挡。沿左侧原路把对手带向网前。','轻挡到同侧前场，让连续横向的对抽变成向前移动。',0),
  R(6,2,'挡网',[1,2,3],'挑球','你在中路低点击球，对手正往前压。怎样用时间换空间？','用高而深的挑球争取回位时间。若挑得短，反而容易让对方在中场进攻。',2)
 ]],
 ['回位不是回中','组织回合','打完一拍后，留意对方击球时你在哪里。把最常漏掉的方向告诉球友。','下一拍我更担心哪里？上一次站位合适吗？',[
  R(3,7,'高远球',[7],'吊球','你在左后场，对手留在右后方。吊向离他最远的前场角。','左前角与右后角相距最远。这是假设你能稳定控制直线吊球的选择。',2),
  R(1,3,'吊球',[7,9],'放网','你提前到网前。保持短球，把对手引向网前任意一侧。','前场两角都符合调动目标。接下来别只盯自己的落点，看看对方如何接球。',1)
 ]],
 ['决胜两拍','组织回合','和球友打一段不计分的自由回合。结束后各说一拍自己主动创造的空当。','我能把来球、落点和下一拍准备连成一句话吗？',[
  R(9,7,'挑球',[1],'高远球','对手站在右前角。你到位充分，要把他调到最远的后场角。','左后角和右前角相距最远。选择长球前，先确认你有把握打深。',1),
  R(1,9,'高远球',[9],'吊球','上一拍把对手压在左后角。现在让他沿对角线向前跑。','右前场让对手经历从左后到右前的变化。调动不等于得分，还要准备下一拍。',0)
 ]]
].map(([name,branch,task,check,rounds])=>({name,branch,task,check,rounds}));
const pad=n=>String(n).padStart(2,'0'), stars=n=>'★'.repeat(n)+'☆'.repeat(3-n), safe=(v,n)=>Number.isInteger(v)&&v>=0&&v<=n?v:0;
const dir=(n,opp=false)=>['左','中','右'][(n-1)%3]+(opp?['后场','中场','前场']:['前场','中场','后场'])[Math.floor((n-1)/3)];
const loc=(n,opp)=>dir(n,opp).replace('中中场','中场正中').replace('中前场','前场中路').replace('中后场','后场中路');
let data;
try{data=JSON.parse(localStorage.getItem(key))||{}}catch{data={}}
const arr=(a,max)=>zero().map((_,i)=>safe(a?.[i],max));
const s={stars:arr(data.stars,3),quests:arr(data.quests,2),misses:arr(data.misses,9999),
 l:safe(data.l,7),r:safe(data.r,1),phase:safe(data.phase,3),best:safe(data.best,2),
 clean:data.clean!==false,expert:!!data.expert,sound:!!data.sound,
 hints:!!data.hints,reverse:!!data.reverse,chosen:safe(data.chosen,9)};
function save(){try{localStorage.setItem(key,JSON.stringify(s))}catch{$('saveError').hidden=false}}
const mirror=n=>n+2-2*((n-1)%3);
function getRound(){
 const t=levels[s.l].rounds[s.r];
 if(!s.reverse)return t;
 const swap=str=>str.replace(/[左右]/g,c=>c==='左'?'右':'左');
 return {...t,a:mirror(t.a),b:mirror(t.b),to:t.to.map(mirror),goal:swap(t.goal),why:swap(t.why)};
}
const correct=()=>{let r=getRound();return [[r.b],r.to,[r.base+1],[]][s.phase]};
let audio;
function beep(notes){
 if(!s.sound)return;
 try{audio??=new (window.AudioContext||window.webkitAudioContext)();audio.resume().catch(()=>{});
 notes.forEach((f,i)=>{const o=audio.createOscillator(),g=audio.createGain(),t=audio.currentTime+i*.085;o.type='sine';o.frequency.value=f;o.connect(g);g.connect(audio.destination);g.gain.setValueAtTime(.0001,t);g.gain.exponentialRampToValueAtTime(.085,t+.012);g.gain.exponentialRampToValueAtTime(.0001,t+.15);o.start(t);o.stop(t+.16)})}catch{}
}
function start(l,replay=false){
 Object.assign(s,{l,r:0,phase:0,best:0,clean:true,hints:false,chosen:0,reverse:replay?!s.reverse:false});
 save();render();window.scrollTo({top:0});
}
function next(){
 if(s.phase!==3)return;
 if(s.r===0){Object.assign(s,{r:1,phase:0,clean:true,hints:false,chosen:0});save();render()}
 else if(s.l===7)openRoute();
 else start(s.l+1);
}
const xy=(n,opp=false)=>[150+110*((n-1)%3),(opp?80:344)+88*Math.floor((n-1)/3)];
const player=(xy,color)=>'<use href="#player" color="'+color+'" x="'+(xy[0]-49)+'" y="'+(xy[1]-44)+'" width="98" height="98"/>';
const path=(a,b,color,opacity=1,dots=true)=>'<path d="M'+a.join(' ')+' L'+b.join(' ')+'" stroke="'+color+'" stroke-width="3.8" '+(dots?'stroke-dasharray="8 7"':'')+' opacity="'+opacity+'" fill="none" stroke-linecap="round"/><circle cx="'+b[0]+'" cy="'+b[1]+'" r="8" fill="'+color+'" opacity="'+opacity+'"/>';
function draw(){
 const r=getRound(),from=xy(r.a,true),here=xy(r.b),dest=xy(r.to.includes(s.chosen)?s.chosen:r.to[0],true),base=[260,432+(r.base-1)*43];
 const phase=s.phase;
 let a=phase>=2?here:from, b=phase>=2?dest:here;
 const portion=phase?1:(s.expert?.53:.92);
 const end=b.map((v,i)=>a[i]+(v-a[i])*portion);
 let trail=path(from,phase?here:end,'#ddff77',phase>=2?.34:1);
 if(phase>=2)trail+=path(here,dest,'#ddff77',1,false);
 if(phase===3)trail+=path(here,base,'#87eaff');
 $('paths').innerHTML=trail;
 $('shade').setAttribute('transform',phase===1?'translate(0 264)':'translate(0 0)');
 const me=phase===0?[260,432]:phase===3?base:here;
 $('players').innerHTML=player(phase>1?dest:from,'#ff8371')+player(me,'#80eaff');
 const angle=Math.atan2(b[1]-a[1],b[0]-a[0])*180/Math.PI-90;
 const motion=matchMedia('(prefers-reduced-motion: reduce)').matches||phase===3?'':'<animateTransform attributeName="transform" type="translate" from="'+a.join(' ')+'" to="'+end.join(' ')+'" dur=".58s" fill="freeze"/>';
 $('bird').innerHTML='<g transform="translate('+end.join(' ')+')">'+motion+'<g transform="rotate('+angle+') translate(0 -15)"><circle r="12" fill="#dfff6c" filter="url(#glow)"/><use href="#shuttle" x="-18" y="-18" width="36" height="36" color="#faffbf"/></g></g>';
 const cells=$('cells');
 cells.className=phase===1?'op':phase===2?'base':'';
 let html='';
 if(phase<3)for(let i=1;i<=(phase===2?3:9);i++){
  const label=phase===2?bases[i-1][0]:loc(i,phase===1);
  const overlap=phase===0?i===5:phase===1?i===r.a:3*i-1===r.b;
  html+='<button data-cell="'+i+'" class="'+(overlap?'overlap ':'')+(s.hints&&correct().includes(i)?'hint':'')+'" aria-label="'+i+' '+label+'" title="'+label+'"><b>'+i+(phase===2?' '+label:'')+'</b></button>';
 }
 cells.innerHTML=html;
 $('where').textContent=['点我方半场','点对方半场','选回位倾向','回合完成'][phase];
}
function reply(label,body,cls=''){
 $('reply').className='notes '+cls;
 $('reply').innerHTML='<strong>'+label+'</strong>'+body;
}
function pick(i){
 const r=getRound();if(s.phase>=3||i<1||i>(s.phase===2?3:9))return;
 if(!correct().includes(i)){
  s.clean=false;s.misses[s.l]=Math.min(9999,s.misses[s.l]+1);save();beep([220,160]);
  const tag=s.phase===2?bases[i-1][0]:loc(i,s.phase===1);
  const why=s.phase===0?((i-1)%3===(r.b-1)%3?'方向对了。再看球的长短：'+shotInfo[r.shot]:'再看黄线向哪侧延伸。方向以你面对球网时的视角为准。')
  :s.phase===1?r.why:'回位要看对方可能的回球。'+bases[r.base][2];
  reply(tag+' · 再试一次',why,'error');$('cells').querySelector('[data-cell="'+i+'"]').classList.add('miss');return;
 }
 if(s.phase===1)s.chosen=i;
 s.phase++;s.hints=false;
 if(s.phase===3){if(s.clean)s.best++;if(s.r===1)s.stars[s.l]=Math.max(s.stars[s.l],1+s.best)}
 beep(s.phase===3?[523,659,784]:[520,720]);save();render();
}
function hint(){
 if(s.phase>=3)return;
 s.clean=false;s.hints=true;save();draw();
 const locs=correct().map(i=>s.phase===2?bases[i-1][0]:loc(i,s.phase===1)).join('、');
 reply('试试亮起的区域',locs+'。'+[shotInfo[getRound().shot],getRound().why,bases[getRound().base][2]][s.phase]);
}
function render(){
 const r=getRound(),l=levels[s.l],p=s.phase;
 $('chapter').textContent=pad(s.l+1)+' / 08 · '+l.branch;
 $('title').textContent=l.name;
 $('stars').textContent=stars(s.stars[s.l]);$('stars').setAttribute('aria-label','本关最高 '+s.stars[s.l]+' 星');
 $('round').textContent='回合 '+(s.r+1)+' / 2';
 $('phases').innerHTML=['读来球','选落点','找回位'].map((t,i)=>'<span class="'+(i===p?'now':i<p?'yes':'')+'">'+(i<p?'✓':pad(i+1))+' '+t+'</span>').join('');
 $('mode').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.mode===+s.expert)));
 $('sound').innerHTML='<svg class="icon"><use href="#'+(s.sound?'volume':'mute')+'"/></svg>';
 $('sound').setAttribute('aria-label',s.sound?'关闭音效':'打开音效');
 $('shot').textContent=['来球 · '+r.shot,'目标 · '+r.move,'预判 · 下一拍',s.r?'本关结算':'回合结束'][p];
 $('ask').textContent=['球会落在哪里？','你打向哪里？','你准备守哪里？',s.r?'拿到 '+(1+s.best)+' 星！':s.clean?'一拍到位！':'球路接上了！'][p];
 $('clue').textContent=[shotInfo[r.shot]+' 看黄线，点下半场。',r.goal+' 点上半场。',bases[r.base][1]+' 选回位倾向。',
 loc(r.b)+'接球 → '+r.move+'到'+loc(s.chosen||r.to[0],true)+' → '+bases[r.base][0]+'准备。'][p];
 if(p===0)reply(s.expert?'挑战 · 只显示前半段':'先看球路，再选格子',s.expert?'根据球种判断长短，沿着球路推断左右。不是在测反应速度。':'上方是对手，下方是你。黄线指向来球方向，越靠近画面底部越深。');
 if(p===1)reply('✓ 接到'+loc(r.b)+'的球','看橙色对手的位置，再选符合目标的落点。球场是俯视图，两边的左右方向不变。','ok');
 if(p===2)reply('✓ '+r.move+' · '+loc(s.chosen||r.to[0],true),r.why,'ok');
 if(p===3)reply('✓ '+bases[r.base][0]+'准备',bases[r.base][2]+' '+(s.clean?'这回合一次通过，加一星。':'可以重玩争星。'),'ok');
 $('actions').innerHTML=p<3?'<button id="again">↻ 重看球路</button><button id="hint">看提示</button>':'<button id="extra">'+(s.r?'上场任务':'重看本拍')+'</button><button id="next" class="primary">'+(s.r?(s.l===7?'看总进度':'下一关'):'下一回合')+' →</button>';
 $('keyboard').textContent=p<3?'数字键选区 · H 提示 · R 重看球路':'按 Enter 继续 · 通关一星，每个无提示全对回合再加一星';
 $('totals').innerHTML='<b>'+s.stars.filter(Boolean).length+'/8</b> 通关 <b>'+s.stars.reduce((a,b)=>a+b,0)+'/24</b> ★';
 $('rail').innerHTML=levels.map((l,i)=>'<button data-l="'+i+'" aria-label="第 '+(i+1)+' 关 '+l.name+' '+s.stars[i]+' 星" '+(i===s.l?'aria-current="step"':'')+' class="'+(s.stars[i]?'done ':'')+(i===s.l?'now':'')+'"><b>'+(s.stars[i]?'✓':pad(i+1))+'</b><span>'+l.name.slice(0,2)+'</span></button>').join('');
 draw();
}
const dialog=document.querySelector('dialog');
function modal(title,content){
 $('modalTitle').textContent=title;$('modalBody').innerHTML=content;
 if(!dialog.open)dialog.showModal();dialog.scrollTop=0;
}
function openRoute(review=false){
 const order=levels.map((_,i)=>i);
 if(review)order.sort((a,b)=>s.misses[b]-s.misses[a]||s.stars[a]-s.stars[b]);
 modal(review?'球路复盘':'进阶路线 · '+s.stars.filter(Boolean).length+' / 8',
 '<p>'+(review?'优先列出累计选错较多的关卡。重练时左右互换，最高星数保留。':'可从任意一关开始，每关两回合。切换关卡会重新开局，已得星星保留。')+'</p><div class="lvls">'+order.map(i=>'<button class="lvl '+(i===s.l?'current':'')+'" data-level="'+i+'" data-replay="'+Number(review)+'"><span>'+stars(s.stars[i])+'</span><b>'+pad(i+1)+' '+levels[i].branch+'</b><strong>'+levels[i].name+'</strong><small>'+(review?'选错 '+s.misses[i]+' 次 · 镜像重练':[ '实练未记录','已试过','做到目标'][s.quests[i]])+'</small></button>').join('')+'</div><p>通关得一星，每个不看提示且一次全对的回合再加一星。星星只代表游戏表现。</p>');
}
function openQuest(i=s.l){
 const l=levels[i];
 modal('上场任务 · 已试 '+s.quests.filter(Boolean).length+' / 8',
 '<select id="selectQ" aria-label="选择实练任务">'+levels.map((item,n)=>'<option value="'+n+'" '+(i===n?'selected':'')+'>'+pad(n+1)+' · '+item.name+'</option>').join('')+'</select><p class="questText">'+l.task+'</p><h3>下场后问自己</h3><p>'+l.check+'</p><div class="quests">'+['还没试','已试过','做到了'].map((v,j)=>'<button class="qchoice" data-q="'+j+'" aria-pressed="'+(s.quests[i]===j)+'">'+(s.quests[i]===j?'✓ ':'')+v+'</button>').join('')+'</div><p id="qSaved" role="status">上场任务可选，按实际体验记录，不影响游戏星星。</p><p>按自己的节奏热身，留足场地空间。不舒服就停，不必勉强追球。</p>');
}
$('help').onclick=()=>modal('怎么玩？','<h3>01 看球 · 下半场</h3><p>蓝色是你，橙色是对手。沿黄线推断来球，点击你这侧的落地区域。引导模式显示大部分路径，挑战模式只显示前半段。</p><h3>02 打球 · 上半场</h3><p>根据本拍意图选落点。左右以屏幕为准。允许多个合理选项，没选中可再试。这里的路线是俯视示意，不是球的真实高度或速度。</p><h3>03 回位 · 下半场</h3><p>三条带表示相对常规准备位置的轻微倾向，不是要求贴网或退到底线。实战看对手、球质和自身情况，没有唯一固定站位。</p><h3>操作与记录</h3><p>数字键 1–9 选区，H 提示，R 重看，Enter 继续。保存仅在当前浏览器。上场任务靠你自己记录，不会从点击推测运动水平。</p><p>战术参考：<a href="https://digibug.ugr.es/bitstream/handle/10481/60960/01.%20%20BWF%20Schools%20Time%20Teachers%20Manuals%20ENGLISH.pdf?isAllowed=y&amp;sequence=1#page=83" target="_blank" rel="noopener noreferrer">BWF Shuttle Time 教师手册，第 5–8 单元 ↗</a>。关卡及评分为本游戏原创。</p>');
$('routeBtn').onclick=()=>openRoute();$('questBtn').onclick=()=>openQuest();$('review').onclick=()=>openRoute(true);
$('close').onclick=()=>dialog.close();
$('modalBody').onchange=e=>{if(e.target.id==='selectQ'){openQuest(+e.target.value);$('selectQ').focus()}};
$('modalBody').onclick=e=>{
 const b=e.target.closest('button');if(!b)return;
 if(b.hasAttribute('data-level')){dialog.close();start(+b.dataset.level,!!+b.dataset.replay)}
 if(b.hasAttribute('data-q')){
   const i=+$('selectQ').value;s.quests[i]=+b.dataset.q;save();openQuest(i);
   $('qSaved').textContent=$('saveError').hidden?'已保存在当前浏览器。':'仅本页暂存。';$('modalBody').querySelector('[aria-pressed=true]').focus();
 }
};
$('rail').onclick=e=>{const b=e.target.closest('button');if(b)start(+b.dataset.l)};
$('cells').onclick=e=>{const b=e.target.closest('button');if(b)pick(+b.dataset.cell)};
$('mode').onclick=e=>{const b=e.target.closest('button');if(b){s.expert=!!+b.dataset.mode;save();render()}};
$('sound').onclick=()=>{s.sound=!s.sound;save();beep([530,750]);render()};
$('actions').onclick=e=>{
 switch(e.target.id){
 case 'again':draw();break;
 case 'hint':hint();break;
 case 'extra':if(s.r)openQuest();else{draw();reply('球路复盘',getRound().why)}break;
 case 'next':next();break;
 }
};
document.addEventListener('keydown',e=>{
 if(dialog.open||e.ctrlKey||e.altKey||e.metaKey||e.repeat)return;
 if(/^[1-9]$/.test(e.key)){const last=s.phase;pick(+e.key);if(s.phase!==last)($('next')||$('cells').querySelector('button'))?.focus({preventScroll:true});}
 if(e.key.toLowerCase()==='h')hint();
 if(e.key.toLowerCase()==='r')draw();
 if(e.key==='Enter'&&s.phase===3&&!e.target.closest('button,a')){e.preventDefault();next()}
});
render();
})();
