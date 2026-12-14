'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const { scenes, tools, inspect } = window.stillBriefs;
  const stage=$('stage'), canvas=$('world'), panel=$('panel'), art=window.createStillRenderer(canvas);
  const count=scenes.length, key='caius.photo.still.v1', reduced=matchMedia('(prefers-reduced-motion: reduce)');
  const icon=name=>'<svg aria-hidden="true"><use href="#i-'+name+'"/></svg>';
  const pad=n=>String(n).padStart(2,'0');
  const row=value=>Array(count).fill(value);
  const bounded=(v,max=1e7)=>Number.isInteger(v)&&v>=0&&v<=max?v:0;
  const text=(id,v)=>{$(id).textContent=v;};
  const fromSource=()=>({best:row(0),first:row(null),attempts:row(0),field:row(false),faults:row(''),index:0,sound:false,blind:[]});
  let saved=fromSource(), hasStorage=true;
  try {
    const stored=JSON.parse(localStorage.getItem(key)||'null');
    if(stored&&typeof stored==='object'){
      for(let i=0;i<count;i++){
        saved.best[i]=bounded(stored.best?.[i],2);
        saved.attempts[i]=bounded(stored.attempts?.[i]);
        saved.field[i]=stored.field?.[i]===true;
        saved.first[i]=[0,1,2].includes(stored.first?.[i])?stored.first[i]:null;
        const miss=stored.faults?.[i];
        if([...Object.keys(tools),'focus'].includes(miss))saved.faults[i]=miss;
      }
      saved.index=bounded(stored.index,count-1);
      saved.sound=stored.sound===true;
      if(Array.isArray(stored.blind))saved.blind=stored.blind.slice(-10).filter(n=>Number.isInteger(n)&&n>=0&&n<=3);
    }
  }catch{hasStorage=false;}
  function save(){try{localStorage.setItem(key,JSON.stringify(saved));hasStorage=true;}catch{hasStorage=false;}}
  let index=0,brief,initial,s,view,mode='live',blind=null,take=null,guide=false,revealed=false,tries=0,compare=false;
  let down=null,selected=null,timeout,audio=null;
  const musicOn=()=>{
    $('sound').setAttribute('aria-pressed',String(saved.sound));
    $('sound').innerHTML=icon(saved.sound?'sound':'mute');
    $('sound').title=saved.sound?'关闭音效':'开启音效';
  };
  function tone(type){
    if(!saved.sound)return;
    try{
      audio ||= new (window.AudioContext||window.webkitAudioContext)();
      if(audio.state==='suspended')audio.resume().catch(()=>{});
      function hit(f,d,wait=0,vol=.025){
        const o=audio.createOscillator(),g=audio.createGain(),now=audio.currentTime+wait;
        o.type=type==='shutter'?'triangle':'sine';
        o.frequency.setValueAtTime(f,now);
        if(type==='shutter')o.frequency.exponentialRampToValueAtTime(45,now+d);
        g.gain.setValueAtTime(.0001,now);g.gain.exponentialRampToValueAtTime(vol,now+.003);g.gain.exponentialRampToValueAtTime(.0001,now+d);
        o.connect(g);g.connect(audio.destination);o.start(now);o.stop(now+d+.01);
      }
      if(type==='shutter'){hit(570,.075,0,.092);hit(315,.08,.062,.07);}
      else if(type==='lock'){hit(760,.065);hit(1090,.072,.065);}
      else hit(370,.04);
    }catch{}
  }
  function glance(v){
    text('glance',v);
    const el=$('glance');el.classList.remove('show');void el.offsetWidth;el.classList.add('show');
    clearTimeout(timeout);timeout=setTimeout(()=>el.classList.remove('show'),1350);
  }
  function seed(i){
    const entry=scenes[i];
    return {scene:i,subject:entry.subject,light:'front',angle:0,soft:false,ev:0,focus:'none',clean:true,
      slow:false,steady:false,snap:false,night:false,t:0,lens:entry.lens,...entry.initial};
  }
  // Sample displayed rigs, not a preset answer sequence. Require at least two
  // meaningful changes, while allowing all visually valid light directions.
  function blindSeed(i){
    const fields=scenes[i].tools;
    const rigs=fields.reduce((list,k)=>list.flatMap(p=>tools[k][1].map(value=>({...p,[k]:value}))),[seed(i)]);
    const good=rigs.filter(r=>!inspect({...r,focus:'subject'}));
    const options=rigs.filter(r=>good.every(g=>fields.filter(k=>r[k]!==g[k]).length>=2));
    return options.length?options[Math.floor(Math.random()*options.length)]:seed(i);
  }
  function render(){
    const state=compare?{...initial,focus:'subject',snap:false}:s;
    const t=reduced.matches||mode==='review'?0:performance.now()/1000;
    const hit=art.render({...state,t});
    if(!compare)view=hit;
    return hit;
  }
  function resize(){
    const w=stage.clientWidth,h=stage.clientHeight;
    if(!w||!h||!s)return;
    art.resize(w,h,Math.min(devicePixelRatio||1,2));
    render();hud();
  }
  function marker(){
    const loc=$('locator'),guided=guide||revealed,hit=s.focus==='subject';
    const miss=s.focus==='background';
    const x=miss&&selected?selected.x*stage.clientWidth:view.x;
    const y=miss&&selected?selected.y*stage.clientHeight:view.y;
    loc.style.left=x+'px';loc.style.top=y+'px';
    const target=guided&&inspect(s,view)?.[0]==='focus';
    loc.dataset.mode=mode==='review'?'':hit?'lock':miss?'miss':target?'guide':'';
    text('locText',hit?'✓ 已合焦':miss?'背景':target?'点这里':'');
  }
  function hud(){
    if(!s||!view)return;
    marker();
    text('focus',compare?'原景':s.focus==='subject'?'AF-S ✓':s.focus==='background'?'背景':'AF-S');
    text('lens',s.lens+' mm');
    const p=compare?initial:s;
    text('readout',p.night?(p.slow?'1/8':'1/125')+' · '+(p.steady?'上架':'手持'):index===4?(p.ev>0?'+':'')+p.ev+' EV':tools.light[2][tools.light[1].indexOf(p.light)]);
    if(compare||mode==='review')return;
    const fault=inspect(s,view),prompt=guide||revealed;
    $('hint').hidden=!!blind;
    $('hint').querySelector('span').textContent=prompt?'收起':'提示';
    $('hint').setAttribute('aria-pressed',String(prompt));
    const active=fault?.[0];
    const tips={
      light:'轻点「光位」切换，观察壶身两侧的明暗。',
      soft:index===0?'把影子收清楚，试试硬光。':'轻点「光质」柔化投影，观察瓶身。',
      clean:'扫过画面四角，点「背景」移开抢眼的道具。',
      focus:'点'+brief.what+'对焦，看见合焦框再拍。'
    };
    let copy;
    if(revealed)copy=fault?fault[2]:'确认画面，按快门。';
    else if(guide)copy=fault?(active==='light'&&index===1?'把光挪到瓶后，观察瓶边。':tips[active]||fault[2]):'壶身与投影都在画面里，可以拍了。';
    else if(!blind&&index===2)copy='左右滑动换机位，观察亮斑跟着往哪走。';
    else if(!blind&&index===3)copy='本场固定光圈与感光度。先看光，再决定如何拿稳。';
    else copy=brief.tools.includes('angle')?'轻点拨轮或左右滑动换机位，点主体对焦。':'轻点拨轮切换，点主体对焦。';
    if(guide&&!fault&&index===1)copy='再看一眼瓶边和标签，按下快门。';
    if(!prompt&&s.focus==='background')copy='焦点在背景上。点'+brief.what+'重新对焦。';
    text('tip',copy);
    for(const button of $('tools').children){
      const k=button.dataset.key,[name,vals,labels]=tools[k],n=vals.indexOf(s[k]);
      button.dataset.guide=String(prompt&&k===active);
      button.setAttribute('aria-label',name+'：'+labels[n]+'，切换为'+labels[(n+1)%vals.length]);
      button.title=name+'：'+labels.join(' / ');
      button.querySelector('strong').textContent=labels[n];
      [...button.querySelectorAll('.ticks b')].forEach((b,j)=>b.classList.toggle('current',n===j));
    }
  }
  function refresh(){
    render();hud();
  }
  function setScene(i){
    compare=false;stage.classList.remove('comparing');$('compare').classList.remove('on');
    textCompare(false);
    index=i;brief=scenes[i];initial=blind?blindSeed(i):seed(i);
    s={...initial};mode='live';selected=null;revealed=false;tries=0;take=null;
    guide=!blind&&i<2&&saved.best[i]===0;
    if(!blind){saved.index=i;save();}
    $('glance').classList.remove('show');
    $('review').hidden=true;$('shoot').hidden=false;
    text('objective',brief.title);
    text('goal',brief.goal);
    text('num',blind?pad(blind.pos+1)+' / 03':pad(i+1)+' / '+pad(count));
    text('phase',blind?'盲拍':guide?'引导':i<4?'少提示':'独立拍摄');
    const dots=blind?blind.order:scenes.map((_,n)=>n);
    $('track').innerHTML=dots.map((j,n)=>'<i class="'+(j===i?'current':(blind?n<blind.pos:saved.best[j])?'done':'')+'"></i>').join('');
    $('tools').dataset.count=brief.tools.length;
    $('tools').innerHTML=brief.tools.map((k,n)=>'<button data-key="'+k+'" class="dial"><small>'+icon(k)+tools[k][0]+'</small><kbd>'+(n+1)+'</kbd><strong></strong><span class="ticks" aria-hidden="true">'+tools[k][1].map(()=>'<b></b>').join('')+'</span></button>').join('');
    canvas.setAttribute('aria-label',brief.goal+' 点'+brief.what+'对焦或按 F，按数字切档，按空格拍摄。');
    resize();
  }
  function adjust(k,dir=1,force){
    if(mode!=='live'||compare||!brief.tools.includes(k))return;
    const vals=tools[k][1],n=vals.indexOf(s[k]);
    const next=force??vals[(n+dir+vals.length)%vals.length];
    if(next===s[k]){
      if(k==='angle')glance('已到这一侧的边界');
      return;
    }
    s[k]=next;
    if(k==='angle'||k==='steady'){
      if(s.focus==='subject')glance('机位变化，请重新对焦');
      s.focus='none';selected=null;
    }
    tone('dial');refresh();
  }
  function lock(x=view.x,y=view.y){
    if(mode!=='live'||compare)return;
    const dx=(x-view.x)/Math.max(28,view.w*.51),dy=(y-view.y)/Math.max(31,view.h*.49);
    const hit=dx*dx+dy*dy<=1;
    s.focus=hit?'subject':'background';
    selected=hit?null:{x:x/stage.clientWidth,y:y/stage.clientHeight};
    tone(hit?'lock':'dial');refresh();
    if(!hit)glance('对在背景，点'+brief.what+'试试');
  }
  function capture(){
    if(mode!=='live'||compare||panel.open)return;
    mode='review';s.snap=true;tries++;
    tone('shutter');
    $('flash').classList.remove('click');void $('flash').offsetWidth;$('flash').classList.add('click');
    $('glance').classList.remove('show');
    render();
    const issue=inspect(s,view),ok=!issue;
    const independent=!guide&&!revealed&&tries===1&&!usedGuide;
    const score=ok?(independent?2:1):0;
    saved.attempts[index]++;
    if(saved.first[index]===null)saved.first[index]=score;
    saved.best[index]=Math.max(saved.best[index],score);
    if(issue)saved.faults[index]=issue[0];
    else if(independent)saved.faults[index]='';
    take={index,issue,ok,score};
    if(blind){
      blind.takes.push(take);
      if(blind.pos===2)saved.blind=[...saved.blind,blind.takes.filter(t=>t.ok).length].slice(-10);
    }
    save();
    $('review').dataset.ok=String(ok);
    $('review').hidden=false;$('shoot').hidden=true;
    text('resultBadge',(blind?'盲拍 '+(blind.pos+1)+'/3':'第 '+tries+' 拍')+' · '+(ok?(independent?'独立完成':'练习完成'):'先修这一处'));
    text('resultTitle',ok?'收片 · '+brief.title:issue[1]);
    text('advice',ok?brief.success:issue[2]);
    $('field').hidden=!!blind||!ok;
    $('again').hidden=!!blind||!ok;
    text('next',blind?(blind.pos===2?'看成绩':'下一景'):!ok?'保留设置，重拍':index===count-1?'看底片':'下一景');
    resize();
  }
  function retry(){
    mode='live';s.snap=false;$('review').hidden=true;$('shoot').hidden=false;
    $('glance').classList.remove('show');
    resize();
  }
  function proceed(){
    if(mode!=='review'||compare||panel.open)return;
    if(blind){
      if(blind.pos===2)return summary();
      blind.pos++;
      start(blind.order[blind.pos]);
    }else if(!take.ok)retry();
    else if(index===count-1)roll();
    else start(index+1);
  }
  let usedGuide=false;
  function start(i){setScene(i);usedGuide=guide;}
  function hint(){
    if(mode!=='live'||blind)return;
    if(guide||revealed){guide=false;revealed=false;}else{revealed=true;usedGuide=true;}
    text('phase',guide||revealed?'引导':index<4?'少提示':'独立拍摄');
    hud();
  }
  function textCompare(on){$('compare').querySelector('span').textContent=on?'原景 · 松开返回':'按住看原景';}
  function compareShot(on){
    if(compare===on||panel.open&&on)return;
    compare=on;
    $('compare').classList.toggle('on',on);
    stage.classList.toggle('comparing',on);textCompare(on);refresh();
  }
  function modal(tag,title,html){
    compareShot(false);
    text('modalTag',tag);text('modalTitle',title);$('inside').innerHTML=html;
    if(!panel.open)panel.showModal();
    panel.scrollTop=0;
    $('close').focus({preventScroll:true});
  }
  const firstText=i=>[null,0,1,2].includes(saved.first[i])?['待拍','首拍待改','首拍通过','首拍独立'][saved.first[i]===null?0:saved.first[i]+1]:'待拍';
  function roll(){
    const n=saved.best.filter(Boolean).length;
    const cards=scenes.map((b,i)=>'<button class="scene '+(saved.best[i]?'pass':'')+'" data-scene="'+i+'" aria-current="'+(i===index)+'"><canvas aria-hidden="true" width="240" height="150"></canvas><span>'+pad(i+1)+' '+b.title+'</span><small>'+['待练','已完成','独立完成'][saved.best[i]]+' · '+firstText(i)+'</small></button>').join('');
    modal('CONTACT SHEET  /  01','造光工坊 · '+n+' / 6',
      '<p class="minor">任选一景。'+saved.best.filter(v=>v===2).length+' 景独立完成，真机自练 '+saved.field.filter(Boolean).length+' 景。</p><div class="scenes">'+cards+'</div>'+
      '<div class="actions"><button id="openField" class="secondary">真机练习</button><button id="blind" class="primary">三景盲拍</button></div>'+
      '<p class="minor">盲拍随机抽三景并改变初始布光。没有引导，每景只拍一次。'+(saved.blind.length?'上次 '+saved.blind.at(-1)+' / 3。':'')+(blind&&blind.pos<2?'切换场景会结束本轮。':'')+(!hasStorage?'浏览器暂时无法保存，记录只保留到离开页面。':'')+'</p>');
    document.querySelectorAll('[data-scene]').forEach((btn,i)=>{
      const cv=btn.querySelector('canvas'),r=window.createStillRenderer(cv);
      r.resize(240,150,1);
      r.render({...seed(i),light:i===1?'back':'side',clean:true,focus:'subject',snap:true,angle:i===2?1:i===5?-1:0,slow:i===3,steady:i===3,soft:[1,2,5].includes(i),ev:i===4?-1:0});
      btn.onclick=()=>{panel.close();blind=null;start(i);};
    });
    $('openField').onclick=field;
    $('blind').onclick=()=>{panel.close();beginBlind();};
  }
  function beginBlind(){
    const order=Array.from({length:count},(_,i)=>i);
    for(let j=count-1;j>0;j--){
      const k=Math.floor(Math.random()*(j+1));[order[j],order[k]]=[order[k],order[j]];
    }
    blind={order:order.slice(0,3),pos:0,takes:[]};
    start(blind.order[0]);
  }
  function summary(){
    const hits=blind.takes.filter(t=>t.ok).length;
    const first=blind.takes.find(t=>!t.ok);
    modal('CONTACT SHEET  /  BLIND','三景盲拍 · '+hits+' / 3',
      blind.takes.map(t=>'<p><b>'+scenes[t.index].title+'</b>　'+(t.ok?'独立完成':t.issue[1])+'</p>').join('')+
      (first?'<p class="minor">先练第一处失误：'+first.issue[2]+'</p>':'<p>换一件身边的物品，在真实的光线下再拍一次。</p>')+
      '<div class="actions"><button id="weak" class="secondary">'+(first?'重练失误':'真机练习')+'</button><button id="more" class="primary">再拍三景</button></div>');
    $('weak').onclick=()=>{if(first){panel.close();blind=null;start(first.index);}else field();};
    $('more').onclick=()=>{panel.close();beginBlind();};
  }
  function field(){
    modal('FIELD NOTES  /  '+pad(index+1),'拿起 α7C II · '+brief.title,
      '<p>'+brief.exercise+'</p><p class="minor">可先用腾龙 28–200 mm 的 '+brief.lens+' mm 附近取景，按实际对焦距离调整。想交代窗边环境，再试 16–25 mm，把主体留在画面中部。</p>'+
      '<p class="minor">进度由你确认，不读取相机或照片，也不计入模拟拍摄成绩。</p>'+
      '<div class="actions"><button id="fieldBack" class="secondary">回到底片</button><button id="fieldDone" class="primary">'+(saved.field[index]?'✓ 已实拍 · 撤销':'我已完成实拍')+'</button></div>');
    $('fieldBack').onclick=roll;
    $('fieldDone').onclick=()=>{saved.field[index]=!saved.field[index];save();panel.close();glance(saved.field[index]?'已记下真机练习':'已撤销真机标记');};
  }
  function help(){
    modal('LIGHTING STUDIO  /  α7C II','先看光，最后确认焦点',
    '<p><b>看影子。</b> 轻点底部拨轮，改变光线位置和软硬。看物体哪一侧亮、投影边缘是清楚还是柔和。</p>'+
    '<p><b>找反光。</b> 有机位拨轮时，左右滑动画面，观察反光有没有挡住刻度。移开抢眼的道具，检查四角。</p>'+
    '<p><b>点主体。</b> 白天看亮部，暗处留意快门。点主体确认合焦后拍摄。按住「看原景」比较初始布景。</p>'+
    '<p class="minor">键盘：1–4 切换拨轮，← → 挪机位，F 对焦，空格拍摄或继续，按住 C 对比，Esc 关闭。Tab 聚焦按钮后，空格操作当前按钮。</p>'+
    '<p class="minor">这是布光模拟，不是相机实时测光。目标按本场意图设定，没有适合所有静物的唯一参数。首拍记录不随重练改写；重开场景，不看引导且第一拍通过，才记为独立完成。</p>'+
    '<div class="actions"><button id="briefs" class="secondary">选场</button><button id="go" class="primary">回取景器</button></div>');
    $('briefs').onclick=roll;$('go').onclick=()=>panel.close();
  }
  $('tools').onclick=e=>{const b=e.target.closest('[data-key]');if(b)adjust(b.dataset.key,e.shiftKey?-1:1);};
  $('sound').onclick=()=>{saved.sound=!saved.sound;musicOn();tone('lock');save();};
  $('snap').onclick=capture;$('field').onclick=field;$('hint').onclick=hint;
  $('again').onclick=retry;$('next').onclick=proceed;
  $('help').onclick=help;$('route').onclick=roll;$('roll').onclick=roll;
  $('close').onclick=()=>panel.close();
  panel.addEventListener('click',e=>{if(e.target!==panel)return;const r=panel.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)panel.close();});
  canvas.addEventListener('pointerdown',e=>{
    if(!e.isPrimary||e.button!==0||mode!=='live'||compare)return;
    down={x:e.clientX,y:e.clientY,id:e.pointerId};
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointerup',e=>{
    if(!down||down.id!==e.pointerId)return;
    const dx=e.clientX-down.x,dy=e.clientY-down.y;down=null;
    const rect=canvas.getBoundingClientRect();
    if(Math.abs(dx)>28&&Math.abs(dx)>Math.abs(dy)&&brief.tools.includes('angle')){
      adjust('angle',1,Math.max(-1,Math.min(1,s.angle+Math.sign(dx))));
    }else if(Math.hypot(dx,dy)<24)lock(e.clientX-rect.left,e.clientY-rect.top);
  });
  canvas.addEventListener('pointercancel',()=>{down=null;});
  const compareBtn=$('compare');
  compareBtn.addEventListener('pointerdown',e=>{if(e.button!==0)return;compareBtn.setPointerCapture(e.pointerId);compareShot(true);});
  ['pointerup','pointercancel','lostpointercapture'].forEach(ev=>compareBtn.addEventListener(ev,()=>compareShot(false)));
  compareBtn.oncontextmenu=e=>e.preventDefault();
  window.addEventListener('blur',()=>{down=null;compareShot(false);});
  document.addEventListener('pointerdown',()=>{keyboardNav=false;},true);
  let keyboardNav=false;
  document.addEventListener('keydown',e=>{
    if(e.key==='Tab')keyboardNav=true;
    if(panel.open||e.altKey||e.ctrlKey||e.metaKey||e.isComposing)return;
    const k=e.key.toLowerCase();
    if(k==='c'&& !e.repeat){e.preventDefault();compareShot(true);return;}
    if(e.code==='Space'||e.key==='Enter'){
      if(keyboardNav&&e.target.closest('button,a'))return;
      e.preventDefault();if(!e.repeat){if(mode==='review')proceed();else capture();}
      return;
    }
    if(mode!=='live'||compare||e.repeat)return;
    if(k==='f'){e.preventDefault();lock();}
    if(k==='h')hint();
    if(brief.tools.includes('angle')&&['ArrowLeft','ArrowRight'].includes(e.key)){
      e.preventDefault();adjust('angle',1,Math.max(-1,Math.min(1,s.angle+(e.key==='ArrowLeft'?-1:1))));
    }
    if(/^[1-4]$/.test(k)&&brief.tools[k-1])adjust(brief.tools[k-1],e.shiftKey?-1:1);
  });
  document.addEventListener('keyup',e=>{if(e.key.toLowerCase()==='c')compareShot(false);});
  musicOn();start(saved.index);
  if('ResizeObserver' in window)new ResizeObserver(resize).observe(stage);
  window.addEventListener('resize',resize);
})();
