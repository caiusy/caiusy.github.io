"use strict";
const $=s=>document.querySelector(s),esc=s=>String(s).replace(/[<>&"']/g,c=>({'<':'&lt;','>':'&gt;','&':'&amp;','"':'&quot;',"'":'&#39;'}[c])),pad=(n,w=2)=>String(n).padStart(w,'0');
const KEY='orbit200.save.v1';
const SRS=window.GameFSRS;
if(!SRS){
  document.querySelector('#main').textContent='复习模块未能加载。你的旧存档未被修改，请刷新页面再试。';
  throw new Error('FSRS module not loaded');
}
const fresh=()=>({version:1,sound:false,lang:'cpp',records:{},last:1,active:null});
const valid=n=>Number.isInteger(n)&&n>=0&&n<1e14;
function checked(src){
  let s=JSON.parse(src);
  if(!s||s.version!==1||!['cpp','py'].includes(s.lang)||!byId.has(s.last)||!s.records||typeof s.records!=='object'||Array.isArray(s.records))throw Error();
  const result=fresh();Object.assign(result,{lang:s.lang,sound:s.sound===true,last:s.last});
  for(let [k,r] of Object.entries(s.records)){
    if(!byId.has(+k)||String(+k)!==k||!r||typeof r!=='object')throw Error();
    let t={};
    for(let prop of ['stars','tries','miss','due','streak','done','seen']){
      const val=r[prop]??0;if(!valid(val)||(prop==='stars'&&val>3))throw Error();t[prop]=val
    }
    for(let prop of ['cpp','py','note']){
      const val=r[prop]??'';if(typeof val!=='string'||val.length>30000)throw Error();t[prop]=val
    }
    t.fav=r.fav===true;t.retry=r.retry===true;
    // Older v1 saves have only a deadline. Keep it; never invent past reviews.
    if(r.fsrs!=null){
      if(!SRS.isValid(r.fsrs))throw Error();
      t.fsrs=r.fsrs;t.due=r.fsrs.due
    }
    result.records[k]=t
  }
  let a=s.active;
  if(a){
    if(!byId.has(a.id)||![0,1,2].includes(a.step)||!valid(a.seed)||!valid(a.faults)||a.faults>7||!Array.isArray(a.sel)||a.sel.length>24)throw Error();
    const t=task(byId.get(a.id),a.step,a.seed);
    if(a.sel.some(i=>!valid(i)||i>=t.cells.length)||(t.mode!=='num'&&a.sel.length>t.chosen.length))throw Error();
    result.active={...(a.review===true?{review:true}:{}),id:a.id,step:a.step,seed:a.seed,faults:a.faults,sel:a.sel,status:['bad','good'].includes(a.status)&&((a.status==='good')===correct(t,a.sel))?a.status:''}
  }
  return result
}
let store=fresh(),volatile=false,toastTimer,ctx;
try{const s=localStorage.getItem(KEY);if(s)store=checked(s)}catch{volatile=true}
let page=store.active?'play':'home',sector=Math.floor(byId.get(store.last).i/10),from=store.active?.review?'review':'home',result=null,query='',filter='',topic='',level='',focus='',lastTap=0;
function toast(t){let n=$('#notice');n.textContent=t;n.className='show';clearTimeout(toastTimer);toastTimer=setTimeout(()=>n.className='',3000)}
function save(){
  if(volatile)return;
  try{localStorage.setItem(KEY,JSON.stringify(store))}catch{volatile=true;toast('本地存储失败，请及时导出存档。')}
}
function tone(ok=true){
  if(!store.sound)return;
  try{ctx=ctx||new (window.AudioContext||window.webkitAudioContext)();ctx.resume();const o=ctx.createOscillator(),g=ctx.createGain(),t=ctx.currentTime;
    o.type='triangle';o.frequency.setValueAtTime(ok?547:230,t);o.frequency.setValueAtTime(ok?824:160,t+.075);
    g.gain.setValueAtTime(.06,t);g.gain.exponentialRampToValueAtTime(.0001,t+.28);o.connect(g).connect(ctx.destination);o.start(t);o.stop(t+.31)
  }catch{}
}
function rec(q){return store.records[q.id]||{}}
function touch(q){return store.records[q.id]??={}}
const done=q=>!!rec(q).done,urgent=q=>rec(q).retry||rec(q).due&&rec(q).due<=Date.now();
const sum=(xs,f)=>xs.reduce((a,q)=>a+(+f(q)||0),0),cleared=xs=>sum(xs,done),xp=(q,s=rec(q).stars||0)=>s?20*q.difficulty+s*10:0;
const grades=['','忘记','困难','正常','轻松'];
const reviewQueue=()=>BOOK.filter(urgent).sort((a,b)=>Number(!!rec(b).retry)-Number(!!rec(a).retry)||(rec(a).due||0)-(rec(b).due||0));
function dueLabel(ms){
 const seconds=Math.round(ms/1000);
 if(seconds<3600&&seconds%60)return Math.floor(seconds/60)+'分'+seconds%60+'秒';
 const minutes=Math.max(1,Math.round(ms/60000));
 if(minutes<60)return minutes+' 分钟';
 if(minutes<1440)return Math.round(minutes/60)+' 小时';
 return Math.round(minutes/1440)+' 天'
}
function settlement(q,a,now=Date.now()){
 const r=rec(q);
 if(a.faults||r.retry)return 'again';
 return r.due&&r.due>now?'practice':'grade'
}
function gradePanel(q,a){
 const now=Date.now(),mode=settlement(q,a,now),card=rec(q).fsrs;
 const wait=g=>dueLabel(SRS.review(card||null,g,now).due-now);
 if(mode!=='grade')return `<div class="srsSingle"><small>${mode==='again'?'本题有过失误，按「忘记」安排，约 '+wait(1)+'后再测。':'提前练习，原复习时间不变。'}</small>${btn('advance','领取星星','primary')}</div>`;
 return `<div class="srsPanel"><b>刚才回想解法有多难？</b><small>靠猜或看提示选「忘记」，自己想对但费力选「困难」。下方是复习间隔，评分不影响星星。</small>
 <div class="srsGrades">${grades.slice(1).map((label,i)=>btn('advance:'+(i+1),label+'<small>'+wait(i+1)+'</small>','srsG'+(i+1))).join('')}</div></div>`
}
// Routes only connect consecutive planets in the same system. A due review
// lights a beacon, never revokes the player's stars or breaks the route.
function orbitStats(pack){
 let run=0,longest=0,links=0;
 for(const q of pack){
   if(q.i%10===0||!done(q))run=0;
   if(done(q)){if(run)links++;longest=Math.max(longest,++run)}
 }
 return {longest,links,due:pack.filter(urgent).length}
}
function orbitStrip(pack){
 return `<span class="orbitStrip" aria-hidden="true">${pack.map((q,i)=>`<i class="${done(q)?'lit':''} ${urgent(q)?'beacon':''} ${i&&q.i%10&&done(pack[i-1])&&done(q)?'link':''}"></i>`).join('')}</span>`
}
function finishRoute(q){
 const pack=BOOK.slice(q.i-q.i%10,q.i-q.i%10+10);
 let begin=q.i%10,end=begin;
 while(begin&&done(pack[begin-1]))begin--;
 while(end<9&&done(pack[end+1]))end++;
 const text=end-begin===9?'全星系已贯通':end===begin?'再点亮一颗相邻星球即可连线':`${pad(begin+1)}–${pad(end+1)} 号已连成一片 · ${end-begin+1} 颗`;
 return `<div class="srsRoute">${orbitStrip(pack)}<span>${route[Math.floor(q.i/10)]} · ${text}</span></div>`
}
const logo='<img src="icon.svg" width="36" height="36" alt="">';
const btn=(act,text,cls='',extra='')=>`<button type="button" data-act="${act}" class="${cls}" ${extra}>${text}</button>`;
const icon=(act,text,title,cls='')=>btn(act,text,`ic ${cls}`,`title="${title}" aria-label="${title}"`);
const tag=q=>`<span class="lvl c${q.difficulty}">${diff[q.difficulty]}</span>`;
const star=n=>`<span class="stars" aria-label="${n} 星">${'★'.repeat(n)}<i>${'☆'.repeat(3-n)}</i></span>`;
const link=q=>`<a href="https://leetcode.cn/problems/${q.slug}/" target="_blank" rel="noreferrer noopener">打开力扣原题 ↗</a>`;
function favorite(q){return icon('fav:'+q.id,rec(q).fav?'★':'☆',rec(q).fav?'取消收藏':'收藏题目',rec(q).fav?'gold':'')}
function header(){
 const active=page==='finish'||page==='play'?from:page;
 $('#nav').innerHTML=`<div class="wrap head">${btn('home',`${logo}<strong>算法星航</strong><small>HOT 200</small>`,'brand')}<nav>${[['home','航站'],['book','题库'],['review','复习'],['log','航志']].map(([k,v])=>btn(k,v+(k==='review'&&BOOK.some(urgent)?`<sup>${BOOK.filter(urgent).length}</sup>`:''),active===k?'on':'')).join('')}</nav><div class="end"><b class="xp">${sum(BOOK,q=>xp(q))} XP</b>${icon('sound',store.sound?'♫':'♩',store.sound?'关闭音效':'开启音效',store.sound?'lit':'mute')}${icon('gear','⚙','设置和存档',active==='gear'?'lit':'')}</div></div>`
}
function home(){
  const pack=BOOK.slice(sector*10,sector*10+10),a=store.active&&byId.get(store.active.id),next=a&&pack.includes(a)?a:pack.find(q=>!done(q))||pack.find(urgent)||pack[0];
  const n=cleared(BOOK),here=cleared(pack),due=BOOK.filter(urgent).length;
  const left=pack.filter(q=>!done(q)).length;
  return `<section class="hero">
  <div class="heroText"><div class="eyeline"><i></i> SECTOR ${pad(sector+1)} <em>/ 20</em></div>
  <h1>${route[sector]}</h1>
  <div class="next">${next===a?'继续':'下一站'} <span>#${next.id}</span> ${esc(next.title)} ${tag(next)}</div>
  <div class="row">${btn('start:'+next.id,next===a?'继续挑战':!left?'重访航段':n?'开始挑战':'启航挑战','primary')}${btn('random','随机跃迁','glass')}</div>
  </div>
  <div class="hud"><div>全航线进度 <b>${n} <small>/ 200</small></b></div><progress value="${n}" max="200"></progress></div></section>
  <section class="sector panel"><div class="split"><h2>航线图 <small>${here} / 10</small></h2><div class="picker">${icon('prev','‹','上一航段')}${dropdown('sector',sector,route.map((r,i)=>[i,pad(i+1)+'  '+r]),'切换航段')}${icon('next','›','下一航段')}</div></div>
  <div class="path">${pack.map((q,i)=>btn('start:'+q.id,`<span class="node">${done(q)?'✓':pad(i+1)}</span><span class="label">${esc(q.title)}</span><small>${done(q)?star(rec(q).stars||0):'#'+q.id}</small>`,`stop ${done(q)?'complete':''} ${next===q?'current':''}`,`title="${esc(q.title)}"`)).join('')}</div>
  </section>
  <div class="banners">${btn('book',`<strong>题库导航</strong><span>200 道题 · 18 类技能</span><i>⌘</i>`)}${btn('review',`<strong>复习舱 <b>${due}</b></strong><span>${due?'错题与到期任务':'答错的题会在这里集合'}</span><i>↻</i>`)}${btn('log',`<strong>航行日志</strong><span>${sum(BOOK,q=>rec(q).stars)} 颗星 · 本机存档</span><i>✦</i>`)}</div>`
}
function dropdown(id,current,opts,title){return `<select id="${id}" aria-label="${title}">${opts.map(([k,v])=>`<option value="${esc(k)}" ${String(k)===String(current)?'selected':''}>${esc(v)}</option>`).join('')}</select>`}
function listItem(q){
  const r=rec(q);return `<div class="item">${btn('start:'+q.id,`<span class="id">#${q.id}</span><strong>${esc(q.title)}</strong>${tag(q)}<span class="topic">${LABEL[q.key]}</span><span class="state">${store.active?.id===q.id?'进行中':r.retry?'订正':urgent(q)?'到期':done(q)?star(r.stars||0):'未探索'}</span>`,'problem')}${favorite(q)}</div>`
}
function filtered(){
  const fs={fav:q=>rec(q).fav,done,blank:q=>!done(q),wrong:q=>rec(q).miss,due:urgent,hot:q=>q.i<100,note:q=>rec(q).note||rec(q).cpp||rec(q).py};
  const k=query.toLowerCase().trim().replace(/^#/,'');
  const xs=BOOK.filter(q=>(!topic||q.key===topic)&&(!level||q.difficulty===+level)&&(!filter||fs[filter](q))&&(!k||[q.id,q.title,q.slug,LABEL[q.key]].some(v=>String(v).toLowerCase().includes(k))));
  return `<div class="count">匹配 ${xs.length} / 200 ${btn('reset','重置筛选','text')}</div><div class="queue">${xs.map(listItem).join('')||'<p>没有匹配的题目。</p>'}</div>`
}
function book(){return `<div class="intro"><small>MISSION INDEX</small><h1>题库导航</h1><p>选一道题独立挑战，或按技能集中训练。</p></div><section class="panel">
  <div class="filters"><input id="search" type="search" aria-label="搜索题目" placeholder="题号、题名或英文关键词" value="${esc(query)}">${dropdown('topic',topic,[['','全部技能'],...Object.entries(LABEL)],'技能')}${dropdown('diff',level,[['','全部难度'],...diff.slice(1).map((d,i)=>[i+1,d])],'难度')}${dropdown('filter',filter,[['','全部题目'],['hot','热题 100'],['blank','未通关'],['done','已通关'],['fav','已收藏'],['wrong','错过的题'],['due','待复习'],['note','有草稿']],'状态')}</div><div id="hits">${filtered()}</div></section>`}
function review(){
 const xs=reviewQueue();
 const soon=BOOK.filter(q=>!urgent(q)&&rec(q).due).sort((a,b)=>rec(a).due-rec(b).due);
 return `<div class="intro"><small>FSRS · RECALL</small><h1>复习舱 <em>${xs.length}</em></h1><p>每题独立安排复习。失误先订正，通关按「忘记」安排；全对后按回忆难度自评。提前重玩全对不改日期。<br>旧存档保留原到期时间，下次到期复习后转入 FSRS。</p>${xs.length?btn('start:'+xs[0].id,'开始复习','primary'):btn('book','去题库挑战','primary')}</div><section class="panel"><h2>当前任务</h2>${xs.map(listItem).join('')||'<p>现在没有到期或待订正的任务。</p>'}</section>${soon.length?`<section class="panel"><h2>接下来</h2>${soon.slice(0,12).map(q=>`<small>${new Date(rec(q).due).toLocaleString('zh-CN')}</small>${listItem(q)}`).join('')}</section>`:''}`
}
function log(){
 const n=cleared(BOOK),notes=BOOK.filter(q=>rec(q).note||rec(q).cpp||rec(q).py);
 return `<div class="intro"><small>EXPEDITION LOG</small><h1>航行日志</h1><p>记录本机的推演通关，不代替代码提交或力扣判题。每关至少 1 星，三阶段首次全对得 3 星；重玩只补差额。</p></div>
 <div class="stats">${[[n+'/200','通关'],[sum(BOOK,q=>rec(q).stars)+'/600','星星'],[sum(BOOK,q=>xp(q)),'经验值'],[BOOK.filter(q=>rec(q).streak>=2).length,'至少两次间隔全对']].map(([k,v])=>`<div class="panel"><b>${k}</b><small>${v}</small></div>`).join('')}</div>
 <section class="panel"><h2>技能星图</h2><div class="grid">${Object.entries(LABEL).map(([k,v])=>{let xs=BOOK.filter(q=>q.key===k),a=cleared(xs);return btn('skill:'+k,`<b>${v}</b><small>${a} / ${xs.length}</small><progress value="${a}" max="${xs.length}"></progress>`)}).join('')}</div></section>
 <section class="panel"><h2>我的草稿 · ${notes.length}</h2>${notes.map(q=>`<details><summary>#${q.id} ${esc(q.title)}</summary>${['note','cpp','py'].map((k,i)=>rec(q)[k]?`<small>${['复盘','C++','Python'][i]}</small><pre>${esc(rec(q)[k])}</pre>`:'').join('')}${btn('start:'+q.id,'重访本题')}</details>`).join('')||'<p>在挑战或结算页打开草稿本，就可以留下思路和代码。</p>'}</section>`
}
function gear(){return `<div class="intro"><small>FLIGHT CONTROL</small><h1>设置和存档</h1></div>
 <section class="panel"><h2>本机进度</h2><p>进度保存在当前浏览器、当前地址下。清除网站数据或更换浏览器前，请导出存档。备份包含代码、笔记和挑战记录。</p><div class="row">${btn('export','导出 JSON','primary')}${btn('import','导入存档')}${btn('sound',store.sound?'音效：开':'音效：关')}</div></section>
 <section class="panel"><h2>玩法</h2><p>每关按顺序做样例、同类技能棋盘和方案排错。点击格子选取，再点一次撤销；数字与拼装题可重复选。数字键可直接输入数值，回车提交或继续。</p><p>一关基础经验为简单 20、中等 40、困难 60，每颗星再加 10。失误不扣历史最佳，会安排复习。通关只代表完成三项推演，代码草稿不在本地执行。</p></section>
 <section class="panel"><h2>独立精选 · 非官方题单</h2><p>${esc(CATALOG_META.method)} 即 100 + 83 + 17。关卡为独立改写的小样例，部分只考原题中的一个环节；同类技能是新生成的练习，与原题输入独立。</p><div class="row">${Object.values(CATALOG_META.plans).map(p=>`<a href="${p.url}" target="_blank" rel="noreferrer noopener">${esc(p.title)} ↗</a>`).join('')}</div><p>无需登录，本机游玩不联网。仅手动打开外链时会访问力扣。</p></section>`}
function draft(q){
 const r=rec(q),k=store.lang;
 return `<details class="draft panel" id="pad"><summary>草稿本 · ${k==='cpp'?'C++':'Python'} / 复盘</summary>
 <div class="split">${dropdown('lang',k,[['cpp','C++'],['py','Python']],'代码语言')}<small>只保存，不运行或上传</small></div>
 <textarea id="code" aria-label="代码草稿" maxlength="30000" spellcheck="false" placeholder="${k==='cpp'?'// C++ 思路与实现':'# Python 思路与实现'}">${esc(r[k]||'')}</textarea>
 <textarea id="note" aria-label="复盘笔记" maxlength="30000" placeholder="复盘：不变量、边界、时间与空间复杂度…">${esc(r.note||'')}</textarea>${link(q)}</details>`
}
function answerLine(t,picks){
 if(t.mode==='one')return picks.length?esc(t.cells[picks[0]]):'请选择一项';
 if(t.mode==='num')return esc(picks.map(i=>t.cells[i]).join('')||'？');
 if(t.mode==='slots')return t.pieces.map((v,i)=>esc(v)+(i<t.chosen.length?`<b class="slot">${esc(t.cells[picks[i]]??'·')}</b>`:'')).join('');
 return picks.length?picks.map(i=>esc(t.cells[i])).join(t.set?'  +  ':'   →   '):'等待点选'
}
function live(){
 const a=store.active,q=byId.get(a.id),t=task(q,a.step,a.seed),s=a.sel;
 const isBad=a.status==='bad',finished=!!a.status,one=t.mode==='one',num=t.mode==='num',slots=t.mode==='slots';
 const enough=num||t.set?s.length>0:s.length===t.chosen.length;
 const field=t.cells.map((label,i)=>{
   const at=s.indexOf(i),yes=finished&&t.chosen.includes(i)&&!slots&&!num,active=at>=0&&!num&&!slots;
   return btn('pick:'+i,`${t.index?`<small>${i+(t.start||0)}</small>`:''}${one?`<kbd>${String.fromCharCode(65+i)}</kbd>`:''}<span>${esc(label)}</span>${active&&!one&&!t.set?`<u>${at+1}</u>`:''}`,`cell ${active?'selected':''} ${yes?'yes':finished&&active?'no':''}`,`${finished?'disabled':''} ${!num&&!slots?`aria-pressed="${active}"`:''}`)
 }).join('');
 const display=t.mode==='num'||t.mode==='slots'?`<div class="out">${answerLine(t,s)}</div>`:'';
 const cols=t.cols||(one?1:t.cells.length<=5?t.cells.length:t.cells.length===6?6:t.cells.length===7?7:4);
 const title=`<div class="split playhead">${btn('return','‹  返回','text')}<span>#${q.id} ${tag(q)} ${favorite(q)}</span></div><h1>${esc(q.title)}</h1>`;
 return `<div class="stage">${title}
 <div class="steps">${dim.map((x,i)=>`<div class="${a.step===i?'now':a.step>i?'past':''}">${a.step>i?'✓':pad(i+1)} ${x}</div>`).join('')}</div>
 <div class="panel game">
 ${a.step!==1?`<p class="question">${esc(q.desc)}</p>${a.step===0?`<pre class="input"><small>输入</small>${esc(q.input)}</pre>`:''}`:`<small>独立技能演练 · ${LABEL[q.key]} · 新输入</small>`}
 <h2>${esc(t.title)}</h2><p class="ask">${esc(t.ask)}</p>
 ${display}<div class="board ${one?'one':''} ${num?'num':''} ${t.tree?'tree':''} n${cols}" style="--cols:${cols}">${field}</div>
 ${!one&&!display?`<div class="trace">${t.set?`已选 ${s.length} 格`:answerLine(t,s)}</div>`:''}
 ${finished?`<div class="feedback ${isBad?'error':''}" role="status"><b>${isBad?'偏离航线，修正后再试':a.step===2?'方案校验通过':'校验通过'}</b>${!one&&a.step===1?`<div>${t.set?'应选':'正确顺序'}：${t.chosen.map(i=>esc(t.cells[i])).join(t.set?'、':' → ')}</div>`:''}<div>${esc(t.note)}</div></div>`:''}
 <div class="actions">${finished?(isBad||a.step<2?btn('advance',isBad?'重新挑战本阶段':'下一阶段','primary'):gradePanel(q,a)):(!one?btn('undo','撤回','',''+(s.length?'':'disabled'))+btn('clear','清空','',''+(s.length?'':'disabled')):'')+btn('submit','确认答案','primary',enough?'':'disabled')}</div>
 </div>${draft(q)}</div>`
}
function finish(){
 const {q,earned,best,delta,loss}=result,next=upcoming(q);
 return `<div class="stage"><div class="panel result"><small>MISSION COMPLETE</small><h1>航点点亮</h1>${star(earned)}<h2>#${q.id} ${esc(q.title)}</h2>
 <p>本次 +${delta} XP · 最佳 ${best} 星 · ${cleared(BOOK)} / 200</p>
 ${finishRoute(q)}
 <p class="srsNext">${result.grade?'FSRS · '+grades[result.grade]:'提前练习 · 间隔不变'}　下次复习 ${new Date(rec(q).due).toLocaleString('zh-CN',{month:'numeric',day:'numeric',hour:'2-digit',minute:'2-digit'})}</p>
 <div class="row">${btn('start:'+next.id,from==='review'&&urgent(next)?'继续复习':'下一关','primary')}${btn('start:'+q.id,'再来一次')}${btn('return','返回')}</div></div>
 <section class="panel"><div class="split"><h2>本关复盘</h2>${favorite(q)}</div>
 <small>${LABEL[q.key]} · ${q.source}</small><p>${esc(q.desc)}</p><pre class="input">${esc(q.input)}\n输出：${esc(q.out)}</pre>
 <p><b>思路</b>　${esc(q.good)}</p><p><b class="warn">误区</b>　${esc(q.bad)}</p><p>${loss?'需巩固：'+dim.filter((v,i)=>loss&(1<<i)).join('、'):'三个阶段均一次通过'}。</p>
 ${link(q)}</section>${draft(q)}</div>`
}
function upcoming(q){
 const list=BOOK.slice(q.i+1).concat(BOOK.slice(0,q.i+1));
 return (from==='review'&&reviewQueue()[0])||list.find(x=>!done(x))||list[0]
}
// Refresh passive views at the next deadline, not during a challenge.
let dueTimer;
function armReviewClock(){
 clearTimeout(dueTimer);
 const now=Date.now(),next=Math.min(...BOOK.map(q=>rec(q).due).filter(t=>t>now));
 if(!Number.isFinite(next))return;
 dueTimer=setTimeout(()=>{
   if(page==='review')render();
   else{
     header();if(page==='home')document.dispatchEvent(new Event('orbit-due'));
     armReviewClock()
   }
 },Math.min(2147483000,next-now+50))
}
function render(top=false){
 armReviewClock();
 const open=$('#pad')?.open,old=page;
 header();
 $('#main').innerHTML=(volatile?'<p class="warn">存档保护中，进度暂存于内存。请导出备份。</p>':'')+({home,book,review,log,gear,play:live,finish}[page]());
 if(!top&&open&&$('#pad'))$('#pad').open=true;
 if(top)window.scrollTo(0,0)
}
function begin(q){
 if(!q)return;
 if(store.active&&store.active.id!==q.id&&!confirm('当前有一关还没结束。切换题目会放弃这次未完成的挑战，保留草稿和错题。继续吗？'))return;
 if(!store.active||store.active.id!==q.id)store.active={id:q.id,step:0,seed:Math.floor(Math.random()*4294967296),sel:[],faults:0,status:''};
 if(!['play','finish'].includes(page))from=page;
 store.active.review=from==='review';
 store.last=q.id;sector=Math.floor(q.i/10);page='play';save();render(true)
}
function conclude(grade){
 const a=store.active,q=byId.get(a.id),r=touch(q),now=Date.now();
 const loss=a.faults,earned=Math.max(1,3-dim.filter((_,i)=>loss&(1<<i)).length),best=Math.max(earned,r.stars||0);
 const mode=settlement(q,a,now);
 if(mode==='grade'&&![1,2,3,4].includes(grade)){
   if(!$('.srsGrades'))render();
   $('.srsGrades button')?.focus();return
 }
 grade=mode==='again'?1:mode==='practice'?0:grade;
 result={q,earned,best,loss,delta:xp(q,best)-xp(q),grade};
 if(grade){
   const due=r.due&&now>=r.due&&!r.retry;
   r.fsrs=SRS.review(r.fsrs||null,grade,now);
   r.due=r.fsrs.due;
   r.streak=grade>1&&due?(r.streak||0)+1:0
 }
 r.retry=false;r.stars=best;r.done=now;
 store.active=null;page='finish';save();tone();render(true)
}
function command(act){
 const [key,str]=act.split(':'),i=+str;
 const a=store.active;
 if(['home','book','review','log','gear','return'].includes(key)){
   page=key==='return'?from:key;render(true);return
 }
 if(key==='prev'||key==='next'){sector=(sector+(key==='next'?1:19))%20;render();return}
 if(key==='random'){const xs=BOOK.filter(q=>!done(q));return begin(shuffle(xs.length?xs:BOOK)[0])}
 if(key==='start')return begin(byId.get(i));
 if(key==='skill'||key==='reset'){query=filter=level='';topic=key==='skill'?str:'';page='book';render(true);return}
 if(key==='sound'){store.sound=!store.sound;save();tone();toast(store.sound?'音效已开启':'音效已关闭');if(page==='gear')render();else header();return}
 if(key==='fav'){let r=touch(byId.get(i));r.fav=!r.fav;save();render();return}
 if(key==='import'){return $('#upload').click()}
 if(key==='export'){
   const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([JSON.stringify(store)],{type:'application/json'}));link.download=`算法星航-${Date.now()}.json`;link.click();setTimeout(()=>URL.revokeObjectURL(link.href),3000);return
 }
 if(page!=='play'||!a)return;
 const q=byId.get(a.id),t=task(q,a.step,a.seed),r=touch(q),s=a.sel;
 if(a.status&&key!=='advance')return;
 if(key==='advance'){
    if(!a.status)return;
    if(a.status==='good'){if(a.step===2)return conclude(i);a.step++}
    else if(t.mode==='one'||t.mode==='slots'){
      const old=t.chosen[0];
      for(let j=0;j<12;j++){a.seed=(Math.imul(1664525,a.seed)+1013904223)>>>0;if(task(q,a.step,a.seed).chosen[0]!==old)break}
    }
    a.status='';a.sel=[];save();render(true);return
 }
 if(key==='pick'){
   if(!valid(i)||i>=t.cells.length)return;
   if(t.mode==='one')a.sel=[i];
   else if(t.mode==='num'){if(s.length<20)s.push(i)}
   else if(t.mode!=='slots'&&s.includes(i))s.splice(s.indexOf(i),1);
   else if(t.set||s.length<t.chosen.length)s.push(i);else toast('已填满，点「撤回」修改。')
 }else if(key==='undo')s.pop();
 else if(key==='clear')a.sel=[];
 else if(key==='submit'){
   if(!s.length||!t.set&&t.mode!=='num'&&s.length!==t.chosen.length)return;
   const ok=correct(t,s);a.status=ok?'good':'bad';r.seen=Date.now();r.tries=(r.tries||0)+1;
   if(!ok){a.faults|=1<<a.step;r.retry=true;r.miss=(r.miss||0)+1;r.streak=0}
   tone(ok)
 }else return;
 save();render();
 if(a.status)document.querySelector('.actions')?.scrollIntoView({block:'nearest'})
}
document.addEventListener('click',e=>{let b=e.target.closest('button[data-act]');if(b&&!b.disabled)command(b.dataset.act)});
document.addEventListener('change',async e=>{
 const v=e.target.value;
 switch(e.target.id){
 case 'sector':sector=+v;break;
 case 'topic':topic=v;break;
 case 'diff':level=v;break;
 case 'filter':filter=v;break;
 case 'lang':store.lang=v;save();break;
 case 'upload':{
   const file=e.target.files[0];if(!file)return;e.target.value='';
   try{
     if(file.size>20000000)throw Error();
     const data=checked(await file.text());
     if(!confirm(`存档有 ${Object.values(data.records).filter(r=>r.done).length} 关已通关。要替换当前存档吗？请确认已备份。`))return;
     store=data;volatile=false;sector=Math.floor(byId.get(store.last).i/10);page=store.active?'play':'home';from=store.active?.review?'review':'home';save();toast('已载入存档')
   }catch{toast('无法读取此存档，原进度未改变。')}break
 }
 default:return
 }
 render()
});
document.addEventListener('input',e=>{
 if(e.target.id==='search'){query=e.target.value;$('#hits').innerHTML=filtered();return}
 if(!['code','note'].includes(e.target.id))return;
 const q=page==='play'?byId.get(store.active.id):result.q;
 touch(q)[e.target.id==='code'?store.lang:'note']=e.target.value;save()
});
document.addEventListener('keydown',e=>{
 if(page!=='play'||e.ctrlKey||e.metaKey||e.altKey||e.isComposing||e.repeat||e.target.closest('input,textarea,select,summary,a'))return;
 const a=store.active,t=task(byId.get(a.id),a.step,a.seed);
 if(e.key==='Enter'&&!e.target.closest('button')){e.preventDefault();return command(a.status?'advance':'submit')}
 if(a.status)return;
 if(e.key==='Backspace'){e.preventDefault();command('undo');return}
 const index=t.mode==='num'?t.cells.indexOf(e.key.replace('-','−')):t.mode==='one'&&/^[a-d]$/i.test(e.key)?e.key.toUpperCase().charCodeAt(0)-65:-1;
 if(index>=0&&index<t.cells.length){e.preventDefault();command('pick:'+index)}
});
render();
