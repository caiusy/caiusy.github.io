"use strict";
const G=Guide,P=PostBook,A=Sounds,{by,all,groups,stops,jumbled,choice}=G,{icon,sprite,drawing}=Ink;
const $=q=>document.querySelector(q), $$=q=>[...document.querySelectorAll(q)], main=$("#app"), modal=$("#modal");
const esc=v=>String(v).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
const jp=(s,cls="")=>`<span lang="ja" class="jp ${cls}">${esc(s)}</span>`;
const btn=(a,label,cls="",id="",aria="")=>`<button type="button" data-act="${a}" data-id="${esc(id)}" class="${cls}"${aria?` aria-label="${esc(aria)}" title="${esc(aria)}"`:""}>${label}</button>`;
const sound=(id,txt="听发音",word=false)=>btn(word?"word":"say",icon("sound",20)+(txt?`<span>${txt}</span>`:""),"speak",id,txt||"播放发音");
const time=ms=>ms<60e3?`${Math.round(ms/1000)} 秒`:`${Math.round(ms/6000)/10} 分钟`;
const pct=(a,b)=>b?Math.round(100*a/b)+"%":"—";
const niceDate=t=>new Date(t).toLocaleDateString("zh-CN",{month:"short",day:"numeric"});
const dueText=t=>!Number.isFinite(t)||!t?"初次相遇":t<=Date.now()?"现在复习":t-Date.now()<3600000?`约 ${Math.ceil((t-Date.now())/60000)} 分钟后`:t-Date.now()<86400000?`约 ${Math.ceil((t-Date.now())/3600000)} 小时后`:niceDate(t);
function intervalText(ms){
  const seconds=Math.max(1,Math.round(ms/1000));
  if(seconds<60)return seconds+" 秒";
  if(seconds<3600)return Math.floor(seconds/60)+" 分"+(seconds%60?" "+(seconds%60)+" 秒":"钟");
  if(ms<P.DAY)return Math.round(seconds/3600)+" 小时";
  return Math.round(ms/P.DAY)+" 天";
}
const grades=["","忘记","困难","正常","轻松"];
const symbols=["芽","苗","叶","木","花","星"];
const markLevel=(id)=>{const k=P.stage(p.chars[id]);return `<i class="lv l${k}" title="${G.levels[k]}">${k?symbols[k]:"○"}</i>`};
let toastTimer=0;
function toast(s){const el=$("#toast");if(modal.open){const t=modal.querySelector(".modal-toast")||document.createElement("div");t.className="modal-toast";t.textContent=s;modal.append(t);clearTimeout(toastTimer);toastTimer=setTimeout(()=>t.remove(),3200);return}el.textContent=s;el.classList.add("show");clearTimeout(toastTimer);toastTimer=setTimeout(()=>el.classList.remove("show"),2900)}
if(!window.GameFSRS?.review||!P.rate){
  main.innerHTML='<p class="loading">复习组件还没准备好。请联网刷新一次，原存档不会被覆盖。</p>';
  throw new Error("The FSRS component is not ready");
}
let p=P.blank(),protect=false;
try{const old=localStorage.getItem(P.KEY);if(old)p=P.validate(JSON.parse(old))}catch{protect=true;toast("未能读取存档，已暂停覆盖。可在设置中导入备份。")}
function save(){if(protect)return;try{localStorage.setItem(P.KEY,JSON.stringify(p))}catch{toast("浏览器未能保存。请到设置中导出备份。")}}
function settings(){document.body.classList.toggle("calm",p.prefs.reduced);A.configure(p.prefs,toast)}
settings();
let page="home",atlasState={tab:0,script:0,query:""},lessonAt=p.cursor,zoneId=0;
let active=null,showing=null,confirmFn=null,transient={},delayIds=[],epoch=0;
const defer=(fn,ms=0)=>{const t=epoch;const id=setTimeout(()=>{if(t===epoch)fn()},ms);delayIds.push(id);return id};
function clean(){
  epoch++;delayIds.forEach(clearTimeout);delayIds=[];A.stop();transient={};active=null;
  if(modal.open)modal.close();showing=null;confirmFn=null;
}
function dialog(title,body,what=""){
  showing=what;
  modal.innerHTML=`<div class="modal-head"><h2 id="modal-title">${title}</h2>${btn("dismiss",icon("close"),"round","","关闭")}</div><section class="modal-body">${body}</section>`;
  if(!modal.open)modal.showModal();modal.scrollTop=0;
}
function dismiss(){modal.close();showing=null;confirmFn=null}
function confirmGame(title,text,label,fn){
  dialog(title,`<p class="hint">${text}</p><div class="row">${btn("dismiss","取消","pale")}${btn("confirm",label,"primary")}</div>`);confirmFn=fn;
}
const nav=()=>`<nav class="dock" aria-label="旅行导航">${[["home","map","岛屿地图"],["practice","practice","自由练习"],["atlas","book","假名图鉴"],["daily","report","旅行手账"]].map(([k,i,label])=>btn("nav",`${icon(i,23)}<span>${label}</span>`,page===k?"selected":"",k)).join("")}</nav>`;
const logo=()=>`<span class="logostamp">${icon("mail",23)}</span><span><strong>寄声岛</strong><small>かなの旅</small></span>`;
const header=()=>`<header>${btn("nav",logo(),"brand","home","回到寄声岛")}<div class="row tools">${btn("nav",`${icon("flower",18)} ${Object.keys(p.chars).length} <small>/ 208</small>`,"count","atlas","已遇见的假名")}${btn("settings",icon("settings"),"round","","声音与存档")}</div></header>`;
function wrap(content){
  main.innerHTML=`<div class="shell">${header()}${content}${nav()}</div>`;window.scrollTo(0,0);
}
const helper=(txt,mood="normal")=>`<div class="helper">${sprite(mood)}<span>${txt}</span></div>`;
function show(name){
  clean();page=name;document.body.dataset.page=name;
  ({home,practice,atlas,daily,play,finish})[name]();
}
// A stop is lit by completing one of its letters. Only adjacent lit stops join.
function routeArt(j){
  const mobile=[[15,52],[25,20],[61,14],[37,73],[45,38],[71,58],[84,34]];
  const draw=(coordinates,layout)=>{
    const path=coordinates.slice(1).map(([x,y],i)=>{
      const [sx,sy]=coordinates[i],lit=j.counts[i]&&j.counts[i+1];
      // Bend the mountain-to-harbour path around the workshop, not through its pin.
      const via=i===2?(layout==="narrow"?"C 29 22 18 46":"C 46 24 18 48"):"L";
      const segment=`M${sx} ${sy} ${via} ${x} ${y}`;
      return `<g class="${lit?"connected":"pending"}"><path d="${segment}"/><path d="${segment}"/></g>`;
    }).join("");
    return `<svg class="route ${layout}" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">${path}</svg>`;
  };
  return draw(groups.map(g=>[g.x,g.y]),"wide")+draw(mobile,"narrow");
}
function journeyText(j){
  return j.longest>1?`最长连通 ${j.longest} 站`:j.visited?"等你连上相邻两站":"七站环岛邮路";
}
function letters(g){
  return `<div class="letters" aria-hidden="true">${g.stops.map(s=>`<i class="${p.cleared.includes(s.n)?"mailed":""}"></i>`).join("")}</div>`;
}
function postRoute(){
  const j=P.journey(p);
  return `<section class="route-notes">
    <h2>环岛邮路</h2>
    <p>已寄 ${j.total} / ${stops.length} 封 · 到访 ${j.visited} / 7 站 · ${journeyText(j)}</p>
    <div class="postmarks">${groups.map((g,i)=>btn("zone",`<i>${jp(g.symbol)}</i><b>${g.title}</b>${letters(g)}<small>${j.counts[i]} / ${g.stops.length} 封</small>`,
    [j.counts[i]?"lit":"",i>0&&j.counts[i]&&j.counts[i-1]?"joined":""].join(" "),i)).join("")}</div>
    <p class="hint">每站寄出一封信就会点亮。相邻两站都亮了，邮路便会连起来。点邮戳选下一封。</p>
  </section>`;
}
function home(){
  const session=p.session&&!p.session.done?p.session:null, st=stops[session?.stop??p.cursor],z=groups[st.zone],d=P.scheduled(p);
  const j=P.journey(p),upcoming=P.upcoming(p);
  const cards=groups.map(g=>{
    const n=j.counts[g.zone],done=n===g.stops.length;
    const text=`${g.title} · ${g.subtitle} · 已寄 ${n} / ${g.stops.length} 封`;
    return `<button class="pin z${g.zone} ${st.zone===g.zone?"current":""} ${n?"lit":""} ${done?"visited":""}" data-act="zone" data-id="${g.zone}" style="--x:${g.x}%;--y:${g.y}%;--pin:${g.color};--mailed:${100*n/g.stops.length}%" aria-label="${text}" title="${text}"><b>${done?icon("check",20):jp(g.symbol)}</b><span>${g.title}</span></button>`;
  }).join("");
  const action=(act,ico,title,desc)=>btn(act,`<i>${icon(ico,25)}</i><span><b>${title}</b><small>${desc}</small></span>`,"quick");
  wrap(`<section class="map-frame"><div class="map" aria-label="点选岛上的地点进入课程">
    ${routeArt(j)}
    ${cards}<div class="seagulls" aria-hidden="true"><svg viewBox="0 0 94 45" fill="none" stroke="ivory" stroke-width="3.3" stroke-linecap="round"><path d="M5 14q15-4 22 7Q34 7 48 8M43 33q9-3 17 4 7-10 15-9M68 6q6-2 11 4 5-6 11-5"/></svg></div>
    <div class="petals">${Array.from({length:8},(_,i)=>`<i style="--i:${i}"></i>`).join("")}</div>
    ${btn("nav",`<span>${j.visited} / 7 站</span> ${journeyText(j)} ›`,"atlas-banner","daily")}
  </div><div class="ticket"><div class="ticket-bird">${sprite()}</div><div class="ticket-copy"><small>${session?`未寄出的信 · ${session.index+1} / ${session.steps.length}`:`${z.title} · ${z.subtitle}`}</small><h1>${esc(session?.title||st.title)}</h1><p>${session?session.selected.slice(0,6).map(k=>jp(k)).join(" "):st.ids.slice(0,5).map(k=>jp(k)).join(" ")}</p></div>
    ${btn("continue",icon("mail",23)+(session||p.cleared.length?"继续冒险":"开始冒险"),"primary launch")}</div></section>
    <section class="quickbar">${action("due","replay","今日复习",d.length?`${d.length} 封回信待收`:upcoming?dueText(upcoming.due):"暂无到期 · 可温习")}${action("detectives","glass","易混特训","绳结与笔锋")}${action("listen","ear","听力挑战","捉住声音精灵")}</section>`);
}
function zone(id){
  zoneId=id;const g=groups[id];
  const buttons=g.stops.map(s=>btn("start",`<span class="num">${p.cleared.includes(s.n)?icon("check",18):`${g.stops.indexOf(s)+1}`}</span><span><b>${s.title}</b><small>${s.kind==="beat"?"听音跟拍":s.kind==="scene"?"读招牌，选商品":s.ids.map(k=>jp(k)).join("　")}</small></span>`,p.cleared.includes(s.n)?"stop cleared":"stop",s.n)).join("");
  dialog(g.title,`<div class="sliver" style="background-position:${g.x}% ${g.y}%"><span>${g.subtitle} · 已寄 ${P.journey(p).counts[g.zone]} / ${g.stops.length} 封</span></div>${letters(g)}<div class="stack">${buttons}</div>`,"zone");
}
function practice(){
  const entries=[
    ["morph","knot","图形变身","动手把故事变成字"],["read","eye","看字读音","先回想，再选读音"],["listen","ear","精灵捕捉","听声音找字"],["pair","merge","镜像连线","平假名找片假名"],
    ["write","write","修复与默写","六种练笔方式"],["detect","glass","假名侦探","辨认相似的笔画"],["mark","bolt","浊点实验室","两点或一个圈"],["fuse","flower","拗音工坊","小假名合成一拍"],
    ["beat","train","节奏列车","促音、长音和拨音"],["scene","shop","海边商店街","读懂菜单和路牌"]
  ];
  wrap(`<div class="spread"><h1>自由练习</h1><p class="sub">选一处停靠，寄出一封短短的信。</p>
    <section class="practice-list">${entries.map(([kind,ic,title,desc])=>btn("practice",`<span class="badge">${icon(ic,27)}</span><span><b>${title}</b><small>${desc}</small></span>`,"exercise",kind)).join("")}</section>
    <div class="mini-note">${icon("book")}想单独练一个字？${btn("nav","去图鉴选字","link","atlas")}</div></div>`);
}
function setup(mode){
  if(mode==="detect"){detectives();return}
  const valid=stops.filter(s=>["mark","fuse","beat","scene"].includes(mode)?s.kind===mode:s.zone<5);
  const sList=valid.map(s=>`<option value="${s.n}">${groups[s.zone].subtitle} · ${s.title}　${s.ids.join(" ")}</option>`).join("");
  const first=valid.some(s=>s.n===lessonAt)?lessonAt:valid[0].n;
  const special=["beat","scene"].includes(mode);
  dialog("选择练习范围",`<label class="field">邮路<select id="chosen"><option value="all">全部${special?"关卡":"假名"} · 随机抽取</option>${sList}</select></label>
    ${mode==="write"?`<label class="field">练笔方式<select id="form">${G.forms.map((x,i)=>`<option value="${x}">${G.formText[i]}</option>`).join("")}</select></label>`:""}
    ${!special?`<label class="field">题量<select id="quantity">${[5,10,15].map(n=>`<option value="${n}">${n} 题</option>`).join("")}</select></label>`:""}
    <p class="hint">${special?"每站包含不同场景，可重复挑战。":"优先练习薄弱字；同一个小组会打乱顺序再来。"}</p>
    ${btn("begin",icon("play",18)+"出发","primary full",mode)}`,"setup");
  $("#chosen").value=String(first);
}
function detectives(){
  const weak=P.confusion(p).filter(x=>x.n>=2).slice(0,5);
  const items=G.pairGroups.map((g,i)=>btn("start",`${jp(g.ids.join("  ·  "))}<small>${g.ids.length===3?"三字":"两字"}对照</small>`,"choice-item",stops.find(s=>s.kind==="detect"&&s.start===i).n));
  dialog("假名侦探",`${weak.length?`<h3>你常掉进的陷阱</h3>${weak.map(x=>btn("special",`${jp(x.id+" / "+x.other)}<small>混淆 ${x.n} 次</small>`,"choice-item priority",x.id+"|"+x.other)).join("")}`:""}
    <p class="hint">拨动笔画、寻找不同，再靠声音认出来。</p>
    <div class="duos">${items.join("")}</div>`,"detectives");
}
function atlas(){
  const labels=["基础 46","浊音 20","半浊音 5","拗音 33"];
  wrap(`<div class="spread"><h1>假名图鉴</h1><p class="sub">${Object.keys(p.chars).length} / 208 位岛民相遇过 · 点击邮票开始单字练习</p>
    <div class="row split">${["平假名","片假名"].map((name,k)=>btn("atlasScript",name,atlasState.script===k?"on":"",k)).join("")}</div>
    <div class="chips">${labels.map((l,i)=>btn("atlasTab",l,i===atlasState.tab?"on":"",i)).join("")}</div>
    <input type="search" id="search" placeholder="输入假名或罗马音，搜索全图鉴" aria-label="搜索全图鉴" value="${esc(atlasState.query)}">
    <div id="sheets"></div><p class="hint">○ 未相遇　苗 初识　叶 熟悉　木 独立辨认　花 跨日巩固　星 长期记住</p></div>`);
  sheets();
}
function sheets(){
  const {tab,script,query}=atlasState;
  const found=all.filter(id=>{const c=by[id];if(query)return id.includes(query)||c.rom.startsWith(query.toLowerCase())||c.h==="を"&&query.toLowerCase()==="wo";return c.k===script&&Math.max(0,c.zone-1)===tab});
  $("#sheets").innerHTML=found.length?`<div class="collection ${tab===3?"triples":""}">${found.map(id=>btn("detail",`${markLevel(id)}${jp(id)}<small>${by[id].rom}</small>`,p.chars[id]?"found":"",id)).join("")}</div>`:`<p class="quiet">没有找到这个读音，试试输入 shi 或 ぬ。</p>`;
}
function detail(id){
  const c=by[id],s=p.chars[id]||P.char(),t=P.stats(s),conf=Object.entries(s.mistakes).sort((a,b)=>b[1].n-a[1].n)[0];
  dialog(`${jp(id)}　${c.rom} · ${G.levels[P.stage(s)]}`,`<section class="detail"><div class="detail-top">${miniArt(id)}<div><b>${c.title}</b><p>${c.hint}</p>${sound(id)} ${btn("detail",jp(c.peer),"twin",c.peer,"查看另一种字形")}</div></div>
  ${c.note?`<p class="note">${c.note}</p>`:""}${wordCard(c)}
  <div class="chips">${[["morph","变身"],["listen","听辨"],["pair","连线"],["write","练字"],...(c.mark?[["mark","浊点"]]:c.small?[["fuse","融合"]]:[])].map(([m,l])=>btn("solo",l,"",m+"|"+id)).join("")}</div>
  <div class="statsline"><b>正确 ${t.ok} / ${t.n}</b><span>${s.last?`上次 ${niceDate(s.last)}`:"还没有练习"}</span></div>
  ${P.skills.map(k=>`<div class="statrow"><span>${G.skills[k]}</span><b>${pct(s[k].ok,s[k].n)}</b><span>${s[k].n?(s[k].ms/s[k].n/1000).toFixed(1)+" 秒":"—"}</span><small>${s[k].n?dueText(s[k].due):"尚未测验"}</small></div>`).join("")}
  ${conf?btn("special",`专项练习 ${jp(id+" / "+conf[0])} · ${conf[1].n} 次混淆`,"link",id+"|"+conf[0]):""}</section>`,"detail");
}
function daily(){
  const day=p.days[P.dayKey(Date.now())]||P.today(),levels=G.levels.map((_,i)=>all.filter(k=>P.stage(p.chars[k])===i).length),due=P.scheduled(p),weak=P.confusion(p).slice(0,4);
  wrap(`<div class="spread journal"><div class="journal-head"><div><small>${niceDate(Date.now())} · 海岛通信</small><h1>今天的旅行手账</h1><p>${day.runs?`寄出 ${day.runs} 封信。休息一下也没关系。`:"每一封信，都带着一个声音。"}</p></div>${sprite(day.runs?"happy":"normal")}</div>
  <div class="numbers">${[[day.studied.length,"接触假名"],[day.n,"完成作答"],[pct(day.ok,day.n),"含书写自评"],[time(day.ms),"作答用时"]].map(([n,l])=>`<span><b>${n}</b><small>${l}</small></span>`).join("")}</div>
  ${postRoute()}
  <h2>留在记忆里的声音</h2><div class="ruler">${levels.map((n,i)=>n?`<i class="l${i}" style="width:${100*n/all.length}%"></i>`:"").join("")}</div>
  <div class="levelgrid">${levels.map((n,i)=>`<span><i class="lv l${i}">${i?symbols[i]:"○"}</i>${G.levels[i]} <b>${n}</b></span>`).join("")}</div>
  <p class="hint">只有隔天还能读、听、互换和默写，才能开花。多次间隔回忆，复习间距达到两周，才会点亮星星。写字成绩由你自己核对。</p>
  <h2>回信日程</h2>
  <p class="hint">FSRS-6 按读音、听辨、平片互换和书写分别安排复习。目标记忆率为 90%。错题记为「忘记」，答对后可按回忆难度调整；猜对也可以点「忘记」，不改变答题记录。</p>
  ${scheduleNote()}
  <div class="row">${btn("due",icon("replay")+(due.length?`复习 ${due.length} 个到期假名`:Object.keys(p.chars).length?"轻松温习":"寄出第一封信"),"primary")}</div>
  ${weak.length?`<h2>容易混淆的字</h2>${weak.map(x=>btn("special",`${jp(x.id+" / "+x.other)}<small>混淆 ${x.n} 次</small>`,"choice-item",x.id+"|"+x.other)).join("")}`:""}
  ${day.studied.length?`<h2>今天遇见</h2><div class="chips">${day.studied.map(id=>btn("detail",jp(id),"",id)).join("")}</div>`:""}</div>`);
}
function scheduleNote(){
  const u=P.upcoming(p);
  return u?`<p class="next-post">${icon("mail",19)} 下次来信 · ${jp(u.id)} ${G.skills[u.skill]} · ${dueText(u.due)}</p>`:"";
}
function prefs(){
  const toggle=(key,label)=>`<label class="switch">${label}<input type="checkbox" data-pref="${key}"${p.prefs[key]?" checked":""}></label>`;
  dialog("邮局设置",`${toggle("sfx","游戏音效")}${toggle("music","背景音乐")}${toggle("reduced","减少动画")}
    <label class="switch">发音与音乐音量<input type="range" min="0.05" max="1" step=".05" value="${p.prefs.volume}" data-pref="volume"></label>
    <h3>随身存档</h3><p class="hint">进度只保存在当前浏览器。换设备前请导出备份。游戏不读写原课程的进度。</p>
    <div class="row">${btn("export",icon("save")+"导出","pale")}${btn("import",icon("restore")+"导入","pale")}</div>
    <h3>离线旅途</h3><p class="hint" id="offline-note">安装在本机的网页直接使用本地音频。离线缓存需要 localhost 或 HTTPS；部分例词会调用本机日语语音。</p>
    ${btn("cache","缓存课程与发音","pale","")}
    <p class="hint"><a href="../index.html">返回原版假名小邮局</a> · <a href="../audio-credits.html">音频来源与许可</a> · <a href="./fsrs-license.txt">FSRS 许可</a></p>`,"prefs");
}
function download(){
  const url=URL.createObjectURL(new Blob([JSON.stringify(p,null,2)],{type:"application/json"}));
  const a=document.createElement("a");a.href=url;a.download="寄声岛-"+P.dayKey(Date.now())+".json";document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),4000);
}
async function restore(file){
  if(!file)return;
  try{
    if(file.size>5000000)throw Error();
    const data=P.validate(JSON.parse(await file.text()));
    confirmGame("导入旅行存档",`备份里有 ${Object.keys(data.chars).length} 个假名。只替换寄声岛进度，不影响旧课程。请先保存现有进度。`,"确认导入",()=>{p=data;protect=false;settings();save();show("home");toast("旅行存档已载入。")});
  }catch{toast("备份格式或版本无效，原进度未改动。")}
  $("#restore").value="";
}
const captions={morph:"图形变身",read:"读音邮戳",listen:"精灵捕捉",pair:"镜像连线",mark:"浊点实验室",fuse:"拗音工坊",write:"假名修复师",beat:"节奏列车",scene:"商店街",spot:"寻找不同",detect:"假名侦探"};
function step(kind,id,extra={}){
  const s={kind,id,...extra},c=by[id];
  if(["listen","read","pair"].includes(kind)){
    const o=s.other||P.confusion(p).find(x=>x.id===id)?.other;
    s.options=G.options(id,4,o,kind!=="pair");
  }
  if(kind==="write"&&!s.form)s.form=(p.chars[id]?.write.ok||0)>=2?"glimpse":"trace";
  return s;
}
function routeSteps(st){
  const {ids,kind}=st;
  if(kind==="beat"||kind==="scene")return ids.map((id,i)=>step(kind,id,{index:st.start+i}));
  if(kind==="detect")return detectiveSteps(ids);
  const steps=[];
  for(const [i,id] of ids.entries()){
    if(P.stage(p.chars[id])<3)steps.push(step("morph",id));
    if(kind!=="morph")steps.push(step(kind,id));
    steps.push(step(i%2?"listen":"read",id));
    if(i>0)steps.push(step("pair",ids[i-1]));
  }
  steps.push(step("pair",ids.at(-1)));
  jumbled(ids).forEach(id=>steps.push(step(ids.indexOf(id)%2?"read":"listen",id)));
  jumbled(ids).sort((a,b)=>(p.chars[a]?.write.ok||0)-(p.chars[b]?.write.ok||0)).slice(0,2).forEach(id=>steps.push(step("write",id)));
  return steps;
}
function detectiveSteps(ids){
  const out=[step("detect",ids[0],{options:ids})];
  for(const id of jumbled(ids)){
    const other=choice(ids.filter(x=>x!==id));out.push(step("spot",id,{options:jumbled(ids),other}));
  }
  for(const id of jumbled(ids)){
    const other=choice(ids.filter(x=>x!==id));
    out.push(step(G.norm(id)===G.norm(other)?"pair":"listen",id,{other}));
  }
  return out;
}
function begin(title,steps,stop=null){
  if(!steps.length){toast("这个分组暂时没有练习。");return}
  const go=()=>{
    p.session={title,stop,index:0,steps,result:{n:0,ok:0,errors:[]},selected:[...new Set(steps.map(s=>s.id))],flagged:[],elapsed:0,done:false};
    save();show("play");
  };
  if(p.session&&!p.session.done)confirmGame("换一段旅途？","会替换正在进行的这轮练习；已经完成的作答记录仍然保留。","开始新一轮",go);
  else go();
}
function start(n){
  const st=stops[n];lessonAt=n;
  begin(st.title,routeSteps(st),n);
}
function custom(mode){
  const n=$("#chosen").value,st=n==="all"?null:stops[+n],form=$("#form")?.value,count=+($("#quantity")?.value||5);
  if(st)lessonAt=st.n;
  if(["beat","scene"].includes(mode)){
    const list=st?routeSteps(st):jumbled(stops.filter(x=>x.kind===mode).flatMap(routeSteps)).slice(0,5);
    begin(captions[mode],list);return;
  }
  const pool=st?st.ids:all.filter(id=>mode==="mark"?!!by[id].mark:mode==="fuse"?!!by[id].small:true);
  let ids=[];while(ids.length<count)ids.push(...jumbled(pool));
  begin(captions[mode],ids.slice(0,count).flatMap(id=>mode==="morph"?[step(mode,id),step("read",id)]:[step(mode,id,form?{form}:{})]));
}
function reviewDue(){
  const due=P.scheduled(p).slice(0,10),old=Object.keys(p.chars);
  if(due.length)begin("今日复习",due.map(x=>step(P.weakest(p,x.id),x.id)));
  else if(old.length)begin("轻松温习",jumbled(old).slice(0,6).map(id=>step(P.weakest(p,id),id)));
  else start(p.cursor);
}
function solo(id,kind){
  if(kind==="write"){
    dialog("练习 "+jp(id),`<div class="stack">${G.forms.map((f,i)=>btn("form",G.formText[i],"pale",id+"|"+f)).join("")}</div>`);return;
  }
  begin(captions[kind],kind==="morph"?[step(kind,id),step("read",id),step("listen",id),step("pair",id)]:[step(kind,id)]);
}
function repeatWrong(r,s,other){
  if(s.retry||r.flagged.includes(s.id)||r.flagged.length>=10)return;
  r.flagged.push(s.id);
  const pool=all.filter(x=>x!==s.id&&by[x].zone===by[s.id].zone&&by[x].k===by[s.id].k);
  while(r.steps.length-r.index<3){
    const id=choice(pool);r.steps.push(step("read",id,{retry:true}));
  }
  const opts=other&&by[other]?{retry:true,other}:{retry:true};
  const special=["scene","beat"].includes(s.kind);
  const alt=s.kind==="listen"?"pair":"listen";
  const gapStep=()=>step("read",choice(pool),{retry:true});
  let at=r.index+3;
  while(at<r.steps.length&&(r.steps[at-1].id===s.id||r.steps[at]?.id===s.id))at++;
  if(r.steps[at-1].id===s.id){r.steps.splice(at,0,gapStep());at++}
  r.steps.splice(at,0,special?{...s,retry:true}:step(alt,s.id,opts));
  if(r.steps.at(-1).id===s.id)r.steps.push(gapStep());
  r.steps.push(special?{...s,retry:true}:step(s.kind==="write"?"write":"read",s.id,opts));
}
const bigSmall={"ゃ":"や","ゅ":"ゆ","ょ":"よ","ャ":"ヤ","ュ":"ユ","ョ":"ヨ"};
function miniArt(id){
  const c=by[id],d=c.path||by[c.base]?.path||by[by[c.base]?.base]?.path;
  return `<svg class="glyphart" aria-label="${esc(c.title)}" viewBox="0 0 106 100"><circle cx="50" cy="50" r="44" fill="#fae6ac"/>
    <g${c.small?' transform="translate(0 4) scale(.76)"':""}><path class="inkpath" d="${esc(d||"")}" pathLength="1" fill="none" stroke="#337a78" stroke-width="5.3" stroke-linecap="round" stroke-linejoin="round"/>
    ${c.mark||by[c.base]?.mark?`<text x="72" y="33" font-size="30" font-weight="800" fill="#c85436">${c.mark||by[c.base].mark}</text>`:""}</g>
    ${c.small?`<text x="64" y="83" font-size="33" font-weight="800" fill="#c85436">${c.small}</text>`:""}
    ${id==="ぬ"?'<path class="nuTie" d="M77 52C87 85 48 81 57 65Q65 56 87 78" pathLength="1" fill="none" stroke="#d55e38" stroke-width="5.8" stroke-linecap="round"/>':""}
    </svg>`;
}
function wordCard(c){
  return `<div class="wordcard">${drawing(c.art)}<span><b>${jp(c.word)}</b><small>${c.zh}</small></span>${A.file(c.word,true)?sound(c.word,"听例词",true):sound(c.word,"系统朗读",true)}</div>`;
}
function morphView(s){
  const c=by[s.id],knot=s.id==="ぬ",past=P.stage(p.chars[s.id])>=2;
  const deco=s.id==="あ"?"cat":knot?"dog":(s.id==="い"?"fish":c.art);
  return `<h1>${past?"先试着想起它的声音":c.title}</h1>
    <div class="morphstage ${past?"recall":""} ${knot?"knot":""}" id="morph">
    <button class="morph-card" data-act="reveal" aria-label="${knot?"打个绳结":"图形变身"}"><div class="drawing">${miniArt(s.id)}<div class="sidekick">${drawing(deco)}</div></div>
      <div class="trueglyph">${jp(s.id)}<strong>${c.rom}</strong></div></button>
    </div>
    <div id="beforeReveal"><p class="story">${past?"在心里读一遍，再翻回故事。":c.hint}</p>
    <div class="pull"><span class="pull-fill"></span><input type="range" aria-label="拖动变身" min="0" max="100" value="0" id="scrub"><small>${knot?"向右拉紧绳结":"拖动滑块，唤醒精灵"}</small></div>
    ${btn("reveal",icon(knot?"knot":"flower")+(past?"翻回故事":knot?"打个绳结":"让它变身"),"primary")}</div>
    <div id="afterReveal" hidden><div class="row centered">${sound(s.id,"再听一遍")}${btn("reverse",icon("replay",18)+"再玩一次","quietbtn")}</div>
    <p class="story">${past?c.hint+" ":""}${c.note||`同一个声音：${jp(s.id)} 与 ${jp(c.peer)}`}</p>${wordCard(c)}
    ${btn("learn",icon("check",18)+"我记住了","primary full")}</div>`;
}
function reveal(){
  if(!active||active.kind!=="morph")return;
  if(transient.flipped){reverse();return}
  transient.flipped=true;const id=active.id,m=$("#morph");
  m.classList.add("flipped");m.style.setProperty("--m","1");
  $("#beforeReveal").hidden=true;$("#afterReveal").hidden=false;
  A.fx("tap");A.play(id);
}
function reverse(){
  A.stop();transient.flipped=false;$("#morph").classList.remove("flipped");$("#morph").style.setProperty("--m","0");
  $("#scrub").value=0;$("#beforeReveal").hidden=false;$("#afterReveal").hidden=true;
}
function diff(id,peer){
  const group=G.pairOf(id,peer);
  if(group)return group.text;
  const c=by[id],d=by[peer];
  if(!d)return c.note||c.hint;
  if(c.h===d.h)return `${id} 和 ${peer} 同音，分属平、片假名。`;
  return `${id}（${c.rom}）：${c.title}。${peer}（${d.rom}）：${d.title}。`;
}
function clue(id){
  const group=G.pairOf(id);return group?group.cues[group.ids.indexOf(id)]:by[id].title;
}
function compareArt(id){
  const c=by[id],sweep={シ:["M18 19l19 9M12 43l20 8","M17 83Q66 73 86 25"],ン:["M15 22l21 13","M15 83Q65 74 87 25"],ツ:["M15 21l9 20M43 13l7 22","M83 17Q77 69 29 86"],ソ:["M17 18l10 25","M82 16Q77 69 29 86"]}[id];
  const pos={"ぬ":[69,70],"め":[69,70],"る":[58,75],"ろ":[58,75],"あ":[77,26],"お":[77,26],"ね":[70,73],"れ":[70,73],"わ":[70,73],"は":[68,26],"ほ":[68,26],"た":[71,67],"な":[71,67],"マ":[46,56],"ム":[46,77],"ユ":[24,78],"コ":[24,78],"ス":[52,55],"ヌ":[52,55],"い":[68,58],"り":[68,58],"ク":[66,40],"ケ":[66,40],"さ":[47,32],"き":[47,32],"ち":[55,60]}[id]||[48,24];
  return `<div class="contrast-art">${sweep?`<svg viewBox="0 0 100 100"><g fill="none" stroke-linecap="round" stroke-linejoin="round" stroke-width="7"><path stroke="#2d4e54" d="${sweep[0]}"/><path stroke="#c4462e" opacity=".2" d="${sweep[1]}"/><path class="penstroke" pathLength="1" stroke="#d45335" d="${sweep[1]}"/></g>
    <circle fill="#d95a35" r="4.5"><animateMotion path="${sweep[1]}" dur="2.1s" repeatCount="indefinite"/></circle></svg>`:`${jp(id)}<i class="loupe" style="left:${pos[0]}%;top:${pos[1]}%"></i>`}</div>`;
}
function detectView(s){
  const ids=s.options;
  const grp=G.pairOf(ids[0],ids[1]);
  const note=grp?.text||diff(...ids);
  return `<h1>找出关键的一笔</h1><p class="sub">${note}</p><div class="contrast-pair">${ids.map(k=>btn("inspect",`${compareArt(k)}<b>${jp(k)} · ${by[k].rom}</b><small>${grp?.cues[grp.ids.indexOf(k)]||by[k].title}</small>`,"contrast-btn",k)).join("")}</div>
    <div class="inspector" id="inspector">${helper("听一听每个字，仔细看红色的笔迹。")}</div>
    ${btn("investigated","开始辨认","primary full")}`;
}
function readView(s){
  const c=by[s.id],familiar=P.stage(p.chars[s.id])>=2;
  return `<h1>给这封信盖上读音</h1><div class="stampcard">${jp(s.id,"largechar")}</div>
    <form id="typeform"><label for="roman">先在心里读出来，或直接输入罗马音</label><div class="typebox"><input id="roman" autocomplete="off" autocorrect="off" autocapitalize="off" placeholder="输入读音" maxlength="12"><button type="submit" class="pale">核对</button></div></form>
    ${familiar?btn("options","看看读音邮戳","link"):""}<div class="answers" id="opts"${familiar?" hidden":""}>${s.options.map((id,i)=>btn("answer",`<small>${i+1}</small><b>${by[id].rom}</b>`,"answer",id)).join("")}</div>`;
}
function listenView(s){
  return `<h1>捉住刚刚发声的精灵</h1>${btn("say",`${icon("sound",26)}<span>再听一次</span>`,"primary waveplay",s.id)}
    <div class="meadow">${s.options.map((id,i)=>btn("answer",`${sprite("normal",["#fff6cf","#d5eddc","#ffebdb","#dcebf5"][i])}${jp(id)}<kbd>${i+1}</kbd>`,"spirit s"+i,id)).join("")}</div>
    <p class="hint">轻点精灵，也可以按数字键。空格重听。</p>`;
}
function pairView(s){
  return `<h1>帮它找到镜子里的自己</h1>
    <div class="mirror"><svg id="thread" viewBox="0 0 100 100" preserveAspectRatio="none"><path d="" stroke="#c66041" fill="none" stroke-width="1.4" stroke-dasharray="3 1.6"/></svg>
    <div class="mirror-base"><div class="source" data-link="1">${jp(s.id)}<i></i></div></div>
    <div class="mirror-dest">${s.options.map((k,i)=>btn("answer",`<i></i>${jp(by[k].peer)}<kbd>${i+1}</kbd>`,"mirror-opt",k)).join("")}</div></div>
    <p class="hint">从左边拉一根线，或轻点右边的${by[s.id].k?"平":"片"}假名。</p>`;
}
function spotView(s){
  const g=G.pairOf(s.id,s.other),cue=g?.cues[g.ids.indexOf(s.id)]||by[s.id].hint;
  return `<h1>哪一个符合线索？</h1><div class="detective-cue">${icon("glass",30)} ${cue}</div>
    <div class="spots">${s.options.map((k,i)=>btn("answer",jp(k)+`<kbd>${i+1}</kbd>`,"spot",k)).join("")}</div><p class="hint">看清笔锋，再盖下邮戳。</p>`;
}
function assemblyView(s){
  const c=by[s.id],fusion=s.kind==="fuse";
  const parts=fusion?(c.k?["ャ","ュ","ョ",bigSmall[c.small]]:["ゃ","ゅ","ょ",bigSmall[c.small]]):["゛","゜"];
  return `<h1>${fusion?"找一位小搭档":"给声音戴顶帽子"}</h1>
    <div class="row centered"><b class="target-rom">目标 / ${c.rom}</b>${sound(s.id,"听目标")}</div>
    <div class="assembly ${fusion?"fuse":"mark"}"><div class="base">${jp(c.base)}<div class="dropzone" data-drop="1">+</div></div></div>
    <div class="parts">${parts.map((x,i)=>btn("place",`${jp(x)}<small>${fusion?i===3?"大字":"小字":i===0?"浊点":"半浊点"}</small>`,"part",x)).join("")}</div>
    <p class="hint">把${fusion?"搭档":"小帽子"}拖进虚线圈，或直接点选。</p>
    ${fusion?btn("contrastSize","听大小两种读法","link",c.id):sound(c.base,"听变化前")}`;
}
function sceneView(s){
  const x=G.scenes[s.index];
  transient.shelf=jumbled([x.word,...x.others]);
  return `<h1>${x.place}</h1><div class="errand">${drawing(x.art)}<span>${x.cue}</span></div>
    <div class="shop"><div class="awning"></div><div class="shelf">${transient.shelf.map((k,i)=>btn("order",`${jp(k)}<small>札 ${i+1}</small>`,"product",k)).join("")}</div>
    <span>海 の 商 店 街</span></div><p class="hint">选中要找的招牌，完成委托。</p>`;
}
function beatView(s){
  const song=G.songs[s.index];
  return `<h1>${jp(song.word)} · ${song.zh}</h1>
    <div class="stations">${song.parts.map((x,i)=>`<span data-beat="${i}">${jp(x)}<small>${i+1}</small></span>`).join("")}</div>
    <p class="story">${song.note}</p><div class="row centered">${btn("song",icon("sound")+"听原词","pale")}${btn("demo",icon("train")+"示范节拍","pale")}</div>
    <button class="drum" data-act="tap"><b>咚</b><small>点击或空格</small></button>
    <div id="rhythm" role="status">跟着拍点敲 ${song.parts.length} 下，第一拍由你开始。</div>`;
}
function writeView(s){
  const c=by[s.id], f=s.form||"trace", cue=G.formText[G.forms.indexOf(f)],canHear=f==="sound"||f==="independent";
  const ambiguous=["お","を","じ","ぢ","ず","づ"].includes(c.h);
  const prompt=f==="picture"?`<div class="mini-clue">${miniArt(s.id)}<b>${c.title}</b></div>`:
    canHear?`<div class="row centered">${f==="sound"?sound(s.id,"再听一次"):`<b>读音：${c.rom}</b>`}${ambiguous?`<span>例词：${jp(c.word)}</span>`:""}</div>`:f==="glimpse"?"<p class='sub'>看清字形，等它消失后再写。</p>":"";
  return `<h1>${cue} · ${G.script(c.k)}</h1>${prompt}<div class="paper ${f}" id="writing">
    <div class="ghost">${jp(s.id,c.small?"twowide":"")}</div><canvas id="ink" width="720" height="720" aria-label="手写区域"></canvas><div class="overlay">${jp(s.id,c.small?"twowide":"")}</div></div>
    <div id="write-actions" class="row centered">${btn("erase",icon("replay",18)+"重写","pale")}${btn("compare",icon("eye",18)+"和范字对照","primary")}</div>
    <p class="hint">在方格里书写。红色叠字只供自评，不做机器打分。</p>`;
}
function play(){
  const r=p.session;if(!r||r.done||!r.steps[r.index]){show("home");return}
  active=r.steps[r.index];const s=active;
  const render={morph:morphView,listen:listenView,read:readView,pair:pairView,detect:detectView,spot:spotView,mark:assemblyView,fuse:assemblyView,write:writeView,scene:sceneView,beat:beatView};
  const g=groups[r.stop!==null?stops[r.stop].zone:by[s.id].zone];
  const heading=r.stop===null?r.title.replace(/ · [ぁ-ヿ]+$/u,""):g.title+" · "+g.subtitle;
  main.innerHTML=`<div class="play-shell" style="--zone:${g.color};--bx:${g.x}%;--by:${g.y}%">
    <header>${btn("nav",icon("back"),"round","home","保存并返回地图")}<div class="travelhead"><b>${esc(heading)}</b><div class="meter"><i style="width:${100*(r.index+1)/r.steps.length}%"></i></div></div><small>${r.index+1} / ${r.steps.length}</small>${btn("settings",icon("settings"),"round","","声音与存档")}</header>
    <section class="postcard ${s.kind}"><div class="postbar">${icon(g.icon,18)} ${captions[s.kind]}${s.retry?" · 回寄复习":""}<i></i><small>${g.title}</small></div><div id="scene">${render[s.kind](s)}</div></section></div>`;
  window.scrollTo(0,0);transient.started=Date.now();
  if(s.kind==="write")initWriting(s);
  if(s.kind==="listen"||s.kind==="mark"||s.kind==="fuse"||s.kind==="write"&&s.form==="sound")A.play(s.id);
}
function initWriting(s){
  const canvas=$("#ink"),ctx=canvas.getContext("2d");ctx.lineWidth=20;ctx.strokeStyle="#203f50";ctx.lineCap="round";ctx.lineJoin="round";let drawing=false;
  const pos=e=>{const r=canvas.getBoundingClientRect();return [(e.clientX-r.left)*720/r.width,(e.clientY-r.top)*720/r.height]};
  if(s.form==="glimpse")defer(()=>$("#writing")?.classList.add("hidden-cue"),1800);
  canvas.onpointerdown=e=>{
    if(transient.compared)return;
    drawing=true;transient.ink=true;canvas.setPointerCapture(e.pointerId);
    if(s.form==="glimpse")$("#writing").classList.add("hidden-cue");
    const [x,y]=pos(e);ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x+.01,y+.01);ctx.stroke();
  };
  canvas.onpointermove=e=>{if(!drawing||transient.compared)return;ctx.lineTo(...pos(e));ctx.stroke()};
  canvas.onpointerup=canvas.onpointercancel=()=>drawing=false;
}
function compare(){
  if(!transient.ink){toast("先在方格中写一笔，再看对照。");return}
  transient.compared=true;$("#writing").classList.add("compared");A.play(active.id);
  $("#write-actions").innerHTML=btn("erase","重写","pale")+btn("self","还要练","pale","no")+btn("self","写对了","primary","yes");
}
function songPlay(){
  const song=G.songs[active.index];if(song.word==="きや")A.play(["き","や"]);else A.play(song.word,true);
}
const gap=620;
function rhythmDemo(){
  if(transient.taps?.length||transient.demo)return;
  A.stop();transient.demo=true;const len=G.songs[active.index].parts.length;
  $("#rhythm").textContent="听一下每个拍点的位置。";
  for(let i=0;i<len;i++)defer(()=>{A.tone(i?660:880,220,.1);$(`[data-beat="${i}"]`).classList.add("on")},i*gap);
  defer(()=>{transient.demo=false;$$("[data-beat]").forEach(b=>b.classList.remove("on"));$("#rhythm").textContent="轮到你了。每个拍点敲一下。"},len*gap);
}
function tap(){
  if(transient.demo||transient.lock)return;
  const t=performance.now(),song=G.songs[active.index],len=song.parts.length;
  const taps=transient.taps??=[];
  if(taps.length&&t-taps.at(-1)<110)return;
  if(taps.length&&t-taps.at(-1)>gap*2){$$("[data-beat]").forEach(el=>el.classList.remove("on","cue"));taps.length=0;transient.bars=(transient.bars||0)+1}
  if(!taps.length){
    A.stop();const n=transient.bars||0;
    for(let i=1;i<len;i++)defer(()=>{if(n!==(transient.bars||0)||transient.lock)return;$(`[data-beat="${i}"]`)?.classList.add("cue");A.tone(880,140,.045)},i*gap);
  }
  A.tone(220,250,.14);$(`[data-beat="${taps.length}"]`).classList.add("on");
  taps.push(t);$("#rhythm").textContent=`${taps.length} / ${len} 拍`;
  if(taps.length===len){
    const avg=len<2?0:taps.slice(1).reduce((a,x,i)=>a+Math.abs(x-taps[i]-gap),0)/(len-1);
    transient.lock=true;defer(()=>score(avg<=210,null,avg<=210?"拍子稳稳落下。":"再慢一点，听清每一拍。"),170);
  }
}
function advance(){
  const r=p.session;
  r.index++;
  if(r.index>=r.steps.length){
    r.done=true;P.newDay(p,Date.now()).runs++;
    if(r.stop!==null){
      if(!p.cleared.includes(r.stop))p.cleared.push(r.stop);
      const next=stops.slice(r.stop+1).find(s=>!p.cleared.includes(s.n))||stops.find(s=>!p.cleared.includes(s.n));
      p.cursor=next?.n??0;
    }
  }
  save();
}
function next(){show(p.session?.done?"finish":"play")}
function finish(){
  const r=p.session;if(!r){show("home");return}
  const {n,ok,errors}=r.result,miss=[...new Set(errors)];
  A.fx("finish");
  main.innerHTML=`<div class="play-shell"><div class="postcard celebrate">${sprite("happy")}<div class="burst">${Array.from({length:14},(_,i)=>`<i style="--i:${i}"></i>`).join("")}</div>
    <small>寄声岛邮局 · ${niceDate(Date.now())}</small><h1>这一封，寄到了！</h1><p>${esc(r.title)}</p>
    <div class="numbers"><span><b>${ok} / ${n}</b><small>正确 · 含自评</small></span><span><b>${time(r.elapsed)}</b><small>作答用时</small></span></div>
    ${r.stop!==null?`<p class="finish-route">${groups[stops[r.stop].zone].title} · 已寄 ${P.journey(p).counts[stops[r.stop].zone]} / ${groups[stops[r.stop].zone].stops.length} 封 · ${journeyText(P.journey(p))}</p>${letters(groups[stops[r.stop].zone])}`:""}
    <h3>${miss.length?"下次来信再相遇":"这次收集到的声音"}</h3>
    <div class="chips centered">${(miss.length?miss:r.selected).map(id=>btn("detail",jp(id),"",id)).join("")}</div>
    <p class="hint">${miss.length?"可以先练错题，巩固刚才容易混淆的地方。":"隔天再认出来，才会开出新的记忆之花。"}</p>
    ${scheduleNote()}
    <div class="row centered">${btn("nav","回到地图","pale","home")}${miss.length?btn("errors",icon("replay")+"再练错题","primary"):r.stop!==null?btn("start",icon("mail")+"下一站","primary",p.cursor):btn("again",icon("replay")+"再来一轮","primary")}</div></div></div>`;
  window.scrollTo(0,0);
}
function alternate(id){
  const c=by[id];
  return c.small?[c.base,bigSmall[c.small],id]:c.mark==="゜"?[c.base,(c.base+"\u3099").normalize("NFC"),id]:[c.base,id];
}
function recallView(attempt,skill){
  if(!P.skills.includes(skill))return "";
  if(!attempt)return '<p class="hint">回寄练习 · 下次复习时间不变</p>';
  const {grade,choices,t}=attempt,card=choices[grade];
  const label=`FSRS · ${G.skills[skill]}`;
  if(!choices[2])return `<p class="next-post">${label} · 忘记 · ${intervalText(card.due-t)}后复习</p>`;
  return `<section class="recall" aria-label="调整复习间隔">
    <p>${label}<small>按回忆难度调整</small></p>
    <div class="grade-strip">${[1,2,3,4].map(g=>`<button data-act="rate" data-id="${g}" aria-pressed="${grade===g}">
      ${grades[g]}<small>${intervalText(choices[g].due-t)}</small></button>`).join("")}</div>
    <small aria-live="polite" id="recall-note">${grade===1?"按忘记安排，答题记录不变。":`已按「${grades[grade]}」安排。猜对了？选「忘记」。`}</small>
  </section>`;
}
function rateAnswer(id){
  const {attempt}=transient,grade=Number(id);
  if(!transient.scored||!attempt?.choices[grade])return;
  P.rate(attempt,grade);save();
  for(const b of $$(".grade-strip button"))b.setAttribute("aria-pressed",String(+b.dataset.id===grade));
  $("#recall-note").textContent=`已按「${grades[grade]}」安排，${intervalText(attempt.target.due-attempt.t)}后复习。`+(grade===1?"答题记录不变。":"");
}
function score(ok,other=null,detail=""){
  if(!active||transient.scored)return;
  transient.scored=true;
  const r=p.session,s=active,c=by[s.id],age=Math.min(180000,Math.max(0,Date.now()-transient.started));
  const skill=({mark:"read",fuse:"read",spot:"read"})[s.kind]||s.kind;
  transient.attempt=P.record(p,s.id,skill,ok,age,other,Date.now(),s.retry);
  r.elapsed+=Math.max(0,age);r.result.n++;
  if(ok)r.result.ok++;else{r.result.errors.push(s.id);repeatWrong(r,s,other)}
  advance();
  A.stop();A.fx(ok?"pass":"miss");
  const song=s.kind==="beat"?G.songs[s.index]:null,scene=s.kind==="scene"?G.scenes[s.index]:null,built=["mark","fuse"].includes(s.kind);
  const word=song||scene;
  const title=ok?"盖好邮戳啦！":"差一点，再看一眼";
  let body="";
  if(word){
    body=`<div class="answerword">${jp(word.word)}<b>${word.zh}</b></div><p class="story">${song?song.note:scene.cue}</p>${song?btn("song",icon("sound")+"听一遍","speak"):sound(word.word,"听一遍",true)}`;
    if(song)songPlay();else A.play(word.word,true);
  }else if(built){
    const size=c.small?bigSmall[c.small]:null,full=c.base+(size||"");
    const alt=c.small?`${jp(full)} · ${by[c.base].rom}-${by[size].rom}，两拍。${jp(c.id)} · ${c.rom}，一拍。`:`${jp(c.base)}（${by[c.base].rom}）加${c.mark==="゛"?"浊点":"半浊点"}，变成 ${jp(c.id)}（${c.rom}）。`;
    body=`<div class="fusion-result"><span>${jp(c.base)}</span><b>＋</b>${jp(c.small||c.mark)}<b>＝</b>${jp(c.id)}</div><p class="story">${alt}</p>
      ${btn("contrastSize",icon("sound")+"听变化前后","speak",s.id)}${wordCard(c)}`;
    A.play(alternate(s.id));
  }else if(!ok&&other&&by[other]){
    const render=k=>btn("say",`${compareArt(k)}<b>${jp(k)} · ${by[k].rom}</b>`,"contrast-btn",k);
    body=`<div class="contrast-pair short">${render(s.id)}${render(other)}</div>
       <p class="story">应选 ${s.kind==="read"?c.rom:s.kind==="pair"?jp(c.peer):jp(c.id)}。${diff(s.id,other)}</p>`;
    A.play(s.id);
  }else{
    body=`<div class="result-id">${jp(s.id)}<i>·</i>${jp(c.peer)}<b>${c.rom}</b>${sound(s.id,"")}</div>
      <p class="story">${s.kind==="spot"?clue(s.id):c.note||(!ok?c.hint:"")}</p>${wordCard(c)}`;
    A.play(s.id);
  }
  $("#scene").innerHTML=`<div class="feedback ${ok?"right":"wrong"}"><div class="result-header">${sprite(ok?"happy":"oops")}<h1>${title}</h1></div>
    ${detail?`<p class="hint">${esc(detail)}</p>`:""}${body}
    ${recallView(transient.attempt,skill)}
    ${btn("next",r.done?"打开收件箱":"下一步","primary full")}</div>`;
  window.scrollTo(0,0);
}
function place(part){
  if(!active||transient.scored||transient.lock)return;
  const c=by[active.id],fusion=active.kind==="fuse";
  if(!fusion&&part==="゜"&&!/[はひふへほ]/.test(G.hira(c.base))){
    score(false,null,"半浊点只给这组课程里的 は 行使用。");return;
  }
  const target=part==="゛"||part==="゜"?(c.base+(part==="゛"?"\u3099":"\u309a")).normalize("NFC"):c.base+part;
  const pass=target===active.id;
  $(".dropzone").textContent=part;$(".assembly").classList.add("joining");transient.lock=true;
  defer(()=>score(pass,!pass&&by[target]?target:null,pass?"":fusion&&bigSmall[c.small]===part?"大字要多占一拍，试试小搭档。":"留意右下搭档和右上符号。"),430);
}
function answer(id){
  if(!active||transient.scored||transient.lock)return;
  const pass=id===active.id;
  transient.lock=true;
  const target=$$('[data-act="answer"]').find(x=>x.dataset.id===id);
  target?.classList.add(pass?"caught":"shaken");
  if(active.kind==="pair"&&target){
    const r=$(".mirror").getBoundingClientRect(),b=target.getBoundingClientRect();
    drawLine(b.x+5,b.y+b.height/2,r);
  }
  defer(()=>score(pass,pass?null:id),pass?260:320);
}
function drawLine(x,y,r){
  const start=$(".source i").getBoundingClientRect();
  const sx=(start.x+start.width/2-r.x)*100/r.width,sy=(start.y+start.height/2-r.y)*100/r.height;
  const tx=(x-r.x)*100/r.width,ty=(y-r.y)*100/r.height;
  $("#thread path").setAttribute("d",`M${sx} ${sy} Q${(sx+tx)/2} ${ty+8} ${tx} ${ty}`);
}
function typed(){
  if(!active||active.kind!=="read"||transient.lock)return;
  const raw=$("#roman").value.trim().toLowerCase();
  if(!raw)return toast("可以先试着读出来。");
  const c=by[active.id], variants={"し":["si"],"ち":["ti"],"つ":["tu"],"ふ":["hu"],"じ":["zi"],"ぢ":["di","zi"],"づ":["du"],"を":["wo"],"ん":["nn"]};
  if(raw===c.rom||variants[c.h]?.includes(raw))score(true);
  else{
    const other=all.find(k=>by[k].k===c.k&&by[k].rom===raw);
    score(false,other,`你输入了 ${raw.slice(0,12)}，这里读 ${c.rom}。`);
  }
}
function special(ids){begin("双字侦探",detectiveSteps(ids.split("|")))}
function again(errorsOnly){
  const r=p.session;
  const steps=r.steps.filter(s=>!s.retry&&(!errorsOnly||r.result.errors.includes(s.id)&&!["morph","detect"].includes(s.kind)));
  const unique=errorsOnly?[...new Set(r.result.errors)]:[];
  if(errorsOnly)for(const id of unique)if(!steps.some(s=>s.id===id))steps.push(step("read",id));
  begin(errorsOnly?"错题回寄":r.title,steps.map(s=>({...s,...(s.options?{options:jumbled(s.options)}:{})})));
}
const actions={
  nav:show, zone:id=>zone(+id),settings:prefs,dismiss,
  confirm:()=>{const fn=confirmFn;dismiss();fn?.()},
  start:id=>start(+id),continue:()=>p.session&&!p.session.done?show("play"):start(p.cursor),
  due:reviewDue,detectives,listen:()=>setup("listen"),practice:setup,begin:custom,
  solo:id=>{const [k,c]=id.split("|");solo(c,k)},
  form:id=>{const [c,f]=id.split("|");begin("书写练习",[step("write",c,{form:f})])},
  special,detail,
  atlasScript:id=>{atlasState.script=+id;atlasState.query="";atlas()},
  atlasTab:id=>{atlasState.tab=+id;atlasState.query="";atlas()},
  say:id=>A.play(id),word:id=>A.play(id,true),
  export:download,import:()=>$("#restore").click(),cache:cacheAll,
  next,reveal,reverse,answer,rate:rateAnswer,
  learn:()=>{P.observe(p,active.id);advance();next()},
  investigated:()=>{active.options.forEach(id=>P.observe(p,id));advance();next()},
  inspect:id=>{
    A.play(id);$("#inspector").innerHTML=helper(`${jp(id)}　${by[id].rom} · ${clue(id)}`,"happy");
    $$(".contrast-btn").forEach(b=>b.classList.toggle("is-picked",b.dataset.id===id));
  },
  options:()=>{$("#opts").hidden=false;$('[data-act="options"]').hidden=true},
  place,contrastSize:id=>A.play(alternate(id)),
  order:id=>{const correct=G.scenes[active.index].word;score(id===correct,null,id===correct?"":"刚才选的是 "+id+"。")},
  tap,demo:rhythmDemo,song:songPlay,compare,erase:()=>show("play"),self:id=>score(id==="yes"),errors:()=>again(true),again:()=>again(false)
};
let drag=null;
document.addEventListener("pointerdown",e=>{
  const target=e.target.closest(".part,.source");if(!target||transient.scored)return;
  drag={target,sx:e.clientX,sy:e.clientY,link:target.classList.contains("source"),moved:false};
  target.setPointerCapture?.(e.pointerId);
});
document.addEventListener("pointermove",e=>{
  if(!drag)return;
  const {target,sx,sy,link}=drag,dx=e.clientX-sx,dy=e.clientY-sy;
  if(!drag.moved&&Math.hypot(dx,dy)<6)return;
  drag.moved=true;
  if(link)drawLine(e.clientX,e.clientY,$(".mirror").getBoundingClientRect());
  else{target.style.transform=`translate(${dx}px,${dy}px) scale(1.12)`;target.classList.add("dragging")}
});
function drop(e){
  if(!drag)return;
  const {target,moved,link}=drag;drag=null;
  target.style.transform="";target.classList.remove("dragging");
  if(!moved)return;
  transient.wasDrag=Date.now();if(e.type==="pointercancel")return;
  const hit=document.elementFromPoint(e.clientX,e.clientY);
  if(link){
    const dest=hit?.closest(".mirror-opt");
    if(dest)answer(dest.dataset.id);else $("#thread path")?.setAttribute("d","");
  }else if(hit?.closest(".assembly"))place(target.dataset.id);
}
document.addEventListener("pointerup",drop);document.addEventListener("pointercancel",drop);
document.addEventListener("click",e=>{
  if(e.target===modal){const r=modal.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)dismiss()}
  const target=e.target.closest("button[data-act]");if(!target||target.disabled)return;
  if(transient.wasDrag&&Date.now()-transient.wasDrag<220&&target.classList.contains("part"))return;
  A.unlock();const act=target.dataset.act;
  if(Object.hasOwn(actions,act))actions[act](target.dataset.id);
});
document.addEventListener("submit",e=>{if(e.target.id==="typeform"){e.preventDefault();typed()}});
document.addEventListener("input",e=>{
  const t=e.target;
  if(t.id==="scrub"){
    $("#morph").style.setProperty("--m",String(+t.value/100));
    if(+t.value>85)reveal();
  }
  if(t.id==="search"){atlasState.query=t.value.trim();sheets()}
  const pref=t.dataset.pref;
  if(pref){
    p.prefs[pref]=t.type==="checkbox"?t.checked:+t.value;settings();A.unlock();save();
  }
});
$("#restore").addEventListener("change",e=>restore(e.target.files[0]));
document.addEventListener("keydown",e=>{
  if(modal.open||e.metaKey||e.altKey||e.ctrlKey||e.repeat||e.isComposing||e.target.matches("input,select,textarea"))return;
  if(e.key==="Escape"&&page==="play"){show("home");return}
  if(page!=="play"||!active)return;
  if(e.key===" "&&active.kind==="beat"&&!transient.scored){e.preventDefault();tap();return}
  if((e.key===" "||e.key==="Enter")&&e.target.matches("button"))return;
  const n=+e.key;
  if(n>=1&&n<=4&&transient.scored&&$(".grade-strip")){
    e.preventDefault();rateAnswer(n);return;
  }
  if(n>=1&&n<=4&&!transient.scored){
    const buttons=$$('[data-act="answer"],.product,.part');
    if(buttons[n-1]?.offsetWidth){e.preventDefault();buttons[n-1].click()}
  }
  if(e.key===" "){e.preventDefault();if(["scene","read","spot","morph"].includes(active.kind)&&!transient.scored)return;if(active.kind==="beat")songPlay();else A.play(active.id)}
  if(e.key==="Enter"){
    const b=$("#scene .primary:not([hidden])");
    if(b&&b.offsetWidth&&(!["listen","read"].includes(active.kind)||transient.scored)){e.preventDefault();b.click()}
    else if(active.kind==="morph"&&transient.flipped)$('[data-act="learn"]')?.click();
  }
});
document.addEventListener("visibilitychange",()=>{
  if(document.hidden){A.stop();if(transient.started)transient.pause=Date.now()}
  else if(transient.pause){transient.started+=Date.now()-transient.pause;transient.pause=0}
});
// Keep the original audio cache independent of versioned app-shell updates.
const SW_NAME="kana-express-r1";
let cached=false;
async function cacheAll(){
  const label=$("#offline-note"),note=t=>{if(label&&label.isConnected)label.textContent=t;else toast(t)};
  if(cached){note("正在保存课程，请稍候。");return}
  if(!("serviceWorker" in navigator)||!window.isSecureContext||!/^https?:/.test(location.protocol)){note("当前地址不支持浏览器缓存。可用本机启动器直接打开本地课程。");return}
  cached=true;
  try{
    const reg=await navigator.serviceWorker.register("./sw.js",{scope:"./"});await Promise.race([navigator.serviceWorker.ready,new Promise((_,reject)=>setTimeout(reject,9000))]);
    const c=await caches.open(SW_NAME),pool=A.audioList();let processed=0,fail=0;
    const total=pool.length;
    await Promise.all(Array.from({length:5},async()=>{
      while(pool.length){
        const f=pool.shift();
        try{if(!(await c.match(f))){const r=await fetch(f);if(r.status!==200)throw Error();await c.put(f,r)}}
        catch{fail++}
        processed++;if(label?.isConnected)label.textContent=`保存发音：${processed} / ${total}`;
      }
    }));
    note(fail?`保存了 ${total-fail} 段发音，${fail} 段没有缓存，可重试。`:`课程与 ${total} 段本地发音已缓存。`);
  }catch{note("当前浏览器未能完成缓存。可使用本机启动器，或稍后重试。")}
  finally{cached=false}
}
if("serviceWorker"in navigator&&window.isSecureContext&&/^https?:/.test(location.protocol))navigator.serviceWorker.register("./sw.js",{scope:"./"}).catch(()=>{});
function refreshSchedule(){
  if(!modal.open&&(page==="home"||page==="daily")){
    const due=P.scheduled(p),u=P.upcoming(p),subtitle=$('.quick[data-act="due"] small');
    if(subtitle)subtitle.textContent=due.length?`${due.length} 封回信待收`:u?dueText(u.due):"暂无到期 · 可温习";
    if(page==="daily"){
      const b=$('.journal [data-act="due"]');
      if(b)b.innerHTML=icon("replay")+(due.length?`复习 ${due.length} 个到期假名`:Object.keys(p.chars).length?"轻松温习":"寄出第一封信");
      const panel=$(".journal .next-post");
      if(panel)panel.outerHTML=scheduleNote();
    }
  }
}
setInterval(refreshSchedule,15000);
document.addEventListener("visibilitychange",()=>{if(!document.hidden)refreshSchedule()});
show("home");
