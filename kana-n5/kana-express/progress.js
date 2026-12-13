"use strict";
const PostBook = (() => {
  // This is intentionally independent of the old kana-post namespaces.
  const KEY = "kana-express.island.v1";
  const DAY = 86400000, now=()=>Date.now(), skills=["read","listen","pair","write"];
  const dayKey = t => {const d=new Date(t);return [d.getFullYear(),String(d.getMonth()+1).padStart(2,"0"),String(d.getDate()).padStart(2,"0")].join("-")};
  const blank=()=>({schema:1,chars:{},days:{},cleared:[],cursor:0,session:null,prefs:{sfx:true,music:false,reduced:false,volume:0.85},scenes:{},rhythm:{},last:0});
  const skill=()=>({n:0,ok:0,ms:0,last:0,lastMs:0,due:0,span:0,stable:0,streak:0});
  const char=()=>({read:skill(),listen:skill(),pair:skill(),write:skill(),mistakes:{},seen:0,last:0});
  const today=()=>({n:0,ok:0,ms:0,studied:[],runs:0,words:0,beats:0});
  const newDay=(p,t)=>p.days[dayKey(t)]??=today();
  function stats(c) {
    const sum=k=>skills.reduce((a,s)=>a+c[s][k],0);
    return {n:sum("n"),ok:sum("ok"),ms:sum("ms"),due:Math.min(...skills.map(s=>c[s].due||Infinity),c.last&&sum("n")===0?c.last:Infinity)};
  }
  // Stages 4 and 5 must be earned by successful, separated retrievals.
  function stage(c,t=now()) {
    if(!c || !c.last)return 0;
    if(!c.read.ok&&!c.listen.ok)return 1;
    if(!c.read.ok||!c.listen.ok)return 2;
    if(!c.pair.ok||!c.write.ok)return 3;
    const a=skills.map(s=>c[s]), overdue=a.some(x=>x.due+x.span<t);
    if(a.every(x=>x.stable>=3&&x.span>=14*DAY&&x.streak)&&!overdue)return 5;
    if(a.every(x=>x.stable>=1&&x.streak)&&!overdue)return 4;
    return 3;
  }
  function observe(p,id,t=now()){
    const c=p.chars[id]??=char(),d=newDay(p,t);
    c.last=t; c.seen++; p.last=t;
    if(!d.studied.includes(id))d.studied.push(id);
  }
  // Regrading uses the same pre-answer state, never an extra repetition.
  // Only recall changes: objective accuracy and confusion history stay intact.
  function rate(attempt,grade){
    if(!attempt?.choices[grade])return;
    const {target:s,previous,choices,t}=attempt,card=choices[grade];
    const delayed=previous.last&&t-previous.last>=20*3600000&&t>=previous.due-3600000;
    s.fsrs=card;
    s.due=card.due;
    s.span=card.due-card.last_review;
    s.stable=grade===1?Math.max(0,previous.stable-1):previous.stable+(delayed?1:0);
    s.streak=grade===1?0:previous.streak+1;
    attempt.grade=grade;
  }
  function record(p,id,mode,success,ms,confused=null,t=now(),retry=false){
    const c=p.chars[id]??=char(), d=newDay(p,t);
    const elapsed=Math.round(Math.min(180000,Math.max(0,ms)));
    c.last=t;p.last=t;
    if(!d.studied.includes(id))d.studied.push(id);
    d.n++;d.ok+=+success;d.ms+=elapsed;
    if(!skills.includes(mode)) {
      const group=mode==="scene"?p.scenes:p.rhythm;
      const q=group[id]??={n:0,ok:0};q.n++;q.ok+=+success;
      if(mode==="scene")d.words+=+success;else d.beats+=+success;
      return;
    }
    const s=c[mode],previous={...s};
    // Immediate, app-inserted remediation must not postpone a real due date.
    const practice=success&&retry&&s.due>t;
    let attempt=null;
    if(!practice){
      // A legacy skill has its own due time but no reliable per-review history.
      // Start FSRS on the first new answer only, with no synthetic past reviews.
      const choices={};
      for(const g of success?[1,2,3,4]:[1]){
        choices[g]=window.GameFSRS.review(previous.fsrs||null,g,t);
      }
      attempt={previous,target:s,t,choices};
      rate(attempt,!success?1:elapsed>(mode==="write"?30000:9500)?2:3);
    }
    if(success)s.ok++;
    else if(confused&&confused!==id){
      const miss=c.mistakes[confused]??={n:0,last:0};miss.n++;miss.last=t;
    }
    s.last=t;s.n++;s.ms+=elapsed;s.lastMs=elapsed;
    return attempt;
  }
  function scheduled(p,t=now()){
    return Object.keys(p.chars).filter(id=>Guide.by[id]).map(id=>{
      const c=p.chars[id],summary=stats(c),due=summary.due;
      const misses=Object.values(c.mistakes).reduce((n,m)=>n+m.n*Math.exp((m.last-t)/(7*DAY)),0);
      return {id,due,priority:Math.min(20,(t-due)/DAY)+Math.min(6,misses)+(5-stage(c,t))*.35};
    }).filter(x=>x.due<=t).sort((a,b)=>b.priority-a.priority);
  }
  function weakest(p,id,t=now()){
    const c=p.chars[id]||char();
    // An untested skill has due=0; it must never steal an overdue review.
    const due=skills.filter(k=>c[k].due>0&&c[k].due<=t);
    if(due.length)return due.sort((a,b)=>c[a].due-c[b].due)[0];
    return [...skills].sort((a,b)=>(c[a].due||0)-(c[b].due||0)||c[a].ok-c[b].ok)[0];
  }
  function upcoming(p,t=now()){
    let first=null;
    for(const [id,c] of Object.entries(p.chars))for(const k of skills){
      const due=c[k].due;
      if(due>t&&(!first||due<first.due))first={id,skill:k,due};
    }
    return first;
  }
  function journey(p){
    const done=new Set(p.cleared);
    const counts=Guide.groups.map(g=>g.stops.filter(s=>done.has(s.n)).length);
    let run=0,longest=0;
    for(const n of counts){run=n?run+1:0;longest=Math.max(longest,run)}
    return {counts,longest,visited:counts.filter(Boolean).length,total:done.size};
  }
  function confusion(p){
    const list=[];
    for(const [id,c] of Object.entries(p.chars)){
      if(!Guide.by[id])continue;
      for(const [other,m] of Object.entries(c.mistakes)){
        if(Guide.by[other]&&id!==other)list.push({id,other,n:m.n,last:m.last});
      }
    }
    return list.sort((a,b)=>b.n-a.n||b.last-a.last);
  }
  function validate(v){
    const cardKeys=Object.keys(window.GameFSRS.empty());
    const fail=()=>{throw new Error("不是可用的寄声岛存档，请检查文件。")};
    const obj=x=>!!x&&typeof x==="object"&&!Array.isArray(x);
    function strict(x,keys){if(!obj(x)||Object.keys(x).some(k=>!keys.includes(k))||keys.some(k=>!(Object.hasOwn(x,k))))fail()}
    const num=(x,max=Number.MAX_SAFE_INTEGER)=>{if(!Number.isSafeInteger(x)||x<0||x>max)fail()};
    const valid=id=>typeof id==="string"&&Object.hasOwn(Guide.by,id);
    const charId=id=>{if(!valid(id))fail()};
    const ids=(arr,max=300)=>{if(!Array.isArray(arr)||arr.length>max)fail();arr.forEach(charId)};
    strict(v,Object.keys(blank()));if(v.schema!==1)fail();
    strict(v.prefs,Object.keys(blank().prefs));
    ["sfx","music","reduced"].forEach(k=>{if(typeof v.prefs[k]!=="boolean")fail()});
    if(typeof v.prefs.volume!=="number"||!(v.prefs.volume>=0&&v.prefs.volume<=1))fail();
    num(v.cursor,Guide.stops.length-1);num(v.last);
    if(!Array.isArray(v.cleared)||v.cleared.length>Guide.stops.length)fail();
    v.cleared.forEach(k=>num(k,Guide.stops.length-1));
    if(!obj(v.chars)||!obj(v.days)||!obj(v.scenes)||!obj(v.rhythm))fail();
    for(const [id,c] of Object.entries(v.chars)){
      charId(id);strict(c,Object.keys(char()));num(c.seen);num(c.last);
      if(!obj(c.mistakes))fail();
      for(const [o,m] of Object.entries(c.mistakes)){charId(o);strict(m,["n","last"]);num(m.n);num(m.last)}
      for(const k of skills){
        const s=c[k],fields=Object.keys(skill());
        if(!obj(s))fail();
        const hasCard=Object.hasOwn(s,"fsrs");
        strict(s,hasCard?[...fields,"fsrs"]:fields);
        fields.forEach(key=>num(s[key]));
        if(s.ok>s.n)fail();
        if(hasCard)strict(s.fsrs,cardKeys);
        if(hasCard&&(!window.GameFSRS.isValid(s.fsrs)||!s.fsrs.reps||s.fsrs.due!==s.due||
          s.fsrs.due-s.fsrs.last_review!==s.span||s.fsrs.reps>s.n))fail();
      }
    }
    for(const [k,d] of Object.entries(v.days)){
      if(!/^\d{4}-\d{2}-\d{2}$/.test(k))fail();
      strict(d,Object.keys(today()));ids(d.studied);for(const f of Object.keys(d))if(f!=="studied")num(d[f]);
    }
    for(const group of [v.scenes,v.rhythm])for(const [k,x] of Object.entries(group)){charId(k);strict(x,["n","ok"]);num(x.n);num(x.ok)}
    const r=v.session;
    if(r!==null){
      strict(r,["title","stop","index","steps","result","selected","flagged","elapsed","done"]);
      if(typeof r.title!=="string"||r.title.length>50||typeof r.done!=="boolean")fail();
      if(r.stop!==null)num(r.stop,Guide.stops.length-1);
      ids(r.selected);ids(r.flagged);num(r.elapsed);
      if(!Array.isArray(r.steps)||!r.steps.length||r.steps.length>600)fail();
      num(r.index,r.steps.length);if(r.done!==(r.index===r.steps.length))fail();
      for(const step of r.steps){
        if(!obj(step)||!Guide.modes.includes(step.kind))fail();
        charId(step.id);if(step.other!=null)charId(step.other);
        if(step.options)ids(step.options,10);
        if(["read","listen","pair","detect","spot"].includes(step.kind)){
          if(!step.options||step.options.length<2||step.options.length>4||new Set(step.options).size!==step.options.length||!step.options.includes(step.id))fail();
          if(["listen","read"].includes(step.kind)&&new Set(step.options.map(x=>Guide.by[x].sound)).size!==step.options.length)fail();
        }
        if(step.kind==="spot"&&!step.options.includes(step.other))fail();
        if(step.form!=null&&!Guide.forms.includes(step.form))fail();
        if(step.index!=null)num(step.index,Math.max(Guide.scenes.length,Guide.songs.length)-1);
        if(step.kind==="scene"&&Guide.scenes[step.index]?.id!==step.id)fail();
        if(step.kind==="beat"&&Guide.songs[step.index]?.id!==step.id)fail();
        if(step.retry!=null&&typeof step.retry!=="boolean")fail();
        if(step.kind==="mark"&&!Guide.by[step.id].mark)fail();
        if(step.kind==="fuse"&&!Guide.by[step.id].small)fail();
        if(Object.keys(step).some(k=>!["kind","id","other","options","form","index","retry"].includes(k)))fail();
      }
      strict(r.result,["n","ok","errors"]);num(r.result.n);num(r.result.ok);ids(r.result.errors,600);
    }
    return v;
  }
  return {KEY,DAY,dayKey,skills,blank,skill,char,today,newDay,stats,stage,observe,record,rate,scheduled,weakest,upcoming,journey,confusion,validate};
})();
