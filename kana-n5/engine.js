window.E=(()=>{
const C=COURSE, all={}, day=(d=new Date())=>Math.floor(Date.UTC(d.getFullYear(),d.getMonth(),d.getDate())/86400000);
C.kana.forEach((x,i)=>['h','k'].forEach(type=>{const id=type+i;all[id]={id,type,i,j:x[type],read:x.rom,bridge:type==='k'?x.h:x.k,shape:type==='k'?x.km:x.hm,zh:x.rom}}));
C.words.forEach(w=>all[w.id]={...w,type:'w'}); Object.values(KWORDS).forEach(([j,zh,hint,origin],i)=>all['p'+i]={id:'p'+i,type:'p',j,read:j,zh,hint,origin});
const due=(s,d=day())=>Object.keys(s.cards).filter(k=>all[k]&&s.cards[k].due<=d).sort((a,b)=>s.cards[a].due-s.cards[b].due);
function next(s,opt='k',limit=5){if(!Object.keys(s.cards).length && opt==='k')return ['k0','k1','k12','p0'];const r=due(s).slice(0,limit);const pool=opt==='w'?C.words.map(w=>w.id):C.kana.map(x=>opt+x.i);for(const id of pool){if(r.length>=limit)break;if(!s.cards[id]&&!r.includes(id))r.push(id)}return r;}
function record(s,id,good,d=day()){const p=s.cards[id],stage=good?Math.min((p?.stage||0)+1,5):0,delta=[1,1,3,7,14,30][stage];s.cards[id]={stage,due:d+delta,seen:(p?.seen||0)+1,last:d};s.events[d]=(s.events[d]||0)+1;}
function shuffle(v){v=v.slice();for(let i=v.length-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[v[i],v[j]]=[v[j],v[i]]}return v;}
function cardquiz(id,mode,sessionIDs){const c=all[id],isKana='hk'.includes(c.type);let question,prompt,answer,pool;
if(isKana){if(mode==='recall'){question='看符号，自己说出读音';prompt=c.j;answer=c.read;pool=[]}
else if(mode==='reverse'||mode==='sound'){question=mode==='sound'?'听读音，找出相应假名':'看读音，找出相应假名';prompt=mode==='sound'?'':c.read;answer=c.j;const opts=C.kana.filter(k=>k.rom!==c.read);pool=shuffle(opts).map(k=>k[c.type]);const related=(sessionIDs||[]).map(k=>all[k]).filter(x=>x&&x.type===c.type&&x.read!==c.read).map(x=>x.j);pool=[...shuffle(related),...pool]}
else{question='这个假名读什么？';prompt=c.j;answer=c.read;const base=(sessionIDs||[]).map(k=>all[k]).filter(x=>x&&x.type===c.type).map(x=>x.read);pool=[...shuffle(base),...shuffle(C.kana.map(k=>k.rom))]}}
else{if(mode==='reverse'||mode==='recall'){question=mode==='recall'?'看中文，想起日语说法':'这个中文对应哪个日语词？';prompt=c.zh;answer=c.j;pool=shuffle(C.words.filter(x=>x.id!==id&&x.zh!==c.zh&&x.g===c.g).map(x=>x.j));pool.push(...shuffle(C.words.map(x=>x.j)))}
else{question=mode==='sound'?'听单词，选中文意思':'这个词在本主题中是什么意思？';prompt=mode==='sound'?'':c.j;answer=c.zh;const valid=C.words.filter(x=>x.id!==id&&x.read!==c.read&&x.j!==c.j);pool=[...shuffle(valid.filter(x=>x.g===c.g).map(x=>x.zh)),...shuffle(valid.map(x=>x.zh))]}}
return{question,prompt,answer,opts:mode==='recall'?[]:shuffle([answer,...Array.from(new Set(pool.filter(x=>x!==answer))).slice(0,2)])}}
function blank(){return {v:1,cards:{},events:{},session:null,modules:{},pref:'k',mode:'auto'}}
function read(raw){try{const s=JSON.parse(raw);if(!s||s.v!==1||!['k','h','w'].includes(s.pref)||!s.cards||!s.events||!s.modules)return blank();for(const[k,x]of Object.entries(s.cards))if(!all[k]||!x||!Number.isFinite(x.due))delete s.cards[k];if(s.session&&(!Array.isArray(s.session.ids)||s.session.ids.some(id=>!all[id])||!Number.isInteger(s.session.pos)||s.session.pos<0||s.session.pos>=s.session.ids.length))s.session=null;return s}catch{return blank()}}
function start(s,ids,label,mode='auto',onlyQuiz=false){ids=[...new Set(ids.filter(id=>all[id]))].slice(0,8);if(!ids.length)return false;s.session={ids,label,pos:0,mode,phase:onlyQuiz?'quiz':'learn',onlyQuiz,marked:0};return true}
return{all,day,due,next,record,shuffle,cardquiz,blank,read,start};})();
