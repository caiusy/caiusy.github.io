'use strict';
(()=>{
const $=s=>document.getElementById(s), v=$('view'), g=v.getContext('2d'), panel=$('panel');
const key='caius.framebook.v2.fallback', lenses=[[16,20,25],[28,50,100,150,200]];
const shotCanvas=document.createElement('canvas');shotCanvas.width=900;shotCanvas.height=600;
let db={stage:0,wins:{},shots:[]},p,id,ux=0,uy=0,dial='f',mode=false,grid=true,drag=null,raf=0,last=null;
try{const s=JSON.parse(localStorage.getItem(key));if(s&&Array.isArray(s.shots)&&s.wins&&Number.isInteger(s.stage)){db={stage:s.stage,wins:s.wins,shots:s.shots.filter(x=>x&&Number.isInteger(x.id)&&typeof x.url==='string'&&/^data:image\/jpeg;base64,[A-Za-z0-9+/=]+$/.test(x.url)&&typeof x.info==='string'&&/^[\d.a-zA-Z /·″]+$/.test(x.info)).slice(0,10)}}}catch{}
function safeSave(){try{localStorage.setItem(key,JSON.stringify(db))}catch{}}
const clamp=(n,a,b)=>Math.min(b,Math.max(n,a)), near=(arr,n)=>arr.reduce((i,x,j)=>Math.abs(x-n)<Math.abs(arr[i]-n)?j:i,0);
if(matchMedia('(pointer:coarse)').matches)$('gesture').textContent='拖动取景 · 下方滑条变焦';
const scene=()=>scenarios[id],lidx=()=>p.f<28?0:1;
function range(){let l=scene();return ({f:lenses[lidx()],a:aperture.filter(a=>a>=lens[p.f]),s:speeds,iso:sensitivities,d:l.distance?Array.from({length:Math.round((l.distance[1]-l.distance[0])*10)+1},(_,i)=>Math.round((l.distance[0]+i/10)*10)/10):[p.d]})[dial]}
const decorate=(k,n)=>({f:n+' mm',a:'f/'+n,s:shutter(n),iso:String(n),d:n.toFixed(1)+' m'})[k];
function display(){let l=scene(),j=judge(l,p),r=range(),n=near(r,p[dial]);
 $('choose').textContent=String(id+1).padStart(2,'0')+' '+l.name+' ▾'; $('where').textContent=l.place;$('scene').textContent=l.title;$('story').textContent=mode?'自由拍摄：随意调整参数，拍下两种效果，再去底片里对比。':l.story;$('count').textContent=db.shots.length;
 $('evtext').textContent=(j.delta>=0?'+':'')+j.delta.toFixed(1)+' EV';$('evtext').className=j.light?'good':'';
 $('dial').max=r.length-1;$('dial').value=n;$('dial').disabled=r.length<=1;
 $('minus').disabled=n<=0;$('plus').disabled=n>=r.length-1;
 $('dial').setAttribute('aria-valuetext',decorate(dial,p[dial]));
 document.querySelectorAll('[data-dial]').forEach(b=>{let k=b.dataset.dial;b.setAttribute('aria-pressed',String(k===dial));$('val-'+k).textContent=decorate(k,p[k]);});
 document.querySelectorAll('[data-lens]').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.lens===lidx())));
 $('support').hidden=!l.special;$('support').setAttribute('aria-pressed',String(p.x));$('free').setAttribute('aria-pressed',String(mode));$('grid').setAttribute('aria-pressed',String(grid));document.querySelector('.grid').hidden=!grid;
}
function render(){raf=0;paint(shotCanvas,id,p);g.setTransform(1,0,0,1,0,0);g.fillStyle='#17150f';g.fillRect(0,0,v.width,v.height);g.drawImage(shotCanvas,-28+ux*80,-19+uy*54,v.width+56,v.height+38)}
function draw(){display();if(!raf)raf=requestAnimationFrame(render)}
function setIndex(i){const r=range();p[dial]=r[clamp(i,0,r.length-1)];p.a=Math.max(p.a,lens[p.f]);draw()}
function change(i){setIndex(near(range(),p[dial])+i)}
function start(i){id=clamp(i,0,scenarios.length-1);p=params(scene().init);db.stage=id;ux=uy=0;dial='f';safeSave();draw()}
function open(name,html){$('heading').textContent=name;$('content').innerHTML=html;if(!panel.open)panel.showModal()}
function select(){open('拍摄任务','<div class="cards">'+scenarios.map((s,i)=>'<button data-level="'+i+'"><strong>'+String(i+1).padStart(2,'0')+' '+s.name+(db.wins[i]?' · 已完成':'')+'</strong><small>'+s.tag+' / '+s.place+'</small></button>').join('')+'</div>')}
function capture(){if(raf){cancelAnimationFrame(raf);render()}
 const l=scene(), j=judge(l,p), centered=Math.abs(ux)<.75&&Math.abs(uy)<.82, pass=j.pass&&centered;
 const url=v.toDataURL('image/jpeg',.74);const pair=db.shots.findIndex(s=>s.id===id);last={url,id,info:p.f+'mm · '+decorate('a',p.a)+' · '+decorate('s',p.s)+' · ISO '+p.iso,pass};
 db.shots.unshift(last);db.shots=db.shots.slice(0,10);if(pass&&!mode)db.wins[id]=true;safeSave();
 $('flash').classList.remove('on');void $('flash').offsetWidth;$('flash').classList.add('on');display();
 const mark=(yes,n)=>'<b class="'+(yes?'good':'')+'">'+(yes?'✓':'△')+' '+n+'</b>';
 open(mode?'自由拍摄 · 底片':pass?'这张拍到了':'底片回看','<img class="modalpic" src="'+url+'" alt="本次模拟成片"><div class="facts">'+mark(j.frame&&centered,'取景 '+Math.round(j.coverage*100)+'%')+mark(j.subject,l.gain)+mark(j.light,'曝光 '+j.delta.toFixed(1)+' EV')+'</div><p>'+(mode?'底片已保存。可以改一个参数再拍一张，观察差异。':!centered?'主体偏出画幅，拖回画内。':pass?l.takeaway:j.hint)+'</p><div class="actions"><button data-do="more">继续拍</button><button data-do="hint">实拍任务</button>'+(pair>=0?'<button data-compare="'+(pair+1)+'">对比上一张</button>':'')+(pass&&!mode&&id<scenarios.length-1?'<button data-do="next">下一站</button>':'')+'</div>')
}
function film(){open('底片 · '+db.shots.length+' 张',db.shots.length?'<div class="cards filmshots">'+db.shots.map((s,i)=>'<button data-shotid="'+i+'"><img src="'+s.url+'" alt=""><small>'+s.info+'</small></button>').join('')+'</div>':'<p>按下快门后，模拟底片会保存在这里。</p>')}
$('choose').onclick=select;$('snap').onclick=capture;$('film').onclick=film;$('close').onclick=()=>panel.close();
$('grid').onclick=()=>{grid=!grid;display()};$('free').onclick=()=>{mode=!mode;display()};$('support').onclick=()=>{p.x=!p.x;draw()};
$('content').onclick=e=>{const b=e.target.closest('button');if(!b)return;
 if(b.dataset.compare!==undefined){
 const prev=db.shots[+b.dataset.compare],curr=db.shots[0];
 if(!prev||!curr)return;
 const tile=(x,label)=>'<figure><img class="modalpic" alt="'+label+'模拟底片" src="'+x.url+'"><figcaption>'+label+' · '+x.info+'</figcaption></figure>';
 open('同场景 · 两张底片','<div class="compare">'+tile(prev,'上一张')+tile(curr,'这一张')+'</div><div class="actions"><button data-do="more">继续拍</button><button data-do="film">回胶卷</button></div>');
 }else if(b.dataset.level!==undefined){panel.close();start(+b.dataset.level)}else if(b.dataset.shotid!==undefined){const s=db.shots[+b.dataset.shotid];open('底片回看','<img class="modalpic" src="'+s.url+'" alt="已保存的模拟成片"><p>'+s.info+'</p><div class="actions"><button data-do="film">回胶卷</button></div>')}
 else switch(b.dataset.do){case 'more':panel.close();break;case 'next':panel.close();start(id+1);break;case 'film':film();break;case 'hint':open('带上相机去拍','<p>'+scene().task+'</p><p>画面为模拟练习，实拍参数按实际光线调整。</p><div class="actions"><button data-do="more">返回取景</button></div>')}
};
$('dial').oninput=e=>setIndex(+e.target.value);$('minus').onclick=()=>change(-1);$('plus').onclick=()=>change(1);
document.querySelectorAll('[data-dial]').forEach(b=>b.onclick=()=>{dial=b.dataset.dial;display()});document.querySelectorAll('[data-lens]').forEach(b=>b.onclick=()=>{const list=lenses[+b.dataset.lens];if(!list.includes(p.f)){p.f=list[0];p.a=Math.max(p.a,lens[p.f]);}dial='f';draw()});
v.addEventListener('wheel',e=>{e.preventDefault();dial='f';change(e.deltaY>0?-1:1)},{passive:false});
v.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY,ux,uy];v.setPointerCapture(e.pointerId)});
v.addEventListener('pointermove',e=>{if(!drag)return;ux=clamp(drag[2]+(e.clientX-drag[0])/110,-1,1);uy=clamp(drag[3]+(e.clientY-drag[1])/110,-1,1);draw()});
v.addEventListener('pointerup',()=>drag=null);v.addEventListener('pointercancel',()=>drag=null);
window.addEventListener('keydown',e=>{if(panel.open||e.target.matches('button,input,a')||e.repeat)return;if(e.code==='Space'){e.preventDefault();capture()}if(e.key==='+'||e.key==='=')change(1);if(e.key==='-')change(-1)});
const query=new URLSearchParams(location.search);const requested=query.get('lesson');const stage=Number(requested);start(requested!==null&&Number.isInteger(stage)&&stage>=0&&stage<scenarios.length?stage:db.stage)
})();
