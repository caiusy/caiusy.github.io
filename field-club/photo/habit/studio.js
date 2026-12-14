'use strict';
(()=>{
const root=document.querySelector('.stage'),get=id=>document.getElementById(id);
const modes={
 portrait:['01 / PORTRAIT','人像训练','遇见','先看脸上的光，再决定站哪、对哪、什么时候拍。',['读脸光','清背景','抓眼神'],'开始人像'],
 still:['02 / STILL LIFE','静物训练','造光工坊','先看反光和阴影怎么落，再动灯、换角度、按快门。',['找主光','避反光','稳住画面'],'开始静物'],
 lake:['03 / WEST LAKE','动态取景','湖光','扫边、看运动和高光，跟住主体，等到值得按下快门的一刻。',['扫边','跟焦','抓时机'],'开始湖光']
};
const savedKey='caius.photo.studio.last.v1';
function read(key){try{return JSON.parse(localStorage.getItem(key))}catch{return null}}
const progress={
 portrait:(read('caius.photo.portrait.v1')?.scenes||[]),
 still:(read('caius.photo.still.v1')?.best||[]),
 lake:(read('caius.photo.reflex.v1')?.best||[])
};
const tabsafe=id=>Object.hasOwn(modes,id);
const buttons=[...document.querySelectorAll('[data-select]')],getMode=()=>location.hash.slice(1);
function choose(id,updateHash){
 if(!Object.hasOwn(modes,id))id='portrait';
 if(updateHash&&location.hash!=='#'+id)history.replaceState(null,'','#'+id);
 if(updateHash||tabsafe(location.hash.slice(1)))try{localStorage.setItem(savedKey,JSON.stringify(id))}catch{}
 const list=progress[id],count=Array.isArray(list)?list.filter(x=>id==='portrait'?(x&&x.passed>0):typeof x==='number'&&x>0).length:0;
 get('requires').textContent=(id==='lake'?'九幅场景':'六个现场')+(count?' · 已通过 '+count:' · 不调用相机');
 root.dataset.track=id;
 const [no,label,name,goal,chips,cta]=modes[id];
 ['serial','label','name','goal'].forEach((k,i)=>get(k).textContent=[no,label,name,goal][i]);
 get('chips').replaceChildren(...chips.map(s=>Object.assign(document.createElement('span'),{textContent:s})));
 get('play').href='./'+id+'/';get('play').firstChild.nodeValue=cta+' ';
 for(const b of buttons)b.setAttribute('aria-pressed',String(b.dataset.select===id));
 for(const p of document.querySelectorAll('[data-plate]'))p.classList.toggle('active',p.dataset.plate===id);
}
buttons.forEach((b,i)=>{
 b.addEventListener('click',()=>choose(b.dataset.select,true));
 b.addEventListener('keydown',e=>{if(e.key!=='ArrowLeft'&&e.key!=='ArrowRight')return;e.preventDefault();const x=buttons[(i+(e.key==='ArrowRight'?1:-1)+buttons.length)%buttons.length];choose(x.dataset.select,true);x.focus()});
});
window.addEventListener('hashchange',()=>choose(getMode(),false));
choose(getMode()||read(savedKey),false);
})();
