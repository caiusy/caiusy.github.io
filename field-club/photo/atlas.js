'use strict';
(()=>{
const $=s=>document.getElementById(s),area=$('area'),sheet=$('sheet'), key='caius.photo.atlas.v1';
const tabs=['map','scenes','labs','fix'], safeId=id=>modules.some(x=>x.id===id), mod=id=>modules.find(x=>x.id===id);
let done=new Set(), view='map', from=null, selected='';
try{const a=JSON.parse(localStorage.getItem(key));if(Array.isArray(a))done=new Set(a.filter(safeId))}catch{}
const save=()=>{try{localStorage.setItem(key,JSON.stringify([...done]))}catch{}};
const num=(v,min,max,otherwise)=>Number.isFinite(v)?Math.min(max,Math.max(min,v)):otherwise;
const bt=(label,a)=>'<button type="button" class="button" '+a+'>'+label+'</button>';
const labState={f1:16,f2:28,d:2.1,width:3.35,crop:false,case:'gallery',a1:5.6,a2:5.6,s1:250,s2:1000,i1:400,i2:1600};
const select=(list,value,format=x=>String(x))=>list.map(x=>'<option value="'+x+'"'+(value===x?' selected':'')+'>'+format(x)+'</option>').join('');
const title=(code,heading,hint)=>'<header class="sectiontitle"><div><p class="eyebrow">'+code+'</p><h2>'+heading+'</h2></div><p>'+hint+'</p></header>';
function drawMap(){
 area.innerHTML=title('01 / THE CAMERA SYSTEM','从看见到交付','实操完成 '+done.size+' / '+modules.length+' 个模块')+'<div class="flow">'+groups.map(([name,note,...ids],i)=>'<section class="station"><header class="stationhead"><span>0'+(i+1)+'</span><h3>'+name+'</h3><small>'+note+'</small></header>'+ids.map(id=>{const m=mod(id);return '<button type="button" data-module="'+id+'"><i>'+ (done.has(id)?'✓':'↗')+'</i><b>'+m.name+'</b><span>'+m.tag+'</span></button>'}).join('')+'</section>').join('')+'</div><div class="spot"><div><h3>拿你遇到过的画展卡点试一遍</h3><p>站在同一个位置，比较 28mm 拍不全和 16mm 拍得下的区别。</p></div>'+bt('比较两支镜头 ↗','data-lab="lens"')+'</div>';
}
function drawScenes(){
 area.innerHTML=title('02 / FIELD RECIPES','带着相机去哪里','参数是起点，不是规定')+'<div class="tabgrid">'+recipes.map(([name,tag,sets,how,exercise,id,n],i)=>'<article class="scene"><div class="eyebrow">S'+String(i+1).padStart(2,'0')+' / '+tag+'</div><h3>'+name+'</h3><span class="set">'+sets+'</span><p>'+how+'</p><p><strong>实拍验收：</strong>'+exercise+'</p><div class="actions">'+bt('看对应原理','data-module="'+id+'"')+(n===null?'':'<a class="button" href="./sim/?lesson='+n+'">进模拟关 ↗</a>')+'</div></article>').join('')+'</div>';
}
function drawFix(){
 area.innerHTML=title('04 / TROUBLESHOOTING','出了问题，先查哪一层','逐项排查，不盲调参数')+cases.map(([pain,lead,answer,id,l])=>'<details class="record"><summary>'+pain+'</summary><p><strong>'+lead+'。</strong>'+answer+'</p><div class="actions">'+bt('看对应原理','data-module="'+id+'"')+(l?bt('打开参数实验','data-lab="'+l+'"'):'')+'</div></details>').join('');
}
function drawLabs(){
 const f=[16,20,25,28,35,50,85,100,150,200],a=[2.8,4,5.6,8,11,16],s=[1,2,4,8,15,30,50,60,100,125,250,500,800,1000,1250,2000,4000],i=[100,200,400,800,1600,3200,6400,12800];
 area.innerHTML=title('03 / BENCH','拨动参数，看哪里变了','对比图与一档逻辑')+'<div class="tabgrid"><article class="lab" id="lens"><p class="eyebrow">01 / FIELD OF VIEW</p><h3>视角和覆盖范围</h3><p>同一机位对比两支镜头。启用 Super 35 时，A 保持全画幅，B 按约 1.5× 等效视角计算。</p><div class="lablegend">'+bt('画展 · 2.1m','data-lenscase="gallery"')+bt('球场 · 12m','data-lenscase="court"')+bt('同焦段看裁切','data-lenscase="crop"')+'</div><div class="form"><label>视角 A <select data-x="f1">'+select(f,labState.f1,x=>x+' mm')+'</select></label><label>视角 B <select data-x="f2">'+select(f,labState.f2,x=>x+' mm')+'</select></label><label>拍摄距离 (m) <input data-x="d" type="number" inputmode="decimal" min=".3" max="100" step=".1" value="'+labState.d+'"></label><label>主体宽度 (m) <input data-x="width" type="number" inputmode="decimal" min=".1" max="40" step=".01" value="'+labState.width+'"></label><label class="full"><input data-x="crop" type="checkbox" '+(labState.crop?'checked':'')+'>B 切到 Super 35（A 保持全画幅）</label></div><svg id="lenschart" class="chart" viewBox="0 0 500 200" role="img" aria-label="画幅和主体宽度对比图"></svg><output class="out" id="lensout" aria-live="polite"></output><small>近似按理想镜头和与成像面平行的主体计算；不包含镜头畸变、对焦呼吸或追加的防抖裁切。图案为比例示意。</small></article><article class="lab" id="ev"><p class="eyebrow">02 / EXPOSURE</p><h3>同样亮，不代表同一张</h3><p>固定场景照度，看哪项改变了到达传感器的光、哪项只是调整成像亮度。</p><div class="lablegend">'+bt('快两档，ISO 补回','data-evcase="freeze"')+bt('收两档光圈','data-evcase="aperture"')+bt('夜景静物','data-evcase="night"')+'</div><div class="form">'+[1,2].map(j=>'<label>'+ (j===1?'A':'B')+' · 光圈 <select data-x="a'+j+'">'+select(a,labState['a'+j],x=>'f/'+x)+'</select></label><label>'+ (j===1?'A':'B')+' · 快门 <select data-x="s'+j+'">'+select(s,labState['s'+j],x=>x===1?'1 秒':'1/'+x+' 秒')+'</select></label><label class="full">'+ (j===1?'A':'B')+' · ISO <select data-x="i'+j+'">'+select(i,labState['i'+j])+'</select></label>').join('')+'</div><output class="out" id="evout" aria-live="polite"></output><small>未模拟自动测光、动态范围、机身内部处理或镜头透过率。跨 ISO 的噪声结果要看真实底片。</small></article></div>';
 chart();
}
function chart(){
 const L=labState,sg=n=>(n>=0?'+':'')+(Math.abs(n)<.06?0:n).toFixed(1);
 const sw=35.9,w1=sw*L.d/L.f1,w2=(sw/(L.crop?1.5:1))*L.d/L.f2;
 const scale=380/Math.max(w1,w2,L.width)*.96, x=250;
 const render=(w,y,stroke,fill)=>'<rect x="'+(x-w*scale/2)+'" y="'+(y-19)+'" width="'+(w*scale)+'" height="38" rx="2" stroke="'+stroke+'" fill="'+fill+'" vector-effect="non-scaling-stroke"/>';
 $('lenschart').innerHTML='<path d="M250 21v158" stroke="#777668" stroke-dasharray="4 6"/>'+render(w1,65,'#f0c380','#f0c38023')+render(w2,132,'#aad6bf','#aad6bf25')+render(L.width,65,'#e9dfc5','none')+render(L.width,132,'#e9dfc5','none')+'<g fill="#fff1d4" font-size="13" font-family="monospace"><text x="16" y="33">A '+L.f1+'mm</text><text x="16" y="101">B '+L.f2+'mm</text><text x="16" y="183">□ 主体 / '+L.width.toFixed(2)+' m</text></g>';
 const line=(name,f,w)=>name+' '+f+'mm：拍宽约 '+w.toFixed(2)+' m · 主体占 '+Math.round(100*L.width/w)+'% · '+(w>=L.width?'拍得下':'会裁切');
 $('lensout').textContent=line('A',L.f1,w1)+'\n'+line('B',L.f2,w2)+(L.crop?'\nB 约等效全画幅 '+(L.f2*1.5).toFixed(1)+' mm 视角，物理焦距不变。':'');
 const op=2*Math.log2(L.a1/L.a2),sh=Math.log2(L.s1/L.s2),gain=Math.log2(L.i2/L.i1),rel=op+sh+gain;
 $('evout').textContent='B 相对 A\n光圈 '+sg(op)+' 档　快门 '+sg(sh)+' 档　ISO '+sg(gain)+' 档\n入射光 '+sg(op+sh)+' 档 · 近似成像亮度 '+sg(rel)+' 档\n'+(L.s2>L.s1?'B 更容易冻结动作。':L.s2<L.s1?'B 更容易留住拖影。':'两张快门相同。')+(L.a2>L.a1?' B 景深通常更大。':L.a2<L.a1?' B 景深通常更浅。':'');
}
function navigate(next,scroll=false){
 if(!tabs.includes(next)) next='map';
 view=next;
 document.querySelectorAll('[data-tab]').forEach(a=>{if(a.dataset.tab===view)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current')});
 ({map:drawMap,scenes:drawScenes,labs:drawLabs,fix:drawFix})[view]();
 if(scroll)document.querySelector('.nav').scrollIntoView({block:'start'});
}
function toLab(which){
 if(sheet.open)sheet.close();
 navigate('labs',true);
 if(location.hash!=='#labs')history.pushState(null,'','#labs');
 const card=$(which);
 if(card)window.requestAnimationFrame(()=>{const dest=window.scrollY+card.getBoundingClientRect().top-document.querySelector('.nav').getBoundingClientRect().height-10;window.scrollTo(0,dest)});
}
function open(id,origin){
 const m=mod(id);if(!m)return;
 if(origin)from=origin;selected=id;$('sheetlabel').textContent=m.group+' / '+m.icon;
 $('details').innerHTML='<h2 id="sheetname">'+m.name+'</h2><p class="intro">'+m.intro+'</p>'+m.steps.map(([n,d])=>'<section class="lesson"><h3>'+n+'</h3><p>'+d+'</p></section>').join('')+'<p class="exercise"><strong>拿相机试一次</strong>'+m.try+'</p><p class="proof"><b>掌握验收：</b>'+m.check+'</p><div class="actions">'+bt(done.has(id)?'✓ 已完成 · 点击取消':'实际做过，记为完成','data-done="'+id+'" aria-pressed="'+done.has(id)+'"')+(m.lab?bt('去动参数 ↗','data-lab="'+m.lab+'"'):'')+'<a class="button" href="'+m.link+'" target="_blank" rel="noopener noreferrer">查官方说明 ↗</a></div>';
 if(!sheet.open)sheet.showModal();
}
window.addEventListener('hashchange',()=>navigate(location.hash.slice(1),true));
sheet.addEventListener('close',()=>{if(from?.isConnected)from.focus();else if(view==='map'&&selected)area.querySelector('[data-module="'+selected+'"]')?.focus();from=null});
$('close').onclick=()=>sheet.close();
sheet.addEventListener('click',e=>{if(e.target!==sheet)return;const b=sheet.getBoundingClientRect();if(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom)sheet.close()});
document.addEventListener('click',e=>{
 const b=e.target.closest('button');
 if(!b)return;
 const d=b.dataset;
 if(d.module)open(d.module,b);
 else if(d.done){if(done.has(d.done))done.delete(d.done);else done.add(d.done);save();b.setAttribute('aria-pressed',String(done.has(d.done)));b.textContent=done.has(d.done)?'✓ 已完成 · 点击取消':'实际做过，记为完成';if(view==='map')drawMap();}
 else if(d.lab)toLab(d.lab);
 else if(d.lenscase){
 Object.assign(labState,({gallery:{f1:16,f2:28,d:2.1,width:3.35,crop:false},court:{f1:28,f2:100,d:12,width:5,crop:false},crop:{f1:16,f2:16,d:2.1,width:3.35,crop:true}})[d.lenscase]);drawLabs();area.querySelector('[data-lenscase="'+d.lenscase+'"]')?.focus({preventScroll:true});
 }else if(d.evcase){
 Object.assign(labState,({freeze:{a1:5.6,a2:5.6,s1:250,s2:1000,i1:400,i2:1600},aperture:{a1:4,a2:8,s1:250,s2:250,i1:400,i2:400},night:{a1:5.6,a2:5.6,s1:30,s2:1,i1:3200,i2:100}})[d.evcase]);drawLabs();area.querySelector('[data-evcase="'+d.evcase+'"]')?.focus({preventScroll:true});
 }
});
area.addEventListener('change',e=>{
 const el=e.target,k=el.dataset.x;if(!k)return;
 if(k==='crop')labState[k]=el.checked;
 else{
 const range=k==='d'?[.3,100]:k==='width'?[.1,40]:[1,12800];
 labState[k]=num(el.valueAsNumber??Number(el.value),range[0],range[1],labState[k]);
 if(el.type==='number')el.value=labState[k];
 }
 chart();
});
document.querySelectorAll('[data-tab]').forEach(a=>a.addEventListener('click',e=>{e.preventDefault();if(location.hash!==a.hash)history.pushState(null,'',a.hash);navigate(a.dataset.tab,true)}));
window.addEventListener('popstate',()=>navigate(location.hash.slice(1),true));
navigate(location.hash.slice(1),Boolean(location.hash));
})();
