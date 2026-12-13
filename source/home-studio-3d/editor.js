(() => {
'use strict';
const $=id=>document.getElementById(id), all=s=>[...document.querySelectorAll(s)], clone=v=>JSON.parse(JSON.stringify(v));
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const icons={
 plan:'M3 3h18v18H3zM3 13h6V3M9 13v3m0 3v2M15 9h6m-6 0v5',
 box:'m12 2 9 5v10l-9 5-9-5V7zM3 7l9 5 9-5m-9 5v10',
 walk:'M9 5a2 2 0 1 0 4 0 2 2 0 1 0-4 0M5 13l2-4 4-1 4 4 4 1M11 9l-1 6 4 2 1 5m-5-7-2 4-4 2',
 undo:'M9 5 3 11l6 6M4 11h10c4 0 6 2 6 6v2',redo:'m15 5 6 6-6 6m5-6H10c-4 0-6 2-6 6v2',
 folder:'M3 5h7l2 3h9v11H3zM3 10h18', plus:'M4 12h16M12 4v16',
 fit:'M3 9V3h6m6 0h6v6M3 15v6h6m12-6v6h-6M9 9h6v6H9z',
 wall:'M3 5h18v14H3zM3 10h18M3 15h18M9 5v5m7 0v5m-7 0v4',
 expand:'M4 10V4h6m4 0h6v6M4 14v6h6m4 0h6v-6',pin:'M19 10c0 4-7 11-7 11S5 14 5 10a7 7 0 1 1 14 0M9 10a3 3 0 1 0 6 0 3 3 0 1 0-6 0',
 arrow:'m14 5-7 7 7 7',right:'m10 5 7 7-7 7',down:'M5 9l7 7 7-7',close:'m5 5 14 14M19 5 5 19',
 help:'M2 12a10 10 0 1 0 20 0 10 10 0 1 0-20 0M9 9c0-4 6-4 6 0 0 2-3 2-3 5m0 3v.1',
 list:'M4 6h16M4 12h16M4 18h16M9 4v4m7 2v4M8 16v4',room:'M4 20V4h16v16H4zm7-16v8H4m12 2h4',
 sofa:'M5 12V8a3 3 0 0 1 3-3h8a3 3 0 0 1 3 3v4M3 18h18v-6a2 2 0 0 0-4 0v2H7v-2a2 2 0 0 0-4 0zM5 18v2m14-2v2',
 bed:'M3 19V5m0 12h18v2m0-2v-5c0-2-1-3-4-3h-6v5m-8 0h18M5 10a2 2 0 1 0 4 0 2 2 0 1 0-4 0',
 table:'M3 8h18v3H3zM6 11l-1 9m13-9 1 9',cab:'M5 3h14v18H5zM12 3v18M9 11v2m6-2v2',
 light:'M12 2v6m-7 7 4-7h6l4 7H5zm5 3a2 2 0 0 0 4 0',
 plant:'M7 15h10l-1 6H8zM12 15V9M4 4q8 0 8 6-8 0-8-6zm8 9q1-7 8-7-1 7-8 7z',
 chair:'M5 14h14v3H5zM6 14V5a2 2 0 0 1 2-2h8a2 2 0 0 1 2 2v9M7 17v4m10-4v4',
 tv:'M3 5h18v12H3zM8 20h8m-4-3v3',copy:'M8 8h12v13H8zM4 16H3V3h12v1',
 trash:'M3 6h18M6 6l1 15h10l1-15M9 6V3h6v3m-5 4v7m4-7v7',
 save:'M5 3h12l4 4v14H3V3h2m2 0v6h9V3M7 21v-7h10v7',
};
function ic(name){return `<svg class="ic" aria-hidden="true" viewBox="0 0 24 24"><path d="${icons[name]||icons.box}"/></svg>`}
all('[data-icon]').forEach(el=>el.insertAdjacentHTML('afterbegin',ic(el.dataset.icon)));
const types={
 sofa:['长沙发',2.6,.91,.82,'fabric','sofa'],armchair:['单人椅',.76,.80,.82,'fabric','chair'],coffee:['茶几',1.1,.63,.4,'stone','table'],ottoman:['脚凳',.48,.48,.42,'fabric','chair'],rug:['地毯',2.5,1.8,.015,'woven','plan'],tv:['电视',1.65,.06,.94,'metal','tv'],media:['电视柜',2.2,.44,.42,'wood','cab'],bookshelf:['书架',1.2,.36,2.1,'wood','cab'],dining:['餐桌',1.65,.82,.76,'wood','table'],chair:['餐椅',.46,.52,.83,'fabric','chair'],cabinet:['收纳柜',1.2,.55,2.2,'wood','cab'],bed:['双人床',1.8,2.05,.94,'fabric','bed'],nightstand:['床头柜',.48,.42,.51,'wood','cab'],desk:['书桌',1.42,.65,.76,'wood','table'],bench:['长凳',1.05,.42,.45,'wood','table'],plant:['绿植',.52,.52,1.32,'plant','plant'],lamp:['台灯',.32,.32,.5,'metal','light'],pendant:['吊灯',.54,.37,.5,'metal','light'],curtains:['窗帘',1.86,.15,2.4,'fabric','cab'],island:['岛台',1.55,.81,.9,'stone','table'],fridge:['冰箱',.85,.7,1.82,'metal','cab'],sink:['水槽',.71,.59,.85,'ceramic','box'],stove:['灶台',.8,.65,.88,'metal','box'],washer:['洗衣机',.6,.64,.86,'metal','cab'],toilet:['坐便器',.41,.68,.72,'ceramic','chair'],shower:['淋浴间',.93,.95,2.1,'glass','box'],box:['自定义块',.65,.65,.65,'paint','box']
};
const materials={fabric:'布艺',wood:'木作',stone:'岩石',metal:'金属',glass:'玻璃',paint:'漆面',tile:'瓷砖',leather:'皮革',woven:'编织',ceramic:'陶瓷',plant:'绿植'};
const finishes={wood:'木地板',tile:'地砖',balcony:'阳台砖'};
const kinds={solid:'实墙',glass:'玻璃',door:'门板'};
const palettes=[['原木暖白','#ede8dc','#b58b68','#ada190','#d5c9b7'],['奶油浅橡','#f8f3e8','#d0b28b','#e5d5bc','#e9dfcc'],['烟熏胡桃','#e0ded8','#775540','#73776d','#b7b3ad']];
const matColors={fabric:'#b9aca0',wood:'#ad805c',stone:'#d7cfc2',metal:'#585654',glass:'#b7d1cf',plant:'#718262',paint:'#e2d6c2',ceramic:'#ebe9e1',woven:'#b8a48b'};
const key='habitat.home.v1', slotsKey=key+'.slots';
const base=clone(window.HOME_SCENE);
let scene=clone(base),selected=null,mode='orbit',cam=null,tab='rooms',query='',view=null,cut=true,undo=[],redo=[],timer,drag=null,zoom=1;
const groups=['rooms','objects','walls'];
function lookup(id){for(const group of groups){const item=scene[group].find(el=>el.id===id);if(item)return {group,item}}return {}}
const round=n=>Math.round(n*1000)/1000, uid=()=> 'custom-'+Date.now().toString(36)+'-'+Math.random().toString(36).slice(2,6);
function currentRoom(){const {group,item}=lookup(selected);return scene.rooms.find(r=>r.id===(group==='rooms'?item.id:item?.room||cam))||scene.rooms.find(r=>r.id==='living')||scene.rooms[0]}
function toast(s){$('tip').textContent=s;$('tip').classList.add('on');clearTimeout(timer);timer=setTimeout(()=>$('tip').classList.remove('on'),2800)}
function valid(data){
 if(!data||!Array.isArray(data.cameras)||data.cameras.length>100||!data.rooms?.length)return false;
 const idset=new Set();for(const g of [...groups,'cameras']){
 if(!Array.isArray(data[g])||data[g].length>1500)return false;
 for(const el of data[g]){
 if(!el||typeof el.id!=='string'||el.id.length>160||!el.id||typeof el.name!=='string'||el.name.length>160)return false;
 if(g!=='cameras'&&idset.has(el.id))return false;idset.add(el.id);
 if(g!=='cameras'&&!/^#[0-9a-f]{6}$/i.test(el.color))return false;
 for(const field of ({walls:['x1','x2','z1','z2','height','thick'],rooms:['x','z','w','d'],objects:['x','z','w','d','h'],cameras:['x','z','y','yaw']})[g]){
 if(!Number.isFinite(el[field])||Math.abs(el[field])>400||(['w','d','h','height','thick'].includes(field)&&el[field]<=0))return false;
 }
 for(const field of ['y','base','rot','pitch'])if(el[field]!=null&&(!Number.isFinite(el[field])||Math.abs(el[field])>3600))return false;
 if(el.textureData!=null&&(!/^data:image\/jpeg;base64,[A-Za-z0-9+/]+=*$/.test(el.textureData)||el.textureData.length>600000))return false;
 for(const field of ['room','kind','material','type','floor'])if(el[field]!=null&&(typeof el[field]!=='string'||el[field].length>160))return false;
 }
 }return true
}
try{const data=JSON.parse(localStorage.getItem(key));if(valid(data))scene=data}catch{}
function save(){let ok=true;try{localStorage.setItem(key,JSON.stringify(scene))}catch{ok=false}
 $('saved').textContent=ok?'已自动保存 · 此浏览器':'未能保存，请导出方案';$('saved').classList.toggle('error',!ok)}
function savePoint(){return {scene:clone(scene),selected}}
function remember(before){undo.push(before);if(undo.length>55)undo.shift();redo=[]}
function change(fn,msg,style=true,keepFields=false){const before=savePoint();fn();if(style)scene.palette=-1;remember(before);save();render(false,keepFields);if(msg)toast(msg)}
function restore(from,to){if(!from.length)return;to.push(savePoint());const old=from.pop();scene=old.scene;selected=old.selected;save();render()}
function select(id){selected=lookup(id).item?id:null;tab='rooms';query='';document.body.classList.remove('focus');document.body.classList.toggle('inspector',!!selected);render(true)}
function viewMode(next,go){
 if(!view&&next!=='plan'){toast('此环境未启用 3D，仍可编辑平面图');next='plan'}
 mode=next;cam=go?.id||null;$('drawing').hidden=mode!=='plan';$('stage').classList.toggle('quiet',mode==='plan');
 $('walltoggle').hidden=mode!=='orbit'||!view?.setWalls;
 $('panorama').hidden=mode!=='walk'||!view?.exportPanorama;
 $('viewname').textContent=mode==='plan'?'平面布局':mode==='orbit'?'全屋鸟瞰':go?.name||'室内漫游';
 $('modehint').textContent=mode==='plan'?'拖动家具 · 点选区域':mode==='walk'?'拖动环视 · WASD 移动':'拖动旋转 · 滚轮缩放';
 all('[data-mode]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.mode===mode));
 if(mode!=='plan'){view.setMode(mode);if(mode==='orbit')view.setWalls?.(cut?'cut':'full');if(go)view.goto(go)}
 render()
}
$('panorama').addEventListener('click',async ev=>{
 const button=ev.currentTarget;button.disabled=true;button.textContent='正在渲染…';
 try{await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));const f=await view.exportPanorama(),u=URL.createObjectURL(f),a=document.createElement('a');a.href=u;a.download='栖居-360-' +(scene.cameras.find(c=>c.id===cam)?.name||'漫游视点')+'.jpg';a.click();setTimeout(()=>URL.revokeObjectURL(u),20000);toast('已导出 2048 × 1024 全景图');}
 catch(error){toast('导出失败，请检查 WebGL 或刷新后重试');}
 finally{button.disabled=false;button.textContent='导出全景';}
});
function gotoCam(id){
 const target=scene.cameras.find(c=>c.id===id)||scene.cameras[0];
 if(!target)return;
 selected=null;document.body.classList.remove('inspector');viewMode('walk',target);
 const active=$('cameras').querySelector('[aria-pressed=true]');active?.scrollIntoView({block:'nearest',inline:'center'})
}
function mark(t,id){return `data-${t}="${esc(id)}"`}
function render(reset=false,keepFields=false){
 $('undo').disabled=!undo.length;$('redo').disabled=!redo.length;
 $('project').textContent=(palettes[scene.palette??0]?.[0]||'自定义')+' · 全屋设计';
 if(mode==='plan')draw();if(view)view.update(scene,selected);
 const left=$('cameras').scrollLeft;$('cameras').innerHTML=scene.cameras.map(c=>`<button ${mark('go',c.id)} aria-pressed="${mode==='walk'&&cam===c.id}">${esc(c.name)}</button>`).join('');$('cameras').scrollLeft=left;
 if(keepFields)return;const panel=$('details'),top=panel.scrollTop;
 $('back').hidden=!selected;$('panel-title').textContent=selected?({rooms:'空间与地面',objects:'家具与陈设',walls:'墙体与开口'})[lookup(selected).group]:'空间总览';
 panel.innerHTML=selected?inspector():overview();panel.scrollTop=reset?0:top
}
function title(t,small=''){return `<div class="row"><b>${esc(t)}</b><span class="tiny">${esc(small)}</span></div>`}
function itemRow(group,item){
 const hint=group==='rooms'?scene.objects.filter(o=>o.room===item.id).length+' 件':group==='objects'?(types[item.type]?.[0]||'家具'):(kinds[item.kind]||'墙体');
 return `<button ${mark('id',item.id)}>${group==='rooms'?ic('room'):`<i class="swatch" style="background:${esc(item.color)}"></i>`}<span class="name">${esc(item.name)}</span><span class="tiny">${esc(hint)}</span>${ic('right')}</button>`
}
function listRows(){return scene[tab].filter(t=>(t.name+' '+(types[t.type]?.[0]||'')).toLowerCase().includes(query.toLowerCase())).map(item=>itemRow(tab,item)).join('')||'<p class="sub">没有找到匹配的项目。</p>'}
function overview(){
 const stat=(n,unit)=>`<div class="stat">${n}<em>${unit}</em></div>`;
 return `<div class="block"><div class="row">${stat(scene.rooms.length,'空间')}${stat(scene.objects.length,'家具')}${stat(scene.cameras.length,'视点')}</div><p class="sub">按户型图比例估算，尺寸需现场复核。 <a href="reference/" target="_blank" rel="noopener" style="color:var(--accent)">查看参考图 ↗</a></p></div>
 <div class="block">${title('全屋配色','点击试换')}<div class="scheme">${palettes.map(([name,...cols],i)=>`<button data-palette="${i}" aria-pressed="${(scene.palette??0)===i}"><span class="sample">${cols.slice(0,3).map(c=>`<span style="background:${c}"></span>`).join('')}</span>${name}</button>`).join('')}</div></div>
 <div class="block">${title('图层','点选编辑')}<div class="segs">${groups.map((g,i)=>`<button data-tab="${g}" aria-pressed="${g===tab}">${['空间','家具','墙与门窗'][i]}</button>`).join('')}</div>
 <input id="search" aria-label="搜索图层" type="search" placeholder="搜索${tab==='rooms'?'空间':tab==='objects'?'家具':'墙与门窗'}" value="${esc(query)}"><div id="list" class="items">${listRows()}</div>
 <button class="ghost" data-action="new">${ic('plus')}${tab==='walls'?'添加墙段':tab==='rooms'?'添加空间':'添加家具'}</button></div>`
}
function field(k,label,v,type='number',a='',wide=false){return `<label class="${wide?'wide':''}">${label}<input data-field="${k}" type="${type}" value="${esc(v)}" ${a}></label>`}
function options(k,label,v,dict,wide=false){return `<label class="${wide?'wide':''}">${label}<select data-field="${k}">${Object.entries(dict).map(([id,t])=>`<option value="${esc(id)}" ${id===v?'selected':''}>${esc(t)}</option>`).join('')}</select></label>`}
function inspector(){
 const {group:g,item:o}=lookup(selected);if(!o)return '';
 const room=g==='rooms',wall=g==='walls';const model=room?finishes:wall?kinds:materials;
 const among=scene.objects.filter(it=>it.room===selected);
 const dims=wall?[['x1','起点 X'],['z1','起点 Z'],['x2','终点 X'],['z2','终点 Z'],['height','高度'],['thick','厚度'],['base','离地']]:[['w','宽度'],['d','进深'],...(!room?[['h','高度'],['rot','旋转 °']]:[]),['x','中心 X'],['z','中心 Z'],...(!room?[['y','离地']]:[])];
 const go=scene.cameras.some(c=>c.id===selected);
 return `<div class="block"><div class="row"><b>${room?'空间':wall?'构件':'单品'}</b>${go?`<button class="link" ${mark('go',selected)}>${ic('walk')}进入漫游</button>`:''}</div>
 <div class="field-grid">${field('name','名称',o.name,'text','maxlength="64"',true)}
 ${room||wall?'':options('type','替换模型',o.type,Object.fromEntries(Object.entries(types).map(([id,[t]])=>[id,t])))+options('room','所属空间',o.room,Object.fromEntries(scene.rooms.map(r=>[r.id,r.name])))}
 ${options(room?'floor':wall?'kind':'material',room?'铺装':wall?'类别':'表面材质',room?o.floor:wall?o.kind||'solid':o.material,model)}
 ${field('color','颜色',o.color,'color')}</div>
 <div class="chips">${['#f4f0e8','#d1bfa7','#b58b68','#7b5942','#5a4131','#8c9a86','#575754','#222424'].map(c=>`<button title="${c}" aria-label="颜色 ${c}" aria-pressed="${c===o.color}" style="--sw:${c}" data-color="${c}"></button>`).join('')}</div>
 <div class="actions">${o.textureData?`<img src="${esc(o.textureData)}" alt="本地贴图" width="36" height="36" style="max-width:36px;object-fit:cover;border-radius:6px">`:''}<button class="ghost" data-action="texture">${o.textureData?'更换贴图':'上传本地贴图'}</button>${o.textureData?'<button class="ghost" data-action="clear-texture">移除</button>':''}</div>
 ${wall?`<p class="sub">${o.structural?'疑似结构墙。':''}这里只修改示意模型，不代表可拆改。请先核对结构图。</p>`:room?'<p class="sub">空间范围控制地面；墙段、家具可独立调整。</p>':'<p class="sub">换模型保留原尺寸。切换所属空间将移动至该空间中央。</p>'}</div>
 <div class="block">${title('尺寸与位置','单位 m')}<div class="field-grid">${dims.map(([k,t])=>field(k,t,round(o[k]??0),'number',k==='rot'?'min="-360" max="360" step="5"':`step="0.01" min="${['w','d','h','height','thick'].includes(k)?.005:['base','y'].includes(k)?0:-30}" max="30"`)).join('')}</div>
 <div class="actions"><button class="ghost" data-action="copy">${ic('copy')}复制</button>${!room&&!wall?'<button class="ghost" data-action="rot">转 90°</button>':''}<button class="danger" data-action="delete">${ic('trash')}删除</button></div></div>
 ${room?`<div class="block"><div class="row"><b>空间内的家具 · ${among.length}</b><button data-action="add" class="link">＋ 添加</button></div><div class="items">${among.map(it=>itemRow('objects',it)).join('')}</div></div>`:''}`
}

function colorize(index){
 const [,paint,wood,fabric,tile]=palettes[index];
 change(()=>{
 for(const group of groups)for(const it of scene[group]){
 const orig=base[group].find(x=>x.id===it.id);
 if(index===0&&orig){it.color=orig.color;continue}
 if(group==='walls')it.color=it.kind==='door'?wood:it.kind==='glass'?it.color:paint;
 else if(group==='rooms')it.color=it.floor==='wood'?wood:tile;
 else if(['wood','fabric','paint','stone','leather','woven'].includes(it.material))it.color=({wood,paint,stone:tile})[it.material]||fabric;
 }
 scene.palette=index
 },'已切换配色，可撤销',false)
}
function modify(input){
 const {item:o,group}=lookup(selected);if(!o)return;
 const k=input.dataset.field;
 let v=input.value.trim();if(input.type==='number'){
 if(v===''||!Number.isFinite(Number(v))){input.value=o[k]??0;return}
 v=round(Math.max(+input.min,Math.min(+input.max,Number(v))))
 }
 if(v===''||v===o[k]){input.value=o[k]??'';return}
 change(()=>{
 o[k]=v;
 if(k==='room'){const target=scene.rooms.find(r=>r.id===v);if(target){o.x=target.x;o.z=target.z}}
 if(k==='name'&&group==='rooms'){let c=scene.cameras.find(c=>c.id===selected);if(c)c.name=v}
 },null,['color','material','floor'].includes(k),input.type==='number'||input.type==='text');input.value=v
}
function addObject(type){
 const room=scene.rooms.find(r=>r.id===$('add-room')?.value)||currentRoom(),[name,w,d,h,material]=types[type],id=uid();
 $('modal').close();change(()=>{scene.objects.push({id,name,room:room.id,x:room.x,z:room.z,w,d,h,y:type==='pendant'?2.1:0,rot:0,color:matColors[material]||'#b0a48c',type,material});selected=id},'已放到'+room.name+'中央；平面图可拖动',false);
 select(id)
}
function duplicate(){const {item,group}=lookup(selected),copy=clone(item);copy.id=uid();copy.name=item.name+' 副本';
 if(group==='walls'){['x1','z1','x2','z2'].forEach(k=>copy[k]=round(copy[k]+.3))}else{copy.x=round(copy.x+.4);copy.z=round(copy.z+.4)}
 change(()=>{scene[group].push(copy);selected=copy.id},null,false);select(copy.id)
}
function dialog(name,html){
 $('title').textContent=name;$('content').innerHTML=html;
 if(!$('modal').open)$('modal').showModal();$('modal').scrollTop=0
}
function catalog(){
 dialog('添加家具',`<label>放入空间<select id="add-room">${scene.rooms.map(r=>`<option value="${esc(r.id)}" ${r.id===currentRoom().id?'selected':''}>${esc(r.name)}</option>`).join('')}</select></label><div class="catalog">${Object.entries(types).map(([type,[name,,,,,icon]])=>`<button class="ghost" data-add="${type}">${ic(icon)}${name}</button>`).join('')}</div>`)
}
function confirmAction(name,text,run){
 dialog(name,`<p>${esc(text)}</p><div class="actions"><button id="cancel" class="ghost">取消</button><button id="ok" class="solid">确认</button></div>`);
 $('ok').onclick=()=>{$('modal').close();run()};$('cancel').onclick=()=>$('modal').close()
}
function remove(){
 const {item,group}=lookup(selected);if(!item)return;
 if(group==='rooms'&&(scene.rooms.length===1||scene.objects.some(o=>o.room===item.id))){toast('请先将家具移出，并保留至少一个空间');return}
 confirmAction('删除“'+item.name+'”？',group==='walls'?'只影响示意模型，不可据此拆改建筑。':'本次删除可以撤销。',()=>change(()=>{scene[group]=scene[group].filter(it=>it!==item);if(group==='rooms')scene.cameras=scene.cameras.filter(c=>c.id!==selected);selected=null},'已删除，可撤销',false))
}
function slots(){try{const list=JSON.parse(localStorage.getItem(slotsKey));return Array.isArray(list)?list.filter(x=>x&&valid(x.data)):[]}catch{return []}}
function fileDialog(){
 dialog('我的方案',`<p>修改会自动保存在这个浏览器中。导出 JSON 可带走尺寸、材质、贴图和家具位置。</p>
 <div class="actions"><button class="ghost" id="import">导入 JSON</button><button class="solid" id="export">${ic('save')}导出 JSON</button></div>
 <div class="block"><label>另存本机快照<input id="snap-title" maxlength="40" value="方案 ${slots().length+1}"></label><div class="actions"><button class="ghost" id="snapshot">＋ 保存当前版本</button><button class="danger" id="reset">恢复原方案</button></div></div>
 ${slots().map((slot,i)=>`<div class="files-row"><span class="stretch">${esc(slot.title)}<small class="tiny">${esc(slot.date)}</small></span><button class="ghost" data-open="${i}">载入</button><button class="danger" aria-label="删除快照" data-drop="${i}">${ic('trash')}</button></div>`).join('')}`);
 $('snapshot').onclick=()=>{const title=$('snap-title').value.trim()||'新方案',list=slots();list.unshift({title,date:new Date().toLocaleString('zh-CN'),data:scene});try{localStorage.setItem(slotsKey,JSON.stringify(list));fileDialog()}catch{$('modal').close();toast('本机空间不足，请导出 JSON 备份')}};
 $('export').onclick=()=>{const url=URL.createObjectURL(new Blob([JSON.stringify(scene,null,2)],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download='栖居-全屋设计-'+new Date().toISOString().slice(0,10)+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),15000)};
 $('import').onclick=()=>$('loadfile').click();
 $('reset').onclick=()=>confirmAction('恢复原方案？','现有改动会被替换，已保存的快照不受影响。',()=>replaceScene(clone(base)))
}
function replaceScene(next){change(()=>{scene=next;selected=null;cam=null;zoom=1},'方案已载入',false);if(mode==='walk')gotoCam(scene.cameras[0]?.id)}
$('loadfile').onchange=async e=>{
 const f=e.target.files[0];if(!f)return;e.target.value='';
 try{if(f.size>25000000)throw Error();const next=JSON.parse(await f.text());if(!valid(next))throw Error();
 confirmAction('导入此方案？',next.rooms.length+' 个空间，'+next.objects.length+' 件家具。将替换当前版本，可撤销。',()=>replaceScene(next))
 }catch{$('modal').close();toast('文件过大或格式不对，请选用本工具导出的 JSON')}
};
function texture(){
 const input=document.createElement('input');input.type='file';input.accept='image/jpeg,image/png,image/webp';const id=selected;
 input.onchange=async()=>{const f=input.files[0];if(!f)return;
 try{
 if(!['image/jpeg','image/png','image/webp'].includes(f.type)||f.size>25000000)throw Error();
 const im=await createImageBitmap(f),ratio=Math.min(1,512/Math.max(im.width,im.height));
 const canv=document.createElement('canvas');canv.width=Math.max(1,Math.round(im.width*ratio));canv.height=Math.max(1,Math.round(im.height*ratio));
 const ctx=canv.getContext('2d');ctx.fillStyle='#fff';ctx.fillRect(0,0,canv.width,canv.height);ctx.drawImage(im,0,0,canv.width,canv.height);im.close();
 const obj=lookup(id).item;if(!obj)return;
 change(()=>{obj.textureData=canv.toDataURL('image/jpeg',.82)},'已应用本地贴图')
 }catch{toast('请选择 25 MB 以内的 JPG、PNG 或 WebP')}
 };input.click()
}
function draw(){
 const xx=scene.rooms.flatMap(r=>[r.x-r.w/2,r.x+r.w/2]),zz=scene.rooms.flatMap(r=>[r.z-r.d/2,r.z+r.d/2]);
 const sx=Math.min(...xx),sz=Math.min(...zz),sw=Math.max(...xx)-sx,sd=Math.max(...zz)-sz;
 const w=(sw+1)/zoom,d=(sd+2.7)/zoom,x=sx+(sw-w)/2,z=sz+(sd-d)/2;
 const svg=`<svg viewBox="${x} ${z} ${w} ${d}" aria-label="户型图，拖动家具调整位置">
 ${scene.rooms.map(r=>`<rect ${mark('id',r.id)} x="${r.x-r.w/2}" y="${r.z-r.d/2}" width="${r.w}" height="${r.d}" fill="${r.color}" fill-opacity=".45" stroke="${r.id===selected?'#b2672e':'#cbc5b8'}" stroke-width="${r.id===selected?.13:.02}"><title>${esc(r.name)}</title></rect>`).join('')}
 ${scene.objects.map(o=>{
 const a=o.w/2,b=o.d/2,on=o.id===selected;
 const shape=['plant','lamp','pendant','ottoman'].includes(o.type)?`<ellipse rx="${a}" ry="${b}"/>`:`<rect x="${-a}" y="${-b}" width="${o.w}" height="${o.d}" rx="${['coffee','dining','chair'].includes(o.type)?.1:.03}"/>`;
 const inside=o.type==='bed'?`<rect x="${-a*.9}" y="${-b*.9}" width="${a*1.8}" height="${b*.36}" rx=".05" fill="#fff9"/><path d="M0 ${-b*.9}v${b*.36}M${-a} ${-b*.4}h${a*2}"/>`:o.type==='sofa'?`<rect x="${-a*.87}" y="${-b*.45}" width="${a*1.74}" height="${b*1.36}" rx=".08" fill="#fff4"/><path d="M0 ${-b*.45}v${b*1.36}"/>`:'';
 return `<g ${mark('id',o.id)} data-drag="1" transform="translate(${o.x} ${o.z}) rotate(${-o.rot||0})" fill="${o.color}" fill-opacity="${o.type==='rug'?.48:.94}" stroke="${on?'#b45e23':'#5c5449'}" stroke-width="${on?.065:.017}"><title>${esc(o.name)}</title>${shape}${inside}</g>`
 }).join('')}
 ${scene.walls.filter(o=>(o.base||0)<2||o.id===selected).map(o=>`<line ${mark('id',o.id)} x1="${o.x1}" y1="${o.z1}" x2="${o.x2}" y2="${o.z2}" stroke="${o.id===selected?'#bb6d2e':o.kind==='glass'?'#7197a5':o.kind==='door'?'#916d45':'#45413b'}" stroke-width="${Math.max(.05,o.thick)}" stroke-linecap="square"><title>${esc(o.name)}</title></line>`).join('')}
 ${scene.rooms.map(r=>`<text ${mark('id',r.id)} x="${r.x}" y="${r.z}" font-size=".20" font-weight="600" text-anchor="middle" dominant-baseline="middle" fill="${r.id===selected?'#a95218':'#3d342b'}" stroke="#faf8ee" paint-order="stroke" stroke-width=".062">${esc(r.name)}</text>`).join('')}
 </svg>`;$('drawing').innerHTML=svg
}
function point(e){const svg=$('drawing').firstElementChild;return new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse())}
$('drawing').onpointerdown=e=>{
 if(e.button!==0)return;const group=e.target.closest('[data-drag]');if(!group)return;
 const o=lookup(group.dataset.id).item;
 drag={o,start:point(e),x:o.x,z:o.z,group,before:savePoint(),moved:false};$('drawing').setPointerCapture(e.pointerId)
};
$('drawing').onpointermove=e=>{
 if(!drag)return;const p=point(e),{start,o,x,z,group}=drag;
 if(!drag.moved&&Math.hypot(p.x-start.x,p.y-start.y)<.045)return;drag.moved=true;
 o.x=round(x+p.x-start.x);o.z=round(z+p.y-start.y);group.setAttribute('transform',`translate(${o.x} ${o.z}) rotate(${-o.rot||0})`)
};
$('drawing').onpointerup=()=>{
 if(!drag)return;const {o,before,moved}=drag;drag=null;
 if(moved){const to=scene.rooms.find(r=>Math.abs(r.x-o.x)<=r.w/2&&Math.abs(r.z-o.z)<=r.d/2);if(to)o.room=to.id;remember(before);save()}select(o.id)
};$('drawing').onpointercancel=()=>{if(drag){scene=drag.before.scene;drag=null;render()}};
$('drawing').onwheel=e=>{e.preventDefault();zoom=Math.max(.6,Math.min(2.8,zoom*Math.exp(-e.deltaY*.001)));draw()};
$('details').onchange=e=>{if(e.target.dataset.field)modify(e.target)};
$('details').oninput=e=>{if(e.target.id==='search'){query=e.target.value;$('list').innerHTML=listRows()}};
function focus(on){document.body.classList.toggle('focus',on);if(on)document.body.classList.remove('inspector');$('expand').setAttribute('aria-pressed',on)}
$('expand').onclick=()=>focus(!document.body.classList.contains('focus'));
$('back').onclick=()=>{select(null);document.body.classList.add('inspector')};
$('hide-panel').onclick=()=>document.body.classList.remove('inspector');
$('show-panel').onclick=()=>document.body.classList.add('inspector');
$('walltoggle').onclick=()=>{cut=!cut;view.setWalls?.(cut?'cut':'full');$('walltoggle').innerHTML=ic('wall')+(cut?'完整墙体':'低墙视图')};
$('fit').onclick=()=>{if(mode==='plan'){zoom=1;draw()}else if(mode==='walk')gotoCam(cam);else view?.reset?.()};
$('undo').onclick=()=>restore(undo,redo);$('redo').onclick=()=>restore(redo,undo);
$('close').onclick=()=>$('modal').close();$('files').onclick=fileDialog;$('add').onclick=catalog;
$('info').onclick=()=>dialog('使用说明','<p>这是根据所给户型草图和效果图搭建的可编辑概念模型。未提供实测尺寸，标注均为估算，不能用作施工图。</p><p>平面图：点选地面、家具、墙段；按住家具拖动。墙段、门窗或高位构件也可以从图层列表选择。位置 X 向右、Z 向下，均为米。</p><p>全屋 3D：拖动旋转，滚轮缩放。漫游：点底部房间进入该视角，拖动环视，WASD 移动。点击实体可编辑，上传本地图片可换贴图。</p><p>⌘Z 撤销，⇧⌘Z 重做。浏览器存储容量有限，请定期导出 JSON。在同一浏览器同一地址重新打开可恢复上次修改。</p>');
document.addEventListener('click',e=>{
 const t=e.target.closest('[data-go],[data-mode],[data-id],[data-add],[data-open],[data-drop],[data-tab],[data-action],[data-palette],[data-color]');if(!t)return;
 const a=t.dataset;
 if(a.mode)return a.mode==='walk'?gotoCam('living'):viewMode(a.mode);
 if(a.go)return gotoCam(a.go);if(a.id)return select(a.id);
 if(a.tab){tab=a.tab;query='';render();return}
 if(a.palette!=null)return colorize(+a.palette);if(a.color)return change(()=>lookup(selected).item.color=a.color);
 if(a.add)return addObject(a.add);
 if(a.open!=null){const data=slots()[+a.open]?.data;if(data)confirmAction('载入快照？','当前编辑会被替换，可撤销。',()=>replaceScene(data));return}
 if(a.drop!=null){const list=slots();confirmAction('删除快照？','此操作不能撤销，不会影响当前场景。',()=>{list.splice(+a.drop,1);localStorage.setItem(slotsKey,JSON.stringify(list));fileDialog()});return}
 switch(a.action){
 case 'rot':return change(()=>{const o=lookup(selected).item;o.rot=((o.rot||0)+90)%360},null,false);
 case 'add':return catalog();
 case 'new':if(tab==='objects')return catalog();
 {const id=uid(),r=currentRoom();change(()=>{scene[tab].push(tab==='walls'?{id,name:'新增墙段',x1:r.x-1,z1:r.z,x2:r.x+1,z2:r.z,base:0,height:2.75,thick:.12,kind:'solid',color:'#eee7db'}:{id,name:'新增空间',x:round(r.x+r.w/2+1),z:r.z,w:2,d:2,floor:'wood',color:'#ccb89d'});selected=id},null,false);return select(id)}
 case 'copy':return duplicate();case 'delete':return remove();case 'texture':return texture();case 'clear-texture':return change(()=>delete lookup(selected).item.textureData)
 }
});
document.addEventListener('keydown',e=>{
 if($('modal').open||e.target.matches('input,select,textarea,[contenteditable=true]'))return;
 if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='z'){e.preventDefault();e.shiftKey?restore(redo,undo):restore(undo,redo)}
 if(e.key==='Escape'){focus(false);select(null)}
 if(e.key==='Delete'&&selected)remove()
});
try{view=window.createHomeView($('stage'),select)}catch(e){console.warn('3D unavailable; using floor plan.',e)}
viewMode(view?'orbit':'plan');
if(!view){$('modehint').textContent='3D 不可用 · 仍可编辑平面';toast('3D 未能启动，已使用平面图')}
})();

