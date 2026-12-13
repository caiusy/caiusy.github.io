(() => {
const T=window.THREE,$=id=>document.getElementById(id),host=$('panorama'),img=$('fallback'),status=$('status'),tilt=$('tilt'),reset=$('reset'),full=$('full'),map=$('roommap');
const scenes=new Map([{"id":"living","label":"客厅","sub":"客餐厅 · 中央视点","series":"HABITAT / 01 / PUBLIC LIVING","src":"pano/v01-oak-living.jpg","yaw":0,"pitch":0,"fov":72,"type":"概念效果图 · 非施工图","file":"栖居-客厅-360.jpg"},{"id":"dining","label":"餐厅","sub":"向右看餐桌与餐边柜 · 与客厅共用全景","series":"HABITAT / 02 / DINING ANGLE","src":"pano/v01-oak-living.jpg","yaw":2.32,"pitch":-0.08,"fov":61,"type":"概念效果图 · 非施工图","file":"栖居-餐厅-360.jpg"},{"id":"balcony","label":"阳台","sub":"面向阳台的公区取景 · 与客厅共用全景","series":"HABITAT / 03 / BALCONY ANGLE","src":"pano/v01-oak-living.jpg","yaw":-0.11,"pitch":-0.045,"fov":53,"type":"概念效果图 · 非施工图","file":"栖居-阳台-360.jpg"},{"id":"kitchen","label":"厨房","sub":"L 形台面 · 灰色哑光砖","series":"HABITAT / 04 / KITCHEN","src":"pano/v03-kitchen.jpg","yaw":0,"pitch":0,"fov":68,"type":"概念效果图 · 非施工图","file":"栖居-厨房-360.jpg"},{"id":"master","label":"主卧","sub":"原木地板 · 暖灰软包 · 米白床品","series":"HABITAT / 05 / PRIMARY BEDROOM","src":"pano/v03-master.jpg","yaw":0,"pitch":-0.025,"fov":72,"type":"概念效果图 · 非施工图","file":"栖居-主卧-360.jpg"},{"id":"second","label":"次卧","sub":"暖白收纳 · 鼠尾草绿布艺","series":"HABITAT / 06 / SECOND BEDROOM","src":"pano/v03-second.jpg","yaw":0,"pitch":-0.025,"fov":72,"type":"概念效果图 · 非施工图","file":"栖居-次卧-360.jpg"},{"id":"study","label":"多功能房","sub":"窗边书桌 · 可替换沙发床","series":"HABITAT / 07 / STUDY & FLEX","src":"pano/v03-study.jpg","yaw":0,"pitch":-0.025,"fov":72,"type":"概念效果图 · 非施工图","file":"栖居-多功能房-360.jpg"},{"id":"bath1","label":"主卫","sub":"哑光灰砖 · 无框玻璃 · 白橡木浴室柜","series":"HABITAT / 08 / PRIMARY BATH","src":"pano/v03-bath1.jpg","yaw":0,"pitch":-0.045,"fov":67,"type":"概念效果图 · 非施工图","file":"栖居-主卫-360.jpg"},{"id":"bath2","label":"客卫","sub":"米灰防滑砖 · 长虹玻璃 · 圆镜","series":"HABITAT / 09 / GUEST BATH","src":"pano/v03-bath2.jpg","yaw":0,"pitch":-0.045,"fov":67,"type":"概念效果图 · 非施工图","file":"栖居-客卫-360.jpg"},{"id":"entry","label":"门厅","sub":"入户门 · 鞋柜 · 客餐厅方向","series":"HABITAT / 10 ENTRY"},{"id":"hall","label":"过道","sub":"卧室、两卫与客餐厅之间的通道","series":"HABITAT / 11 HALL"}].map(s=>[s.id,s])),plan=[["balcony",65.9,10.1],["master",19.8,24],["second",48.5,30],["living",79.1,33],["hall",41,46.7],["bath1",12.2,55.1],["study",31.3,64],["bath2",52,64.3],["dining",79.1,63],["kitchen",68.9,86.1],["entry",88.2,86.6]],common=new Set(['living','dining','balcony']);
function locationRoom(){const k=new URL(location.href).searchParams.get('room');return scenes.has(k)?k:'living'}
function choices(k){return new Set([...(common.has(k)?['reference']:[]),'layout',])}
function desired(k){const s=new URL(location.href).searchParams.get('view');return choices(k).has(s)?s:'layout'}
let room=locationRoom(),source=desired(room),yaw=0,pitch=0,fov=58,seq=0,locked=true;
const clamp=(x,l,h)=>Math.max(l,Math.min(h,x));
function fallback(message){status.textContent=message;host.classList.remove('ready')}
function btn(id){const b=document.createElement('button');b.textContent=scenes.get(id).label;b.type='button';b.dataset.room=id;b.onclick=()=>{if(map.open)map.close();setRoom(id)};return b}
$('materials').onclick=()=>$('palette').showModal();$('rooms').onclick=()=>map.showModal();
for(const k of scenes.keys()){$('quickrooms').append(btn(k));$('roomlist').append(btn(k))}
for(const [k,x,y] of plan){const b=btn(k);Object.assign(b.style,{left:x+'%',top:y+'%'});map.querySelector('.schematic').append(b)}
function writeLink(){const url=new URL(location.href);if(room==='living')url.searchParams.delete('room');else url.searchParams.set('room',room);url.searchParams.set('view',source);history.replaceState(null,'',url)}
function setRoom(k){if(!scenes.has(k))return;room=k;if(source==='reference'&&!common.has(k))source='layout';writeLink();go()}
function current(){
 const s=scenes.get(room);
 if(source==='layout')return {...s,src:'pano/layout-strict/'+room+'.jpg',yaw:0,pitch:-.08,fov:58,file:'栖居-户型模型-4K-'+s.label+'.jpg',type:'原图描摹 · 4K · 不作施工尺寸',sub:s.sub.split(' · 与客厅共用全景')[0].replace('公区取景','户型视点')};
 if(source==='reference')return {...s,label:room==='living'?'原始全景':s.label,src:'reference/look.jpg',series:'REFERENCE / ORIGINAL',yaw:s.yaw||0,pitch:-.025,fov:59,type:'原始公区参考全景',sub:'你上传的原始全景 · 非生成图',file:'栖居-原始参考全景.jpg'};
 return {...s,src:'pano/layout-strict/'+room+'.jpg',yaw:0,pitch:0,fov:58};
}
for(const b of document.querySelectorAll('[data-view]'))b.onclick=()=>{if(choices(room).has(b.dataset.view)){source=b.dataset.view;writeLink();go()}};
function showTrace(){
 const svg=$('plan-trace'), t=$('trace-toggle'), active=svg.hasAttribute('hidden');
 if(active&&svg.childElementCount===0){
  const ns='http://www.w3.org/2000/svg', map=new Map();
  for(const w of (window.HOME_SCENE?.walls||[])){
   const coords=[Math.round(w.x1*110+594),Math.round(w.z1*110+611),Math.round(w.x2*110+594),Math.round(w.z2*110+611)];
   const reverse=[coords[2],coords[3],coords[0],coords[1]];
   const id=[coords.join('.'),reverse.join('.')].sort()[0], code=w.kind==='glass'?'window':w.kind==='door'?'door':(w.base||0)>1.9?'lintel':'wall';
   const weights={lintel:0,wall:1,window:2,door:3},prior=map.get(id);
   if(!prior||weights[code]>weights[prior.code])map.set(id,{code,coords,name:w.name});
  }
  for(const {code,coords,name} of map.values()){
   const line=document.createElementNS(ns,'line');line.setAttribute('x1',coords[0]);line.setAttribute('y1',coords[1]);line.setAttribute('x2',coords[2]);line.setAttribute('y2',coords[3]);line.setAttribute('stroke',{window:'#187cac',door:'#28835e',wall:'#8e461d',lintel:'#aa8d60'}[code]);line.setAttribute('stroke-width',code==='lintel'?4:7);if(code==='lintel')line.setAttribute('stroke-dasharray','7 8');const title=document.createElementNS(ns,'title');title.textContent=name;line.append(title);svg.append(line);
  }
 }
 svg.toggleAttribute('hidden',!active);t.setAttribute('aria-pressed',String(active));t.textContent=active?'只看原图':'叠看描摹线';
}
$('trace-toggle').onclick=showTrace;
window.addEventListener('popstate',()=>{room=locationRoom();source=desired(room);go()});
let r,m,stage,cam,canvas,a=1;const cache=new Map(),pointers=new Map();let pinch=0;
try{if(!T)throw Error();r=new T.WebGLRenderer({antialias:false})}catch{fallback('当前浏览器未开启全景渲染，仍可下载图片。')}
function draw(){if(!r||!m.uniforms.panorama.value)return;m.uniforms.direction.value.set(yaw,pitch);m.uniforms.scale.value=Math.min(Math.tan(fov*Math.PI/360),Math.tan(87*Math.PI/360)/a);m.uniforms.aspect.value=a;r.render(stage,cam)}
function go(){
 const s=current(),request=++seq;host.setAttribute('aria-label',s.label+' 360 度全景');
 for(const b of document.querySelectorAll('[data-room]'))b.setAttribute('aria-current',String(b.dataset.room===room));
 for(const b of document.querySelectorAll('[data-view]')){b.hidden=!choices(room).has(b.dataset.view);b.setAttribute('aria-pressed',String(b.dataset.view===source))}
 const sc=$('quickrooms'),active=sc.querySelector('[aria-current=true]');if(active)sc.scrollLeft=Math.max(0,active.offsetLeft+active.offsetWidth/2-sc.clientWidth/2);
 yaw=s.yaw;pitch=s.pitch;fov=s.fov;
 $('heading').textContent=room==='living'&&source==='layout'?'原图核对版':s.label;$('series').textContent=s.series;$('sub').textContent=s.sub;$('type').textContent=s.type;
 $('download').href=s.src;$('download').download=s.file;
 if(!r) {img.src=s.src;return;}
 status.textContent='正在载入全景…';
 const ready=t=>{if(request!==seq)return;t.colorSpace=T.SRGBColorSpace;t.wrapS=T.RepeatWrapping;t.minFilter=T.LinearFilter;t.generateMipmaps=false;m.uniforms.panorama.value=t;host.classList.add('ready');status.textContent='';draw()};
 if(cache.has(s.src))ready(cache.get(s.src));else new T.TextureLoader().load(s.src,t=>{cache.set(s.src,t);ready(t)},undefined,()=>{if(request===seq){img.src=s.src;fallback('全景加载失败 · 刷新重试或下载图片')}});
}
if(!r){go();return}
r.setPixelRatio(Math.min(1.7,devicePixelRatio||1));r.outputColorSpace=T.SRGBColorSpace;
stage=new T.Scene();cam=new T.OrthographicCamera(-1,1,1,-1,0,10);cam.position.z=1;canvas=r.domElement;canvas.tabIndex=0;canvas.setAttribute('aria-label','方向键环视，正负号缩放');host.insertBefore(canvas,host.querySelector('.wash'));
m=new T.ShaderMaterial({uniforms:{panorama:{value:null},direction:{value:new T.Vector2()},scale:{value:.7},aspect:{value:1}},vertexShader:'varying vec2 pixel; void main(){pixel=uv*2.-1.;gl_Position=vec4(position.xy,0.,1.);}',fragmentShader:`uniform sampler2D panorama; uniform vec2 direction; uniform float scale; uniform float aspect; varying vec2 pixel;
void main(){
 vec3 ray=normalize(vec3(pixel.x*scale*aspect,pixel.y*scale,-1.));
 float p=direction.y,y=direction.x;
 ray=vec3(ray.x,ray.y*cos(p)-ray.z*sin(p),ray.y*sin(p)+ray.z*cos(p));
 ray=vec3(ray.x*cos(y)-ray.z*sin(y),ray.y,ray.x*sin(y)+ray.z*cos(y));
 vec2 st=vec2(.5+atan(ray.x,-ray.z)/6.283185307,.5+asin(clamp(ray.y,-1.,1.))/3.14159265);
 gl_FragColor=texture2D(panorama,st);
 #include <colorspace_fragment>
}`});
stage.add(new T.Mesh(new T.PlaneGeometry(2,2),m));
const res=()=>{const w=host.clientWidth,h=host.clientHeight;if(!w||!h)return;a=w/h;r.setSize(w,h,false);draw()};new ResizeObserver(res).observe(host);

tilt.onclick=()=>{locked=!locked;tilt.setAttribute('aria-pressed',String(locked));tilt.querySelector('span:last-child').textContent=locked?'水平锁定':'上下环视';if(locked){pitch=current().pitch;draw()}};
reset.onclick=()=>{const s=current();yaw=s.yaw;pitch=s.pitch;fov=s.fov;draw()};
full.onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else if(document.documentElement.requestFullscreen)await document.documentElement.requestFullscreen();else if(document.documentElement.webkitRequestFullscreen)document.documentElement.webkitRequestFullscreen();else throw Error()}catch{status.textContent='当前浏览器不支持全屏';setTimeout(()=>{if(status.textContent==='当前浏览器不支持全屏')status.textContent=''},1900)}};
function spacing(){const [a,b]=[...pointers.values()];return a&&b?Math.hypot(a.x-b.x,a.y-b.y):0}
canvas.addEventListener('pointerdown',e=>{canvas.setPointerCapture(e.pointerId);pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});pinch=spacing()});
canvas.addEventListener('pointermove',e=>{if(!pointers.has(e.pointerId))return;const old=pointers.get(e.pointerId);pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});if(pointers.size===1){yaw-=(e.clientX-old.x)*.00285;if(!locked)pitch=clamp(pitch+(e.clientY-old.y)*.0025,-.98,.98)}else{const d=spacing();if(pinch>0&&d>0)fov=clamp(fov*pinch/d,42,71);pinch=d}draw()});
for(const key of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(key,e=>{pointers.delete(e.pointerId);pinch=spacing()});
canvas.addEventListener('wheel',e=>{e.preventDefault();fov=clamp(fov+e.deltaY*.024,42,71);draw()},{passive:false});
canvas.addEventListener('keydown',e=>{const k=e.key;if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','-','='].includes(k))return;e.preventDefault();if(k.startsWith('Arrow')){yaw+=(+(k==='ArrowRight')-+(k==='ArrowLeft'))*.09;if(!locked)pitch=clamp(pitch+(+(k==='ArrowUp')-+(k==='ArrowDown'))*.08,-.98,.98)}else fov=clamp(fov+(k==='-'?4:-4),42,71);draw()});
res();go();
})();