(() => {
const T=window.THREE,$=id=>document.getElementById(id);
const host=$('panorama'),img=$('fallback'),status=$('status'),original=$('original'),rotate=$('rotate'),reset=$('reset'),full=$('full'),map=$('roommap');
const scenes=new Map([{"id":"living","label":"客厅","sub":"客餐厅 · 中央视点","series":"HABITAT / 01 / PUBLIC LIVING","src":"pano/v01-oak-living.jpg","yaw":0,"pitch":0,"fov":72,"type":"概念效果图 · 非施工图","file":"栖居-客厅-360.jpg"},{"id":"dining","label":"餐厅","sub":"向右看餐桌与餐边柜 · 与客厅共用全景","series":"HABITAT / 02 / DINING ANGLE","src":"pano/v01-oak-living.jpg","yaw":2.32,"pitch":-0.08,"fov":61,"type":"概念效果图 · 非施工图","file":"栖居-餐厅-360.jpg"},{"id":"balcony","label":"阳台","sub":"面向阳台的公区取景 · 与客厅共用全景","series":"HABITAT / 03 / BALCONY ANGLE","src":"pano/v01-oak-living.jpg","yaw":-0.11,"pitch":-0.045,"fov":53,"type":"概念效果图 · 非施工图","file":"栖居-阳台-360.jpg"},{"id":"kitchen","label":"厨房","sub":"L 形台面 · 灰色哑光砖","series":"HABITAT / 04 / KITCHEN","src":"pano/v03-kitchen.jpg","yaw":0,"pitch":0,"fov":68,"type":"概念效果图 · 非施工图","file":"栖居-厨房-360.jpg"},{"id":"master","label":"主卧","sub":"原木地板 · 暖灰软包 · 米白床品","series":"HABITAT / 05 / PRIMARY BEDROOM","src":"pano/v03-master.jpg","yaw":0,"pitch":-0.025,"fov":72,"type":"概念效果图 · 非施工图","file":"栖居-主卧-360.jpg"},{"id":"second","label":"次卧","sub":"暖白收纳 · 鼠尾草绿布艺","series":"HABITAT / 06 / SECOND BEDROOM","src":"pano/v03-second.jpg","yaw":0,"pitch":-0.025,"fov":72,"type":"概念效果图 · 非施工图","file":"栖居-次卧-360.jpg"},{"id":"study","label":"多功能房","sub":"窗边书桌 · 可替换沙发床","series":"HABITAT / 07 / STUDY & FLEX","src":"pano/v03-study.jpg","yaw":0,"pitch":-0.025,"fov":72,"type":"概念效果图 · 非施工图","file":"栖居-多功能房-360.jpg"},{"id":"bath1","label":"主卫","sub":"哑光灰砖 · 无框玻璃 · 白橡木浴室柜","series":"HABITAT / 08 / PRIMARY BATH","src":"pano/v03-bath1.jpg","yaw":0,"pitch":-0.045,"fov":67,"type":"概念效果图 · 非施工图","file":"栖居-主卫-360.jpg"},{"id":"bath2","label":"客卫","sub":"米灰防滑砖 · 长虹玻璃 · 圆镜","series":"HABITAT / 09 / GUEST BATH","src":"pano/v03-bath2.jpg","yaw":0,"pitch":-0.045,"fov":67,"type":"概念效果图 · 非施工图","file":"栖居-客卫-360.jpg"}].map(s=>[s.id,s]));
const reference={src:'reference/look.jpg',label:'原始参考',series:'REFERENCE / ORIGINAL',sub:'原设计公区全景 · 仅供对照',type:'你上传的参考图',yaw:0,pitch:0,fov:72,file:'栖居-原始参考全景.jpg'};
const plan=[["balcony",64,13,53,12],["master",21,28,33,37],["second",48,33,23,28],["living",79,35,32,31],["bath1",14,59,20,23],["study",36,74,23,24],["bath2",57,73,18,24],["dining",80,63,21,24],["kitchen",73,90,24,10]];
const common=new Set(['living','dining','balcony']);
function locationRoom(){const k=new URL(location.href).searchParams.get('room');return scenes.has(k)?k:'living'}
let room=locationRoom(),compare=false, yaw=0,pitch=0,fov=72,spin=false,seq=0,frame=0,last=0;
const clamp=(x,l,h)=>Math.max(l,Math.min(h,x));
function fallback(message){status.textContent=message;host.classList.remove('ready');}
$('materials').onclick=()=>$('palette').showModal();
$('rooms').onclick=()=>map.showModal();
function btn(id){let b=document.createElement('button');b.textContent=scenes.get(id).label;b.type='button';b.dataset.room=id;b.onclick=()=>{if(map.open)map.close();setRoom(id)};return b;}
for(const k of scenes.keys()){$('quickrooms').append(btn(k));$('roomlist').append(btn(k))}
for(const [k,x,y,w,h] of plan){let b=btn(k);Object.assign(b.style,{left:x+'%',top:y+'%',width:w+'%',height:h+'%'});map.querySelector('.schematic').append(b);}
function setRoom(k,save=true){
 if(!scenes.has(k))return;room=k;compare=false;
 if(save){const url=new URL(location.href);if(k==='living')url.searchParams.delete('room');else url.searchParams.set('room',k);history.replaceState(null,'',url)}
 go();
}
function current(){return compare?reference:scenes.get(room);}
window.addEventListener('popstate',()=>setRoom(locationRoom(),false));
let r;try{if(!T)throw Error();r=new T.WebGLRenderer({antialias:false});}catch(e){fallback('当前浏览器未开启全景渲染，仍可下载图片。');}
let m,stage,cam,canvas,a=1;const cache=new Map(),pointers=new Map();let pinch=0;
function draw(){if(!r||!m.uniforms.panorama.value)return;m.uniforms.direction.value.set(yaw,pitch);m.uniforms.scale.value=Math.tan(fov*Math.PI/360);m.uniforms.aspect.value=a;r.render(stage,cam)}
function go(){
 if(spin)setSpin(false);const s=current();const request=++seq;host.setAttribute('aria-label',s.label+' 360 度全景');
 for(const b of document.querySelectorAll('[data-room]'))b.setAttribute('aria-current',String(b.dataset.room===room));
 const chips=$('quickrooms'), active=chips.querySelector('[aria-current="true"]');
 if(active){const off=active.offsetLeft+active.offsetWidth/2-chips.clientWidth/2;chips.scrollLeft=Math.max(0,off);}
 original.hidden=!common.has(room);
 yaw=s.yaw;pitch=s.pitch;fov=s.fov;
 $('heading').textContent=compare?s.label:(room==='living'?'原木暖白':s.label);$('series').textContent=s.series;$('sub').textContent=s.sub;$('type').textContent=s.type;$('download').href=s.src;$('download').download=s.file;original.textContent=compare?'回到方案':'对照原图';original.setAttribute('aria-pressed',String(compare));
 img.src=s.src;if(!r)return;status.textContent='正在载入全景…';
 function ready(tex){if(request!==seq)return;tex.colorSpace=T.SRGBColorSpace;tex.wrapS=T.RepeatWrapping;tex.minFilter=T.LinearFilter;tex.generateMipmaps=false;m.uniforms.panorama.value=tex;host.classList.add('ready');status.textContent='';draw()}
 if(cache.has(s.src))ready(cache.get(s.src));else new T.TextureLoader().load(s.src,t=>{cache.set(s.src,t);ready(t)},undefined,()=>{if(request===seq)fallback('全景加载失败 · 刷新重试或下载图片')});
}
original.onclick=()=>{compare=!compare;go()};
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
function setSpin(on){spin=on;rotate.setAttribute('aria-pressed',String(on));rotate.querySelector('span:last-child').textContent=on?'停止环视':'自动环视';if(!on)cancelAnimationFrame(frame);if(on){last=0;frame=requestAnimationFrame(tick)}}
function tick(t){if(!spin)return;if(last)yaw+=(t-last)*.000125;last=t;draw();frame=requestAnimationFrame(tick)}
rotate.onclick=()=>setSpin(!spin);reset.onclick=()=>{setSpin(false);const s=current();yaw=s.yaw;pitch=s.pitch;fov=s.fov;draw()};
full.onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else if(document.documentElement.requestFullscreen)await document.documentElement.requestFullscreen();else if(document.documentElement.webkitRequestFullscreen)document.documentElement.webkitRequestFullscreen();else throw Error()}catch{status.textContent='当前浏览器不支持全屏';setTimeout(()=>{if(status.textContent==='当前浏览器不支持全屏')status.textContent=''},2500)}};
function spacing(){const [a,b]=[...pointers.values()];return a&&b?Math.hypot(a.x-b.x,a.y-b.y):0}
canvas.addEventListener('pointerdown',e=>{setSpin(false);canvas.setPointerCapture(e.pointerId);pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});pinch=spacing()});
canvas.addEventListener('pointermove',e=>{if(!pointers.has(e.pointerId))return;const old=pointers.get(e.pointerId);pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});if(pointers.size===1){yaw-=(e.clientX-old.x)*.0045;pitch=clamp(pitch+(e.clientY-old.y)*.0044,-1.53,1.53)}else{const d=spacing();if(pinch>0)fov=clamp(fov*pinch/d,30,103);pinch=d}draw()});
for(const key of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(key,e=>{pointers.delete(e.pointerId);pinch=spacing()});
canvas.addEventListener('wheel',e=>{e.preventDefault();fov=clamp(fov+e.deltaY*.032,30,103);draw()},{passive:false});
canvas.addEventListener('keydown',e=>{const k=e.key;if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','-','='].includes(k))return;e.preventDefault();setSpin(false);if(k.startsWith('Arrow')){yaw+=(+(k==='ArrowRight')-+(k==='ArrowLeft'))*.14;pitch=clamp(pitch+(+(k==='ArrowUp')-+(k==='ArrowDown'))*.12,-1.53,1.53)}else fov=clamp(fov+(k==='-'?5:-5),30,103);draw()});
res();go();
})();