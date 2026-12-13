(() => {
"use strict";
window.createHomeView=function(host,choose){
 const T=window.THREE;if(!T){host.textContent="3D 运行库未加载，请刷新或使用平面视图。";return {update(){},setMode(){},goto(){},setWalls(){},reset(){},dispose(){}}}
 let r;try{r=new T.WebGLRenderer({antialias:true,alpha:false,preserveDrawingBuffer:true})}catch(err){host.textContent="当前浏览器无法启动 WebGL。仍可使用平面图编辑。";return {update(){},setMode(){},goto(){},setWalls(){},reset(){},dispose(){}}}
 r.setPixelRatio(Math.min(devicePixelRatio,1.65));r.shadowMap.enabled=true;r.shadowMap.type=T.PCFSoftShadowMap;r.toneMapping=T.ACESFilmicToneMapping;r.toneMappingExposure=1.43;r.outputColorSpace=T.SRGBColorSpace;host.appendChild(r.domElement);let canvas=r.domElement;canvas.style.cssText='display:block;width:100%;height:100%;touch-action:none;cursor:grab;outline:none';canvas.tabIndex=0;canvas.setAttribute('aria-label','3D 户型：拖动视角，滚轮缩放，点击选中；漫游时使用方向键');
 const scene=new T.Scene(), bg=new T.Color('#e6dfd3');scene.background=bg;
 const model=new T.Group();scene.add(model);
 const hemi=new T.HemisphereLight('#fff7ea','#ae9d87',2.5);scene.add(hemi);
 const sun=new T.DirectionalLight('#fff4df',2.6);sun.position.set(-5,10,-8);sun.castShadow=true;sun.shadow.mapSize.set(1536,1536);sun.shadow.camera.left=-12;sun.shadow.camera.right=12;sun.shadow.camera.top=12;sun.shadow.camera.bottom=-12;sun.shadow.normalBias=.032;sun.shadow.bias=-.0003;scene.add(sun);
 const edge=new T.DirectionalLight('#fff3df',.48);edge.position.set(5,5,8);scene.add(edge);
 const camera=new T.PerspectiveCamera(42,1,.045,95);
 const axes=new T.Vector3(0,1,0), pointer=new T.Vector2(), ray=new T.Raycaster();
 const clamp=(n,a,b)=>Math.min(b,Math.max(a,n)), radians=n=> Number(n||0)*Math.PI/180;
 const geometry={box:new T.BoxGeometry(1,1,1),round:new T.CylinderGeometry(.5,.5,1,36),sphere:new T.SphereGeometry(.5,24,16),cone:new T.CylinderGeometry(.31,.50,1,16)};
 const mats=new Map(), textures=new Map(), localMaps=new Map();let data=null,selected=null,mode='orbit',cut=true,drag=null,outline=null;
 let target=new T.Vector3(0,.12,0), az=.71, alt=.77, radius=20.8, yaw=0,pitch=0,eye=new T.Vector3(2.7,1.62,1), keySet=new Set(), last=0, frame=0;
 function texture(kind){
  if(!['wood','stone','tile','fabric','woven'].includes(kind))return null;
  if(textures.has(kind))return textures.get(kind);
  let c=document.createElement('canvas');c.width=c.height=160;let a=c.getContext('2d');let seed=91;function rng(){seed=(seed*1664525+1013904223)>>>0;return seed/4294967296}
  a.fillStyle=kind==='wood'?'#efdfcb':'#eee9e1';a.fillRect(0,0,160,160);
  if(kind==='wood'){for(let i=0;i<450;i++){let y=rng()*160; a.strokeStyle='rgba(103,64,37,'+(.025+rng()*.16)+')';a.beginPath();a.moveTo(-5,y);a.bezierCurveTo(52,y+rng()*8,108,y-rng()*8,163,y+rng()*2);a.stroke()}for(let y of [1,53,106,159]){a.fillStyle='#9b826f';a.fillRect(0,y,160,1)}}
  else if(kind==='stone'||kind==='tile'){for(let i=0;i<190;i++){let x=rng()*160,y=rng()*160;a.strokeStyle='rgba(102,85,69,'+(.02+rng()*.12)+')';a.beginPath();a.moveTo(x,y);a.bezierCurveTo(x+6,y+3,x+8,y+14,x+25,y+17);a.stroke()}if(kind==='tile'){a.strokeStyle='#aea499';a.strokeRect(.75,.75,158.5,158.5)}}
  else{for(let i=0;i<6800;i++){a.fillStyle=rng()>.5?'rgba(83,65,47,.18)':'rgba(255,255,255,.56)';a.fillRect(rng()*160,rng()*160,kind==='woven'?2:1,kind==='woven'?2:1)}}
  let t=new T.CanvasTexture(c);t.colorSpace=T.SRGBColorSpace;t.wrapS=t.wrapT=T.RepeatWrapping;t.anisotropy=Math.min(4,r.capabilities.getMaxAnisotropy());textures.set(kind,t);return t
 }
 function localMap(src){
  if(!/^data:image\/(jpeg|png|webp);base64,[A-Za-z0-9+/=]+$/.test(src||'')||src.length>750000)return null;
  if(localMaps.has(src))return localMaps.get(src);
  const bitmap=new Image(),tex=new T.Texture(bitmap);tex.colorSpace=T.SRGBColorSpace;
  tex.anisotropy=Math.min(4,r.capabilities.getMaxAnisotropy());bitmap.onload=()=>{tex.needsUpdate=true;paint()};bitmap.src=src;localMaps.set(src,tex);return tex;
 }
 function material(color,kind='paint',userTex){
  const id=color+'|'+kind+(userTex?'|'+userTex.uuid:'');if(mats.has(id))return mats.get(id);let transparent=kind==='glass';
  const opts={color:color||'#ded5c7',roughness:kind==='metal'?.37:kind==='stone'?.56:transparent?.15:.87,metalness:kind==='metal'?.31:0};
  const tx=userTex||texture(kind);if(tx)opts.map=tx;if(userTex)opts.color='#ffffff';if(transparent){opts.transparent=true;opts.opacity=.29;opts.depthWrite=false;}if(kind==='light'){opts.emissive='#ffd48b';opts.emissiveIntensity=.48}
  let m=new T.MeshStandardMaterial(opts);mats.set(id,m);return m
 }
 function part(g,sh,x,y,z,w,h,d,c,m){let a=new T.Mesh(geometry[sh]||geometry.box,material(c,m,g.userData.texture));a.position.set(x,y,z);a.scale.set(Math.max(.008,w),Math.max(.008,h),Math.max(.008,d));a.castShadow=m!=='glass';a.receiveShadow=true;g.add(a);return a}
 const dark='#3c372d', linen='#eee4d3', oak='#a8815e', stone='#eeebe1', lush='#748269'; const wood='wood',fabric='fabric';
 const outdoors=new T.Group();outdoors.visible=false;scene.add(outdoors);
 const sky=new T.Mesh(new T.SphereGeometry(41,32,16),new T.ShaderMaterial({side:T.BackSide,depthWrite:false,vertexShader:'varying vec3 v; void main(){v=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',fragmentShader:'varying vec3 v; void main(){float h=clamp(normalize(v).y*2.+.15,0.,1.);gl_FragColor=vec4(mix(vec3(.97,.94,.85),vec3(.65,.79,.85),h),1.);}' }));outdoors.add(sky);
 for(let i=0;i<13;i++){let x=(i-6)*2.9,z=-15-(i%4)*2.3,h=1.6+((i*83)%7)*.34;part(outdoors,'round',x,h*.29,z,.14,h*.58,.14,'#857357','paint');for(let j=0;j<4;j++)part(outdoors,'sphere',x+(j-1.5)*.37,h*.73+(j%2)*.41,z+(j%3)*.42,2-.12*j,h*.78,1.54,['#b8bf9d','#a2ad8d','#b1b89a'][i%3],'paint')}
 const ground=part(outdoors,'box',0,-.43,-18,78,.30,22,'#bec0a7','paint');ground.castShadow=false;
 function furniture(o){
  const g=new T.Group(),w=o.w,d=o.d,h=o.h,c=o.color||oak,m=o.material||'paint';
  g.position.set(o.x,o.y||0,o.z);g.rotation.y=radians(o.rot);g.userData.id=o.id;g.userData.kind='object';g.userData.texture=localMap(o.textureData);
  const b=(x,y,z,ww,hh,dd,cc=c,mm=m)=>part(g,'box',x,y,z,ww,hh,dd,cc,mm);
  const s=(x,y,z,ww,hh,dd,cc=c,mm=m)=>part(g,'sphere',x,y,z,ww,hh,dd,cc,mm);
  const cy=(x,y,z,ww,hh,dd,cc=c,mm=m)=>part(g,'round',x,y,z,ww,hh,dd,cc,mm);
  const leg=(xx,zz,lh)=>b(xx,lh/2,zz,Math.max(.035,w*.04),lh,Math.max(.035,d*.04),dark,wood);
  const legs=lh=>{for(let xx of [-w*.39,w*.39])for(let zz of [-d*.38,d*.38])leg(xx,zz,lh)};
  if(['sofa','armchair','bench','ottoman'].includes(o.type)){
   legs(h*.14);b(0,h*.26,0,w*.98,h*.24,d*.94,c,m);let n=o.type==='sofa'?3:1;
   for(let i=0;i<n;i++){const x=((i+.5)/n-.5)*w*.77;b(x,h*.45,d*.045,w*.77/n*.98,h*.19,d*.67,c,m);if(!['bench','ottoman'].includes(o.type))b(x,h*.68,-d*.36,w*.77/n*.97,h*.54,d*.18,c,m)}
   if(['sofa','armchair'].includes(o.type)){b(-w*.44,h*.47,0,w*.12,h*.47,d*.94,c,m);b(w*.44,h*.47,0,w*.12,h*.47,d*.94,c,m);const p=s(-w*.27,h*.69,-d*.22,w*.22,h*.3,d*.2,linen,fabric);p.rotation.z=.28;if(n>1)s(w*.21,h*.66,-d*.23,w*.20,h*.26,d*.2,'#a98e70',fabric);}
  }else if(o.type==='bed'){
   legs(h*.12);b(0,h*.24,0,w,h*.30,d,c,m);b(0,h*.46,d*.01,w*.96,h*.25,d*.96,linen,fabric);
   b(0,h*.55,-d*.47,w,h*.9,d*.065,c,m);b(0,h*.59,d*.15,w*.99,h*.10,d*.62,'#b7aa96',fabric);
   for(const x of [-w*.23,w*.23])s(x,h*.68,-d*.285,w*.43,h*.19,d*.24,'#fff4df',fabric);
  }else if(['dining','coffee','desk','nightstand'].includes(o.type)){
   const hh=Math.min(.085,h*.19);if(o.type==='coffee'){cy(0,h-hh/2,0,w,hh,d,c,m);cy(0,h*.46,0,w*.24,h*.91,d*.34,dark,wood);cy(w*.13,h+.025,-d*.14,w*.16,.05,w*.16,'#d9cebd','ceramic');}
   else{legs(h-hh);b(0,h-hh/2,0,w,hh,d,c,m);if(o.type==='nightstand')b(0,h*.65,0,w*.92,h*.43,d*.9,c,m);if(o.type==='dining'){s(0,h+.025,0,w*.16,.075,d*.22,linen,'ceramic');}}
  }else if(o.type==='chair'){
   legs(h*.44);b(0,h*.47,0,w,h*.10,d,c,m);b(0,h*.73,-d*.44,w*.92,h*.50,d*.12,c,m);
  }else if(['cabinet','media','bookshelf','island','fridge','washer','stove'].includes(o.type)){
   const woodCase= !['fridge','washer','stove'].includes(o.type);
   b(0,h*.50,0,w*.96,h,d*.95,c,m);
   if(woodCase){const div=Math.max(1,Math.min(6,Math.round(w/.55)));for(let i=0;i<div;i++){const x=((i+.5)/div-.5)*w;b(x,h*.47,d*.485,w/div*.973,h*.89,.016,c,m);if(o.type!=='bookshelf')b(x,h*.64,d*.51,w/div*.23,Math.max(.013,h*.012),.025,dark,'metal')}if(o.type==='island'||o.type==='media')b(0,h*.99,0,w,.035,d,stone,'stone');
    if(o.type==='bookshelf'){for(let j=1;j<=3;j++){b(0,h*j/4,d*.49,w*.91,.024,.05,oak,wood);for(let k=0;k<5;k++)b((k-2)*w*.14,h*(j+.19)/4,d*.519,w*.095,h*.09,.024,[linen,'#808476','#b29375'][k%3],fabric)}}}
   else{b(0,h*.73,d*.48,w*.91,.018,.014,dark,'metal');if(o.type==='washer'){let round=cy(0,h*.49,d*.49,w*.65,.04,w*.65,dark,'metal');round.rotation.x=Math.PI/2;}if(o.type==='stove')for(let x of [-w*.22,w*.22])cy(x,h+.008,0,w*.27,.016,d*.38,dark,'metal');}
  }else if(o.type==='tv'){
   b(0,h*.52,0,w,h,Math.max(d,.045),'#282b2a','metal');b(0,h*.53,d*.52,w*.969,h*.929,.006,'#3d4645','metal')
  }else if(o.type==='rug'){let z=o.material==='woven'||o.id.includes('rug-living');(z?cy:b)(0,h/2,0,w,h,d,c,m)}
  else if(['pendant','lamp'].includes(o.type)){
   let wire=Math.min(.022,w*.08);
   if(o.type==='pendant'&&w>d*2){b(0,h*.77,0,w,h*.08,d*.34,dark,'metal');b(0,h*.65,0,w*.91,h*.08,d*.22,'#fff5da','light');for(let x of [-w*.37,w*.37])b(x,h*.88,0,wire,h*.28,wire,dark,'metal')}
   else{if(o.type==='lamp')cy(0,h*.045,0,w*.69,h*.09,d*.69,dark,'metal');cy(0,h*.46,0,wire,h*.91,wire,dark,'metal');part(g,'cone',0,h*.77,0,w,h*.31,d,c,'light')}
  }else if(o.type==='plant'){
   cy(0,h*.19,0,w*.7,h*.38,d*.7,'#a1856d','ceramic');cy(0,h*.58,0,w*.065,h*.7,d*.065,oak,wood);
   for(let i=0;i<8;i++){let a=i*2.4,leaf=s(Math.cos(a)*w*.29,h*(.51+(i%4)*.139),Math.sin(a)*d*.29,w*.43,h*.17,d*.23,lush,'paint');leaf.rotation.y=-a;leaf.rotation.z=(i%2?1:-1)*.35;}
  }else if(o.type==='sink'){
   b(0,h*.41,0,w,h*.82,d,c,m);b(0,h*.83,0,w,.043,d,stone,'stone');b(0,h*.855,0,w*.71,.025,d*.61,'#acaea6','metal');cy(0,h*.95,-d*.31,.052,h*.19,.052,dark,'metal');
  }else if(o.type==='toilet'){
   s(0,h*.31,d*.12,w,h*.63,d*.76,stone,'ceramic');s(0,h*.66,d*.09,w*.95,h*.13,d*.70,stone,'ceramic');b(0,h*.62,-d*.34,w*.86,h*.76,d*.27,stone,'ceramic');
  }else if(o.type==='shower'){
   b(0,.038,0,w,.075,d,stone,'stone');b(w*.475,h*.50,0,.025,h,d,'#c7d9d3','glass');b(0,h*.50,-d*.48,w,h,.026,'#c7d9d3','glass');cy(0,h*.55,-d*.40,.03,h*.86,.03,dark,'metal');
  }else if(o.type==='curtains'){
   for(let i=0;i<12;i++){let x=((i+.5)/12-.5)*w;cy(x,h*.48,(i%2?1:-1)*d*.15,w/9,h*.96,d*.55,c,m)}b(0,h*.975,0,w,.045,d*.21,dark,'metal')
  }else b(0,h/2,0,w,h,d,c,m);
  return g
 }
 function drawModel(){
  if(!data)return;model.clear();outline=null;
  const floorMat={'wood':'wood','tile':'tile','stone':'stone','balcony':'tile','concrete':'stone','terrazzo':'tile','paint':'paint','oak':'wood'};
  for(let f of data.rooms||[]){const g=new T.Group();g.userData.id=f.id;g.userData.kind='floor';g.position.set(f.x,0,f.z);
   part(g,'box',0,-.109,0,f.w,.218,f.d,'#c5b9a4','paint');g.userData.texture=localMap(f.textureData);
   const kind=floorMat[f.floor]||f.floor||'tile',col=f.color||(kind==='wood'?'#c5966a':'#ded4c5'),step=kind==='wood'?.38:.78,nx=Math.ceil(f.w/(kind==='wood'?1.38:step)),nz=Math.ceil(f.d/step);
   for(let iz=0;iz<nz;iz++)for(let ix=0;ix<nx;ix++){let dx=f.w/nx,dz=f.d/nz;
    part(g,'box',(ix+.5)*dx-f.w*.50,-.010,(iz+.5)*dz-f.d*.50,dx-.003,.022,dz-.003,col,kind)}
   g.userData.texture=null;if(mode==='walk'){part(g,'box',0,2.81,0,f.w,.08,f.d,'#fff5e6','paint')}
   model.add(g);
  }
  for(let wall of data.walls||[]){let dx=wall.x2-wall.x1,dz=wall.z2-wall.z1,len=Math.hypot(dx,dz);if(len<.008)continue;
   let g=new T.Group();g.userData.id=wall.id;g.userData.kind='wall';g.position.set((wall.x1+wall.x2)/2,0,(wall.z1+wall.z2)/2);g.rotation.y=-Math.atan2(dz,dx);g.userData.texture=localMap(wall.textureData);
   let base=wall.base||0,h=wall.height||2.75,thick=wall.thick||.14,k=wall.kind||'solid',col=wall.color||'#ece3d4';
   if(mode==='orbit'&&cut){if(base>.84&&!wall.id.includes('ext'))continue;h=Math.min(h,wall.structural?.58:.32);base=Math.min(base,.32);}
   if(k==='glass'){part(g,'box',0,base+h/2,0,len,h,thick*.45,col,'glass');for(let i=0;i<4;i++)part(g,'box',(i/3-.5)*len,base+h/2,0,.035,h,Math.max(.04,thick*.63),dark,'metal');for(let y of [base+.014,base+h-.014])part(g,'box',0,y,0,len,.034,Math.max(.04,thick*.63),dark,'metal');}
   else{part(g,'box',0,base+h/2,0,len,h,thick,col,k==='door'?'wood':'paint');if(k==='solid'&&base<=.03)part(g,'box',0,.04,0,len,.08,thick+.022,'#b7a58d','wood');if(k==='door'&&h>1)part(g,'box',len*.36,base+1.04,thick*.72,.069,.023,.043,dark,'metal')}
   model.add(g);
  }
  for(let o of data.objects||[]){if(mode==='orbit'&&cut&&['pendant','curtains'].includes(o.type)&&!o.showInCut)continue;model.add(furniture(o))}
  let active=model.children.find(a=>a.userData.id===selected);
  if(active){outline=new T.BoxHelper(active,'#b28856');scene.add(outline);}
 }
 function refresh(){if(outline){scene.remove(outline);outline.geometry.dispose();outline.material.dispose();outline=null}drawModel();paint()}
 function place(){
  if(mode==='orbit'){camera.fov=42;camera.position.copy(target).add(new T.Vector3(radius*Math.cos(alt)*Math.sin(az),radius*Math.sin(alt),radius*Math.cos(alt)*Math.cos(az)));camera.lookAt(target);}
  else{camera.fov=67;camera.position.copy(eye);camera.lookAt(eye.x+Math.cos(pitch)*Math.sin(yaw),eye.y+Math.sin(pitch),eye.z-Math.cos(pitch)*Math.cos(yaw))}
  camera.updateProjectionMatrix();camera.updateMatrixWorld();
 }
 function paint(){if(host.clientWidth<4||host.clientHeight<4)return;place();r.render(scene,camera)}
 const ro=new ResizeObserver(()=>{const w=host.clientWidth,h=host.clientHeight;if(w&&h){camera.aspect=w/h;r.setSize(w,h,false);paint()}});ro.observe(host);
 function select(ev){
  const box=canvas.getBoundingClientRect();pointer.set((ev.clientX-box.left)/box.width*2-1,1-(ev.clientY-box.top)/box.height*2);
  ray.setFromCamera(pointer,camera);const hits=ray.intersectObjects(model.children,true);
  for(let x of hits){let a=x.object;while(a.parent&&a.parent!==model)a=a.parent;if(a.userData.id&&a.userData.kind!=='floor'){choose(a.userData.id);return}}
  for(let x of hits){let a=x.object;while(a.parent&&a.parent!==model)a=a.parent;if(a.userData.id){choose(a.userData.id);return}}
 }
 canvas.addEventListener('pointerdown',ev=>{canvas.focus({preventScroll:true});canvas.setPointerCapture(ev.pointerId);drag={x:ev.clientX,y:ev.clientY,total:0,pan:ev.shiftKey||ev.button===2};canvas.style.cursor='grabbing'});
 canvas.addEventListener('pointermove',ev=>{if(!drag)return;const dx=ev.clientX-drag.x,dy=ev.clientY-drag.y;drag.x=ev.clientX;drag.y=ev.clientY;drag.total+=Math.abs(dx)+Math.abs(dy);
  if(mode==='orbit'&&drag.pan){let k=radius*.00165;target.x-=k*(Math.cos(az)*dx+Math.sin(az)*dy);target.z-=k*(-Math.sin(az)*dx+Math.cos(az)*dy)}
  else if(mode==='orbit'){az-=dx*.007;alt=clamp(alt+dy*.006,.18,1.50)}
  else{yaw+=dx*.0055;pitch=clamp(pitch-dy*.0052,-1.35,1.35)}paint()
 });
 canvas.addEventListener('pointerup',ev=>{if(drag&&drag.total<6&&!drag.pan)select(ev);drag=null;canvas.style.cursor='grab'});
 canvas.addEventListener('pointercancel',()=>{drag=null;canvas.style.cursor='grab'});
 canvas.addEventListener('contextmenu',ev=>ev.preventDefault());
 function walk(dx,dz){if(!data)return;const x=eye.x+dx,z=eye.z+dz;let inside=(data.rooms||[]).some(f=>Math.abs(x-f.x)<f.w/2+.09&&Math.abs(z-f.z)<f.d/2+.09);if(!inside)return;
  for(let w of data.walls||[]){if((w.base||0)>.9||(w.height||2.7)<.5||w.kind==='door'&&!w.structural)continue;let a=w.x2-w.x1,b=w.z2-w.z1,l=a*a+b*b;if(l<.0001)continue;let u=clamp(((x-w.x1)*a+(z-w.z1)*b)/l,0,1),d=Math.hypot(x-w.x1-a*u,z-w.z1-b*u);if(d<.11+(w.thick||.10)/2)return}
  eye.x=x;eye.z=z
 }
 canvas.addEventListener('wheel',ev=>{ev.preventDefault();if(mode==='orbit')radius=clamp(radius*Math.exp(ev.deltaY*.001),5.3,37);else {let k=clamp(ev.deltaY*.009,-.34,.34);walk(k*Math.sin(yaw),-k*Math.cos(yaw))}paint()},{passive:false});
 const movement=new Set(['w','a','s','d','arrowup','arrowdown','arrowleft','arrowright']);
 canvas.addEventListener('keydown',e=>{const k=e.key.toLowerCase();if(mode==='walk'&&movement.has(k)){e.preventDefault();keySet.add(k)}});
 const keyup=e=>keySet.delete(e.key.toLowerCase());window.addEventListener('keyup',keyup);canvas.addEventListener('blur',()=>keySet.clear());
 function loop(ts){const dt=Math.min(.035,(ts-last)/1000||0);last=ts;if(mode==='walk'&&keySet.size){let v=(+keySet.has('w') + +keySet.has('arrowup'))-(+keySet.has('s') + +keySet.has('arrowdown')),u=(+keySet.has('d') + +keySet.has('arrowright'))-(+keySet.has('a') + +keySet.has('arrowleft'));const k=dt*1.9;walk((v*Math.sin(yaw)+u*Math.cos(yaw))*k,(-v*Math.cos(yaw)+u*Math.sin(yaw))*k);paint()}frame=requestAnimationFrame(loop)}
 frame=requestAnimationFrame(loop);
 function goto(c){if(!c)return;eye.set(c.x,c.y??1.60,c.z);yaw=radians(c.yaw);pitch=radians(c.pitch);paint()}
 async function exportPanorama(){
  if(!data)throw Error('场景尚未加载');
  const size=640,W=2048,H=1024, start=mode==='walk'?eye.clone():new T.Vector3(data.cameras?.[0]?.x||0,data.cameras?.[0]?.y||1.6,data.cameras?.[0]?.z||0);
  const heading=mode==='walk'?yaw:radians(data.cameras?.[0]?.yaw);
  const prevMode=mode,prevRatio=r.getPixelRatio();
  const faces=[
   [[1,0,0],[0,1,0]], [[-1,0,0],[0,1,0]], [[0,1,0],[0,0,1]],
   [[0,-1,0],[0,0,-1]], [[0,0,1],[0,1,0]], [[0,0,-1],[0,1,0]]
  ].map(([d,u])=>{const dir=new T.Vector3(...d),up=new T.Vector3(...u),right=new T.Vector3().crossVectors(dir,up);return {dir,up,right}});
  const capture=document.createElement('canvas');capture.width=capture.height=size;
  const temp=capture.getContext('2d',{willReadFrequently:true}), cube=new T.PerspectiveCamera(90,1,.045,95);
  try{
   if(prevMode!=='walk'){mode='walk';outdoors.visible=true;refresh();}
   r.setPixelRatio(1);r.setSize(size,size,false);cube.position.copy(start);
   for(const f of faces){cube.up.copy(f.up);cube.lookAt(start.clone().add(f.dir));r.render(scene,cube);temp.drawImage(canvas,0,0);f.data=temp.getImageData(0,0,size,size).data;}
  }finally{if(prevMode!=='walk'){mode=prevMode;outdoors.visible=false;refresh()}r.setPixelRatio(prevRatio);r.setSize(host.clientWidth,host.clientHeight,false);paint()}
  const out=document.createElement('canvas');out.width=W;out.height=H;const cb=out.getContext('2d'),img=cb.createImageData(W,H),dst=img.data;
  const ss=Array.from({length:W},(_,x)=>{const a=((x+.5)/W-.5)*2*Math.PI+heading;return [Math.sin(a),-Math.cos(a)]});
  for(let iy=0,j=0;iy<H;iy++){const phi=(.5-(iy+.5)/H)*Math.PI,dy=Math.sin(phi),cs=Math.cos(phi);
   for(let ix=0;ix<W;ix++,j+=4){const dx=cs*ss[ix][0],dz=cs*ss[ix][1];
    const ax=Math.abs(dx),ay=Math.abs(dy),az=Math.abs(dz),f=faces[ax>=ay&&ax>=az?(dx>=0?0:1):ay>=az?(dy>=0?2:3):(dz>=0?4:5)];
    const depth=dx*f.dir.x+dy*f.dir.y+dz*f.dir.z;
    const u=(dx*f.right.x+dy*f.right.y+dz*f.right.z)/depth,v=(dx*f.up.x+dy*f.up.y+dz*f.up.z)/depth;
    const px=clamp(((u+1)*size*.5)|0,0,size-1),py=clamp(((1-v)*size*.5)|0,0,size-1),k=(py*size+px)*4;
    dst[j]=f.data[k];dst[j+1]=f.data[k+1];dst[j+2]=f.data[k+2];dst[j+3]=255;
   }
  }
  cb.putImageData(img,0,0);
  return await new Promise((resolve,reject)=>out.toBlob(blob=>blob?resolve(blob):reject(Error('浏览器未生成 JPG')),'image/jpeg',.94));
 }
 return {exportPanorama,update(next,id){data=next;selected=id;refresh()},setMode(m){if(m===mode)return;mode=m;outdoors.visible=m==='walk';keySet.clear();if(m==='walk')goto(data?.cameras?.[0]);refresh()},goto,setWalls(v){cut=v==='cut';refresh()},reset(){if(mode==='walk')goto(data?.cameras?.[0]);else{target.set(0,.12,0);az=.71;alt=.77;radius=20.8;paint()}},dispose(){ro.disconnect();window.removeEventListener('keyup',keyup);cancelAnimationFrame(frame);geometry.box.dispose();geometry.round.dispose();geometry.sphere.dispose();geometry.cone.dispose();for(let m of mats.values())m.dispose();for(let t of textures.values())t.dispose();for(let t of localMaps.values())t.dispose();r.dispose();canvas.remove()}};
};
})();