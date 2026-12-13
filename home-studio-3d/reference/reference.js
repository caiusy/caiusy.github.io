document.addEventListener('DOMContentLoaded',()=>{
const el=document.getElementById('pano'),T=window.THREE;let r;
try{r=new T.WebGLRenderer({antialias:true})}catch(e){el.innerHTML='<img src="look.jpg" alt="室内效果图">';return}
r.setPixelRatio(Math.min(devicePixelRatio,1.6));el.appendChild(r.domElement);
const a=new T.Scene(),c=new T.PerspectiveCamera(70,1,.05,85);let yaw=180,pitch=0,down=null;
const tex=new T.TextureLoader().load('look.jpg',render);
tex.colorSpace=T.SRGBColorSpace;const g=new T.SphereGeometry(40,70,48);g.scale(-1,1,1);
a.add(new T.Mesh(g,new T.MeshBasicMaterial({map:tex})));
const bind=r.domElement;
function render(){const w=el.clientWidth,h=el.clientHeight;c.aspect=w/h;c.updateProjectionMatrix();r.setSize(w,h,false);const p=pitch*Math.PI/180,t=yaw*Math.PI/180;c.lookAt(Math.cos(p)*Math.cos(t),Math.sin(p),Math.cos(p)*Math.sin(t));r.render(a,c)}
function reset(){yaw=180;pitch=0;c.fov=70;render()}
new ResizeObserver(render).observe(el); document.getElementById('reset').onclick=reset;
bind.addEventListener('pointerdown',e=>{down=[e.clientX,e.clientY];bind.setPointerCapture(e.pointerId)});
bind.addEventListener('pointermove',e=>{if(!down)return;yaw+=(down[0]-e.clientX)*.19;pitch=Math.max(-84,Math.min(84,pitch+(e.clientY-down[1])*.17));down=[e.clientX,e.clientY];render()});
bind.addEventListener('pointerup',()=>{down=null});bind.addEventListener('pointercancel',()=>{down=null});
bind.addEventListener('wheel',e=>{e.preventDefault();c.fov=Math.max(34,Math.min(99,c.fov+e.deltaY*.032));render()},{passive:false});render();
});