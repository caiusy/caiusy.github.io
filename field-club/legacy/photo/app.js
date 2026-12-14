'use strict';
const $=id=>document.getElementById(id), num=i=>String(i+1).padStart(2,'0');
const key='caius.framebook.v1', db={wins:Array(8).fill(null),field:Array(8).fill(false),current:0};
function save(){try{localStorage.setItem(key,JSON.stringify(db))}catch{$('storage').textContent='存储不可用，本次仅临时记录'}}
function valid(l,p){
 return p && Object.hasOwn(lens,p.f)&& Number.isFinite(p.f) && aperture.includes(p.a) && p.a>=lens[p.f] && speeds.includes(p.s) && sensitivities.includes(p.iso) && Number.isFinite(p.d) && (l.distance?p.d>=l.distance[0] && p.d<=l.distance[1]:p.d===l.init[1]) && typeof p.x==='boolean' && judge(l,p).pass;
}
try{
 const old=JSON.parse(localStorage.getItem(key));
 if(old){
  for(let i=0;i<8;i++){
   if((i===0||db.wins[i-1])&&valid(scenarios[i],old.wins?.[i]))db.wins[i]=old.wins[i];
   db.field[i]=old.field?.[i]===true;
  }
  if(Number.isInteger(old.current) && old.current>=0 && old.current<8 && (!old.current||db.wins[old.current-1]))db.current=old.current;
 }
}catch{}
let index,level,p,result;
const cols=[
 ['f','焦距',v=>v+' mm'],['d','距离',v=>v.toFixed(1)+' m'],['a','光圈',v=>'f/'+v],['s','快门',shutter],['iso','ISO',String]
];
function options(k){
 switch(k){
  case 'f':return p.f<=25?[16,20,25]:[28,50,100,150,200];
  case 'd':return level.distance?Array.from({length:Math.round((level.distance[1]-level.distance[0])*10)+1},(_,i)=>+(level.distance[0]+i/10).toFixed(1)):[level.init[1]];
  case 'a':return aperture.filter(n=>n>=lens[p.f]);
  case 's':return speeds;
  case 'iso':return sensitivities;
 }
}
for(const [key,label] of cols){
 let row=document.createElement('div');row.className='control';
 row.innerHTML='<label for="'+key+'">'+label+'</label><input type="range" min="0" step="1" id="'+key+'"><output id="'+key+'Val" for="'+key+'"></output>';
 $('settings').append(row);
 $(key).oninput=e=>{p[key]=options(key)[+e.target.value];update()};
}
function update(){
 if(p.a<lens[p.f])p.a=lens[p.f];
 result=judge(level,p);
 for(const [k,label,format] of cols){
  let arr=options(k),el=$(k),n=arr.indexOf(p[k]),text=format(p[k]);
  el.max=arr.length-1;el.value=n;el.disabled=arr.length===1;
  el.style.setProperty('--ratio',Math.max(0,n)/(arr.length>1?arr.length-1:1)*100+'%');
  el.setAttribute('aria-valuetext',text);$(k+'Val').textContent=text;
  el.labels[0].textContent=el.disabled?'固定':label;
 }
 $('wide').setAttribute('aria-pressed',p.f<=25);$('zoom').setAttribute('aria-pressed',p.f>=28);
 $('lensName').textContent=p.f<=25?'16–25 mm':'TAMRON 28–200';
 $('maxA').textContent=p.f<=25?'练习档 f/4 起':'最大光圈 f/'+lens[p.f];
 $('trick').hidden=!level.special;
 if(level.special){$('trick').textContent=level.special[Number(p.x)];$('trick').setAttribute('aria-pressed',p.x)}
 const {coverage,delta,frame,light,subject,hint}=result;
 $('size').textContent='占宽 '+Math.round(coverage*100)+'%';
 $('ev').textContent=(delta>=.05?'+':'')+(Math.abs(delta)<.05?'0.0':delta.toFixed(1))+' EV';
 document.querySelector('.meter').style.setProperty('--at',Math.max(0,Math.min(100,50+delta*50/3))+'%');
 $('checks').innerHTML=[[frame,'构图'],[subject,level.gain],[light,'亮度']].map(([ok,name])=>'<span class="'+(ok?'ok':'')+'"><i>'+(ok?'✓':'○')+'</i>'+name+'</span>').join('');
 $('hint').textContent=hint;
 paint($('plate'),index,p);
}
$('wide').onclick=()=>{if(p.f>25){p.f=16;update()}};
$('zoom').onclick=()=>{if(p.f<28){p.f=28;update()}};
$('trick').onclick=()=>{p.x=!p.x;update()};
$('grids').onclick=()=>{let g=document.querySelector('.grid');g.hidden=!g.hidden;$('grids').setAttribute('aria-pressed',!g.hidden)};
$('reset').onclick=()=>{p=params(level.init);update()};
function fields(){ $('fieldCount').textContent=db.field.filter(Boolean).length+'/8' }
function roll(){
 $('progress').textContent=db.wins.filter(Boolean).length+' / 8 张已收集';
 $('roll').replaceChildren();
 for(let i=0;i<8;i++){
  const l=scenarios[i],completed=!!db.wins[i],locked=i>0&&!db.wins[i-1];
  const preview=document.createElement('canvas');preview.width=240;preview.height=160;paint(preview,i,db.wins[i]||params(l.solution));
  const btn=document.createElement('button');btn.className='frame';btn.disabled=locked;btn.dataset.current=index===i;
  btn.setAttribute('aria-label',num(i)+' '+l.name+(locked?' 待解锁':completed?' 已收集':' 进行中'));
  if(i===index)btn.setAttribute('aria-current','step');
  btn.innerHTML='<img alt="" src="'+preview.toDataURL('image/jpeg',.86)+'"><small>'+num(i)+'</small>'+l.name+(locked?'<svg viewBox="0 0 24 24"><rect x="4" y="9" width="16" height="13" rx="3"/><path d="M7 9V6a5 5 0 0 1 10 0v3"/></svg>':completed?'<b>✓</b>':'');
  btn.onclick=()=>start(i,true);$('roll').append(btn);
 }
}
function start(i,scroll){
 if(i<0||i>=8||(i>0&&!db.wins[i-1]))return;
 index=i;level=scenarios[i];db.current=i;save();p=db.wins[i]?{...db.wins[i]}:params(level.init);
 $('sceneTag').textContent='FRAME '+num(i)+' / 08　·　'+level.tag;
 $('story').textContent=level.story;$('title').textContent=level.title;$('place').textContent=level.place;
 $('plate').setAttribute('aria-label',level.name+'模拟取景，'+level.story);
 update();roll();fields();
 if(scroll)window.scrollTo(0,0);
}
const dialog=$('popup');
function popup(heading,title,content){
 $('content').innerHTML='<div class="eyebrow">'+heading+'</div><h2>'+title+'</h2>'+content;
 if(!dialog.open)dialog.showModal();dialog.scrollTop=0;
}
$('close').onclick=()=>dialog.close();
dialog.onclick=e=>{if(e.target===dialog)dialog.close()};
$('coach').onclick=()=>popup('FIELD NOTE / '+num(index),'试试这一招','<p>'+level.coach+'</p><div class="footops"><button class="primary" id="tryAgain">回到取景器</button></div>');
$('content').addEventListener('click',e=>{if(e.target.id==='tryAgain')dialog.close()});
$('help').onclick=()=>popup('PHOTO LAB / 说明','怎么玩？','<p>选择镜头，拖动滑杆调整参数。取景器左下角显示主体占画面宽度的比例，右下角显示与本关目标的亮度差。三项都打勾再拍，解锁下一张。</p><p>键盘：Tab 切换控制项，方向键调档，G 开关网格，空格拍摄（按钮聚焦时触发该按钮）。点胶卷可回看已收集的作品，按「还原」重练。</p><p>模拟拍摄不调用摄像头。每关有独立的实拍自评，所有记录只留在此浏览器，不上传照片。</p><p class="meta">35.9 mm 横幅针孔近似。曝光差按场景 EV100 与光圈、快门、ISO 估算，容差约半档。插画的背景虚化、透视、颗粒与运动为示意，阈值是练习要求。</p><p class="meta">16–25 mm 仅练习 f/4 及更小光圈，不代表镜头最大光圈。28–200 mm 用厂方公布的 5 个焦段。资料：<a href="https://www.sony.com/electronics/support/e-mount-body-ilce-7-series/ilce-7cm2/specifications" target="_blank" rel="noopener noreferrer">Sony α7C II</a> · <a href="https://www.tamron.com/global/news/detail/20200611001003.html" target="_blank" rel="noopener noreferrer">Tamron A071</a></p>');
$('journal').onclick=()=>{
 popup('ON LOCATION / '+db.field.filter(Boolean).length+' OF 8','实拍手记','<p>拿起相机，在真实场景中试过再勾选。这里是自评，不影响模拟闯关。</p>'+scenarios.map((l,i)=>'<label class="todo"><input type="checkbox" '+(db.field[i]?'checked':'')+'><span><strong>'+num(i)+'　'+l.name+'</strong>'+l.task+'</span></label>').join(''));
 document.querySelectorAll('.todo input').forEach((node,i)=>node.onchange=()=>{db.field[i]=node.checked;save();fields();$('content').querySelector('.eyebrow').textContent='ON LOCATION / '+db.field.filter(Boolean).length+' OF 8'});
};
function shoot(){
 if(dialog.open)return;
 const v=$('view');v.classList.remove('flash');void v.offsetWidth;v.classList.add('flash');
 if(!result.pass){$('hint').textContent='未收录 · '+result.hint;return}
 db.wins[index]={...p};save();roll();
 const last=index===7;
 popup('SIMULATED / '+num(index)+'　·　'+db.wins.filter(Boolean).length+'/8',last?'这一卷，拍完了。':'已收录 · '+level.name,'<img id="proof" alt="刚拍下的模拟插画"><p class="meta">'+p.f+' mm　f/'+p.a+'　'+shutter(p.s)+'　ISO '+p.iso+'</p><p>'+level.takeaway+'</p><p class="meta">实拍练习：'+level.task+'</p><div class="footops"><a id="download" class="secondary" download="取景手记-'+num(index)+'.png">保存插画</a><button id="next" class="primary">'+(last?'打开实拍手记':'下一关　→')+'</button></div>');
 $('proof').src=$('download').href=$('plate').toDataURL('image/png');
 $('next').onclick=()=>{dialog.close();if(last)$('journal').click();else start(index+1,true)};
}
$('shoot').onclick=shoot;
document.addEventListener('keydown',e=>{
 if(e.repeat||e.metaKey||e.altKey||e.ctrlKey||dialog.open)return;
 if(e.code==='Space'&&!e.target.closest('button,a')){e.preventDefault();shoot()}
 if(e.code==='KeyG')$('grids').click();
});
start(db.current,false);
