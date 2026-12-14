/* Atelier / still-life. Original vector study rendered offline on Canvas2D.
   Subject plane, reflected window and key shadow share the camera/light controls.
   This is a visual teaching model, not measured lens or exposure simulation. */
(function(){
'use strict';
const pi=Math.PI,T=2*pi,clamp=(n,min,max)=>Math.max(min,Math.min(max,n));
const sheet=(w=1,h=1)=>Object.assign(document.createElement('canvas'),{width:w,height:h});
function sequence(seed){return ()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)/4294967296)}
let grain=null;
function emulsion(){
 if(grain)return grain;
 grain=sheet(223,221);
 let g=grain.getContext('2d'),image=g.createImageData(223,221),data=image.data,random=sequence(11);
 for(let i=0;i<data.length;i+=4){
   let v=random()-.5;
   data[i]=data[i+1]=data[i+2]=v>0?255:0; data[i+3]=Math.abs(v)*17;
 }
 g.putImageData(image,0,0);return grain;
}
window.createStillRenderer=function(canvas){
 const display=canvas.getContext('2d'),stage=sheet(),wash=sheet();
 let W,H,dpr,last='',hit=null;
 function resize(w,h,ratio){
   w=Math.max(1,Math.round(w));h=Math.max(1,Math.round(h));
   ratio=Math.max(.2,Math.min(ratio||devicePixelRatio||1,2.5,Math.sqrt(3100000/(w*h))));
   if(W===w&&H===h&&dpr===ratio)return;
   W=w;H=h;dpr=ratio;last='';
   stage.width=canvas.width=Math.round(W*dpr);stage.height=canvas.height=Math.round(H*dpr);
 }
 function render(s={}){
   if(!W)resize(canvas.clientWidth||canvas.width,canvas.clientHeight||canvas.height);
   const scene=Number.isFinite(s.scene)?s.scene:({tea:0,glass:1,metal:2}[s.subject]||0),
     tea=scene%3===0,glass=scene%3===1,watch=scene%3===2,
     night=!!s.night||scene===3,ice=scene===4,warm=scene===5,
     a=clamp(+s.angle||0,-1,1),side=(s.light||'side')==='side',back=s.light==='back',front=!side&&!back,
     soft=!!s.soft,clean=s.clean!==false,ev=clamp(+s.ev||0,-2,2),slow=!!s.slow,
     sharp=s.focus===undefined?s.focused!==false:s.focus==='subject',
     drag=slow&&s.steady===false,
     glare=(watch&&(front||a!==(warm?-1:1)))||(glass&&front);
   const key=[scene,a,side,back,night,soft,clean,ev,slow,sharp,drag,s.focus].join('|');
   if(key===last)return hit;
   const c=stage.getContext('2d'),w=stage.width,h=stage.height;
   const scale=Math.min(w/(tea?800:630),h/(watch?920:825)),cx=.5*w+22*a*scale,cy=h*(W/H<=1.1?.545+clamp((540-H)/1950,0,.065):W/H<=1.44?.50:.465);
   const range=Math.ceil(Math.max(w,h)/scale)+128;
   let rand=sequence(4421+scene*319);
   const gradient=(g,colors)=>{colors.forEach((v,i)=>typeof v==='string'?g.addColorStop(i/(colors.length-1),v):g.addColorStop(v[0],v[1]));return g};
   const L=(x,y,u,v,...colors)=>gradient(c.createLinearGradient(x,y,u,v),colors);
   const R=(x,y,r,...colors)=>gradient(c.createRadialGradient(x,y,0,x,y,r),colors);
   const loc=(x,y,draw,rot=0,sx=1,sy=1)=>{c.save();c.translate(x,y);if(rot)c.rotate(rot);if(sx!==1||sy!==1)c.scale(sx,sy);draw();c.restore()};
   const fill=(p,f,st,b=1)=>{if(f){c.fillStyle=f;c.fill(p)}if(st){c.strokeStyle=st;c.lineWidth=b;c.stroke(p)}};
   const P=(d,...args)=>{let p=new Path2D(d); fill(p,...args);return p};
   const clip=(p,fn)=>{c.save();c.clip(p);fn();c.restore()};
   const box=(x,y,w,h,f,r=0,st,b)=>{let p=new Path2D();if(r&&p.roundRect)p.roundRect(x,y,w,h,r);else p.rect(x,y,w,h);fill(p,f,st,b);return p};
   const E=(x,y,rx,ry,f,st,b)=>{let p=new Path2D();p.ellipse(x,y,rx,ry,0,0,T);fill(p,f,st,b);return p};
   const stroke=(d,color,size=1)=>P(d,null,color,size);
   const glow=(x,y,rx,ry,color,tilt=0)=>loc(x,y,()=>E(0,0,1,1,R(0,0,1,color,color.slice(0,7)+'00')),tilt,rx,ry);
   const text=(str,x,y,size,col,font='Georgia,serif')=>{c.fillStyle=col;c.font=size+'px '+font;c.textAlign='center';c.fillText(str,x,y)};
   const bloom=(x,y,r)=>{glow(x,y,r,r,'#ffde9788');glow(x,y,r*.5,r*.5,'#fffac9aa');glow(x,y,r*1.5,1.2,'#fff9d4cc');E(x,y,1.2,1.2,'#fffff0')};
   const blend=(op,alpha,fn)=>{c.save();c.globalCompositeOperation=op;c.globalAlpha*=alpha;fn();c.restore()};
   const A=(alpha,fn)=>blend('source-over',alpha,fn);
   // Downsample the focal planes rather than depending on Canvas.filter on Safari.
   function blur(radius){
     if ('filter' in c){
       // Copy before the pass: no feedback loop or stale edge pixels.
       wash.width=w;wash.height=h;wash.getContext('2d').drawImage(stage,0,0);
       c.save();c.resetTransform();c.filter='blur('+Math.max(.3,scale*radius*.55)+'px)';
       c.drawImage(wash,0,0);c.restore();return;
     }
     const div=Math.max(1.01,scale*radius);
     const sw=Math.max(2,Math.round(w/div)),sh=Math.max(2,Math.round(h/div));
     wash.width=sw;wash.height=sh;
     let b=wash.getContext('2d');b.imageSmoothingQuality='high';b.drawImage(stage,0,0,sw,sh);
     c.save();c.resetTransform();c.imageSmoothingQuality='high';c.drawImage(wash,0,0,w,h);c.restore();
   }
   c.setTransform(scale,0,0,scale,cx,cy);c.lineCap='round';c.lineJoin='round';
   const left=side?-1:back?.83:0,reflection=150*left-a*33,lightX=side?-450:back?80:-40;
   const steel=(x,w)=>L(x,0,x+w,0,'#151f24','#aabcc1','#f9f5e4','#727479','#25333a','#606b71','#c0cbcb','#f6f5ea','#444949','#0d1617');
   const brass=(x,w)=>L(x,0,x+w,0,'#381f13','#c78942','#fff7d8','#edb575','#93542b','#542b1a','#7e502b','#ffdf98','#7f492d','#321c12');
   function circleMetal(gold){
      const vals=gold?['#754325','#e7ad72','#fff5cb','#ad6d40','#4e2917','#cd9d5e','#efddaf','#845122','#eab37e','#56391c','#734022','#ffe4b7','#ca8c4c','#5a331d','#b68347','#754325']:['#303c44','#fafff2','#7a919e','#39444d','#8e9495','#242633','#e5eee6','#697c88','#acbbc1','#fbefdc','#bbbeb7','#333e45','#8f999f','#f6fffc','#576a74','#303c44'];
      return gradient(c.createConicGradient?c.createConicGradient(a*.45+(back?.75:0),0,0):c.createLinearGradient(-170,-160,170,160),vals)
   }
   // A eucalyptus twig is repeated at different depths, also as a window gobo.
   function sprig(x,y,s,rot,pale=false){
     loc(x,y,()=>{
       stroke('M0 0 Q72 -207 302 -387',pale?'#856039':'#424227',4);
       for(let i=0;i<16;i++){
         let t=(.3+i)/17,dir=i%2?-1:1;
         loc(144*t+158*t*t,-414*t+27*t*t,()=>{
           let len=68+rand()*60;
           stroke('M0 0L0 -34',pale?'#986d35':'#5b6536',2);
           loc(0,-23,()=>{
             const leaf=P('M0 0 C-39 -25 -19 -78 3 -100 Q43 -20 0 0',pale?L(-24,-75,18,0,'#fbdb80','#b18b46','#644729'):L(-26,-40,25,-10,'#aec18b','#456c50','#153935','#0b3028'));
             stroke('M0 1 Q-8 -46 3 -98','#e2d89081',1.4);
             clip(leaf,()=>{for(let k=1;k<7;k++)stroke('M-3 -'+(k*12)+'l25 -13m-25 13l-22 -20','#fff7af42',.7)});
           },rand()*.45-.25,.65+rand()*.55,len/100)
         },.71+dir*(.56+rand()*.64))
       }
     },rot,s,s)
   }
   function walls(){
     const pal=night?['#101728','#284451','#0d2630','#0a141f']:watch?(warm?['#906243','#70432c','#302322','#170d0b']:['#324d5e','#3c667a','#162b3b','#050e16']):glass?(ice?['#5f3821','#ffce84','#b95f2d','#63291e']:['#444936','#eadbb8','#a08c68','#454731']):['#704e34','#949269','#32534a','#0b2725'];
     box(-range,-range,range*2,range*2,R(lightX-120*a,-90,1020,...pal));
     loc(-110*a,0,()=>{
       if(tea){
         // Timber slats, hand-laid shoji paper, and luminous garden reflections.
         const x=back?22:-410;
         box(x-365,-range,730,range+100,L(0,-480,0,100,...(night?['#0d1931','#31748b','#14263e']:['#f9dfa4','#e7ba6a','#749464','#23564d'])));
         for(let i=0;i<120;i++){
           const u=x-340+rand()*680,v=-540+rand()*546,r=rand()*37+4;
           E(u,v,r,r,rand()<.5?'#ffface46':night?'#ffaf694c':'#1642392d')
         }
         for(let i=-3;i<=3;i++)box(x+i*118,-range,i%3?12:31,range+120,'#221a17d4');
         for(let i=-6;i<=0;i++)box(x-354,-50+i*158,722,12,'#473122cf');
         for(let i=0;i<32;i++)box(x+365+i*26,-range,23,range+110,L(0,-400,0,100,'#091e1e8c','#2d2e1d81','#071c20c9'));
         sprig(x+590,105,1.34,-1.62);sprig(x-365,170,1.18,.25);
         if(night){
           glow(365,-137,214,263,'#fb8c33ad');
           box(296,-257,142,246,L(295,0,438,0,'#ca4f26','#ff993a','#ffe28e','#ffbb58','#a93a1c'),61);
           for(let i=0;i<12;i++)box(297,-231+i*17,140,3,'#883b2144');
           for(let i=0;i<15;i++){let u=rand()*590-605,v=rand()*430-330,z=rand()*14+8;E(u,v,z,z,'#fa9d4c9a');glow(u,v,z*2,z*2,'#ffde7aaa')}
         }
       }else if(glass){
         const x=back?0:-343;
         box(x-177,-range,527,range+100,L(0,-340,0,40,...(ice?['#ffffd1','#ffe278','#fff0ae']:['#ffffff','#fff6c5','#b8b289'])));
         for(let i=-2;i<3;i++)box(x+65+i*135,-range,11,range+100,'#34271966');
         for(let i=0;i<15;i++)box(x+308+i*45,-range,46,range+112,L(x+305+i*45,0,x+352+i*45,0,'#472e2155','#ffebbd22','#fffac85a','#613f186c'));
         sprig(650,92,1.9,-1.53);sprig(-690,100,1.5,.1);
         for(let i=0;i<65;i++){const r=rand()*28+13;E(x-225+rand()*540,-rand()*460,r,r,'#ffffe834')}
       }
     });
     if(front)box(-range,-range,range*2,range*2,'#191e2772');
     else if(back)glow(-65*a,-164,480,550,night?'#85dcf07e':'#fff4c9ca');
     else glow(-550,-290,650,800,night?'#4a9bb960':'#ffe49666');
     box(-range,-75,range*2,185,L(0,-78,0,75,'#00000000','#06151455','#091313c7'));
     if(s.focus!=='background')blur(8);
   }
   function surfaces(){
     let top=watch?-range:29;
     const palettes=tea?(night?['#101e26','#2d2f31','#433129','#141921']:['#563e28','#bc8650','#9a5d38','#492b1f']):watch?(warm?['#563929','#815842','#5b3e31','#281a17']:['#0a161e','#284659','#102533','#070e19']):ice?['#875436','#d1995f','#b7783f','#63361e']:['#716451','#d9bc8f','#bca581','#7b6957'];
     box(-range,top,range*2,range-top,L(0,watch?-422:28,0,615,...palettes));
     let linen=watch||glass;
     if(linen){
       const grain=watch?'#c7edf010':'#f5e4c321';
       clip(box(-range,top,range*2,range-top,null),()=>{
         for(let i=-1100;i<1180;i+=3.4){
           stroke('M'+i+' -900l-372 1910',grain,.8);
           stroke('M-1400 '+i+'l2750 602',grain,.9)
         }
         if(watch){
           loc(265-a*115,110,()=>{
             box(-300,-900,1350,1800,L(-300,0,980,0,...(warm?['#2f1d18','#4e3022','#b77d50','#361b12']:['#09151e','#212e37','#506a7e','#142634'])));
             box(-293,-980,2,1960,'#fffac232');box(-310,-900,10,1800,'#00040a5a');
             for(let i=-810;i<810;i+=19)box(-281,i,2,13,'#ffecac62');
           },-.93);
           loc(-415-85*a,-205,()=>{
             for(let n=0;n<3;n++)E(0,0,146+n*12,146+n*12,null,brass(-162,324),n===1?7:2);
             for(let n=0;n<120;n++)loc(0,0,()=>box(-.7,-139,1.4,n%5?7:16,'#eed6a485'),n*pi/60);
             E(0,0,106,106,null,'#dca97282',2);
             for(let n=0;n<8;n++)loc(0,0,()=>P('M0 -101L-14 -14L0 -3Z','#d6a35d5a'),n*pi/4)
           },.27);
         }
       })
     }else{
       for(let i=0;i<1850;i++){
         const x=-1230+rand()*2250,y=top+rand()*890;
         E(x,y,rand()**3*175+1,.25+rand()*.85,rand()<.48?'#f5b97635':'#290b0052')
       }
       for(let i of [83,176,321,538]){box(-range,i,range*2,2,'#14080364');box(-range,i+3,range*2,1,'#ffc57849')}
     }
     if(soft)glow(lightX,90,660,715,night?'#f39c7252':'#fff1be68');
     else if(!front){
       clip(box(-range,top,range*2,range-top,null),()=>{
         loc(-120*a,0,()=>{
           c.transform(1,0,side?1.35:.17,1,0,0);
           for(let j=-6;j<=6;j++){
             box(282*j-257,-range,243,range+620,L(0,watch?-300:18,0,480,'#fff0c32c',night?'#e5945166':'#fff5c24c','#ffeda104'));
             box(282*j-14,-range,39,range*2,L(0,watch?-300:18,0,480,'#100a201d','#100a203b','#100a2004'))
           }
         })
       });
     }
     if(night)glow(330,128,100,216,'#ffad5494',-.24);
     if(glass&&back){glow(-39*a,158,230,270,'#fff5b4d2');glow(14,115,110,185,'#fffcd68c')}
     if(front)glow(0,194,450,340,'#fff4d579');
   }
   function shadow(x,y,rx,ry,extent=168){
     const dx=side?extent:back?-35:12,dy=(back?.56:front?-.57:.22)*extent;
     const angle=Math.atan2(dy,dx);
     if(soft)glow(x+dx*.38,y+dy*.46,rx+extent*.57,ry*1.75,'#100e10be',angle*.11);
     else{
       // Extrude an ellipse along the projected key-light vector, joining the two
       // arc tangents. This avoids self-intersecting shadows at oblique angles.
       const dir=Math.atan2(dy/ry,dx/rx),path=new Path2D();
       path.ellipse(x,y,rx,ry,0,dir+pi/2,dir+pi*1.5);
       path.ellipse(x+dx,y+dy,rx,ry,0,dir-pi/2,dir+pi/2);
       path.closePath();
       fill(path,L(x,y,x+dx*1.55,y+dy*1.55,'#0e11156e','#15121454','#130e0e0d'));
     }
     glow(x,y,rx*1.31,ry*1.55,'#0a0909da');E(x,y,rx*.95,ry*.75,'#180d0b7c')
   }
   function clutter(){
     // An unrolled film canister competes with the subject's outline.
     loc(258+55*a,watch?-94:57,()=>{
       const ribbon='M-22 12 C153 90 240 -180 355 -145 S730 -47 774 -210';
       stroke(ribbon,'#251619',33);stroke(ribbon,'#60402a',24);
       c.save();c.setLineDash([13,4]);stroke(ribbon,'#291510',21);c.restore();
       glow(0,23,126,45,'#180808b6');E(0,19,85,26,'#15111b93');
       const varnish=L(-80,0,80,0,'#511414','#dc5b35','#d23421','#a51a1c','#57101e');
       box(-79,-122,158,137,varnish,13,'#db5441',1.5);
       E(0,7,80,14,'#221817');
       box(-78,-54,156,56,varnish,6);
       E(0,-119,80,17,'#311e1a','#db9270',3);
       E(0,-123,70,11,steel(-78,155));E(0,-122,62,10,'#261917');
       box(-23,-145,46,21,steel(-30,54),4);E(0,-144,23,6,'#271714','#d8b785',1.2);
       box(-77,-80,154,49,L(-78,0,77,0,'#ba6335','#ffe1b1','#a65d29'),1);
       text('4 0 0',-2,-46,28,'#451818','Georgia,serif');text('F I L M   •   3 6  exp.',0,-12,10,'#ffe1b3');
     },.08);
   }

   function ceramics(){
     const keyX=front?-23:back?152:-104, litX=keyX-21*a;
     const porcelain=(x1,x2)=>L(x1,0,x2,0,...(back?
       ['#e0bc77','#53877c','#183c3d','#123535','#25534a','#6b937c','#ffde9a']:
       ['#6c8278','#f1e4ad','#97c1a8','#608e80','#346057','#122d30','#40625f']));
     shadow(5,172,225,48,241);glow(29,192,279,50,'#1c0d0bbb');
     // Weathered edge of a round walnut tea board.
     box(-246,135,492,26,L(-245,0,246,0,'#673f1f','#b87f47','#744b29','#301c18','#402321'));
     E(0,158,246,57,L(-245,0,246,0,'#744726','#b87f47','#744b29','#301c18','#402321'));
     E(0,139,246,57,L(-210,110,194,157,'#c79557','#7a512d','#442820'),'#d59859',2);
     for(let i=0;i<6;i++)E(0,139,243-i*4,57-i*.75,null,i%2?'#4a1e0e9c':'#ffe1a72b',1.2);
     glow(8,142,217,58,'#080d0edb');E(0,144,116,23,'#0d1713c7');
     // Curved bamboo carrying handle and brass ferrules.
     const loop='M-133 -48 C-178 -320 '+(163+54*a)+' -320 136 -48';
     stroke(loop,'#291e12',26);stroke(loop,L(-175,0,180,0,'#966037','#ebc989','#ab7742','#573019','#9d6235'),21);
     c.save();c.setLineDash([1.2,3.6]);stroke(loop,'#291604a3',21);c.restore();
     stroke(loop,L(-140,0,143,0,'#ffebac91','#fffacd56','#2a110543'),8);
     for(let sign of [-1,1])loc(133*sign,-60,()=>{
       box(-16,-29,33,55,brass(-16,33),8);for(let j=0;j<4;j++)box(-15,-22+j*4,31,1,'#492111bb');
       E(0,12,19,22,porcelain(-24,21));E(-4,8,4,8,'#fff9e1a1')
     },sign*.07);
     // Tapered spout; the angle changes the projection and the rim highlight.
     loc(-136,-44,()=>{
       P('M20 31 C-70 41 -80 -13 -114 -38 L-162 -41 Q-153 -24 -143 -20 C-102 12 -145 150 22 158 Z',
         L(-106,2,-53,111,...(back?['#c8b078','#30564a','#102f2d','#385852']:['#ecdfae','#9cba99','#265551','#1a3d3a','#698572'])));
       E(-138,-40,25,8,'#867342','#f7dfad',2);E(-132,-39,18,5,'#2a3a2b');
       stroke('M-120 -33C-81 10 -62 23 -39 26','#fff0cb9c',4);
       stroke('M-149 -25Q-124 -17 -117 14','#fbe29880',1.6)
     },a*.13,1+.23*a,1);
     E(0,136,110,23,porcelain(-118,110));E(0,141,105,16,null,'#e5b770',1);
     const body=P('M-106 -88 C-200 -56 -221 90 -101 139 Q-6 175 104 139 C223 87 205 -61 109 -88 Q0 -124 -106 -88Z',
       R(litX,-54,soft?359:298,...(back?['#fff0a9','#a9ba8a','#33685e','#143b3c','#143030','#426057']:night?['#ffe2a3','#a19d75','#477062','#234447','#102627','#426864']:['#fff6c7','#ccdcb8','#86b7a1','#3b7165','#1e4743','#102c30','#588279'])));
     clip(body,()=>{
       if(!soft&&side)P('M-179 -55 Q99 5 28 160L240 165L226 -137Z',L(-5,-10,76,42,'#101b1d00','#05272c35','#091f2056'));
       for(let i=-12;i<12;i++){
         const b=i*14+a*8;
         stroke('M'+b*.64+' -83Q'+b*1.61+' 30 '+b*.59+' 149','#f3edce16',3);
         stroke('M'+(b*.64+2)+' -83Q'+(b*1.61+2)+' 30 '+(b*.59+2)+' 149','#09241e14',1);
       }
       // Copper oxide pinholing and a gold underglaze plum branch.
       for(let i=0;i<1430;i++){
         const x=rand()*364-182,y=rand()*253-96,r=rand()**4*1.3+.15;
         E(x,y,r,r,rand()<.28?'#e6ffdf4a':'#1a302f4d')
       }
       loc(a*-49,0,()=>{
         const twig=brass(-180,360);
         stroke('M-172 103 Q-136 70 -106 82Q-73 71 -59 39 Q-28 14 -14 -6Q10 -18 35 -5L76 -30M-62 43 Q-58 17 -70 -18M-47 34 Q-19 40 11 26L51 30M-34 15L-38 -16L-29 -48M28 -8L24 -35',twig,2.7);
         stroke('M-106 81 Q-78 71 -60 41 Q-30 12 -14 -6L15 -10','#ffdfa1a9',1.1);
         for(let [x,y,r] of [[-69,-17,10],[-29,-48,8],[43,-8,11],[80,-31,7],[9,28,12],[55,30,6],[-49,26,14],[-21,7,8],[24,-33,13],[-100,76,8],[-34,-12,5],[-66,54,4]]){
           loc(x,y,()=>{
             for(let i=0;i<5;i++)loc(0,0,()=>E(0,-r*.63,r*.45,r*.69,L(0,-r*1.2,0,0,'#fff0bd','#dda362','#ab6740')),i*T/5);
             E(0,0,r*.34,r*.33,'#894e2a');E(-.7,-1,r*.19,r*.18,'#fff2b5')
           },rand()*T)
         }
       });
       glow(litX,-31,soft?115:61,soft?108:68,'#fffbdc66');
       loc(.69*reflection,-26,()=>{
         if(soft)glow(0,0,68,102,'#fffcda87');
         else{
           const white=L(-20,-43,20,59,'#fffde8ac','#fffde527','#fffad605');
           for(let i=0;i<3;i++)for(let j=0;j<2;j++)box(-32+i*25,-34+j*39,21,35,white,3)
         }
       },back?.35:side?-.35:0);
       glow(0,147,155,16,'#d082498c');
       if(back){stroke('M-177 20Q-170 -83 -91 -91','#ffd999',6);stroke('M97 -92Q164 -61 179 8','#ffe9a8',8)}
     });
     // Lid profile and soft recessed shadow.
     E(0,-77,119,34,'#142c2b99');E(0,-86,119,31,porcelain(-131,121),'#e1bd73',2);
     E(0,-90,110,27,'#243f37');E(0,-93,108,26,porcelain(-114,113),'#c3af7a',1);
     P('M-102 -94 Q-86 -136 -8 -135Q74 -139 101 -94Q75 -50 -102 -94Z',
       R(litX*.54,-118,172,...(back?['#eed7a4','#3b7469','#104345']:['#ffedbf','#83ac94','#396a58','#173639'])));
     E(0,-94,101,20,null,'#edd28b80',1.4);glow(6,-123,46,13,'#061d1f8f');
     box(-16,-156,32,34,brass(-16,32),7);
     E(0,-151,26,20,R(-13,-161,44,'#fff3bf','#b38843','#492414','#e6b563'));
     bloom(-13,-163,13);
     // Separate cup, lower right foreground, with tea surface reflections.
     loc(233-44*a,161,()=>{
       shadow(0,53,88,22,90);
       E(0,50,43,12,porcelain(-45,46));
       P('M-87 -17 Q-79 63 0 54Q69 62 86 -17Z',porcelain(-87,88));
       E(0,-17,87,25,'#ead8a6','#fff0c8',3);E(0,-15,78,20,'#51301a');
       E(0,-11,76,16,L(-70,-3,28,-35,'#e69b37','#a45e12','#502a0b','#d38926'));
       E(-34,-18,21,3,'#fff0b2ad');E(-19,-23,26,1,'#ffed9bba');
       E(0,-16,88,27,null,'#dec07b',2);
       stroke('M-68 8Q-64 24 -49 31','#fffece90',4)
     },.02);
     // Gossamer curls: many translucent strands, not a solid steam icon.
     for(let k=0;k<38;k++){
       loc(-274+rand()*14+a*-38,-76,()=>{
         stroke('M0 0 C-23 -36 50 -42 16 -90 S-22 -136 21 -198',L(0,0,0,-198,'#fff7d907','#fffedd0d','#fffee809','#fffad600'),rand()*4+.6)
       },rand()*.14-.05,.75+rand()*.71,.8+rand()*.45)
     }
   }

   function glassware(){
     const cx=reflection*.64, rim=back?'#fffdecdc':'#fffcdbaa';
     shadow(0,179,157,33,202);
     if(!front) {
       loc(side?171:4,back?247:213,()=>{
         glow(0,0,224,65,'#fff4ac92');
         for(let k=0;k<13;k++)glow(-98+rand()*195,rand()*31,60+rand()*25,2+rand()*9,'#fff9b952',rand()*.8-.5)
       },side?.25:0)
     }
     loc(-347+a*64,139,()=>sprig(0,0,.65,.83,ice),0);
     glow(0,ice?183:184,166,29,'#381e16bb');
     E(0,ice?174:185,ice?108:141,12,'#2e171575');
     if(!ice){
       const f=P('M-45 -104Q-157 -89 -158 -41L-158 148Q-157 187 -123 191Q-10 201 123 191Q158 187 158 148L158 -41Q157 -88 45 -104Z',
         L(-158,0,158,0,'#231714d6','#f3b7618a','#fbefc18f','#f8edc16f','#ffcf767c','#c05e2fba','#642b15c8'),rim,3);
       clip(f,()=>{
         box(-137,-54,274,225,L(-99,-57,99,134,...(back?['#b75921','#ffe2a4','#fac677','#f6a84c','#8f3617']:['#744525','#cf8b3d','#a05719','#6b310f','#38180c'])),21);
         box(-150,-62,297,18,L(0,-63,0,-42,'#ffe4961b','#712e0e90','#ffdb91a1'));
         E(0,-50,141,9,'#fff2cd59','#ffdcc8a1',1.5);
         stroke('M4 -103 Q19 44 74 171','#fffef950',5);
         for(let sign of [-1,1])loc(0,0,()=>{
           for(let k=0;k<5;k++){
             box(121+k*8,-44,6,212,L(0,-44,0,168,'#ffefa557','#51211569','#ffdb5d86'),2);
             stroke('M'+(121+k*8)+' -39L'+(39+4*k)+' -97','#fff4da66',2)
           }
         },0,sign,1);
         box(-153,158,306,41,L(0,158,0,198,'#fae1aa58','#7c4013bb','#edac6b90','#442616ba'));
         E(0,183,136,7,null,'#fffadaaa',2.6);E(-44,174,80,2,'#fef9bd4f');
         glow(back?56:-103,43,89,141,'#ffef9ba7');
         loc(-23*a,33,()=>{
           box(-85,-64,170,131,'#261b11b8',4);box(-85,-68,170,131,L(0,-68,0,64,'#fff5df','#f6e5c7','#ddcba5'),2);
           box(-79,-62,158,119,null,1,'#a67a3a',1.4);
           stroke('M-23 -3L23 -3','#b3975e',1);
           text('N °   1 7',0,-37,12,'#634f37');
           text('SILLAGE',0,-9,25,'#433420');
           text('E A U    D E    P A R F U M',0,23,8.6,'#4b3c27');
           text('50 ml   /   1.7 fl. oz.',0,45,8.2,'#59402c');
         });
         E(-148,52,4,98,'#fffadd82');E(146,54,3,90,'#ffdcabc7');
         stroke('M-148 -42Q-143 -80 -37 -93','#fff9d698',7);
         stroke('M46 -98Q136 -78 144 -58','#ffeac8c4',3.3)
       });
       box(-51,-139,102,44,brass(-52,104),8);
       for(let i=0;i<6;i++)box(-51,-129+i*5,102,1.5,'#321e0ea2');
       E(0,-134,70,12,'#271611');
       box(-70,-218,140,87,L(-70,0,70,0,'#382820','#786654','#352d25','#181311','#393027','#211512'),8);
       for(let i=0;i<38;i++)box(-66+i*3.55,-211,1,80,i%3?'#f1d3a11b':'#150e08a3');
       box(-70,-142,140,12,brass(-70,140),3);
       E(0,-215,70,12,'#32261c','#ceb379',2);
       E(-6,-217,60,6,'#fff3cc19');
       bloom(-59,-129,18)
     }else{
       // Lime wheel in backlight, with a translucent pith and radiating juice vesicles.
       function lime(x,y,r,rot){
         loc(x,y,()=>{
           E(0,0,84,84,L(-43,-73,22,81,'#efed81','#9aab32','#63771c','#485d26'));
           E(0,0,77,77,'#fff4ba');
           for(let k=0;k<10;k++)loc(0,0,()=>{
             let p=P('M-19 -66 Q-2 -75 19 -66L5 -11Q0 0 -5 -11Z',R(0,0,77,'#ffe88e','#f7dc6e','#bcbb41'));
             clip(p,()=>{for(let j=0;j<19;j++)E(rand()*36-18,-rand()*56-11,.8,rand()*7+1,'#fffdd857')})
           },k*T/10)
         },rot,r/84,r/84)
       }
       lime(-109+15*a,-129,94,-.33);
       let cup=P('M-154 -157L-126 149Q-122 189 0 185Q122 189 126 149L154 -157Z',L(-151,0,151,0,'#4b301aaa','#fff7dc98','#ffecc69b','#e892457a','#974615a2','#fff9d675','#4b2c17b0'),rim,3);
       clip(cup,()=>{
         box(-151,-104,302,248,L(-52,-104,24,144,...(back?['#fffcb7','#ffb949','#f89232','#c44413','#f88520']:['#f4a71c','#be6013','#f49b17','#99350f','#cc6112'])));
         E(0,-101,153,24,'#ffc6429a','#fff5b7',2);lime(61,66,73,.15);
         for(let i=0;i<20;i++)box(-142+i*14.5,-143,4,288,'#fffbcd33');
         box(-130,143,260,41,L(0,143,0,189,'#faedc3','#84360881','#f2e691','#48251c'));
         E(0,152,122,21,'#e780292f','#ffee97ac',2.5);E(0,163,117,17,null,'#fffcb98d',2);
         for(let k=0;k<210;k++){
           const x=rand()*265-132,y=rand()*215-88,r=rand()**3*3.5+.4;
           E(x,y,r,r,'#8c4f1b2a','#ffffcd9f',.7);E(x-r*.3,y+r*.22,r*.4,r*.26,'#fffed2b8')
         }
       });
       E(0,-154,154,35,'#f7e5a542','#fff5b281',3);
       function cube(x,y,rot,z=1){
         loc(x,y,()=>{
           box(-45,-44,90,92,L(-34,-37,31,39,'#fffef5ed','#fff8c592','#ffe59334','#fffcd1b8'),15,'#fffbddbd',3);
           box(-38,-36,74,76,L(-28,31,28,-37,'#f6e3b9a6','#fffdd100','#fffde9b0'),12,'#feeeb38c',2);
           P('M-42 -33L-15 -49L50 -42L31 -30 L-24 -23Z','#fffde1ac');
           P('M-26 -17L26 -33L40 4L31 33Z','#faffffa3');P('M-32 36L12 24L-2 -12Z','#9ec6be40');
           stroke('M-35 17L-34 -25L-3 -36M16 39L35 36L43 14','#fffff7bd',3)
         },rot,z,z)
       }
       cube(-54,61,-.43,.95);cube(18,-12,.14);cube(80,-85,.52);cube(-59,-76,-.2,.84);
       cube(-51,-144,-.35,1.1);cube(36,-153,.34,.94);
       for(let x of [-1,1])loc(0,0,()=>stroke('M141 -119L114 132','#fff9d2c0',4),0,x,1);
       stroke('M-152 -153C-162 -106 162 -106 152 -153','#ffffdfee',4);
       bloom(-113,-123,46);bloom(72,-177,39);bloom(41,162,18)
     }
     // Reflected source: a front light wipes across the label, a flag removes it.
     loc(front?-a*13:cx,-3,()=>{
       const width=front?109:soft?55:26;
       box(-width/2,-66,width,217,L(0,-66,0,143,'#ffffff00',front?'#fffffbd4':'#ffffff40',front?'#fffceaa7':'#fffef43f','#ffffed00'),6);
       glow(0,11,width*1.33,125,front?'#fffcdfcc':'#ffffdf52');
       if(!soft)box(-width/2,-72,5,180,L(0,-66,0,117,'#ffffff00','#fffefbd5','#fffde100'))
     },front?.29:side?.033:-.045)
   }

   function timepiece(){
     const dial=warm?'#e0ae6d':'#d3e1e3',metal=warm?brass:steel;
     loc(0,0,()=>{
       box(-103,-range,241,range*2,'#030b1082',22);
       for(let sign of [-1,1])loc(0,0,()=>{
         if(warm){
           const strap=box(-101,123,202,range,L(-102,0,102,0,'#241810','#865339','#b77642','#814828','#562519','#412419','#28140e'),15,'#24100a',3);
           clip(strap,()=>{
             for(let j=0;j<2500;j++)E(rand()*190-95,rand()*560+164,2+rand()*5,.8+rand(),j%2?'#23130e31':'#ffe8c312');
             for(let x of [-90,90]){
               box(x-4,127,8,range,'#2b100d54');
               for(let k=0;k<45;k++)box(x-1.7,175+k*15,3.4,10,L(x-2,0,x+2,0,'#a37447','#ffe2aa','#ad753a'),2)
             }
             for(let k=0;k<7;k++)E(0,356+k*68,8,10,'#281206','#c78550',2)
           })
         }else for(let j=0;j<16;j++){
           let y=122+j*48,m=109-Math.min(j*2,24);
           box(-m,y,2*m,49,steel(-m,2*m),7,'#121d21',2);
           box(-m+3,y+2,2*m-6,43,L(0,y,0,y+44,'#f1f1db91','#010c1515','#131b2977','#060f1db5'),7);
           for(let n=0;n<16;n++)box(-m+4,y+6+n*2.25,m*2-8,.55,'#d8faff47');
           box(-m*.47,y-18,m*.94,46,steel(-m*.71,m*1.14),6,'#1b2324',1.2);
           box(-m*.47+1,y-16,m*.94-2,42,L(0,y-18,0,y+28,'#fffff96e','#36404852','#020c197f'),7)
         }
         for(let n of [-1,1])loc(0,0,()=>{
           P('M84 108L128 105L125 209 L92 209Z',metal(81,48),'#162228',2);
           stroke('M94 162L99 202L123 204','#fff7d7aa',2);
         },0,n,1)
       },0,1,sign);
       glow(side?58:0,back?41:13,276,250,'#07090cdb');E(side?14:3,back?27:16,191,188,'#080b0dd5');
       box(178,-31,34,62,L(0,-31,0,31,'#1d160f',dial,'#352a1d',dial,'#20170d'),8);
       for(let i=0;i<13;i++)box(187,-28+i*4.6,22,1.7,'#040608a0');
       E(0,0,188,188,circleMetal(warm),'#080e11',2);
       for(let i=0;i<180;i++)loc(0,0,()=>box(-1.5,-187,2,11,'#0009168c'),i*T/180);
       E(0,0,178,178,circleMetal(warm),dial,1.3);
       E(0,0,170,170,warm?'#593218':'#1e3441','#06121b',2);
       E(0,0,163,163,circleMetal(warm),'#fffeda82',2);
       E(0,0,153,153,R(reflection*.5,-63,240,...(warm?['#7c4b34','#422621','#150e0c']:['#226682','#0b354a','#04111b'])),'#040f16',3);
       for(let k=0;k<540;k++)loc(0,0,()=>box(-.45,0,.9,148,k%2?'#e0f7f315':'#00121814'),k*T/540);
       E(0,0,143,143,null,dial,.8);E(0,0,111,111,null,dial,.46);
       for(let k=0;k<60;k++){
         loc(0,0,()=>{
           if(k%5===0){
             box(-5,-139,10,26,circleMetal(warm),1,'#0c0f11',1);
             box(-3,-135,6,18,'#fff6d0',1);
           }else box(-.9,-138,1.8,8,dial)
         },k*T/60)
       }
       text('A U R A',0,-69,17,'#ffedbf');text('A U T O M A T I C',0,-53,7.6,dial);
       text('12',0,-90,14,dial);
       box(70,-13,35,26,metal(65,51),3);box(73,-11,29,22,'#fef5de',2);text('17',87,6,16,'#191616');
       loc(0,64,()=>{
         E(0,0,33,33,circleMetal(warm));E(0,0,31,31,warm?'#392017':'#0c222f');
         for(let k=0;k<30;k++)loc(0,0,()=>box(-.5,-30,1,k%5?3:6,dial),k*T/30);
         stroke('M-9 8L16 -18','#f0ab57',2);E(0,0,3,3,dial)
       });
       for(let [q,length,width] of [[-1.001,87,7],[.82,125,4.8],[2.21,135,1.2]])loc(0,0,()=>{
         P('M-3 20L-'+width+' -'+(length-22)+'L0 -'+length+'L'+width+' -'+(length-22)+'L3 20Z',width<2?'#ff9a44':metal(-width,width*2),'#140d0ac9',1);
         if(width>2)box(-width*.45,-length+22,width*.9,length-37,'#fffbd5',2)
       },q);
       E(0,0,8,8,metal(-8,16));E(0,0,3,3,'#19191a');
       clip(E(0,0,150,150,null),()=>{
         const dest=warm?-1:1,q=glare?(front?28*a:-47*a*dest+(back?14:-14)):246*dest;
         loc(q,0,()=>{
           const x=soft?140:97;
           box(-x,-240,2*x,480,L(-x,0,x,0,'#fffeec00',soft?'#fff8e478':'#f5ffff9f',front?'#ffffffea':'#fffefabd',soft?'#fdf9f282':'#ffffff42','#ffffff00'));
           if(!soft){
             box(-x*.58,-208,x*.4,411,'#fffce674');
             box(2,-211,x*.59,420,'#fffeeb69')
           }
         },a*.17+.42);
         glow(0,-141,149,50,'#a6ebff37')
       });
       bloom(side?-137:138,-107,31)
     },(warm?.42:-.46)+a*.14,1-Math.abs(a)*.092,.974);
   }
   walls();surfaces();
   if(!clean){clutter();if(sharp)blur(2.5)}
   if(!front&&!watch){
     for(let i=0;i<84;i++){
       const x=rand()*1150-593,y=rand()*430-411,r=rand()**4*2.5+.38;
       E(x,y,r,r,'#fff6c858');if(i%8===0)glow(x,y,7,7,'#fff8bd57');
     }
   }
   // Keep the environment in focus when the player locks on the wrong plane.
   if(s.focus==='background'){
     display.save();display.resetTransform();display.drawImage(stage,0,0);display.restore();
   }
   if(tea)ceramics(); else if(watch)timepiece(); else glassware();
   if(!sharp && s.focus==='background'){
     blur(11);
     const edge=tea?325:watch?235:272;
     blend('destination-in',1,()=>box(-range,-range,range*2,range*2,
       R(0,0,edge+44,'#ffffffff',[edge/(edge+44),'#ffffffff'],'#ffffff00')));
     c.save();c.resetTransform();blend('destination-over',1,()=>c.drawImage(canvas,0,0));c.restore();
   }else if(!sharp && scale>.9)blur(1.26);
   if(drag){
     wash.width=w;wash.height=h;wash.getContext('2d').drawImage(stage,0,0);
     c.save();c.resetTransform();for(let k=1;k<=12;k++){c.globalAlpha=1/(1+k);c.drawImage(wash,k*scale*1.98,k*scale*.89)}c.restore()
   }
   const exp=ev*(ice?.66:.53)+(night&&!slow?-1.32:0)+(ice?.66:0);
   if(exp<0)A(1-Math.pow(2,exp),()=>box(-range,-range,range*2,range*2,'#010412'));
   else if(exp>0){
     wash.width=w;wash.height=h;wash.getContext('2d').drawImage(stage,0,0);
     c.save();c.resetTransform();blend('lighter',Math.min(1,Math.pow(2,exp)-1),()=>c.drawImage(wash,0,0));c.restore()
   }
   const radius=Math.max(w*.48,h*.51)/scale;
   box(-range,-range,range*2,range*2,R(0,0,radius*1.38,'#07101500',[.28,'#07101501'],[.65,'#07101538'],'#040916ad'));
   c.save();c.resetTransform();c.fillStyle=c.createPattern(emulsion(),'repeat');c.fillRect(0,0,w,h);c.restore();
   display.save();display.resetTransform();display.drawImage(stage,0,0);display.restore();
   hit={x:(cx+scale*(scene===1?-23*a:0))*W/w,y:(cy+scale*(scene===1?33:tea?12:0))*H/h,w:(tea?354:watch?354:283)*scale*W/w,h:(tea?275:watch?354:341)*scale*H/h,glare};
   last=key;return hit;
 }
 return {render,resize};
};
})();
