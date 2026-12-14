/* 观景 | Original 2D scene rig. Coordinates: 600-unit viewfinder, CSS-pixel hit map.
   No remote assets. The scenic plate and its out-of-focus version are memoized;
   subject, gestures, catchlights, eye closures and shutter are live. */
(() => {
  'use strict';
  const PI = Math.PI, sin = Math.sin, cos = Math.cos;
  const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x));
  const mix=(a,b,t)=>a+(b-a)*t;
  let c, w, seed;
  const R=()=>((seed=(1664525*seed+1013904223)>>>0)/4294967296);
  const pick=a=>a[Math.floor(R()*a.length)];
  const G=(g,a)=>{a.forEach((v,i)=>g.addColorStop(i/(a.length-1),v));return g};
  const L=(x,y,X,Y,...a)=>G(c.createLinearGradient(x,y,X,Y),a);
  const V=(a,b,...v)=>L(0,a,0,b,...v);
  const H=(a,b,...v)=>L(a,0,b,0,...v);
  const D=(x,y,r,...a)=>G(c.createRadialGradient(x,y,0,x,y,r),a);
  const pathCache=new Map();
  const B=(d)=>{if(d instanceof Path2D)return d;if(!pathCache.has(d)){if(pathCache.size>800)pathCache.clear();pathCache.set(d,new Path2D(d))}return pathCache.get(d)};
  const P=(d,a,s,k=1)=>{let p=B(d);if(a){c.fillStyle=a;c.fill(p)}if(s){c.strokeStyle=s;c.lineWidth=k;c.stroke(p)}return p};
  const S=(d,s,k=1)=>P(d,null,s,k);
  const box=(x,y,W,h,a)=>{c.fillStyle=a;c.fillRect(x,y,W,h)};
  function O(x,y,rx,ry,a,rot=0,s,l=1){c.beginPath();c.ellipse(x,y,rx,ry,rot,0,PI*2);if(a){c.fillStyle=a;c.fill()}if(s){c.strokeStyle=s;c.lineWidth=l;c.stroke()}}
  function seg(x,y,X,Y,a,b=1){c.beginPath();c.moveTo(x,y);c.lineTo(X,Y);c.strokeStyle=a;c.lineWidth=b;c.stroke()}
  function poly(a,f,s,k=1){c.beginPath();c.moveTo(a[0],a[1]);for(let j=2;j<a.length;j+=2)c.lineTo(a[j],a[j+1]);if(f){c.fillStyle=f;c.fill()}if(s){c.lineWidth=k;c.strokeStyle=s;c.stroke()}}
  function glow(x,y,r,col,str=1){c.save();c.globalAlpha*=str;box(x-r,y-r,2*r,2*r,D(x,y,r,col,col.slice(0,7)+'00'));c.restore()}
  function text(s,x,y,size,color,align='left'){c.font='bold '+size+'px Georgia, "Songti SC", serif';c.fillStyle=color;c.textAlign=align;c.fillText(s,x,y)}
  function curve(x,y,q,z,X,Y,col,l=1){c.beginPath();c.moveTo(x,y);c.quadraticCurveTo(q,z,X,Y);c.lineWidth=l;c.strokeStyle=col;c.stroke()}
  function patch(x,y,rx,ry,color,rot=0){c.save();c.translate(x,y);c.rotate(rot);c.scale(rx,ry);glow(0,0,1,color);c.restore()}
  function lake(horizon,sky,sun,night){
    box(0,0,w,600,V(0,horizon,...sky));
    const x=w*sun, y=horizon-103;
    for(let j=0;j<45;j++){
      let pos=R()*w, base=20+R()*(horizon-65),r=(.2+R())*103;
      for(let i=0;i<8;i++)O(pos+(R()-.5)*r,base+R()*10,r*R(),R()*5.5,night?'#72759409':'#ffe5c225',-.025);
    }
    if(!night){
      glow(x,y,307,'#ffb570');glow(x,y,183,'#ffdc8d');glow(x,y,90,'#fffaad');
      O(x,y,34,34,'#fffde1');
      for(let j=0;j<21;j++)O(x+(R()-.5)*310,y+R()*70-24,R()*100,.4+R(), '#fff4bd72',-.02)
    }
    for(let j=0;j<3;j++){
      let points=[-20,horizon+15];
      for(let i=-20;i<w+29;i+=7){
        let v=i/67+j*2.47;
        points.push(i,horizon-22-(2-j)*29+sin(v)*16+cos(v*.44)*23+sin(v*2.7)*4+R()*5)
      }
      points.push(w+30,horizon+20);
      poly(points,night?['#363754','#282e50','#17263d'][j]:['#c683798f','#906578b5','#654e68be'][j])
    }
    // Soft silhouettes of a distant skyline, antennas, mixed window lights.
    for(let j=0;j<2;j++){
      let x=-20;
      while(x<w){
        let bw=5+R()*(night?43:23),h=(night?40:5)+R()*(night?164:63),y=horizon-h;
        box(x,y,bw,h+6,j?(night?'#0b1f36':'#3b4755'):(night?'#293e5b':'#615169'));
        if(R()<.3)box(x+bw*.35,y-7,3,10,night?'#16283d':'#4a4d5b');
        for(let r=y+4;r<horizon;r+=7)for(let p=x+1;p<x+bw-2;p+=5)if(R()<(night?.37:.094))box(p,r,3,2, pick(['#ffd27ac1','#ff9e669c','#fff1cb9c','#a4d7ef93']));
        x+=bw+R()*6;
      }
    }
    box(0,horizon,w,600-horizon,V(horizon,600,...(night?['#102c45','#244a63','#201331']:['#977481','#ebb58e','#587585','#253345'])));
    for(let i=0; i<Math.round(w*2.4);i++){
      let x1=R()*w,y1=horizon+R()*(600-horizon);
      O(x1,y1,1+R()*24,.2+R()*1.15,Math.abs(x-x1)<(y1-horizon)*.38+R()*18&&!night?'#ffebafbd':pick(night?['#72eaff42','#ff89c24d','#01172d99']:['#ffdd9c59','#ff937359','#28344536']))
    }
    if(!night){for(let k=0;k<6;k++){
      const a=x-55-R()*Math.min(200,w*.35), b=y+32-R()*78;
      curve(a-9,b-4,a-3,b-4,a,b+1,'#795363',1.4);curve(a,b+1,a+2,b-2,a+8,b-2,'#795363',1.4)
    }}
  }
  function leaves(x,y,len,dir,depth,palette,branch,flower=false) {
    let X=x+cos(dir)*len, Y=y+sin(dir)*len;
    curve(x,y,x+len*cos(dir+.25)*.62,y+len*sin(dir+.25)*.62,X,Y,branch,Math.max(1,len*.081));
    if(depth) {
      leaves(X,Y,len*(.62+R()*.22),dir-.34-R()*.26,depth-1,palette,branch,flower);
      leaves(X,Y,len*(.63+R()*.21),dir+.18+R()*.59,depth-1,palette,branch,flower);
      if(R()>.65)leaves(X,Y,len*.63,dir-.1+R()*.25,depth-1,palette,branch,flower);
    } else for(let i=0;i<13;i++) {
      let X1=X+R()*54-25,Y1=Y+R()*51-22,a=R()*PI;
      O(X1,Y1,3+R()*13,2+R()*4,pick(palette),a);
      if(flower&&i%3===0) {
         for(let p=0;p<5;p++)O(X1+4*cos(p*1.257),Y1+4*sin(p*1.257),4+R()*2,3,pick(['#ffe4d6','#ffedcd','#fdbdbd']),p*1.257);
         O(X1,Y1,1.8,1.8,'#e89363')
      }
    }
  }
  function rail(y,color){
    box(0,y+4,w,8,color);box(0,y,w,4,'#ffe2ad96');
    for(let i=-10;i<w+25;i+=45)box(i,y+9,4,600-y,color);
    box(0,y+51,w,3,color);
  }
  function mullion(x,s,side=false){
    box(x-s*.5,0,s,600,H(x-s*.5,x+s*.5,side?'#bc9568':'#b9875e','#544040','#29303b','#20272d'));
    box(x-s*.48,0,1.2,600,'#fff0c389')
  }
  function windowScene(){
    box(0,0,w,600,V(0,490,'#538a9f','#b7d5da','#ffdaa1','#c38855'));
    glow(w*.2,180,300,'#fff3c6');
    for(let j=0;j<32;j++){const x=R()*w*.72,y=R()*267;O(x,y,15+R()*100,1+R()*10,'#fff8df66',-.09)}
    for(let j=0;j<2;j++){
      for(let i=-20;i<w*.75;i+=23) {
        let h=25+R()*116,x=i,y=331+69*j-h;
        box(x,y,35,h+130,j?'#748377':'#72889773');box(i,y,35,3,'#ffd6989e');
        for(let m=0;m<5;m++)for(let n=0;n<4;n++) box(x+3+n*6,y+4+m*9,3,5,'#fceed078');
      }
    }
    const shades=['#214744','#345744','#56683d','#849342','#c3c46f','#eff2ac'];
    for(let i=0;i<610;i++){let x=R()*w*.7,y=370-80*sin(x/173)+R()*170;O(x,y,3+R()*27,7+R()*16,pick(shades),.64)}
    leaves(-10,11,114,.33,4,['#354a40','#638359','#7f9b45','#9aaf46','#b6bb64'],'#384f45');
    for(let j=0;j<2;j++)curve(0,188+j*11,w*.23,238+j*12,w*.7,115+j*11,'#3c5b6177',1.4);
    box(w*.595,0,w*.44,600,L(w*.6,0,w,430,'#8b7359','#42383a','#303637','#13252d'));
    for(let i=0;i<13;i++) box(w*.62+i*w*.034,0,3,600,'#241f223d');
    for(let j=0;j<2;j++) {
      let y=165+j*162;
      for(let i=0;i<19;i++) {
        let x=w*(.65+R()*.33), h=30+R()*78;
        box(x,y-h,9+R()*14,h,pick(['#442d2a','#614938','#795840','#36453f','#755641']));
        box(x,y-h+6,9+R()*6,2,'#bc966390');
      }
      box(w*.605,y,w*.4,11,'#332e2b');box(w*.605,y,w*.4,4,'#956e43')
    }
    box(0,37,w*.61,14,'#42393a');box(0,50,w*.61,3,'#ffe2a8');
    box(0,358,w*.61,10,'#604638');box(0,367,w*.61,2,'#ffe2a8');
    mullion(w*.5,20,true);mullion(w*.112,12,true);mullion(w*.604,27,true);
    for(let i=0;i<57;i++){
      let x=w*.63*R(), y=R()*565;
      seg(x,y,x-5,y+R()*70,'#fffee952',.6+R());
    }
    box(0,468,w,132,V(468,600,'#bc8852','#e1b373','#92633f','#624742','#382a2b'));
    box(0,495,w,14,'#68463a');box(0,492,w,3,'#f0c37a');
    const ax=w*.212;
    for(let j=0;j<4;j++){
      let x=ax-75+R()*19,y=479-j*13;
      box(x,y,143-j*7,11,'#624738');box(x+3,y+1,134-j*7,8,j%2?'#f5be80':'#ca9f74');box(x-1,y-1,141-j*7,1.4,'#f3deae')
    }
    for(let i=0;i<14;i++){
      const x=ax+R()*135-70,y=300+R()*101;
      curve(ax,447,x+R()*65-26,365,x,y,'#544932',1.7);O(x,y,17,4,pick(shades),R()*2.9);
      if(i%3===0){for(let j=0;j<8;j++)O(x+cos(j*.785)*7,y+sin(j*.785)*7,9,4,'#fff2c8',j*.785);O(x,y,4,4,'#edab33')}
    }
    c.save();c.translate(ax,445);P('M-13 -55 Q-8 -40 -21 -28 Q-31 -14 -16 0 H16 Q31 -14 21 -28 Q8 -40 13 -55 Z',H(-24,24,'#3d6668','#deebc1','#84a38b','#263f44'));S('M-15 -31 Q-25 -24 -19 -12','#fff2c6',2);c.restore();
    c.save();c.globalCompositeOperation='screen';
    glow(w*.11,232,315,'#fabb65',.7);
    poly([-10,66,w*.69,502,w,555,0,282],'#ffd88522');
    poly([0,270,w*.84,548,w*.9,571,0,419],'#ffd88526');
    c.restore();
  }

  function city(scene){
    const night=scene===5, cafe=scene===3;
    const van=w*(cafe?.68:.65), vy=322;
    box(0,0,w,600,V(0,600,...(night?['#181127','#305882','#487f8d','#125171','#130f24']:['#4c8dab','#91cccb','#ffe1ac','#74777d','#2e424f'])));
    for(let i=0;i<45;i++){
      let x=w*R(),y=85+R()*147,wd=R()*41+12;
      box(x,y,wd,275,night?pick(['#253156','#202539','#153453']):pick(['#bcd1cb','#e6caa6','#90adb0']));
      for(let z=y+8;z<325;z+=8)for(let l=x+3;l<x+wd-4;l+=7)if(R()<.66)box(l,z,3,4,night?pick(['#ffc485ba','#86deffba','#cf799d']):'#53657399')
    }
    box(0,vy,w,600-vy,V(vy,600,...(night?['#5e6484','#243654','#211836']:['#bfd1ba','#76797a','#38404c'])));
    for(let side of [-1,1])for(let j=7;j>0;j--){
      let f=1-j*.102,ed=van+side*(side===1?w-van:van)*f,ww=side*w*.2*f;
      let top=212-f*340+R()*50, bot=vy+f*f*71, bx=ed+ww;
      poly([ed,top,bx,top-f*166,bx,bot+76*f,ed,bot],pick(night?['#182a40','#271f37','#0c1d33']:['#5a5b59','#635250','#306064','#86715e']));
      for(let i=0;i<6;i++){
        let y=bot-(49*i+20)*f; if(y<top+20)break;
        poly([ed,y,bx,y+(y-vy)*.39,bx,y+(y-vy)*.39-43*f,ed,y-27*f],pick(night?['#ef476c','#125682','#103944','#ff8f76','#298681']:['#c19d6f','#ecd5a4','#233e48','#45717a']));
        seg(ed,y,bx,y+(y-vy)*.39,night?'#66eaff':'#222e36',2*f);
      }
      for(let i=0;i<5;i++) {
        const x=ed+ww*i/5;box(x,top+3,2+f,bot-top,night?'#141829':'#383f42');
      }
      if(j<6){
        c.save();c.translate(ed,bot-286*f);c.scale(f,f);let color=pick(night?['#ff618d','#53f8fa','#eb947d']:['#ebe6ca','#f7a653','#dfa976']);
        box(-22,0,44,127,'#152731');if(night){glow(0,72,110,color,.27);box(-23,0,3,127,color)}
        const sign=pick(['街 角','食 堂','照 相','拉 面','花 市','音 乐']).split(' ');
        text(sign[0],0,49,28,color,'center');text(sign[1],0,88,28,color,'center');c.restore()
      }
    }
    // Ground planes, converging lines and asphalt reflections.
    for(let x=-250;x<w+250;x+=97)seg(van,vy,x,600,'#26293659',1.3);
    for(let j=0;j<130;j++){
      const x=w*R(),y=vy+R()*(600-vy),t=(y-vy)*.01, col=pick(night?['#82fcff','#fa5cb9','#ff9265','#9ecbff']:['#fff4a9','#ffad78','#9bbec0']);
      c.save();c.globalAlpha=.08+R()*.24;for(let i=0;i<6;i++)O(x+R()*9,y+R()*48,1+R()*8*t,t*R(),col);c.restore()
    }
    if(!cafe&&!night)for(let j=-6;j<=7;j++){
      const x=van+j*66;
      let u=van+(x-van)*.64,v=van+(x-van)*1.95;
      poly([u,406,u+29,406,v+88,565,v,565],'#f4debaac')
    }
    for(let j=0;j<8;j++){
      const y=R()*80-15;curve(-40,y-68,w*.5,y+193,w+40,y-49,'#132735c0',.9+R()*1.3)
    }
    for(let j=0;j<17;j++){
      let x=van+(R()-.5)*w*.5,y=315+R()*18, s=3+R()*11;
      O(x,y,s*.56,s*.7,'#242d38'); O(x,y+s*2,s,s*1.55,'#203843');
      seg(x,y+s*3,x-s*.55,y+s*5,'#2b3036',s*.52);seg(x,y+s*3,x+s*.55,y+s*5,'#2b3036',s*.52)
    }
    // Side-front of an old tram, looking past the moving subject.
    if(!cafe&&!night){
      c.save();c.translate(w*.77,330);let s=Math.min(1.18,w/633);c.scale(s,s);
      poly([-65,-157,21,-122,21,42,-65,70],'#476e68');
      for(let i=0;i<4;i++) box(-58+i*20,-118,13,70,'#a2d5da');
      box(-55,-145,161,184,'#313d40');box(-51,-136,155,171,'#e7c792');
      box(-51,-39,155,64,'#05726d');box(-39,-110,133,72,'#243e46');
      for(let x of [-36,29])box(x,-107,60,65,L(-36,-110,69,-53,'#acc8b2','#9eb6aa','#486269'));
      box(-12,-138,71,20,'#213a3a');text('  08   西湖',25,-124,11,'#ffd38b','center');box(-49,-9,153,4,'#ffcb6c');
      for(let x of [-26,80]){O(x,5,7,7,'#fff7bd');glow(x,5,25,'#ffde89',.72)}
      seg(-17,-146,52,-186,'#213b41',3);seg(52,-186,7,-232,'#213b41',3);c.restore();
    }
    if(cafe){
      const aw=.53*w, ah=Math.min(143,aw*.42);
      box(-2,0,aw+3,515,'#215049');box(0,11,aw,104,'#1c413e');
      for(let i of [21,103])box(0,i,aw,1,'#deb778');
      text('FLEUR',aw*.46,77,Math.min(53,aw*.22),'#f4cb8a','center');
      box(0,172,aw-19,267,V(172,423,'#233233','#946047','#e6a858'));
      for(let i=0;i<4;i++) {
        box(i*aw*.232,224,aw*.013,213,'#173a33');
        let x=(i+.5)*aw*.232,b=274+R()*42;
        seg(x,200,x,b,'#423930',2);O(x,b,11,13,'#ffe7a2');glow(x,b,46,'#ffc672',.75)
      }
      for(let i=0;i<13;i++){
        let a=aw*i/13, b=aw*(i+1)/13, col=i%2?'#d05738':'#fff0c8';
        poly([a,115,b+.5,115,b*1.05+.5,119+ah,a*1.05,119+ah],col);
        O((a+b)*.525,118+ah,(b-a)*.54,10,col)
      }
      for(let j=0;j<30;j++){
        let x=R()*aw,y=438+R()*50;
        box(x-13,y,25,36,pick(['#bc663c','#723d28','#876048']));
        for(let k=0;k<8;k++){
          let X=x+R()*53-25,Y=y-5-R()*78;seg(x,y,X,Y,'#455a39',2);O(X,Y,12,6,pick(['#426333','#557845','#96a65d']),R()*3);
          if(R()<.6)O(X,Y-5,6+R()*6,5+R()*7,pick(['#fbb949','#e87263','#f9d1a6','#cc4435','#fdecce']))
        }
      }
    }
    if(night) {
      c.save();c.translate(.79*w,54);
      let r=Math.min(1.15,w/533);c.scale(r,r);
      box(-31,0,62,217,'#192035');c.shadowBlur=15;c.shadowColor='#ff478c';
      for(let i=-1;i<=1;i+=2)seg(31*i,0,31*i,217,'#ff99af',4);
      ['留','声','机'].forEach((s,i)=>text(s,0,56+i*65,39,'#ffb1c4','center'));c.restore();
      glow(.79*w,171,212,'#ff4596',.36);
      for(let i=0;i<215;i++){
        let x=R()*w,y=R()*600;
        seg(x,y,x-3*R(),y+R()*18,'#96daff65',.6+R()*.59)
      }
      for(let j=0;j<15;j++) {let x=R()*w,y=211+R()*150, col=pick(['#ffb778','#68fbff','#f37abd']);O(x,y,4,4,col);glow(x,y,25,col,.8)}
    }
    mullion(w*.5,15);
    box(w*.5-24,70,48,7,'#28323a');
    box(w*.5-10,105,20,3,'#a59778');
    if(!night)glow(van,239,260,'#ffe69f',.46);
  }
  function plate(scene){
    seed=2324+scene*1400;
    if(scene===0)windowScene();
    else if(scene===2||scene===3||scene===5)city(scene);
    else {
      lake(357,scene===1?['#445f89','#cf7995','#ffb768','#e38551']:['#346c80','#cc9d9b','#ffda9a','#fce6b6'],.71,false);
      if(scene===1) {
        leaves(-17,12,106,.12,4,['#132d38','#243e34','#394932','#697036'],'#322e2f');
        rail(451,'#24313a');mullion(w*.5,16);seg(w*.5,48,w*.5-68,48,'#533c40',6);
        for(let i=0;i<3;i++)curve(-10,-20+i*11,w*.3,130+i*10,w*.5,48+i*12,'#3b303e',2);
        c.save();c.globalCompositeOperation='screen';glow(w*.71,250,280,'#ff7954',.55);c.restore();
      } else {
        for(let j of [w*.2,w*.8]){
          box(j-5,160,8,241,'#3e414a');
          for(let side of [-1,1])for(let i=1;i<16;i++)seg(j,167+i*6,j+side*i*w*.028,348,'#71505599',1.3);
        }
        box(0,348,w,11,'#3f4047');
        rail(444,'#372e34');
        for(let i of [0,1])leaves(i*w,0,97,i?PI-.13:.13,4,['#603643','#984452','#ffbe91','#f98786','#ffd6bc'],'#553641',true);
      }
    }
    // Defocused pin lights and a gentle halation layer.
    c.save();c.globalCompositeOperation='screen';
    for(let i=0;i<53;i++){
      const x=R()*w,y=199+R()*292,r=2+R()**3*17;
      c.globalAlpha=.05+R()*.37;
      let col=pick(scene===5?['#529dff','#ff4583','#89f7ff']:['#ffd384','#fda96a','#fff2c6']);
      O(x,y,r,r,col,0,'#fffdeb',.9);glow(x,y,r*2.8,col,.38)
    }
    c.restore()
  }

  function eye(x,y,k,open,look,lookY,boy,night){
    const irisX=look, irisY=lookY;
    c.save();c.translate(x,y);c.scale(k,boy?.82:1);
    patch(0,1,37,23,'#b6524c66');patch(0,-9,31,12,'#7d333469');
    const lash=boy?'#271f2a':'#3b1a26';
    S('M-20 -5 Q-3 -18 17 -9','#983c378e',1.1);
    S('M-16 11 Q-2 14 10 11','#ad473c67',.8);
    c.save();c.translate(0,(1-open)*3);c.scale(1,Math.max(.025,open));
    let mask=P('M-19 1 Q-6 -17 18 -5 Q14 9 -2 8 Q-15 8 -19 1Z',V(-8,8,'#865459','#e6c8b3','#fff9ee'));
    c.save();c.clip(mask);c.translate(irisX,irisY);
    O(0,-1,10.5,11.4,V(-9,10,...(night?['#121832','#215274','#2ed5d4']:['#130e19','#633334','#ffb755'])),0,'#261621',1.6);
    for(let i=0;i<13;i++){let v=i*.2+.35;seg(cos(v)*6,sin(v)*6-1,cos(v)*9,sin(v)*9-1,'#f1b66d90',.8)}
    O(0,-2.1,5.8,6.8,'#161426');O(-3,-4,3.2,3.2,'#fff9db');O(-6,-1.2,1.3,1.4,'#fffefa');O(4.5,3.4,1.7,1.7,night?'#c1faff':'#fff1b2');
    c.restore();S('M-17 4 Q-8 12 10 6','#853d41',.9);
    c.restore();
    const upper=-16*open+6*(1-open), tip=-5*open;
    P('M-20 2 Q-6 '+upper+' 17 '+tip+' L24 '+(tip-3)+' Q20 '+(tip+3)+' 15 '+(tip+4)+' Q0 '+(upper+1.2)+' -20 2Z',lash);
    for(let j=0;j<(boy?1:4);j++)curve(14-j*3,tip-1-j*.35,17-j*3,tip-2.5,18-j*3,tip-4-j*.7,lash,.95);
    P(boy?'M-21 -25 Q-8 -31 4 -30 Q18 -29 26 -23 Q13 -26 2 -23 Q-17 -20 -21 -25Z':'M-21 -23 Q-2 -33 13 -28 L24 -22 Q11 -28 -3 -24 Q-20 -18 -21 -23Z',boy?'#312331':'#5a2930');
    c.restore()
  }
  const face='M-78 -62 Q-88 -28 -78 -7 Q-89 20 -77 40 Q-64 63 -43 79 Q-26 94 -16 93 Q-3 92 32 71 Q50 61 63 33 Q82 14 72 -43 Q54 -116 -13 -112 Q-61 -110 -78 -62Z';
  function head(scene,open,look,lookY,smile,t,boy,tilt){
    const night=scene===5;
    const rim=night?'#ff8dce':'#ffcb80',edge=night?'#84faff':'#ffe6ae',ink=night?'#111329':'#2e1c28';
    const hair=L(-100,-110,97,107,...(night?['#7fe9ea','#25364f','#121a3b','#241531','#581c47']:boy?['#cc916c','#54444b','#302732','#191f32','#213540']:['#ffbd79','#70363a','#3a2130','#221d2a','#4b2532']));
    let wind=4*sin(t*1.68)+3*sin(t*.89+1);
    c.save();c.translate(0,4);c.rotate(tilt);c.translate(0,-4);
    if(!boy) {
      // The back mass and loose silhouettes of fine hair.
      P('M-106 13 C-130 -110 -72 -162 3 -151 Q97 -152 108 -47 C120 52 132 84 207 90 C168 114 129 82 120 54 Q162 154 228 146 Q179 163 141 138 Q189 189 147 247 L-92 209 Q-119 117 -91 48 Q-119 91 -154 77 Q-95 57 -106 13Z',hair,rim,1.25);
      for(let i=0;i<10;i++) {
        let a=78+sin(i)*19;
        S('M'+a+' -77 C124 '+(-11+i*3)+' '+(90+i*6)+' '+(138-i*7)+' '+(175+i*8)+' '+(107-i*4+wind*2),i%3===0?rim+'bb':'#5928359a',i%3===1?2.8:.8)
      }
    }
    // Neck.
    P('M-43 42 Q-34 109 -63 138 Q-57 164 17 183 Q90 161 95 122 Q51 113 54 21Z',L(-43,66,64,155,'#ac463d','#bb594a','#f6b17f','#e38362','#7c3134'));
    P('M-37 63 L47 45 Q31 99 -41 114Z','#82363b7c');
    if(!boy){
      S('M-41 127 Q-26 154 0 170 Q39 133 72 122','#9c5338',2);
      S('M-41 126 Q-26 153 0 169 Q39 132 72 121','#ffdd9a',1);
    }
    const skull=boy?'M-75 -65 Q-90 -34 -81 -11 L-75 39 L-45 80 Q-35 91 -17 94 L15 84 L52 61 Q61 52 67 22 L76 -50 Q42 -121 -11 -115 Q-67 -109 -75 -65Z':face;
    let skin=night?['#eaffe6','#fba293','#dd6b7d','#703156']:boy?['#ffe9b3','#dfa274','#b66b59','#793a39']:['#ffefc8','#ffcfaa','#ed9675','#a64e4d'];
    c.save();
    c.clip(P(skull,L(-81,0,82,18,...skin),'#6f3034',1.2));
    // Sculpt light over cheek, jaw and brow.
    patch(-42,0,117,132,night?'#b6e5f267':'#ffeedf9c');
    patch(46,-14,76,115,'#9a273951');
    P('M-89 -13 Q-33 -34 -13 -91 Q8 -34 71 18 L95 -100 L-80 -132 Z','#9b3e3650');
    P('M-85 36 Q-73 65 -30 80 Q-14 94 25 64 Q58 45 77 -18 L88 46 L-12 123 L-73 73Z','#98273737');
    for(let x of [-62,32])patch(x,24,37,24,boy?'#db665b5c':'#ee4a536a',-.12);
    P('M-21 -11 Q-24 8 -33 22 Q-38 27 -22 30 L-16 28 Q-23 23 -21 -11Z',L(-33,23,-17,25,'#c26659','#f6ac82a8','#fbad7500'));
    S('M-34 24 Q-34 27 -26 29 M-22 29 Q-19 27 -16 28','#ac4b48',1.2);
    S('M-25 14 L-28 21',night?'#aff9ee':'#fff2c5',1.8);
    patch(-23,21,8,6,'#fffdeaa6');patch(-14,70,21,8,'#ffedc67d');
    seg(-75,17,-63,16,'#fff6d377',1.7);
    if(!boy){for(let i=0;i<13;i++)O(i%2?-67+(i*8)%26:12+(i*8)%26,18+sin(i*25)*5,.55+i%3*.17,.62,'#ac463b70')}
    eye(-52,0,.79,open,look,lookY,boy,night);eye(16,-1,1.07,open,look,lookY,boy,night);
    const y=47-smile*5;
    patch(-16,59,20,5,'#a33d426b');
    P('M-37 '+(y+2)+' Q-28 46 -22 44 L-17 45 Q-12 42 -4 45 L6 '+y+' Q-15 57 -37 '+(y+2)+'Z',boy?'#ad5650':'#ae3c49');
    P('M-37 '+(y+2)+' Q-20 55 6 '+y+' Q-16 68 -37 '+(y+2)+'Z',boy?'#bb675e':V(47,59,'#d2494b','#ff9c8a'));
    if(smile>.3){P('M-33 '+(y+4)+' Q-18 49 3 '+(y+2)+' Q-15 '+(49+smile*6)+' -33 '+(y+4)+'Z','#fff1d2')}
    curve(-37,y+2,-19,53,6,y,'#692735',1.25);
    if(!boy)S('M-20 54 L-12 53','#ffe4bd',1.4);
    c.restore();
    S('M-78 -50 Q-84 -32 -78 -7 Q-86 16 -80 34 Q-70 56 -50 74',edge,1.75);
    P('M57 1 Q67 -13 78 -6 Q94 2 72 33 Q63 45 55 38Z',L(60,5,82,19,'#bf5b49','#ee9272','#fdb88b'),'#672137',1.1);
    S('M66 24 Q59 8 72 2 Q83 4 71 19 Q76 12 67 13','#a33c3d',2.2);
    if(boy){
      P('M-78 -22 Q-101 -52 -83 -101 L-103 -88 Q-88 -129 -51 -132 L-69 -143 Q-26 -161 -5 -145 Q12 -165 56 -143 L42 -142 Q102 -136 98 -62 L111 -75 Q99 -26 74 1 L60 18 L54 -16 Q29 -30 28 -79 Q13 -47 -14 -45 L-2 -67 Q-43 -30 -59 -33 L-49 -60 Q-73 -46 -78 -22Z',hair,rim,1.5);
      S('M-88 -81 Q-85 -124 -21 -132 Q-51 -109 -58 -88 M-47 -55 Q-14 -80 5 -121 M53 -127 Q77 -96 73 -36','#d7aa8659',3.5);
      for(let x of [-51,15]){O(x,1,x<0?23:29,21,'#cae4e61c',-.07,'#352c35',2.9);seg(x-12,-8,x-6,-12,'#ffeba2',1.5)}
      S('M-28 -3 Q-22 -7 -13 -3 M43 -6 L68 -9','#312832',2.6)
    }else{
      P('M-91 81 Q-118 46 -112 -13 Q-113 -151 -6 -154 C89 -155 111 -78 108 -16 Q101 13 142 50 Q91 24 85 -10 Q89 28 101 64 Q72 39 75 -17 Q57 -36 49 -70 Q45 -42 59 1 Q15 -40 5 -88 Q6 -63 28 -34 Q-10 -55 -14 -98 Q-26 -47 -71 -32 Q-58 -44 -56 -57 Q-88 -6 -88 10 Q-94 48 -79 80 Q-92 63 -95 50Z',hair,ink,1.3);
      P('M-109 -17 C-105 -127 -33 -167 24 -151 Q-73 -146 -109 -17Z',edge);
      P('M-95 -69 Q-58 -147 -9 -125 L-36 -116 L-27 -118 Q-75 -103 -95 -69Z','#ffc88344');
      P('M-7 -128 Q47 -149 78 -91 L61 -102 Q75 -90 76 -79 Q49 -107 -7 -128Z',rim+'38');
      P('M-21 -125 Q-38 -67 -68 -51 Q-35 -83 -21 -125Z','#ffce8f44');
      S('M-105 23 C-132 -36 -99 -120 -41 -140 M-95 -11 Q-81 -78 -40 -117 M-65 -45 Q-28 -65 -16 -114 M-49 -39 Q-11 -71 -16 -101 M-16 -100 Q-10 -39 31 -29',rim+'b0',.92);
      S('M-105 -36 Q-76 -136 -15 -132 M7 -141 Q56 -145 85 -73 M26 -107 Q35 -57 53 -40 M-24 -111 Q-39 -79 -57 -65 M66 -103 Q79 -65 74 -12','#ffa36c55',1.7);
      S('M-11 -119 Q-27 -61 -66 -44 M-85 -14 Q-93 41 -75 72 M8 -103 Q17 -53 46 -28 M49 -77 Q41 -26 65 9 M77 -54 Q77 25 125 50',ink,1.1);
      S('M-93 -47 Q-112 27 -119 '+(51+wind)+' Q-124 76 -146 '+(82+wind*2),ink,1.15);
      S('M-87 -46 Q-107 23 -99 '+(80+wind)+' Q-98 118 -129 '+(120+wind),rim,1);
      S('M70 -101 Q101 -70 103 -26 Q106 17 146 39 M16 -144 Q61 -150 88 -99',night?rim:'#e69765',1.4);
      // Polished gold and jade drop.
      c.save();c.translate(66,36);c.rotate(.09*sin(t*1.55));
      O(0,0,4,4,'#fff5be',0,'#a97543',1);
      seg(0,3,0,27,'#fee6b5',1.8);
      P('M0 18 Q-17 37 0 42 Q17 37 0 18Z',L(-7,18,5,42,'#f5fbcd','#61b7b1','#163845'),'#ffdfa0',1.6);
      O(-2,31,1.8,4,'#d9f0e5',.29);c.restore()
    }
    c.restore()
  }

  function body(scene,boy,stride,t){
    let night=scene===5;
    const trim=night?'#7edcfa':boy?'#f4b27f':'#f9dda8',coat=boy?['#dc966b','#8b503e','#4c2c2b']:night?['#59648a','#312f53','#11142b']:['#659595','#26535c','#112c3c'];
    let lightcoat=L(-162,166,127,256,...coat),darkcoat=L(-35,200,149,346,coat[1],coat[2],'#081926'),rim=night?'#ff98cf':'#daa273';
    if(scene===2) {
      // Contact shadows follow the feet so the stride reads against the stripes.
      patch(0,1002,346,21,'#09162494');
      for(let i of [1,-1]){
        const step=56+460*sin(.255*stride);
        patch(i*step-34,1002,119,15,'#0a1627be');
        c.save();c.translate(i*56,543);c.rotate(-i*.255*stride);
        P('M-69 -19 L58 -44 L45 419 L-28 419 L-56 228Z',H(-60,58,'#567483','#284156','#192d3d'));
        P('M-54 227 Q-37 227 25 201 L-56 257Z M-16 390 L37 369 L24 398Z','#061d2f82');
        c.scale(-1,1);P('M-42 401 L27 404 Q64 437 107 444 L120 460 L-42 460Z','#3e292c',rim,2);S('M-40 454 L112 454 M56 430 L47 437 M72 435 L63 442',trim,3);c.restore()
      }
    }
    if(scene!==2){
      P('M-127 524 L139 535 L156 1312 L12 1312 L0 710 L-12 1312 L-134 1312Z',H(-124,118,'#47505e','#252d3d','#1d2232'))
    }
    P('M-75 115 Q-183 127 -196 219 L-183 484 L-138 499 L-122 400 L-155 613 Q-22 645 165 605 L147 455 L190 524 L226 487 Q196 250 177 180 Q158 132 66 111 Q25 144 -75 115 Z',lightcoat,trim,2.3);
    P('M-108 115 L-67 102 Q0 147 75 97 Q144 154 102 211 L24 405 L-51 312Z',L(-98,153,55,326,'#fff4cf','#f4cd9f','#ba907f','#835d57'));
    P('M-42 98 Q-15 114 54 97 L91 116 Q42 184 -8 218 Q-37 187 -65 106Z',V(98,204,'#c36e53','#f0b280','#e69373'));
    P('M-185 193 Q-136 203 -149 347 L-187 430 L-157 370 L-133 254 L-98 210 L-137 263 L-113 294 L-106 424 L-131 591 L-73 612 L-45 291 L-81 149Z',darkcoat);
    P('M100 116 Q173 139 178 193 L215 430 L179 375 L154 231 L156 317 L137 356 L177 612 L-6 625 L-5 321Z',darkcoat);
    P('M-73 106 L-131 139 L-118 171 L-141 179 L-35 331Z',L(-143,157,-41,251,coat[0],coat[1],coat[2]),trim+'6a',1.8);
    P('M64 99 Q96 108 116 152 L94 177 L126 189 L-19 354 Q-7 235 64 99Z',L(35,109,79,229,coat[0],coat[1],coat[2]),trim+'76',1.8);
    S('M-181 172 Q-144 165 -148 241 M-185 392 L-162 353 M-190 203 L-187 283 M-122 152 L-105 159 M123 137 Q146 140 160 179',trim+'aa',2.3);
    S('M-114 185 L-54 274 M34 209 L86 160 M-9 359 L-42 592 M77 377 L127 358 M74 383 L127 364',trim+'60',1.4);
    for(let i=0;i<3;i++)O(3-i*9,359+i*96,7,7,L(-4,356,9,366,'#efa761','#87674a','#e5bf8e'),0,'#161f2d',2);
    if(!boy) {
      const silk=night?['#ffb5d2','#c1447e','#682044','#371c39']:scene===3?['#fff4ba','#f2b24e','#be5524','#6b2e29']:['#ffc883','#db533b','#902436','#401f32'];
      if(scene===2||scene===1||night) {
        const n=sin(t*1.75)*24;
        P('M65 124 C163 154 153 52 284 105 Q344 '+(132+n)+' 424 '+(54+n)+' L402 '+(106+n)+' Q333 171 267 156 Q211 128 193 167 Q137 225 53 179 Z',V(63,189,...silk),rim,1);
        S('M65 152 C159 171 174 84 271 122 Q357 '+(150+n)+' 415 '+(78+n),silk[0]+'a8',3);
      }
      P('M-47 98 Q-70 105 -81 119 Q-102 119 -106 148 Q-109 185 -56 202 L-34 212 Q-8 226 52 185 Q102 169 107 146 Q115 122 95 117 L64 98 Q71 126 11 126 Q-37 124 -47 98Z',L(-92,105,39,218,...silk),rim,1.1);
      P('M-86 118 Q-80 167 -9 166 Q-67 178 -98 145 L-102 158 Q-81 193 -33 193 Q22 192 78 137 Q-35 203 -86 118Z',silk[2]+'c6');
      S('M-100 134 Q-78 184 -1 172 M-77 112 Q-42 155 37 135 M-69 196 Q-18 229 70 156',silk[0]+'99',2.4);
      S('M-40 120 Q-9 154 59 122 M-97 150 Q-74 188 -17 184',silk[0]+'90',1.5);
      P('M46 178 Q78 156 80 197 Q101 286 57 390 L26 377 Q-5 315 35 238 Q54 203 46 178Z',H(24,84,silk[3],silk[1],silk[2]));
      S('M76 190 Q84 253 45 313 L42 371 M63 193 Q69 205 47 265',silk[0]+'77',2.4);
      for(let i=0;i<8;i++)seg(26+4*i,376+1.8*i,31+4*i,386+2*i,silk[1],2);
    }else{
      P('M-77 105 L-48 94 L-5 176 L53 95 L78 114 L7 234 L-45 198Z',V(98,232,'#372832','#1b1927','#122430'));
      S('M-68 125 Q-23 225 54 128','#865d48',2)
    }
    if(scene===2){
      // A bent sleeve across the satchel, with a thumb just visible above the flap.
      c.save();c.translate(-151,224);c.rotate(.11*stride);
      P('M-36 -20 Q-53 116 -26 143 L94 179 L120 128 L19 78 Q42 -28 7 -59Z',L(-24,-18,34,146,coat[0],coat[1],coat[2]));
      S('M-35 -12 Q-44 118 -18 139 L94 172 M-30 110 L24 87',trim+'80',3);
      P('M91 129 Q105 114 124 133 Q158 134 164 150 Q166 162 145 161 L119 166 Q100 155 87 152Z',V(133,164,'#ffdbb3','#b55647'));
      S('M93 124 L77 157 M84 122 L71 154',rim,3);
      c.restore();
      P('M-125 155 L-101 155 L140 522 L116 526Z','#4e2c2a','#f5c983',3);
      P('M71 462 L197 452 L217 608 L52 627Z',V(460,626,'#d88c42','#67342a'),'#4d2d31',5);
      P('M71 462 L197 452 L202 509 Q129 561 62 520 Z',V(450,536,'#e4a954','#90432c'),'#542d23',3);
      P('M121 497 L145 494 L148 562 L125 564 Z','#5d3028',rim,1.4);box(123,514,23,15,'#fbd486')
    }
    if(night)S('M88 114 Q154 126 171 169 Q188 215 192 270','#ff87af',4);
  }
  function outfit(scene,boy,sc,phase,t,dir,facePoint){
    let beat=sin((phase-.25)*2*PI);
    let blink=clamp((Math.abs(phase-(boy?.192:.108))-.023)/.055);
    let smile=clamp((beat+.17)/1.17);
    let look=clamp((.35-smile)*1.74)*-5.6-1.8,lookY=(1-smile)*2;
    let tilt=(boy?-.055:.056)+.048*sin(phase*2*PI)+.027*sin(1.11*t);
    if(scene===5){tilt-=.105*beat;look-=3*(1-smile);lookY+=1.8*(1-smile)}
    c.save();c.scale(dir*sc,sc);
    // Slide hair behind the coat, then dress the neckline over it.
    head(scene,blink,look,lookY,smile,t,boy,tilt);
    body(scene,boy,clamp((beat+.45)/1.45)*1.47-.46,t);
    c.restore();
    const hit=(x,y)=>({
      x:facePoint.x+dir*sc*((x+look)*cos(tilt)-(y-4)*sin(tilt)),
      y:facePoint.y+sc*(4+(y-4)*cos(tilt)+(x+look)*sin(tilt)+lookY),
      r:Math.max(12,sc*22)
    });
    return {eyes:[hit(16,-1),hit(-52,0)],blink:blink<.53}
  }
  const records=new WeakMap(),last=new WeakMap();
  const make=(x,y)=>{const el=document.createElement('canvas');el.width=x;el.height=y;return el};
  const setup=(e,sx,sy)=>{c=e.getContext('2d');c.setTransform(sx,0,0,sy,0,0);c.lineJoin=c.lineCap='round'};
  function prep(canvas,width,height,scene) {
    let d=Math.min(2,window.devicePixelRatio||1,2180/Math.max(width,height));
    const CW=Math.max(1,Math.round(width*d)),CH=Math.max(1,Math.round(height*d));
    if(canvas.width!==CW)canvas.width=CW;if(canvas.height!==CH)canvas.height=CH;
    const key=[scene,CW,CH].join('/');
    let record=records.get(canvas);
    if(record&&record.key===key)return record;
    // Render the plate once. A scaled fallback softens it even in webviews without canvas.filter.
    let bg=make(CW,CH),soft=make(CW,CH),layer=make(CW,CH);
    setup(bg,CW/w,CH/600);plate(scene);
    setup(soft,1,1);
    const radius=CH*(scene===3?.002:.0039),adj=Math.ceil(radius*2);
    if('filter' in c){
      c.filter='blur('+radius+'px)';c.drawImage(bg,-adj,-adj,CW+adj*2,CH+adj*2);c.filter='none'
    }else{
      const mini=make(Math.max(1,CW>>2),Math.max(1,CH>>2));
      mini.getContext('2d').drawImage(bg,0,0,mini.width,mini.height);c.drawImage(mini,0,0,CW,CH)
    }
    // A subtle grain plate, deliberately static to avoid a flashing texture.
    let grain=make(169,173),g=grain.getContext('2d'), pixels=g.createImageData(169,173);
    for(let i=0;i<pixels.data.length;i+=4){let v=R()<.5?255:0;pixels.data[i]=pixels.data[i+1]=pixels.data[i+2]=v;pixels.data[i+3]=R()*12}
    g.putImageData(pixels,0,0);
    record={key,bg,soft,layer,grain};records.set(canvas,record);return record
  }
  function draw(canvas,state={}){
    let {scene=0,t=0,frame=0,ev=0,phase=.5,focus='eye',shot=false,slow=false}=state;
    scene=clamp(Number(scene)||0,0,5)|0;
    const width=canvas.clientWidth||canvas.width||800,height=canvas.clientHeight||canvas.height||480;
    w=width*600/height;
    const unit=height/600, rec=prep(canvas,width,height,scene),CW=canvas.width,CH=canvas.height;
    const ideal=[1,-1,-1,1,0,-1][scene], group=scene===4,walk=scene===2,night=scene===5;
    const anchor=.5*w+frame*(group?.5*w-Math.min(.173*w,134):.204*w),shift=walk?w*.062*sin((phase-.5)*PI*2):0;
    const eyes=[],faces=[];
    let blink=false;
    const narrow=clamp((675-w)/217), walkOffset=Math.max(narrow,clamp((530-height)/90));
    const context=canvas.getContext('2d');
    context.save();context.setTransform(1,0,0,1,0,0);
    context.drawImage(focus==='bg'||focus==='ready'?rec.bg:rec.soft,0,0,CW,CH);
    // Street walker and two-person framing both stay in true perspective.
    for(let i=group?1:0;i>=0;i--){
      const scale=Math.min([1.23,1.11,.463-.069*walkOffset,.79,.926,1.18][scene],w/(group?660:430))*(i?.915:1);
      const x=anchor+shift+(group?Math.min(.173*w,134)*(i?1:-1):0)+(4*sin(t*.97+i));
      const y=[244,239,99+75*walkOffset,200,211+17*narrow,239][scene]+(i?-17:0)+(walk?6*cos(phase*PI*4):4*sin(t*1.66+.3));
      const dir=(ideal<0||i===0&&group)?-1:1;
      const soft=focus==='bg'||focus==='ready'||!i&&focus==='other'||i&&focus!=='other'&&state.shallow;
      const smear=shot&&slow;
      c=soft||smear?rec.layer.getContext('2d'):context;
      c.save();c.setTransform(CW/w,0,0,CH/600,0,0);if(c!==context)c.clearRect(0,0,w,600);
      c.lineJoin=c.lineCap='round';c.translate(x,y);
      let marks=outfit(scene,!!i,scale,phase,t,dir,{x,y});c.restore();
      if(c!==context) {
        context.save();
        if(soft&&'filter' in context)context.filter='blur('+Math.max(.35,CH*(focus==='bg'?.007:focus==='ready'?.0011:.0049))+'px)';
        if(smear||soft&&focus!=='ready'&&!('filter'in context)) {
          const N=smear?6:4,r=CH*(walk?.033:.012);
          for(let k=0;k<N;k++) {
            context.globalAlpha=1/(k+1);
            context.drawImage(rec.layer,smear?-r*(1-k/N):r*.44*cos(1.57*k),smear?r*.16*(1-k/N):r*.44*sin(1.57*k));
          }
        }else context.drawImage(rec.layer,0,0);
        context.restore()
      }
      blink=blink||marks.blink;
      eyes.unshift(...marks.eyes.map(p=>({x:p.x*unit,y:p.y*unit,r:Math.max(12,p.r*unit)})));
      faces.unshift({x:(x-88*scale)*unit,y:(y-112*scale)*unit,w:170*scale*unit,h:206*scale*unit})
    }
    c=context;c.setTransform(CW/w,0,0,CH/600,0,0);
    if(scene===1){
      c.save();c.globalCompositeOperation='screen';glow(w*.71,254,117,'#fff5ac',.8);glow(w*.66,245,215,'#ff8056',.4);c.restore()
    }
    // Dust, blossom or evening drizzle, rendered separately to leave eyes clean.
    seed=9283;
    for(let i=0;i<(night?76:42);i++){
      let x=((R()*w+t*(group?16:3))%w),y=((R()*600+t*(night?117:group?21:4))%600),s=.52+R()**3*3;
      if(faces.some(f=>x*unit>f.x&&x*unit<f.x+f.w&&y*unit>f.y&&y*unit<f.y+f.h))continue;
      if(night)seg(x,y,x-3,y+13,'#8addfb55',s*.36);
      else O(x,y,s*(group?2.7:1),s,group?'#fff2cea8':'#fff3d078',i+t*.5)
    }
    const loss=ev-[0,1,0,0,0,-1][scene];
    if(loss<0)box(0,0,w,600,'rgba(5,11,28,'+(1-Math.pow(.66,-loss))+')');
    else if(loss>0) {
      c.save();c.globalCompositeOperation='lighter';box(0,0,w,600,'rgba(255,233,207,'+Math.min(.57,loss*.23)+')');c.restore()
    }
    c.save();c.translate(w*.5,287);c.scale(w/600,1);box(-300,-288,601,603,D(0,0,446,'#08132700','#08132700','#0813279d'));c.restore();
    c.setTransform(1,0,0,1,0,0);c.fillStyle=c.createPattern(rec.grain,'repeat');c.fillRect(0,0,CW,CH);c.restore();
    const result={eyes,faces,blink,phase,headsClear:group||frame!==0,edgesClear:group?frame===0:frame!==-ideal};
    last.set(canvas,result);
    return result
  }
  window.PortraitArt=Object.freeze({draw,last:canvas=>last.get(canvas)});
})();
