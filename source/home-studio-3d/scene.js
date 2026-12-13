/* 朝仕轩 · 从用户上传的平面图描摹。原图无尺寸链，以床长约 2.15m 推算，
   非施工图。X 向图右，Z 向图下，Y 向上；家具高度从底面起算，正面默认 +Z。
   下方短表以图中像素定位，输出给编辑器的是独立的、以米为单位的普通对象。 */
(function(){
  'use strict';
  const rooms=[], walls=[], objects=[], cameras=[];
  const m=n=>Math.round(n/110*1000)/1000, X=n=>m(n-594), Z=n=>m(n-611);
  const cream='#eee7db', oak='#a57851', walnut='#77513b', linen='#c4b6a7',
    marble='#ded7cc', ivory='#eae2d6', ink='#2e302f', white='#f7f4ec', fern='#66765a';
  function floor(id,name,left,top,right,bottom,finish='tile',color='#d6cbbd'){
    rooms.push({id,name,x:X((left+right)/2),z:Z((top+bottom)/2),w:m(right-left),d:m(bottom-top),floor:finish,color});
  }
  floor('living','客厅',729,209,1136,611);
  floor('dining','餐厅',729,611,1136,950);
  floor('kitchen','厨房',675,950,951,1186,'tile','#c9c2b6');
  floor('entry','门厅',951,950,1136,1186);
  floor('master','主卧',50,40,417,530,'wood','#ba946f');
  floor('second','次卧',417,209,729,530,'wood','#c5a583');
  floor('study','多功能房',235,645,500,950,'wood','#c7a788');
  floor('bath1','主卫',50,530,235,821,'tile','#b4b0a5');
  floor('bath2','客卫',500,645,729,950,'tile','#bfbab1');
  floor('balcony','阳台',417,40,1136,209,'balcony','#cbc8bb');
  floor('hall','过道',235,530,729,645);
  const H=2.75;
  function wall(id,name,x1,z1,x2,z2,thick=.12,structural=false,kind='solid',base=0,height=H,color=cream){
    walls.push({id,name,x1:X(x1),z1:Z(z1),x2:X(x2),z2:Z(z2),height,thick,color,base,kind,structural});
  }
  function outer(id,name,x1,z1,x2,z2){wall(id,name,x1,z1,x2,z2,.22,true);}
  function opening(id,name,x1,z1,x2,z2,sill=.76,top=2.48,thick=.17,isExt=true){
    if(sill>0)wall(id+'-sill',name+' · 窗下墙',x1,z1,x2,z2,thick,isExt,'solid',0,sill);
    wall(id,name,x1,z1,x2,z2,.045,false,'glass',sill,+(top-sill).toFixed(3),'#b9d3d9');
    wall(id+'-head',name+' · 过梁',x1,z1,x2,z2,thick,isExt,'solid',top,+(H-top).toFixed(3));
  }
  function lintel(id,name,x1,z1,x2,z2,top=2.22,t=.12){
    wall(id,name+' · 门楣',x1,z1,x2,z2,t,false,'solid',top,+(H-top).toFixed(3));
  }
  // 周界凹入两次：主卫外的采光井、多功能房至厨房之间的退界。
  outer('west','西侧外墙',50,40,50,821);
  outer('nw','主卧 · 西窗垛',50,40,91,40);
  opening('master-window','主卧 · 横窗',91,40,400,40,.64);
  outer('north-core','主卧与阳台 · 北墙垛',400,40,505,40);
  opening('balcony-w1','阳台 · 西窗',505,40,687,40,.25,2.58);
  opening('balcony-w2','阳台 · 中窗',687,40,871,40,.25,2.58);
  opening('balcony-w3','阳台 · 东窗',871,40,1055,40,.25,2.58);
  outer('ne','阳台 · 东窗垛',1055,40,1136,40);
  outer('east-b','家政区 · 侧墙',1136,40,1136,209);
  outer('east-l','客厅 · 电视背景墙',1136,209,1136,540);
  outer('east-d','餐厅 · 餐边柜后墙',1136,540,1136,950);
  outer('east-e','门厅 · 玄关墙',1136,950,1136,1186);
  outer('se','入户 · 右门垛',1080,1186,1136,1186);
  wall('front','入户门',959,1186,1080,1186,.082,false,'door',0,2.24,'#795844');
  lintel('front-head','入户',959,1186,1080,1186,2.24,.2);
  outer('kw-r','厨房 · 南窗右垛',928,1186,959,1186);
  opening('k-window','厨房 · 灶台高窗',739,1186,928,1186,1.36,2.45);
  outer('kw-l','厨房 · 南窗左垛',675,1186,739,1186);
  outer('k-side-s','厨房 · 西南墙',675,1047,675,1186);
  opening('k-side-window','厨房 · 水槽侧窗',675,964,675,1047,1.07,2.42);
  outer('k-side-n','厨房 · 西北墙',675,950,675,964);
  wall('bar-back','冰箱 · 背板墙',729,950,812,950,.14);
  outer('guest-s1','客卫 · 南墙',593,950,729,950);
  opening('guest-window','客卫 · 磨砂窗',531,950,593,950,1.35,2.38);
  outer('guest-s2','客卫 · 窗侧墙',458,950,531,950);
  opening('study-window','多功能房 · 南窗',301,950,458,950,.78,2.48);
  outer('study-s','多功能房 · 窗侧墙',235,950,301,950);
  outer('study-west','多功能房 · 外墙',235,821,235,950);
  opening('ensuite-window','主卫 · 磨砂窗',153,821,235,821,1.32,2.4);
  outer('ensuite-s','主卫 · 南墙',50,821,153,821);
  // 门洞下段留空，行走视点可跨房间。阳台保留一扇打开的通道。
  wall('master-party','主卧 · 阳台侧墙',417,40,417,209,.23,true);
  wall('between-beds','两卧 · 分隔墙',417,209,417,530,.22,true);
  wall('balcony-return','次卧 · 北窗左墙',417,209,500,209,.20,true);
  opening('second-window','次卧 · 面阳台窗',500,209,713,209,.84,2.46,.14,false);
  wall('second-pier','次卧 · 北窗右墙',713,209,729,209,.19,true);
  wall('sofa-wall','客厅 · 沙发背景墙',729,209,729,530,.23,true);
  opening('slider-left','客厅 · 左移门',741,209,832,209,0,2.48,.12,false);
  opening('slider-right','客厅 · 右移门',1024,209,1136,209,0,2.48,.12,false);
  lintel('slider-beam','阳台通道',832,209,1024,209,2.48);
  wall('master-bath-a','主卫 · 洗手台侧墙',50,530,141,530);
  lintel('master-bath-door','主卫',235,530,235,621);
  wall('master-bath-b','主卫 · 门后墙',141,530,235,530);
  wall('master-bath-east','主卫 · 东墙',235,621,235,821,.15);
  wall('master-vest','主卧 · 门后短墙',235,630,378,630,.12);
  lintel('master-door','主卧',378,540,378,630);
  wall('hall-north','过道 · 北墙',378,530,618,530);
  wall('master-jamb','主卧 · 门垛',378,530,378,540,.12);
  lintel('second-door','次卧',618,530,713,530);
  wall('second-jamb','次卧 · 门垛',713,530,729,530);
  wall('study-north','多功能房 · 北墙',235,645,395,645);
  lintel('study-door','多功能房',395,645,483,645);
  wall('study-bath-jamb','客卫 · 门间墙',483,645,546,645);
  lintel('guest-door','客卫',546,645,633,645);
  wall('guest-north','客卫 · 北墙',633,645,729,645);
  wall('study-east','多功能房 · 东墙',500,645,500,950,.12);
  wall('guest-east','客卫 · 吧台侧墙',729,645,729,950,.21,true);
  // cx, cz, local width and depth below are in drawing pixels; h, y are metres.
  function add(room,id,name,type,cx,cz,w,d,h,rot,color,material,y=0){
    objects.push({id,name,room,type,x:X(cx),z:Z(cz),w:m(w),d:m(d),h,y,rot,color,material});
  }
  function inRoom(room){return (...params)=>add(room,...params)}
  const L=inRoom('living'), D=inRoom('dining'), M=inRoom('master'), S=inRoom('second'),
    F=inRoom('study'), K=inRoom('kitchen'), E=inRoom('entry'), B=inRoom('balcony'),
    A=inRoom('bath1'), G=inRoom('bath2'), C=inRoom('hall');
  L('l-rug','燕麦色编织地毯','rug',935,384,237,272,.018,0,'#bfb19d','fabric');
  L('l-sofa','暖灰三人沙发','sofa',798,384,265,100,.83,90,'#b1a599','fabric');
  L('l-table','云朵石材茶几','coffee',951,351,116,70,.36,75,'#eee6d8','stone',.018);
  L('l-stool','胡桃木边几','ottoman',941,444,45,42,.31,15,walnut,'wood',.018);
  L('l-chair','弧背休闲椅','armchair',1018,524,72,72,.78,-139,'#d1bda4','fabric');
  L('l-panel','电视墙 · 木饰面','box',1120,375,266,6,2.61,-90,oak,'wood',.04);
  L('l-stone','电视墙 · 浅纹岩板','box',1115,375,257,4,1.87,-90,'#eeeae2','stone',.48);
  L('l-screen','壁挂电视','tv',1109,376,169,6,.88,-90,ink,'glass',.83);
  L('l-base','悬浮电视柜','media',1093,375,257,38,.23,-90,'#9a7355','wood',.17);
  L('l-curtain-l','阳台 · 左侧落地帘','curtains',770,225,52,13,2.57,0,'#afa090','fabric');
  L('l-curtain-r','阳台 · 右侧落地帘','curtains',1091,225,54,13,2.57,0,'#afa090','fabric');
  B('l-bonsai','窗边绿植','plant',785,171,36,36,1.33,0,fern,'plant');
  D('d-table','长方橡木餐桌','dining',950,779,84,194,.76,0,'#a77649','wood');
  for (let i=0;i<3;i++)for (let side=0;side<2;side++)
    D('d-chair-'+(i*2+side+1),'餐椅 · '+(i*2+side+1),'chair',side?1015:885,700+i*60,48,44,.86,side?-90:90,'#c3ab8d','fabric');
  D('d-linear','餐桌线性吊灯','pendant',950,779,150,8,.71,90,'#a98158','metal',2.02);
  L('l-shelf','客餐厅 · 转角展示格','bookshelf',1102,576,65,42,2.62,-90,'#a77b56','wood');
  D('d-shelf','餐边柜 · 开放层架','bookshelf',1102,749,274,42,2.62,-90,'#d7c9b5','wood');
  D('d-storage','餐边柜 · 高柜','cabinet',1101,917,59,44,2.62,-90,'#e2d6c4','paint');
  D('d-bar','水吧 · 地柜','island',770,743,182,54,.91,90,'#a27b59','wood');
  D('d-top','水吧 · 吊柜','cabinet',761,743,182,36,.77,90,'#906c4e','wood',1.87);
  D('d-cold','双开门冰箱','fridge',775,892,101,63,1.92,90,'#968e82','metal');
  E('e-tall','玄关鞋柜','cabinet',1101,1057,209,44,2.62,-90,ivory,'paint');
  E('e-rug','入户地垫','rug',1011,1111,111,65,.014,0,'#978673','fabric');
  K('k-sink','厨房 · 双槽水池','sink',719,1032,119,61,.90,90,'#d8d4ca','stone');
  K('k-corner','厨房 · 转角柜','cabinet',719,1134,77,61,.89,90,oak,'wood');
  K('k-stove','厨房 · 双灶台','stove',841,1140,171,63,.90,180,'#c7beb0','stone');
  K('k-wall','厨房 · 侧吊柜','cabinet',708,1131,74,40,.86,90,'#d7c6ac','paint',1.77);
  M('m-rug','主卧 · 羊毛地毯','rug',235,285,188,267,.014,0,'#d6c6ad','fabric');
  M('m-bed','主卧 · 双人床','bed',186,284,201,236,.99,90,'#e2d6c7','fabric');
  M('m-night-a','主卧 · 左床头柜','nightstand',94,155,47,52,.48,90,oak,'wood');
  M('m-night-b','主卧 · 右床头柜','nightstand',94,416,47,52,.48,90,oak,'wood');
  M('m-lamp-a','主卧 · 左阅读灯','lamp',94,155,23,23,.37,0,'#ebd9b7','fabric',.48);
  M('m-lamp-b','主卧 · 右阅读灯','lamp',94,416,23,23,.37,0,'#ebd9b7','fabric',.48);
  M('m-closet','主卧 · 通顶衣柜','cabinet',155,482,177,65,2.61,180,'#b48c69','wood');
  M('m-corner','主卧 · 转角收纳','cabinet',383,484,64,43,2.61,-90,'#b89473','wood');
  M('m-drape-a','主卧 · 西侧窗帘','curtains',118,62,55,14,2.60,0,linen,'fabric');
  M('m-drape-b','主卧 · 东侧窗帘','curtains',370,62,55,14,2.60,0,linen,'fabric');
  S('s-bed','次卧 · 双人床','bed',555,311,160,234,.94,90,'#c6c9b7','fabric');
  S('s-cabinet','次卧 · 整墙衣柜','cabinet',516,488,157,63,2.59,180,'#d1b799','wood');
  S('s-night','次卧 · 床头柜','nightstand',466,425,51,55,.48,90,oak,'wood');
  S('s-lamp','次卧 · 小台灯','lamp',466,425,22,22,.36,0,'#ede0ba','fabric',.48);
  S('s-drape','次卧 · 侧帘','curtains',667,224,60,8,2.6,0,'#b7ab9b','fabric');
  F('f-desk','多功能房 · 书桌','desk',280,732,148,65,.76,90,'#b1845c','wood');
  F('f-chair','多功能房 · 书椅','chair',348,730,52,54,.89,-90,'#9b9c8b','fabric');
  F('f-shelf','多功能房 · 书架','bookshelf',469,845,161,43,2.42,-90,'#ae8767','wood');
  F('f-bench','多功能房 · 窗下矮榻','bench',368,905,138,56,.46,180,'#afa58d','fabric');
  F('f-lamp','多功能房 · 阅读灯','lamp',282,681,23,23,.42,0,'#c2b590','metal',.76);
  A('a-sink','主卫 · 台盆','sink',95,577,79,55,.84,90,white,'ceramic');
  A('a-toilet','主卫 · 坐便器','toilet',109,660,54,82,.76,90,white,'ceramic');
  A('a-shower','主卫 · 玻璃淋浴间','shower',146,757,156,92,2.13,180,'#bad5d6','glass');
  G('g-sink','客卫 · 台盆','sink',682,698,91,60,.84,-90,white,'ceramic');
  G('g-toilet','客卫 · 坐便器','toilet',670,788,56,82,.76,-90,white,'ceramic');
  G('g-shower','客卫 · 玻璃淋浴间','shower',611,883,198,95,2.14,180,'#b6cfd0','glass');
  B('b-washer','阳台 · 洗衣机','washer',1087,124,70,65,.87,-90,white,'metal');
  B('b-laundry','阳台 · 洗涤池','sink',469,157,74,65,.91,90,ivory,'stone');
  B('b-storage','阳台 · 家政柜','cabinet',469,85,59,65,2.54,90,ivory,'paint');
  B('b-tree','阳台 · 琴叶榕','plant',571,103,53,53,1.64,0,'#728466','plant');
  C('c-art','走廊 · 木质挂画','box',521,539,79,4,.59,0,'#a28261','wood',1.18);
  function view(id,px,pz,yaw,pitch=-7,y=1.55){
    cameras.push({id,name:rooms.find(r=>r.id===id).name,x:X(px),z:Z(pz),y,yaw,pitch});
  }
  view('living',948,603,-2,-7,1.50);
  view('dining',830,632,139,-11);
  view('kitchen',937,990,-142,-17);
  view('entry',1017,1144,-10,-7);
  view('master',335,440,-48,-12);
  view('second',669,484,-48,-15);
  view('study',430,697,-126,-15);
  view('bath1',183,563,-155,-23);
  view('bath2',565,687,153,-20);
  view('balcony',986,137,-87,-6);
  view('hall',701,583,-90,-5);
  window.HOME_SCENE={rooms,walls,objects,cameras};
})();
