'use strict';
window.stillBriefs = (() => {
 const tools={
  light:['光位',['front','side','back'],['顺光','侧光','逆光']],
  soft:['光质',[false,true],['硬光','柔光']],
  angle:['机位',[-1,0,1],['左移','正中','右移']],
  ev:['明暗',[-1,0,1],['−1 EV','0 EV','+1 EV']],
  slow:['快门',[false,true],['1/125','1/8']],
  steady:['支撑',[false,true],['手持','上架']],
  clean:['背景',[false,true],['留道具','移开']]
 };
 const scenes=[
  {title:'窗下青瓷',subject:'tea',what:'茶壶',lens:50,initial:{clean:false},tools:['light','soft','clean'],
   goal:'台面干净，壶身有明暗，投影利落。',success:'侧面来的硬光拉开明暗，影子也有了清晰的边。',exercise:'把杯子放到窗边，先背对窗拍，再转到窗的侧面。两张都点杯身对焦，比较哪张更能看出弧度。'},
  {title:'一瓶晨光',subject:'glass',what:'香水瓶',lens:70,initial:{clean:false},tools:['light','soft','clean'],
   goal:'背景干净，瓶身透亮，瓶贴清楚，影子柔和。',success:'光从瓶后透过来。柔光让阴影过渡更缓，亮边依然在。',exercise:'找一个带标签的玻璃瓶，窗户放在瓶子后面。先直拍，再在光源与瓶子之间挂一层白纱。回看两张的瓶边和小字。'},
  {title:'分针之外',subject:'metal',what:'表盘',lens:85,initial:{},tools:['light','soft','angle'],
   goal:'反光避开表盘，钢带上留一条柔光。',success:'换了反射角，刻度才露出来。柔光保留了钢带的亮泽。',exercise:'将腕表平放在桌面，固定窗光。保持拍摄距离，左右各挪约 20°，每次重新对焦，挑一张能看清刻度的。'},
  {title:'入夜一壶茶',subject:'tea',what:'茶壶',lens:50,initial:{night:true},tools:['light','slow','steady'],
   goal:'暗处保住釉色，壶身有明暗，不留重影。',success:'静止的茶壶可以等慢门。支撑稳住的是相机，不是运动中的物体。',exercise:'只拍放着不动的杯子。固定感光度与光圈，比较快门快慢对亮度的影响。再用稳固支撑重拍慢门那张，放大杯口看是否重影。'},
  {title:'冰里的阳光',subject:'glass',what:'冰杯',lens:50,initial:{soft:true,clean:false},tools:['light','soft','ev','clean'],
   goal:'背景干净，投影清晰，冰块透亮、纹理分明。',success:'冰纹回来了，杯边仍然闪亮。不必把每一个反光点都压暗。',exercise:'拍亮窗前的冰杯，先按测光拍，再试减一点曝光。放大比较冰纹与杯沿。斑马纹只提示亮度，不等于照片一定过曝。'},
  {title:'皮革与时间',subject:'metal',what:'表盘',lens:85,initial:{angle:1,clean:false},tools:['light','soft','angle','clean'],
   goal:'背景干净，皮革光泽柔和，表针和刻度清楚。',success:'把亮斑移出表盘后，保留了表壳的光泽，背景没有抢戏。',exercise:'把腕表放到窗边，先挪机位避开窗户倒影，再在暗侧竖一张白纸。对比两张，留下既看得清刻度又能看出表壳形状的一张。'}
 ];
 // These are compositional briefs for this set, not universal exposure settings.
 function inspect(s,view){
  const {scene:i,light,soft,clean,slow,steady,angle,ev,focus}=s;
  const tea=i===0||i===3,metal=i===2||i===5;
  if(tea&&light!=='side')return ['light','壶身缺少明暗起伏','轻点「光位」换到侧光，看壶身一侧亮起、另一侧沉下去。'];
  if(i===1&&light!=='back')return ['light','光没穿过瓶身','把光位移到瓶后，试试逆光。看液体边缘能否透出亮线。'];
  if(i===4&&light==='front')return ['light','杯面太平，冰纹不突出','把光挪到侧面或背后，让它穿过冰块。'];
  if(metal&&light==='front')return ['light','表镜正迎着光源','先将顺光换成侧光或逆光，再挪机位看亮斑。'];
  if((i===0||i===4)&&soft)return ['soft','投影边缘太散','换成硬光，观察桌上的影子，找出轮廓清楚的一面。'];
  if(i===1&&!soft)return ['soft','瓶影边缘太硬','轻点「光质」换成柔光，像在窗前加一层白纱。'];
  if(metal&&(view?.glare??(angle!==(i===2?1:-1))))return ['angle','亮斑挡住了刻度','在画面上向'+(i===2?'右':'左')+'滑动换机位，让反光滑出表盘。只压暗画面挪不走倒影。'];
  if(metal&&!soft)return ['soft','亮带边缘太锐利','把光源柔化，让明暗平缓过渡，别把整张表都压暗。'];
  if(!clean)return ['clean','边上的道具在抢眼','扫一遍画面四角。点「背景」移开道具，让轮廓独立出来。'];
  if(i===3&&!slow)return ['slow','暗部的釉色看不清','本场光圈和感光度固定。静物不动，试试 1/8 秒，让光多进来一些。'];
  if(i===3&&!steady)return ['steady','慢门下出现了重影','相机在曝光时动了，换成上架，再点壶身对焦。真实拍摄可用稳固支撑和延时释放。'];
  if(i===4&&ev!==-1)return ['ev','冰块太亮，纹理消失了','调低「明暗」至 −1 EV，看看冰块的细纹。杯沿的小亮点可以保留。'];
  if(focus!=='subject')return ['focus',focus==='background'?'焦点落在了背景上':'没有确认焦点','点画面中的'+scenes[i].what+'，看见合焦框后再按快门。'];
  return null;
 }
 return {tools,scenes,inspect};
})();
