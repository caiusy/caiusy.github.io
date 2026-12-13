"use strict";
const Guide=(()=>{
  const hira=s=>s.replace(/[ァ-ヶ]/g,c=>String.fromCharCode(c.charCodeAt(0)-96));
  const kata=s=>s.replace(/[ぁ-ゖ]/g,c=>String.fromCharCode(c.charCodeAt(0)+96));
  const norm=s=>hira(s).replace(/ぢ/g,"じ").replace(/づ/g,"ず").replace(/を/g,"お");
  const by={}, groups=[], stops=[];
  const modes=["morph","read","listen","pair","write","mark","fuse","beat","scene","spot","detect"];
  const forms=["trace","repair","glimpse","sound","picture","independent"];
  const formText=["沿字描写","缺笔修复","看一眼默写","听音默写","看图默写","罗马音默写"];
  const skills={read:"看字识音",listen:"听音识字",pair:"平片互换",write:"书写自评"};
  const levels=["待相遇","初次认识","开始熟悉","独立辨认","跨日巩固","长期记住"];
  const pairGroups=[
    ["あお","あ 的竖笔穿过大圈；お 的右上角另有一点。",["竖笔穿圈","右上独立一点"]],
    ["いり","い 左长右短；り 的右笔长，向左下收。",["左长右短","右长左短"]],
    ["きさ","数上方的横笔：き 两横，さ 一横。",["上方两横","上方一横"]],
    ["さち","さ 的弯尾在下方托住；ち 的下半段向右鼓。",["下方像小碗","右边鼓个肚子"]],
    ["ぬめ","盯住右下角：ぬ 把绳子打成小结，め 直接滑出去。",["右下有结","右下不打结"]],
    ["ねれわ","ね 尾巴打结；れ 右脚往外挑；わ 的右边鼓成圆弧。",["尾巴打结","右脚外挑","右边圆鼓鼓"]],
    ["るろ","る 在尾巴绕个小圈；ろ 没有圈。",["尾巴卷个圈","尾巴不卷圈"]],
    ["はほ","は 右边一横；ほ 右边两横，竖不冒头。",["右边一横","右边两横"]],
    ["たな","た 的右下是两笔；な 右下绕成小圈。",["右下分两笔","右下有小圈"]],
    ["うつ","う 有顶上的短笔；つ 像一道连着的浪。",["上面有短笔","一笔画浪"]],
    ["シツ","シ 两短笔上下排，长笔从左下往右上提；ツ 的短笔左右排，长笔往左下扫。",["从左下往右上提","从右上往左下扫"]],
    ["ソン","ソ 的短笔较竖，长笔从右上往左下扫；ン 的短笔较平，长笔往右上提。",["从右上往左下扫","从左下往右上提"]],
    ["クケ","ク 有折角，像半开的小口；ケ 的横笔下另伸出一条腿。",["横折连起来","横下一条腿"]],
    ["スヌ","ス 的斜笔从中间伸出；ヌ 的斜笔横穿长撇。",["尾巴从中间伸出","两笔交叉"]],
    ["ウワフ","ウ 有顶点和左侧短竖；ワ 没有顶点；フ 连左侧短竖也没有。",["头顶短笔","只有左侧短竖","只剩一笔"]],
    ["マム","マ 的短斜笔穿在下方；ム 左侧落笔后向右折，底边托住。",["上方长横","底边托住"]],
    ["チテ","チ 的第一笔是短撇；テ 上面有一条平横。",["上面一撇","上面一横"]],
    ["ユコ","ユ 的底横左边伸出；コ 的两横左端大致齐平。",["底横伸出","左端齐平"]]
  ].map(([str,text,cues])=>({ids:[...str],text,cues}));
  const special={
    "し":"shi，舌面接近上腭，不要卷舌。",
    "ち":"chi，发音短促，舌尖不要卷起。",
    "つ":"tsu，先发 ts，再带一个轻短的 u。",
    "ふ":"fu，双唇轻吹，不要用牙咬住下唇。",
    "を":"读作 o，输入可用 wo。通常用作宾语助词。",
    "は":"单独读 ha；作主题助词时读 wa。",
    "へ":"单独读 he；作方向助词时读 e。",
    "じ":"与 ぢ 在现代标准语中通常同音，要靠词来分。",
    "ぢ":"通常读 ji，常见于 はなぢ（鼻血）。靠词区分 じ。",
    "ず":"通常与 づ 同音，要靠词来分。",
    "づ":"通常读 zu，例如 つづく（继续）。靠词区分 ず。",
    "ん":"拨音独占一拍。闭口或鼻腔共鸣随下一个音变化。"
  };
  
  const voiced=[..."がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽ"];
  
  const twin=[..."きしちにひみりぎじびぴ"].flatMap((v,i)=>[..."ゃゅょ"].map((s,k)=>({h:v+s,rom:"ky sh ch ny hy my ry gy j by py".split(" ")[i]+"auo"[k]})));
  const extras=COURSE.extra.slice(0,2).flatMap(row=>row[2].trim().split(/\s+/).map(pair=>{const [h,rom]=pair.split("/");return {h,rom}}));
  const raw=[...COURSE.kana.map((v,i)=>({...v,i})),...extras];
  const locs=[
    ["风车原野","平假名","あ","wind",15,49,"#78aa68"],
    ["樱坂小径","片假名","ア","flower",35,22,"#d68480"],
    ["鸣雷山谷","浊音","が","bolt",69,20,"#7373a7"],
    ["水泡渔港","半浊音","ぱ","bubble",49,67,"#388994"],
    ["红桥工坊","拗音","きゃ","merge",46,40,"#be6348"],
    ["海风小站","节拍与实景","っ","train",66,49,"#48798b"],
    ["山麓神社","易混侦探","ぬ","glass",86,32,"#c35837"]
  ];
  const overrides={
    "あ":["线团小猫","猫爪一扑，毛线绕过横杆，缠住了竖线。「あ！」","M17 28Q51 29 75 20M44 10Q32 50 47 81M65 32C57 61 13 97 16 67S80 26 82 55 72 80 60 86"],
    "ぬ":["绳结小狗","小狗绕过两根绳，在右下打一个圈。拉紧小结，听见「ぬ」。","M17 19Q25 57 44 71M57 10C39 83 10 96 13 55S83 12 78 62C76 89 49 77 57 65Q65 56 87 78"],
    "め":["滑开的绳子","绳子也交叉，却没打结。右下轻轻滑走，就是「め」。","M18 22Q26 59 45 75M57 11C34 88 7 82 15 53S86 14 83 59Q81 76 60 84"]
  };
  const ex={
    "あ":"あめ|雨|rain","い":"いぬ|狗|dog","う":"うみ|海|wave","え":"えき|车站|train","お":"おにぎり|饭团|rice",
    "か":"かさ|伞|umbrella","き":"き|树|tree","く":"くも|云|cloud","け":"けむり|烟|cloud","こ":"こえ|声音|music",
    "さ":"さかな|鱼|fish","し":"しお|盐|bottle","す":"すし|寿司|sushi","せ":"せんろ|铁轨|train","そ":"そら|天空|cloud",
    "た":"たまご|鸡蛋|egg","ち":"ちず|地图|map","つ":"つき|月亮|moon","て":"てがみ|信|mail","と":"とり|鸟|bird",
    "な":"なみ|海浪|wave","に":"にく|肉|meat","ぬ":"いぬ|狗|dog","ね":"ねこ|猫|cat","の":"のり|海苔|rice",
    "は":"はな|花|flower","ひ":"ひ|太阳|sun","ふ":"ふね|船|boat","へ":"へや|房间|house","ほ":"ほし|星星|star",
    "ま":"まめ|豆子|bean","み":"みず|水|bottle","む":"むし|虫子|bug","め":"め|眼睛|eye","も":"もも|桃子|peach",
    "や":"やま|山|mountain","ゆ":"ゆき|雪|snow","よ":"よる|夜晚|moon","ら":"らいねん|明年|calendar","り":"りんご|苹果|apple",
    "る":"くるま|汽车|car","れ":"れいぞうこ|冰箱|fridge","ろ":"ろうそく|蜡烛|candle","わ":"わに|鳄鱼|croc","を":"パンをたべる|吃面包|bread","ん":"ほん|书|book",
    "が":"がっこう|学校|school","ぎ":"ぎん|银|coin","ぐ":"ぐんて|劳保手套|mitten","げ":"げんかん|门厅|house","ご":"ごはん|米饭|rice",
    "ざ":"ざっし|杂志|book","じ":"じしょ|词典|book","ず":"みず|水|bottle","ぜ":"かぜ|风|wind","ぞ":"ぞう|大象|elephant",
    "だ":"だるま|达摩|doll","ぢ":"はなぢ|鼻血|drop","づ":"つづく|继续|train","で":"でんしゃ|电车|train","ど":"どようび|周六|calendar",
    "ば":"ばら|玫瑰|flower","び":"びん|瓶子|bottle","ぶ":"ぶどう|葡萄|grape","べ":"べんとう|便当|rice","ぼ":"ぼうし|帽子|cap",
    "ぱ":"パン|面包|bread","ぴ":"ピアノ|钢琴|piano","ぷ":"プリン|布丁|custard","ぺ":"ペン|笔|pen","ぽ":"さんぽ|散步|shoe",
    "きゃ":"きゃく|客人|face","きゅ":"きゅうり|黄瓜|cucumber","きょ":"きょう|今天|calendar",
    "しゃ":"しゃしん|照片|camera","しゅ":"しゅくだい|作业|book","しょ":"しょくどう|食堂|rice",
    "ちゃ":"おちゃ|茶|tea","ちゅ":"ちゅうしゃ|打针|needle","ちょ":"ちょう|蝴蝶|butterfly",
    "にゃ":"にゃん|猫叫声|cat","にゅ":"ぎゅうにゅう|牛奶|bottle","にょ":"にょきにょき|噌噌冒出|tree",
    "ひゃ":"ひゃく|一百|coin","ひゅ":"ひゅう|呼呼的风声|wind","ひょ":"ひょう|豹|cat",
    "みゃ":"みゃく|脉搏|heart","みゅ":"ミュージック|音乐|music","みょ":"みょうじ|姓氏|mail",
    "りゃ":"りゃく|省略|pen","りゅ":"りゅう|龙|dragon","りょ":"りょこう|旅行|bag",
    "ぎゃ":"ぎゃく|相反|sign","ぎゅ":"ぎゅうにく|牛肉|meat","ぎょ":"きんぎょ|金鱼|fish",
    "じゃ":"じゃがいも|土豆|potato","じゅ":"じゅう|十|coin","じょ":"じょうぎ|尺子|ruler",
    "びゃ":"さんびゃく|三百|coin","びゅ":"ビュー|景观|mountain","びょ":"びょういん|医院|hospital",
    "ぴゃ":"はっぴゃく|八百|coin","ぴゅ":"ぴゅう|嗖的一声|wind","ぴょ":"ぴょん|蹦的一下|rabbit"
  };
  const loan={
    "ア":"アイス|冰淇淋|ice","イ":"インク|墨水|bottle","ウ":"ウール|羊毛|yarn","エ":"エアコン|空调|wind","オ":"オレンジ|橙子|orange",
    "カ":"カメラ|相机|camera","キ":"キウイ|猕猴桃|fruit","ク":"クッキー|饼干|cookie","ケ":"ケーキ|蛋糕|cake","コ":"コーヒー|咖啡|coffee",
    "サ":"サンドイッチ|三明治|bread","シ":"シャツ|衬衫|shirt","ス":"スプーン|勺子|spoon","セ":"セーター|毛衣|shirt","ソ":"ソファ|沙发|chair",
    "タ":"タクシー|出租车|car","チ":"チーズ|奶酪|cheese","ツ":"ツナ|金枪鱼|fish","テ":"テレビ|电视|tv","ト":"トマト|西红柿|apple",
    "ナ":"ナイフ|餐刀|knife","ニ":"ニット|针织衫|shirt","ヌ":"ヌードル|面条|noodle","ネ":"ネクタイ|领带|tie","ノ":"ノート|笔记本|book",
    "ハ":"ハンカチ|手帕|map","ヒ":"ヒーター|暖气|sun","フ":"フルーツ|水果|apple","ヘ":"ヘルメット|头盔|cap","ホ":"ホテル|酒店|hotel",
    "マ":"マスク|口罩|face","ミ":"ミルク|牛奶|bottle","ム":"ハム|火腿|meat","メ":"メロン|甜瓜|fruit","モ":"モーター|电动机|motor",
    "ヤ":"タイヤ|轮胎|car","ユ":"ユズ|柚子|lemon","ヨ":"ヨット|帆船|boat","ラ":"ラジオ|收音机|tv","リ":"リュック|背包|bag",
    "ル":"ルール|规则|book","レ":"レモン|柠檬|lemon","ロ":"ロボット|机器人|robot","ワ":"ワイン|葡萄酒|wine","ン":"パン|面包|bread"
  };
  // Do not use a yōon example when introducing an isolated full-sized mora.
  loan.シ="シール|贴纸|star"; loan.リ="リンゴ|苹果|apple";
  const script=b=>b?"片假名":"平假名";
  for(let k=0;k<2;k++)for(const [idx,v] of raw.entries()){
    const id=k?(v.k||kata(v.h)):v.h, h=v.h, version=z=>k?kata(z):z, small=h.length===2?version(h[1]):null;
    const mark=idx>=46&&idx<71?(idx<66?"゛":"゜"):null;
    const base=version(mark?h[0].normalize("NFD")[0]:h[0]);
    const sound=norm(id);
    const rom=({"じ":"ji","ぢ":"ji","ず":"zu","づ":"zu","を":"o"})[h]||v.rom;
    const [word,zh,art]=(loan[id]||ex[h]).split("|");
    const match=COURSE.words.find(w=>w.read===word&&KANA_WORD_AUDIO[w.j+"|"+w.read]);
    const row=idx<46?Math.min(Math.floor(idx/5),6):idx<66?2:idx<71?3:4;
    const zone=idx<46?k:row;
    const src=idx<46?(k?KMEM[idx]:HPICTURES[idx]):null;
    const [title,hint,path]=overrides[id]||(src?[src[1],src[2],src[k?3:4]]:small?[`${base} 的小搭档 ${small}`,`把小写 ${small} 靠在 ${base} 右下角，一口读成 ${rom}，只占一拍。`,null]:
      [`${base} 的${mark==="゛"?"两道雷光":"泡泡帽"}`,`${base} 右上添${mark==="゛"?"两点浊点":"一个半浊点"}。听一听开头的变化。`,null]);
    by[id]={id,h,rom,k,idx,zone,word,zh,art,match,base,mark,small,sound,title,hint,path,peer:version(h)===h?kata(h):h,note:special[h]||"",cn:idx<46?KMEM[idx][0]:""};
  }
  const groupDefs=[
    ["初声风车","あいうえお"],["竹林邮路","かきくけこ"],["山涧回声","さしすせそ"],["灯塔小径","たちつてと"],["绳结渔村","なにぬねの"],["小镇花店","はひふへほ"],["木桥集市","まみむめも"],["夜空灯笼","やゆよ"],["潮声船坞","らりるれろ"],["最后一封","わをん"]
  ];
  function add(zone,title,ids,kind="morph",extra={}){
    const stop={n:stops.length,zone,title,ids,kind,...extra};stops.push(stop);return stop;
  }
  for(const k of [0,1])groupDefs.forEach(([title,str],i)=>add(k,(k?"镜中 · ":"")+title,[...(k?kata(str):str)]));
  for(let i=0;i<20;i+=5)for(const k of [0,1])add(2,`浊音 · ${script(k)} ${k?kata(voiced[i]):voiced[i]} 行`,voiced.slice(i,i+5).map(c=>k?kata(c):c),"mark");
  for(const k of [0,1])add(3,"半浊音 · "+script(k),voiced.slice(20).map(c=>k?kata(c):c),"mark");
  for(const k of [0,1])for(let i=0;i<twin.length;i+=3){
    const ids=twin.slice(i,i+3).map(x=>k?kata(x.h):x.h);
    add(4,`${ids[0][0]} 的三位搭档`,ids,"fuse");
  }
  const songs=[
    ["きって","邮票","き っ て","促音 っ 留一拍，先截住气，再发 て。","き"],
    ["がっこう","学校","が っ こ う","っ 先闭塞一拍，こう 的 o 再延长一拍。","が"],
    ["おばさん","阿姨","お ば さ ん","最后的拨音 ん 也独占一拍。","ん"],
    ["おばあさん","奶奶","お ば あ さ ん","ば 后延长一拍，再读 さ；别和阿姨混淆。","ば"],
    ["コーヒー","咖啡","コ ー ヒ ー","片假名长音符 ー 把前面的元音再延一拍。","コ"],
    ["アイス","冰淇淋","ア イ ス","每个大假名一拍，ア 和 イ 各自落地。","ア"],
    ["きゃ","拗音","きゃ","小写 ゃ 和前面的 き 合成一拍。","きゃ"],
    ["きや","两拍对照","き や","大写 や 自己占一拍。对比 きゃ 的一拍。","き"],
    ["カメラ","相机","カ メ ラ","三拍匀速，不要只重读第一拍。","カ"],
    ["ホテル","酒店","ホ テ ル","最后的 ル 同样是一拍。","ホ"],
    ["タクシー","出租车","タ ク シ ー","长音符把 シ 的 i 延长一拍。","シ"],
    ["きっぷ","车票","き っ ぷ","中间 っ 要留出一拍，不能跳过。","き"],
    ["ベッド","床","ベ ッ ド","小写的 ッ 也独占一拍。","ベ"],
    ["おおきい","大的","お お き い","おお 和 きい 分别写作两个同元音的拍。","お"],
    ["せんせい","老师","せ ん せ い","ん 单占一拍；せい 通常读成拉长的 e。","せ"]
  ].map(([word,zh,parts,note,id])=>({word,zh,parts:parts.split(" "),note,id}));
  const scenes=[
    ["海边便利店","今天好热，买一支冰淇淋。","アイス","冰淇淋","ice","ア",["コーヒー","タクシー"]],
    ["照相馆","想把岛上的风车拍下来，找一台相机。","カメラ","相机","camera","カ",["カレー","テレビ"]],
    ["车站咖啡屋","给值夜班的邮差点一杯咖啡。","コーヒー","咖啡","coffee","コ",["ミルク","ジュース"]],
    ["港口寻路","天色暗了，找一家酒店。","ホテル","酒店","hotel","ホ",["カメラ","バス"]],
    ["出站广场","赶不上末班车了，叫辆出租车。","タクシー","出租车","car","タ",["ホテル","バス"]],
    ["渔村食堂","店主说今天有新鲜的鱼。","さかな","鱼","fish","さ",["やさい","にく"]],
    ["村口邮局","给这封信买一枚邮票。","きって","邮票","mail","き",["きっぷ","かさ"]],
    ["登车之前","找到售票机上的「车票」。","きっぷ","车票","train","き",["きって","きつね"]],
    ["樱坂面包房","想买一块面包，读读橱窗的标签。","パン","面包","bread","パ",["ペン","ピアノ"]]
  ].map(([place,cue,word,zh,art,id,others])=>({place,cue,word,zh,art,id,others}));
  for(let i=0;i<songs.length;i+=5)add(5,"节奏列车 · "+(i/5+1),songs.slice(i,i+5).map(x=>x.id),"beat",{start:i});
  for(let i=0;i<scenes.length;i+=3)add(5,"岛上见习 · "+(i/3+1),scenes.slice(i,i+3).map(x=>x.id),"scene",{start:i});
  pairGroups.forEach((g,i)=>add(6,`侦探 · ${g.ids.join(" / ")}`,g.ids,"detect",{start:i}));
  locs.forEach(([title,subtitle,symbol,icon,x,y,color],zone)=>groups.push({title,subtitle,symbol,icon,x,y,color,zone,stops:stops.filter(s=>s.zone===zone)}));
  const pairOf=(id,other)=>pairGroups.find(p=>p.ids.includes(id)&&(!other||p.ids.includes(other)));
  const all=Object.keys(by);
  const jumbled=arr=>{const o=[...arr];for(let i=o.length-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[o[i],o[j]]=[o[j],o[i]]}return o};
  const choice=arr=>arr[Math.floor(Math.random()*arr.length)];
  function options(id,count,other=null,excludeHomonyms=true,preferred=[]){
    const c=by[id], conf=pairOf(id)?.ids||[], pool=all.filter(k=>by[k].k===c.k&&by[k].zone===c.zone);
    const out=[id];
    for(const item of [other,...jumbled(conf),...jumbled(preferred),...jumbled(pool),...jumbled(all)]){
      if(out.length===count)break;
      if(!by[item]||by[item].k!==c.k||out.includes(item))continue;
      if(excludeHomonyms&&out.some(k=>by[k].sound===by[item].sound||by[k].rom===by[item].rom))continue;
      out.push(item);
    }
    return jumbled(out);
  }
  return {by,groups,stops,all,pairGroups,pairOf,options,hira,kata,norm,levels,skills,songs,scenes,jumbled,choice,modes,forms,formText,script};
})();
