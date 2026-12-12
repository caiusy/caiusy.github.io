(()=>{'use strict';
const C=COURSE,A=E.all,main=document.getElementById('main'),key='kana-post.v1';
let s=E.blank(),persist=true;try{s=E.read(localStorage.getItem(key))}catch{persist=false}
let page='home',qt=null,result=null,revealed=false,group=-1,search='',offset=0,tab='k',unit=null,unitFeedback=null,transcript=false,pairIdx=0,doneTitle='',doneCount=0,toastTimer,modeTemp='auto';
function save(){try{localStorage.setItem(key,JSON.stringify(s))}catch{persist=false;msg('浏览器未允许保存进度。本次仍可练习；关闭后记录可能丢失。')}}
function esc(x){return String(x??'').replace(/[&<>"']/g,v=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[v]))}
const ja=x=>'<span lang="ja">'+esc(x)+'</span>',tag=x=>'<span class="stamp">'+esc(x)+'</span>',btn=(a,t,cls='outline',v='')=>'<button type="button" class="'+cls+'" data-action="'+a+'" data-v="'+esc(v)+'">'+t+'</button>',go=(r,t,cls='outline')=>'<button data-route="'+r+'" class="'+cls+'">'+t+'</button>',speakbtn=(txt,label='▷ 听日语',cls='tiny')=>btn('speak',label,cls,txt),head=(en,h,p)=>'<div class="pagehead"><div class="eyebrow"><i></i>'+en+'</div><h1>'+h+'</h1><p>'+p+'</p></div>',tile=(route,badge,title,sub,action=null,v='')=>'<button class="cardlink" '+(action?'data-action="'+action+'" data-v="'+esc(v)+'"':'data-route="'+route+'"')+'><span class="badge">'+badge+'</span><span class="arrow">↗</span><b>'+title+'</b><small>'+sub+'</small></button>';
function msg(text){const toast=document.getElementById('toast');toast.textContent=text;clearTimeout(toastTimer);toastTimer=setTimeout(()=>toast.textContent='',6500)}
function hashGo(r,focus=true,fromHistory=false){if(!['home','kana','words','route','review','about','study','unit','done','pair','gallery'].includes(r))r='home';if(r==='study'&&!s.session)r='home';if(r==='unit'&&!unit)r='route';if(r==='done'&&!doneTitle)r='home';if(location.hash!=='#'+r){history[fromHistory||!location.hash?'replaceState':'pushState'](null,'','#'+r)}page=r;render();if(focus){window.scrollTo(0,0);main.focus({preventScroll:true})}}
const resume=()=>s.session?btn('resume','继续上次 · '+(s.session.pos+1)+'/'+s.session.ids.length,'btn'):btn('daily','开始今天的小课 →','btn');
const counts=type=>Object.keys(s.cards).filter(k=>A[k]?.type===type).length;
const tabs=(items,val,a)=>'<div class="filters">'+items.map(([v,n])=>btn(a,n,'chip '+(String(v)===String(val)?'sel':''),v)).join('')+'</div>';
const toKana=rom=>C.kana.find(y=>y.rom===rom);
function kana(){let out=head('LETTERPRESS / 01','假名字形室','哪两个字总打架，就先练那一对。认得平假名的话，直接把它当片假名的声音提示。')+tabs([['k','片假名'],['h','平假名'],['pairs','易混对照'],['extra','浊音、拗音与节拍']],tab,'kanatab');
if(tab==='pairs')return out+'<div class="list">'+KPAIRS.map((p,i)=>btn('pair','<span><b class="jp">'+p[0]+' ／ '+p[1]+'</b><small>'+p[2]+'</small></span><span>→</span>','row',i)).join('')+'</div>';
if(tab==='extra')return out+typingGuide()+C.extra.map((x,i)=>'<section class="panel"><h2>'+x[0]+'</h2><p>'+x[1]+'</p><details><summary>展开读音表</summary><div class="kana-row">'+x[2].split(' ').map(y=>{const[g,r]=y.split('/');return btn('speak','<b lang="ja">'+g+'</b><small>'+r+(i<2?' · '+C.toK(g):'')+'</small>','key',g)}).join('')+'</div></details></section>').join('');
out+=typingGuide();const arr=C.kana,part=tab==='h'?'h':'k';
out+='<div class="panel"><div class="toolbar"><div><span class="stamp">小份练习</span><h2>'+(part==='k'?'从熟悉的声音出发':'先认 あ・い・う')+'</h2></div>'+btn('starter',part==='k'?'ア・イ・ス 小课 →':'あ・い・う 小课 →','btn',part)+'</div></div>';
const starts=[0,5,10,15,20,25,30,35,38,43],ends=[5,10,15,20,25,30,35,38,43,46],names=['元音','K 行','S 行','T 行','N 行','H 行','M 行','Y 行','R 行','W 行与拨音'];
return out+'<div class="list">'+starts.map((start,i)=>{const a=arr.slice(start,ends[i]);return '<section class="panel" style="margin:0"><div class="toolbar"><b>'+names[i]+'</b>'+btn('rowstudy','练本组','tiny',part+','+start+','+ends[i])+'</div><div class="kana-row">'+a.map(y=>btn('single','<b lang="ja">'+y[part]+'</b><small>'+y.rom+'</small>','key',part+y.i)).join('')+'</div></section>'}).join('')+'</div>'}
function words(){const filtered=C.words.filter(w=>(group<0||w.g===group)&&(!search||[w.j,w.read,w.zh].some(x=>x.toLowerCase().includes(search.toLowerCase()))));if(offset>=filtered.length)offset=0;
return head('WORD ARCHIVE / 02','生活词库',C.words.length+' 个原创整理的词、短语与计数例，按 '+C.groups.length+' 个主题分开。它是 N5 核心学习与生活延伸选词，不是官方考纲。')+btn('wordgallery','先看：插画词卡精选 ↗','outline')+'<div class="filters"><label for="query">查词</label><input id="query" type="search" placeholder="如：水、みず、喝水" value="'+esc(search)+'"><label for="group">主题</label><select id="group"><option value="-1">所有主题</option>'+C.groups.map(x=>'<option value="'+x.i+'" '+(group===x.i?'selected':'')+'>'+x.title+'</option>').join('')+'</select></div><div class="toolbar"><p class="tinytext">找到 '+filtered.length+' 条 · 点一个查看记法</p>'+(filtered.length?btn('wordbatch','本页练 5 张','tiny'):'')+'</div><div id="wordrows" class="list">'+filtered.slice(offset,offset+16).map(w=>btn('single','<span><b lang="ja">'+esc(w.j)+'</b><small lang="ja">'+esc(w.read)+'</small></span><span>'+esc(w.zh)+'</span>','row',w.id)).join('')+'</div>'+(!filtered.length?'<p class="note">没有匹配项。试试日文写法、假名或一个中文关键词。</p>':'')+'<div class="filters">'+(offset?btn('prevwords','← 上一页','tiny'):'')+(offset+16<filtered.length?btn('morewords','下一页 →','tiny'):'')+'</div>'}
function route(){return head('FIELD GUIDE / 03','从会认字，到读懂一句话','沿顺序走，也可以跳过已会的。N5 不只考词义，还需要读短文、听慢速对话。')+'<div class="tiles">'+tile('kana','01','假名与节拍','片假名、平假名 → 长音、促音')+tile('words','02','生活词汇','从一小组常用词开始')+tile('review','03','提取与复习','看字、反向、遮住想、听音')+'</div><div class="sectionhead"><div><div class="eyebrow"><i></i>GRAMMAR NOTES</div><h2>用一句话学语法</h2></div></div><div class="list">'+C.lessons.map((x,i)=>btn('unit','<span><b>'+String(i+1).padStart(2,'0')+'　'+x.title+'</b><small>'+esc(x.rule)+'</small></span><span>'+(s.modules['g'+i]?'✓':'→')+'</span>','row','g'+i)).join('')+'</div><div class="sectionhead"><div><div class="eyebrow"><i></i>READ & LISTEN</div><h2>短文与听力</h2></div></div><div class="list">'+C.drills.map((x,i)=>btn('unit','<span><b>'+x.type+'　'+x.title+'</b><small>'+(x.type==='听'?'先听再选，可切文字':'读一则生活消息')+'</small></span><span>'+(s.modules['d'+i]?'✓':'→')+'</span>','row','d'+i)).join('')+'</div><p class="note">下一步：用<a href="https://www.jlpt.jp/e/samples/forlearners.html" target="_blank" rel="noopener">官方样题</a>感受真实题型；本站微课不是完整模拟考。</p>'}
function review(){const due=E.due(s);return head('RETURN MAIL / 04','复习收件箱','能想起来，再隔久一点见；想不起来，明天再见。不会扣分。')+'<section class="panel"><div class="toolbar"><div>'+tag('DUE TODAY')+'<h2>'+due.length+' 张卡等你取回</h2></div>'+(due.length?btn('due','练到期卡 →','btn'):s.session?btn('resume','继续上次练习 →','btn'):btn('daily','去做一小课 →','btn'))+'</div><p class="sub">'+(due.length?'这次最多取 5 张，其余留在收件箱。':'今天没有到期卡。刚学的新卡从明天开始复习。')+'</p></section><section class="panel"><h2>我的练习偏好</h2><p class="tinytext">日常小课优先加入哪类新卡？已到期的卡仍优先出现。</p>'+tabs([['k','片假名'],['h','平假名'],['w','词汇']],s.pref,'pref')+'<p class="tinytext">要用哪种方式提取记忆？听辨不可用时可以切换文字。</p>'+tabs([['auto','交替练习'],['direct','看字辨认'],['reverse','反向选择'],['recall','遮住自答'],['sound','听音辨认']],s.mode,'mode')+'</section><p class="tinytext">间隔按当地日期计算：自评或作答后约 1、3、7、14、30 天再访；这是本工具的练习安排，不是记忆保证。清除浏览器数据会清除进度。</p>'}
function about(){return head('COLOPHON','这间小邮局','一套为中文母语初学者设计的轻量练习。无需账号。')+'<section class="panel sources"><h2>哪些是事实，哪些是记忆钩子？</h2><p>平假名和片假名都是正式文字，用途不同。片假名常用于外来语、拟声词和强调。字形故事、图像和近音联想是本站原创提示，不是历史词源，也不能代替听日语。</p><ul><li><a href="https://rec.aynu.org/ja/characters/jibo">古记录数据库 · 假名字母对照</a>：本工具在 46 张片假名卡中标出通行的参考字母，也注明有争议或不明确的字。它们是字形来源，不是现代汉语读音表。</li><li><a href="https://www.jpf.go.jp/j/kansai/clip/kanamemoryhint/">国际交流基金 · Kana Memory Hint</a>：更多图像与发音学习资源。</li><li><a href="https://www.irodori.jpf.go.jp/starter/audio/lesson01.html">《彩》入门第 1 课音频</a>：听真人录音、练习日常问候。</li><li><a href="https://www.jlpt.jp/e/about/levelsummary.html">JLPT 等级说明</a>、<a href="https://www.jlpt.jp/e/faq/">常见问题</a>及<a href="https://www.jlpt.jp/e/samples/forlearners.html">官方样题</a>。本站的 '+C.words.length+' 个词条包含实用延伸，不是官方发布的固定词表。</li></ul><h2>声音和学习记录</h2><p>基础假名真人录音来自 Lingua Libre 的 Fukujinzuke（<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>）。557 个词条使用 Tofugu 和 WaniKani 的真人录音（CC BY-SA 4.0）。词语和句子也收录了标为「合成」的 Open JTalk · Mei 示范（MMDAgent / 名古屋工业大学，CC BY 3.0），不作为标准音调考核。所有音频都直接从本站播放，不用安装系统语音。没有收录的词句会标为「暂无录音」，听辨题可用文字练习。<a href="audio-credits.html">录音出处与授权</a>。试听：'+speakbtn('あ','▷ 听 あ')+'</p><p>进度存在当前浏览器本站的本地存储中，没有账号、排行榜或上传学习记录的接口。换浏览器或清理数据不会同步。本站原创编排中文释义、场景记法、测验及字形简图，录音的来源与许可见上方清单。</p></section>'}
const memoKey='kana-post.associations.v1';let memo={};try{const prev=JSON.parse(localStorage.getItem(memoKey)||'{}');if(prev&&typeof prev==='object'&&!Array.isArray(prev))memo=prev}catch{}
function notebook(c){return '<details class="personal"><summary>✎ 我的联想：给这张卡写一句</summary><p>写自己的画面或近音，不作为词源或标准读法。只保存在当前浏览器。</p><label for="mypicture">我的提示（最多 160 字）</label><textarea id="mypicture" maxlength="160" rows="2" placeholder="例如：我家门口那把咔一下弹开的雨伞">'+esc(memo[c.id]||'')+'</textarea>'+btn('savememo','保存我的提示','tiny',c.id)+'</details>'}
function rhythmHint(c){const m=art.mora(c.read),h=[];if(m.includes('っ')||m.includes('ッ'))h.push('小「っ／ッ」停一拍，别念成独立的 tsu');if(m.includes('ん')||m.includes('ン'))h.push('「ん／ン」独占一拍');if(m.includes('ー'))h.push('每条「ー」把前一元音延长一拍');if(m.some(x=>x.length>1))h.push('相连的小假名与前字合成同一拍');return h.length?h.join('；')+'。':'先拍出 '+m.length+' 下，再把每个格子的声音放进去。'}

const art=ATELIER,ssvg=(path,alt='',accent='#f7a65b')=>'<svg viewBox="0 0 96 96" role="img" aria-label="'+esc(alt)+'"><circle cx="49" cy="49" r="38" fill="'+accent+'"/><path d="'+path+'" fill="none" stroke="#234566" stroke-width="3.6" stroke-linecap="round" stroke-linejoin="round"/></svg>';
const marker=(a,b)=>'<span class="kicker"><i></i>'+a+' <em>/</em> '+b+'</span>';
let pairHidden=false, tappedSound=false;
function newHome(){const first=!s.session&&!Object.keys(s.cards).length&&s.pref==='k',today=s.events[E.day()]||0;
return '<section class="feature"><div class="feature-copy">'+marker('KANA PRESS','图像记忆专刊')+'<div class="issue">VOL. 01 <span>✦</span> 假名画报</div><h1>'+(s.session?'上一封信，<br><i>接着读。</i>':first?'把假名，<br><i>记成一幅画。</i>':today?'练过的字，<br><i>留在记忆里。</i>':'用几分钟，<br><i>收一封日语。</i>')+'</h1><p>'+(s.session?'上次停下的位置还在。看图找出形状，再盖住提示回想。':first?'第一站，街角冰淇淋店。把 ア・イ・ス 认成三个画面，再试着自己读出招牌。':'从一张图、一个词开始。先取回到期的记忆，再加一点新鲜的。')+'</p><div class="launch">'+resume()+'<small>看图联想 → 指尖描字 → 遮住回想</small></div></div><figure class="coverprint"><img src="postcard.svg?v=paper3" width="640" height="410" alt="海边冰淇淋店的彩色明信片，店头招牌写着 アイス"><figcaption><span>旅のはがき&nbsp; 01</span> 冰淇淋店的招牌 <i>✦</i></figcaption></figure></section>'+
'<section class="quickdeck" aria-label="象形练习">'+btn('atlas','<b lang="ja">あ</b><span>平假名图卡</span>','deckentry','h')+btn('atlas','<b lang="ja">ア</b><span>片假名图卡</span>','deckentry','k')+btn('pair','<b lang="ja">シツ</b><span>易混字对照</span>','deckentry','0')+'</section><section class="counter"><div class="counter-head"><div>'+marker('FIELD NOTES','形近字练习')+'<h2>先分清这一组</h2></div>'+btn('wordgallery','单词画片 ↗','paper-link')+'</div><div class="shelves">'+
 [['ぬめ','右下有没有扣？'],['ねれわ','打结、甩尾还是圆肚？'],['るろ','尾巴有没有卷起来？']].map(([group,hint])=>btn('contrast','<span class="shelf-art">'+ssvg(HPICTURES[C.kana.find(x=>x.h===group[0]).i][4],hint,'#ffe5a8')+'</span><span class="shelf-copy"><b lang="ja">'+[...group].join(' ・ ')+'</b><span>'+hint+'</span></span>','shelf contrast',group)).join('')+'</div></section><section class="record"><div>'+marker('POSTMARK','练习邮戳')+'</div><span>平假名 <b>'+counts('h')+'/46</b></span><span>片假名 <b>'+counts('k')+'/46</b></span><span>词卡 <b>'+(counts('w')+counts('p'))+'</b></span><span>待复习 <b>'+E.due(s).length+'</b></span>'+go('route','去 N5 路线 ↗','paper-link')+'</section>'}
function typing(x){
 const keys={し:'shi / si',ち:'chi / ti',つ:'tsu / tu',ふ:'fu / hu',を:'wo',ん:'nn'};
 return '<span class="typing">输入法 <kbd>'+esc(keys[x.h]||x.rom)+'</kbd></span>';
}
function typingGuide(){
 return '<details class="typeguide"><summary>罗马字怎么打？</summary><p>切到日语罗马字输入。读音和按键有时不同，片假名可用输入法转换。</p><p>を／ヲ 读 o，打 wo。ん／ン 单独输入打 nn。ぢ 与 じ 通常都读 ji，分别打 di 和 ji。づ 与 ず 通常都读 zu，分别打 du 和 zu。</p><p>きゃ → kya　がっこう → gakkou<br>コーヒー → ko-hi-（长音用减号）</p></details>';
}
function newPair(){const p=KPAIRS[pairIdx],tips=art.cuePairs[pairIdx],geo=art.pairGeo[pairIdx],hide=pairHidden;return '<section class="pairstory">'+marker('SPOT THE DIFFERENCE','易混字侦探')+'<div class="pairtitle"><div><h1>'+tips[0]+'</h1><p>'+p[2]+'。看示意图里<strong>珊瑚色的关键笔</strong>，再遮住读音。</p></div><span class="movie">PLATE '+String(pairIdx+1).padStart(2,'0')+' / 08</span></div><div class="diptych">'+p.slice(0,2).map((j,i)=>{const x=C.kana.find(z=>z.k===j);const pp=geo[i];return '<article class="plate plate-'+i+'"><div class="platehead"><small>'+['A','B'][i]+' / 形状示意</small><span lang="ja">'+j+'</span></div><svg viewBox="0 0 96 96" role="img" aria-label="'+esc(p[2])+'，'+j+' 的关键笔"><path d="M10 48H86M48 9V87" stroke="#9ba7a8" stroke-width=".9" stroke-dasharray="2 3"/><path d="'+pp[0]+'" class="pa"/><path d="'+pp[1]+'" class="pb"/>'+(pairIdx<2?'<circle cx="'+(i===0?(pairIdx===1?77:25):(pairIdx===1?24:77))+'" cy="'+(i===0?(pairIdx===1?19:72):(pairIdx===1?72:20))+'" r="3.2" fill="#fff6db" stroke="#a9452c" stroke-width="1.5"/>':'')+'</svg><div class="platecap">'+(hide?'<b>读什么？</b><span>先自己说一遍</span>':'<b>'+esc(x.rom)+' <em>/</em> '+ja(x.h)+'</b><span>'+esc(tips[i+1])+'</span>'+typing(x)+speakbtn(x.h,'▷ 听 '+esc(x.rom),'paper-link'))+'</div></article>'}).join('')+'</div><p class="caption">'+(pairIdx<2?'空心点标出长笔起点。':'珊瑚色只标本组区分点，不是完整笔顺。')+' '+esc(p[3])+'</p><div class="actions">'+btn('blindpair',hide?'翻开读音和联想':'盖住读音和联想','outline')+btn('pairtest','认字形','btn',pairIdx)+btn('pairlisten','听音选字','outline',pairIdx)+'</div><section class="examplebank"><h2>把差别放回真词</h2><p>认出目标字，再听整个词。</p>'+[0,1].map(i=>'<div><strong lang="ja">'+esc(p[i?6:4])+'</strong><span>'+esc(p[i?7:5])+'</span>'+speakbtn(p[i?6:4],'▷ 听词','tiny')+'</div>').join('')+'</section><div class="actions">'+btn('pairnext','下一组易混字 →','tiny')+btn('kanatab','选其他组','paper-link','pairs')+'</div></section>'}
function soundBlocks(word,i){return '<div class="beat" aria-label="逐拍分组">'+art.mora(word).map((w,n)=>'<span class="'+(n===i?'on':'')+'" lang="ja">'+esc(w)+'</span>').join('')+'</div>'}
function pictureSketch(c,path,name){
 const marks={ぬ:[66,70,11],ね:[65,69,10],る:[49,70,11],ほ:[58,18,12],ま:[48,13,8],め:[72,72,10],ろ:[48,79,10]};
 const mark=marks[c.j];
 const svg=ssvg(path,name,c.type==='h'?'#b0dbcd':'#ffc27e');
 if(!mark)return svg;
 const [x,y,r]=mark;
 const dots=c.j==='ぬ'?'<circle cx="64" cy="70" r="1.5"/><circle cx="69" cy="70" r="1.5"/>':'';
 return svg.replace('<path','<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="#ffb579"/>'+dots+'<path');
}
function pictureCard(c){
 const h=c.type==='h',x=C.kana[c.i],m=KMEM[c.i],pic=HPICTURES[c.i];
 const [,title,story,reading,path]=pic;
 const word=h&&C.words.find(w=>w.read===reading);
 const [sample,meaning,at]=h?[reading,word?.zh||'吃面包',reading.indexOf(c.j)+1]:art.signs[c.i];
 const clip=word?word.j+'|'+word.read:sample;
 const clue=h?story:m[2],name=h?title:m[1];
 const close=['ぬめ','ねれわ','るろ','はほ','まよ','いり','さき','あお','ちさ','うら','くへ','しつ'];
 const family=h?close.find(group=>group.includes(c.j)):KPAIRS.find(p=>p.slice(0,2).includes(c.j))?.slice(0,2);
 const compare=family?'<div class="compare"><b>对照听</b>'+[...family].map(j=>{
   const z=C.kana.find(k=>k[c.type]===j);
   return speakbtn(z.h,ja(j)+' '+z.rom,j===c.j?'tiny here':'tiny');
 }).join('')+'</div>':'';
 return '<section class="picture" data-step="see">'+
 '<div class="folio"><b>'+(h?'平假名':'片假名')+' · 象形联想</b><span>'+String(c.i+1).padStart(2,'0')+' / 46</span></div>'+
 '<div class="artlesson"><div class="letter-block"><span lang="ja">'+c.j+'</span><strong>'+c.read+' · '+ja(c.bridge)+'</strong>'+speakbtn(x.h,'▷ 听读音','paper-link')+'</div>'+
 '<figure class="sketch">'+pictureSketch(c,h?path:m[3],name)+'<figcaption>'+esc(name)+'</figcaption></figure></div>'+
 '<div class="picture-copy"><h2>'+esc(name)+'</h2><p>'+esc(clue)+'</p>'+
 (memo[c.id]?'<p class="personalcue">我的联想 · '+esc(memo[c.id])+'</p>':'')+'</div>'+
 '<div class="practicecue" aria-live="polite"></div>'+
 '<div class="steps">'+[['see','看图'],['draw','描一遍'],['hide','只看字']].map(([v,t],i)=>btn('picturestep',t,'phase',v)).join('')+'</div>'+
 '<div class="detailsheet">'+compare+
 '<section class="realword"><small>放进'+(c.j==='を'?'句子':'词里')+' · '+esc(meaning)+'</small><div class="spoken">'+soundBlocks(sample,Number(at)-1)+speakbtn(clip,'▷ 听'+(c.j==='を'?'句子':'词'),'tiny')+'</div></section>'+
 '<details class="explain"><summary>拆形与输入法</summary><p>'+esc(c.shape)+'</p>'+typing(x)+'<p>图画只用来联想，字形以左侧印刷字为准。'+(!h&&m[0]!=='—'?'参考字母：'+esc(m[0])+'。':'')+'</p></details></div></section>';
}
function pictureStep(b,v){
 const card=b.closest('.picture');
 card.dataset.step=v;
 card.querySelectorAll('.phase').forEach(el=>el.setAttribute('aria-pressed',String(el===b)));
 card.querySelector('.practicecue').textContent= v==='hide'?'读出这个字，再点「看图」核对。':v==='draw'?'用手指沿着浅色字描一遍，边描边读。':'';
 card.querySelector('canvas')?.remove();
 if(v!=='draw')return;
 const pad=document.createElement('canvas');
 pad.width=pad.height=600;
 pad.setAttribute('aria-label','指尖描字区');
 card.querySelector('.letter-block').append(pad);
 const ctx=pad.getContext('2d');
 ctx.lineWidth=23;ctx.lineCap=ctx.lineJoin='round';ctx.strokeStyle='#ae492e';
 function point(e){const r=pad.getBoundingClientRect();return [(e.clientX-r.left)*600/r.width,(e.clientY-r.top)*600/r.height]}
 pad.onpointerdown=e=>{pad.setPointerCapture(e.pointerId);ctx.beginPath();ctx.moveTo(...point(e))};
 pad.onpointermove=e=>{if(pad.hasPointerCapture(e.pointerId)){ctx.lineTo(...point(e));ctx.stroke()}};
}
function newCard(c){if(c.type==='h'||c.type==='k')return pictureCard(c);
const sample=C.samples[c.j],v=art.special[c.j],grp=c.type==='p'?'词组明信片':C.groups[c.g].title,scene=v?v[1]:(c.hint||sample?.[0]||(C.groups[c.g]?.hint||'用自己的真实经历提取这个词。')),g=v?v[0]:'书';return marker('WORD PRINT',grp)+'<div class="wordprint"><div><div class="wordbig" lang="ja">'+esc(c.j)+'</div><b>'+esc(c.zh)+'</b><div>'+speakbtn(c.j+'|'+c.read,'▷ 听这个词','paper-link')+'</div></div><figure>'+ssvg(art.ico[g],v?'场景插图':'词汇笔记','#f4cb77')+'</figure></div><div class="memorylines"><div><i>01</i><section><b>按拍子拆开读</b>'+soundBlocks(c.read,-1)+'<p>'+esc(rhythmHint(c))+'</p></section></div><div><i>02</i><section><b>'+(v?'画面联想':'场景练习')+'</b><p>'+esc(scene)+'</p></section></div><div><i>03</i><section><b>不看词，想一想</b><p>'+esc(v?v[2]:'如果刚才那个场景需要说“'+c.zh+'”，你能用日语读出来吗？')+'</p></section></div></div>'+(c.origin?'<p class="tinytext">'+esc(c.origin)+'</p>':'')+(sample?.[1]?'<div class="realword">'+ja(sample[1])+' '+speakbtn(sample[1],'▷ 听例句')+'<p>'+esc(sample[2])+'</p></div>':'')}
function gallery(){const picks=['傘','猫','駅','水','学校','図書館','電車','切手','牛乳','飛行機','コーヒー','アイス'];return head('ILLUSTRATED WORDS / 特选','单词画片','选择一张开始。先看图、分拍，再盖住读音从场景里把词找回来。')+'<div class="gallery">'+picks.map((j,i)=>{const c=C.words.find(x=>x.j===j)||Object.values(A).find(x=>x.j===j);if(!c)return '';const v=art.special[j];return '<button data-action="single" data-v="'+c.id+'" class="wordtile wt'+(i%4)+'"><span>'+ssvg(art.ico[v[0]],'场景：'+c.zh,i%2?'#f9d79a':'#dfebc8')+'</span><strong lang="ja">'+j+'</strong><small>'+esc(c.zh)+'</small><i>↗</i></button>'}).join('')+'</div><div class="actions">'+go('words','打开完整生活词库 →','btn')+'</div>'}

function currentMode(ss){if(ss.mode!=='auto')return ss.mode;return ['direct','reverse','recall','direct','reverse'][ss.pos%5]}
function study(){const ss=s.session;if(!ss)return newHome();const c=A[ss.ids[ss.pos]],kana='hk'.includes(c.type);
let out='<div class="sessiontop" tabindex="-1" role="group" aria-label="小课进度"><div class="toolbar"><div><div class="eyebrow"><i></i>SMALL SESSION</div><strong>'+esc(ss.label)+'</strong></div>'+btn('pause','先休息','tiny')+'</div><div class="progress" role="progressbar" aria-label="本组进度" aria-valuenow="'+(ss.pos+1)+'" aria-valuemin="1" aria-valuemax="'+ss.ids.length+'"><i style="width:'+((ss.pos+1)/ss.ids.length*100)+'%"></i></div><div class="meta">第 '+(ss.pos+1)+' / '+ss.ids.length+' 张 · '+(ss.phase==='learn'?'先认识':'试着想起来')+'</div></div><article class="card">';
if(ss.phase==='learn')return out+newCard(c)+notebook(c)+'<hr class="divider"><div class="actions">'+btn('quiz','盖住提示，试一下 →','btn')+btn('skip','先跳过','tiny')+'</div></article>';
const requested=ss.override||currentMode(ss),spoken=kana?(c.type==='k'?c.bridge:c.j):c.j+'|'+c.read;
const noClip=requested==='sound'&&!audioPath(spoken),mode=noClip?'direct':requested;if(!qt)qt=recoverQuestion(ss,mode,c);
if(noClip)out+='<p class="note">这张卡还没有站内录音，本题改为看字辨认。</p>';
out+=tag(mode==='sound'?'听音练习':kana?'假名练习':c.type==='p'?'第一封词卡':C.groups[c.g].title)+'<h2 class="study-title" tabindex="-1">'+qt.question+'</h2>';
if(mode==='sound')out+=speakbtn(kana?(c.type==='k'?c.bridge:c.j):c.j+'|'+c.read,'▷ 播放 / 重听','btn')+' '+btn('textmode','不方便听，换文字','tiny')+'<p class="tinytext">没听清就再播一次，不计次数。</p>';
else out+='<div class="'+(kana?'glyph':'wordbig')+'" lang="'+(mode==='reverse'&&!kana?'zh-CN':'ja')+'">'+esc(qt.prompt)+'</div>';
if(!result&&mode==='recall'&&!revealed)out+='<p class="sub">先自己说出来，不需要输入。想好再翻开。</p>'+btn('reveal','翻开答案','btn');
else if(mode==='recall'&&revealed){out+='<div class="feedback" id="answer-feedback" tabindex="-1">参考答案：<b>'+esc(qt.answer)+'</b>'+(!kana?' · '+ja(c.read):'')+'</div><div class="actions">'+btn('mark','想起来了 →','btn','1')+btn('mark','还想再练','outline','0')+'</div>'}
else out+='<div class="options">'+qt.opts.map((v,i)=>{
 if(!result)return btn('answer',esc(v),'option',i);
 const right=v===qt.answer,picked=i===result.pick,label=right?(picked?'✓ 选对了':'✓ 正确答案'):picked?'× 你选的':'';
 return '<div class="option locked '+(right?'right':picked?'miss':'')+'"><span>'+esc(v)+'</span>'+(label?'<small>'+label+'</small>':'')+'</div>'
}).join('')+'</div>';
if(result){out+='<div id="answer-feedback" tabindex="-1" class="feedback '+(result.good?'':'warm')+'"><b>'+(result.good?'答对了。':'再认一次：'+esc(qt.answer)+'。')+'</b> '+esc(c.j)+' · '+esc(c.read)+(kana?'':' · '+esc(c.zh))+(result.good?'':'<br><small>你选的是 '+esc(qt.opts[result.pick])+'。这张卡明天再练。</small>')+'</div>'+btn('advance',ss.pos+1===ss.ids.length?'收好这一组 →':'下一张 →','btn')}
else if(mode!=='recall'||!revealed)out+='<p>'+btn('skip','这张先跳过','tiny')+'</p>';return out+'</article>'}
function lesson(){const t=unit.id[0],i=Number(unit.id.slice(1)),x=t==='g'?C.lessons[i]:C.drills[i],listen=t==='d'&&x.type==='听';let o=head(t==='g'?'GRAMMAR NOTE':listen?'LISTENING POST':'READING ROOM',x.title,t==='g'?x.rule:(listen?'先听一遍，不急着选。':'读完这段生活小消息，再看问题。'))+'<div class="card">';
if(t==='g')o+='<p>'+esc(x.hint)+'</p><div class="hint"><b>例句</b>'+ja(x.j)+' '+speakbtn(x.j)+'<br>'+esc(x.zh)+'</div>';
else if(listen){if(audioPath(x.body))o+=speakbtn(x.body,'▷ 听这段话','btn')+' '+btn('transcript',transcript?'收起原文':'改用文字 / 看原文','tiny')+(transcript?'<p class="hint" lang="ja">'+esc(x.body)+'</p>':'');
else o+='<p class="note">这段话暂无站内录音，先读原文，再选答案。</p><p class="hint" lang="ja">'+esc(x.body)+'</p>';}else o+='<p class="hint" lang="ja">'+esc(x.body)+'</p>';
o+='<h2>'+esc(x.q)+'</h2>'+(unitFeedback?'<div class="feedback '+(unitFeedback.good?'':'warm')+'">'+(unitFeedback.good?'对了。':'答案：'+esc(x.opts[0])+'。')+' '+esc(x.why)+'</div><div class="actions">'+go('route','回到路线 →','btn')+btn('redo','再做一次','tiny')+'</div>':'<div class="options">'+unit.opts.map((v,i)=>btn('unitanswer',esc(v),'option',i)).join('')+'</div>');return o+'</div>'}
function render(){stopAudio();main.innerHTML=({home:newHome,kana,pair:newPair,gallery,words,route,review,about,study,unit:lesson,done:()=>head('DELIVERED / 投递成功',doneCount?'这一小封，寄到了。':'这组先放下。',doneCount?'刚练过 '+doneCount+' 张。不用现在再背一遍，下次到期再收。':'跳过不算答错，准备好时随时回来。')+'<div class="panel"><div class="actions">'+go('home','回到今日','btn')+btn('kanatab','看看易混字','tiny','pairs')+go('words','翻翻词库','tiny')+'</div></div>'}[page]||newHome)();labelAudio();speedControl();main.querySelectorAll('.phase').forEach(el=>el.setAttribute('aria-pressed',String(el.dataset.v==='see')));document.querySelectorAll('nav button').forEach(b=>{if(b.dataset.route===(page==='pair'?'kana':page==='unit'?'route':page==='gallery'?'words':page))b.setAttribute('aria-current','page');else b.removeAttribute('aria-current')});document.getElementById('review-dot').textContent=E.due(s).length||'';if(!persist)main.insertAdjacentHTML('beforeend','<p class="note">当前无法永久保存；你仍可以完成本次练习。</p>')}
const dialog=document.getElementById('switch-lesson');let pendingStart=null;
function begin(ids,label,mode,q){if(!E.start(s,ids,label,mode,q)){msg('暂时没有这类新卡；可以选择其他主题或复习已练卡。');return}clearAnswer();qt=result=null;revealed=false;save();hashGo('study')}
function start(ids,label,mode=s.mode,q=false){
 if(!ids.some(id=>A[id])){msg('暂时没有可练的卡，试试其他主题或复习已练卡。');return}
 if(!s.session){begin(ids,label,mode,q);return}
 const prev=s.session;
 if(prev.mode===mode&&prev.onlyQuiz===q&&prev.ids.join(',')===ids.join(',')){hashGo('study');return}
 const current=prev.label+'（第 '+(prev.pos+1)+' / '+prev.ids.length+' 张）';
 const detail='当前是「'+current+'」。改练「'+label+'」会替换这组未完成的练习，已经收好的卡和笔记不受影响。';
 if(typeof dialog.showModal!=='function'){if(window.confirm(detail+' 要改练吗？'))begin(ids,label,mode,q);return}
 pendingStart={ids,label,mode,q};dialog.querySelector('[data-detail]').textContent=detail;
 dialog.showModal();dialog.querySelector('[data-decision="keep"]').focus();
}
dialog.addEventListener('close',()=>{
 const next=pendingStart,decision=dialog.returnValue;pendingStart=null;dialog.returnValue='';
 if(!next)return;
 if(decision==='switch')begin(next.ids,next.label,next.mode,next.q);
 else if(decision==='resume')hashGo('study')
});
const answerKey='kana-post.quiz-tab.v1';
function answerSignature(ss){return JSON.stringify([ss.ids,ss.pos,ss.label,ss.override||ss.mode,ss.phase])}
function clearAnswer(){try{sessionStorage.removeItem(answerKey)}catch{}}
function rememberAnswer(ss){try{sessionStorage.setItem(answerKey,JSON.stringify({sig:answerSignature(ss),q:qt,pick:result?.pick,revealed}))}catch{}}
function recoverQuestion(ss,mode,c){
 const fresh=E.cardquiz(c.id,mode,ss.ids);
 try{const prev=JSON.parse(sessionStorage.getItem(answerKey)||'null');
 if(prev?.sig!==answerSignature(ss)||prev.q?.question!==fresh.question||prev.q?.prompt!==fresh.prompt||prev.q?.answer!==fresh.answer)return fresh;
 const opts=prev.q.opts;
 if(!Array.isArray(opts)||opts.length!==fresh.opts.length||opts.some(x=>typeof x!=='string'||x.length>300)||(!opts.includes(fresh.answer)&&mode!=='recall'))return fresh;
 if(Number.isInteger(prev.pick)&&prev.pick>=0&&prev.pick<opts.length)result={pick:prev.pick,good:opts[prev.pick]===fresh.answer};
 revealed=mode==='recall'&&prev.revealed===true;
 return {...fresh,opts};
 }catch{return fresh}
}
function focusAt(selector,top=false){const el=main.querySelector(selector)||main;el.focus({preventScroll:true});
 if(top)window.scrollTo(0,0);else el.scrollIntoView({block:'nearest'})}
function advance(good,skip=false){const ss=s.session;if(!ss)return;if(!skip){E.record(s,ss.ids[ss.pos],good);ss.marked++}ss.pos++;clearAnswer();qt=result=null;revealed=false;delete ss.override;if(ss.pos>=ss.ids.length){doneTitle=ss.label;doneCount=ss.marked;s.session=null;save();hashGo('done')}else{ss.phase=ss.onlyQuiz?'quiz':'learn';save();render();focusAt('.sessiontop',true)}}
// A clip is a whole recorded reading, never a concatenation of kana.
function audioPath(text){const map=window.KANA_AUDIO||{},v=String(text||'').normalize('NFKC'),h=v.replace(/[ァ-ヶ]/g,c=>String.fromCharCode(c.charCodeAt(0)-96));const lex=window.KANA_WORD_AUDIO||{},syn=window.KANA_SYNTH||{};
 const p=v.includes('|')?(lex[v]||syn.word?.[v]):(map[v]||map[h]||syn.clip?.[v]||syn.clip?.[h]);
 return typeof p==='string'&&/^audio\/[a-zA-Z0-9_./-]+\.mp3$/.test(p)&&!p.includes('..')?p:null
}
function labelAudio(){main.querySelectorAll('[data-action="speak"]').forEach(b=>{
 const key=b.dataset.v;if(audioPath(key)){const synthetic=audioPath(key).startsWith('audio/model/');b.dataset.voice=synthetic?'合成':'真人';b.title=synthetic?'播放站内日语合成示范（Mei）':'播放站内真人录音';
 if(!b.classList.contains('key')){const kind=document.createElement('small');kind.className='sound-kind';kind.textContent=b.dataset.voice;b.append(kind)}return}
 b.disabled=true;b.title='这条内容暂时没有站内录音';b.setAttribute('aria-label',key+'：暂无录音');
 if(b.classList.contains('key')){b.querySelector('small')?.append(' · 暂无录音')}else b.textContent='暂无录音'
});if(main.querySelector('[data-voice="真人"]'))main.insertAdjacentHTML('beforeend','<aside class="sound-credit"><a href="audio-credits.html">真人录音来源与许可</a> · 基础音 Fukujinzuke / 词音 Tofugu、WaniKani</aside>');
 if(main.querySelector('[data-voice="合成"]'))main.insertAdjacentHTML('beforeend','<aside class="sound-credit">合成示范：Open JTalk · Mei（MMDAgent / 名古屋工业大学），<a href="https://creativecommons.org/licenses/by/3.0/">CC BY 3.0</a>。<a href="audio-credits.html">查看声音来源</a></aside>')
}
let activeAudio=null,slow=false;
function speedControl(){
 if(!main.querySelector('[data-action="speak"]:enabled'))return;
 const target=main.querySelector('.picture,.diptych,.wordprint,.artlesson,.specimen,.study-title')||main.querySelector('[data-action="speak"]').closest('section,article')||main;
 target.insertAdjacentHTML(target===main?'afterbegin':'beforebegin','<div class="speedbar"><span>听读速度</span>'+btn('speed',slow?'慢速 0.8×':'原速 1×','tiny')+'</div>');
}
function stopAudio(){const a=activeAudio;if(!a)return;activeAudio=null;
 clearTimeout(a.timer);a.b.classList.remove('sound-loading','sound-playing');a.b.removeAttribute('aria-busy');
 a.b.title=a.title;a.b.setAttribute('aria-label',a.label);a.el.onended=a.el.onerror=a.el.onplaying=null;
 a.el.pause();a.el.removeAttribute('src');a.el.load()
}
function speak(j,b){const p=audioPath(j);if(!p)return;
 const same=activeAudio?.b===b;stopAudio();if(same)return;
 const el=new Audio(),label=b.getAttribute('aria-label')||b.textContent.trim(),a={el,b,label,title:b.title,timer:0};activeAudio=a;
 b.classList.add('sound-loading');b.setAttribute('aria-busy','true');b.title='正在载入，轻点可取消';el.preload='none';
 const fail=()=>{if(activeAudio!==a)return;stopAudio();msg('录音没有播出来。请检查网络，再点一次重试；听辨题也可换成文字。')};
 el.onplaying=()=>{if(activeAudio!==a)return;clearTimeout(a.timer);b.classList.replace('sound-loading','sound-playing');b.removeAttribute('aria-busy');b.title='正在播放，轻点停止';b.setAttribute('aria-label','停止播放：'+label)};
 el.onended=()=>{if(activeAudio===a)stopAudio()};el.onerror=fail;
 a.timer=setTimeout(fail,12000);
 try{el.src=p;el.preservesPitch=true;el.playbackRate=slow ? 0.8 : 1;const playing=el.play();if(playing)playing.catch(fail)}catch{fail()}
}
function openUnit(id){const i=Number(id.slice(1)),x=id[0]==='g'?C.lessons[i]:C.drills[i];unit={id,opts:E.shuffle(x.opts)};unitFeedback=null;transcript=false;hashGo('unit')}
document.addEventListener('click',ev=>{const b=ev.target.closest('button');if(!b)return;const r=b.dataset.route;if(r){hashGo(r);return}const a=b.dataset.action,v=b.dataset.v,ss=s.session;switch(a){
case 'contrast':start([...v].map(j=>'h'+C.kana.find(x=>x.h===j).i),'形近字 · '+v,'direct');break;case 'picturestep':pictureStep(b,v);break;case 'savememo':{const raw=document.getElementById('mypicture')?.value;if(typeof raw!=='string'||!A[v])break;const next={...memo};if(raw.trim())next[v]=raw.trim().slice(0,160);else delete next[v];try{localStorage.setItem(memoKey,JSON.stringify(next));memo=next;const copy=main.querySelector('.picture-copy');if(copy){copy.querySelector('.personalcue')?.remove();if(memo[v])copy.insertAdjacentHTML('beforeend','<p class="personalcue">我的联想 · '+esc(memo[v])+'</p>')}msg(raw.trim()?'这张卡收下了你的联想。':'已清空这张卡的个人提示。')}catch{msg('本机存储未允许，提示没有保存。')}break}case 'daily':start(E.next(s,s.pref),Object.keys(s.cards).length||s.pref!=='k'?'今日小课':'ア・イ・ス：第一封');break;case 'resume':hashGo('study');break;case 'pause':save();hashGo('home');break;
case 'pref':s.pref=v;save();render();break;case 'mode':s.mode=v;save();render();break;case 'due':start(E.due(s).slice(0,5),'到期复习',s.mode,true);break;
case 'kanatab':tab=v;hashGo('kana');break;case 'rowstudy':{const [p,startAt,end]=v.split(',');start(C.kana.slice(+startAt,+end).map(x=>p+x.i),'本行小课');break}
case 'starter':start(v==='k'?['k0','k1','k12','p0']:['h0','h1','h2','w0'],v==='k'?'ア・イ・ス：第一封':'あ・い・う：第一封');break;
case 'single':start([v],A[v].type==='w'?'一张生活词卡':'字形小卡');break;case 'wordgallery':hashGo('gallery');break;case 'atlas':tab=v==='h'?'h':'k';hashGo('kana');break;case 'blindpair':pairHidden=!pairHidden;render();break;case 'pair':pairHidden=false;pairIdx=+v;hashGo('pair');break;case 'pairnext':pairHidden=false;pairIdx=(pairIdx+1)%KPAIRS.length;hashGo('pair');break;case 'pairlisten':case 'pairtest':{const p=KPAIRS[+v];start(E.shuffle(p.slice(0,2)).map(j=>'k'+C.kana.find(x=>x.k===j).i),'易混辨认：'+p[0]+'／'+p[1],a==='pairlisten'?'sound':'reverse',true);break}
case 'prevwords':offset=Math.max(0,offset-16);hashGo('words');break;case 'morewords':offset+=16;hashGo('words');break;case 'wordbatch':{const ids=[...document.querySelectorAll('#wordrows button')].slice(0,5).map(e=>e.dataset.v);start(ids,'生活词卡小课');break}
case 'speed':slow=!slow;b.textContent=slow?'慢速 0.8×':'原速 1×';if(activeAudio)activeAudio.el.playbackRate=slow ? 0.8 : 1;break;
case 'speak':speak(v,b);break;case 'skip':advance(false,true);break;case 'quiz':qt=result=null;revealed=false;ss.phase='quiz';clearAnswer();save();render();focusAt('.study-title',true);break;case 'reveal':revealed=true;rememberAnswer(ss);render();focusAt('#answer-feedback');break;case 'textmode':qt=result=null;revealed=false;ss.override='direct';clearAnswer();save();render();focusAt('.study-title',true);break;case 'answer':if(qt&&!result){result={pick:+v,good:qt.opts[+v]===qt.answer};rememberAnswer(ss);render();focusAt('#answer-feedback')}break;case 'advance':if(result)advance(result.good);break;case 'mark':if(revealed)advance(v==='1');break;
case 'unit':openUnit(v);break;case 'redo':openUnit(unit.id);break;case 'transcript':transcript=!transcript;render();break;case 'unitanswer':{const x=unit.id[0]==='g'?C.lessons[Number(unit.id.slice(1))]:C.drills[Number(unit.id.slice(1))];const good=unit.opts[+v]===x.opts[0];unitFeedback={good};if(good){s.modules[unit.id]=1;save()}render();break}}});
document.addEventListener('change',e=>{if(e.target.id==='group'){group=+e.target.value;offset=0;render()}});
let composing=false;main.addEventListener('compositionstart',()=>composing=true);main.addEventListener('compositionend',e=>{composing=false;if(e.target.id==='query')searchInput(e.target)});function searchInput(el){search=el.value;offset=0;const pos=el.selectionStart;render();const q=document.getElementById('query');if(q){q.focus();try{q.setSelectionRange(pos,pos)}catch{}}}main.addEventListener('input',e=>{if(e.target.id==='query'&&!composing)searchInput(e.target)});
window.addEventListener('hashchange',()=>hashGo(location.hash.slice(1),true,true));
document.querySelector('.skiplink').addEventListener('click',ev=>{ev.preventDefault();main.focus();main.scrollIntoView({block:'start'})});
window.addEventListener('pagehide',()=>stopAudio());
hashGo(location.hash.slice(1)||'home',false,true);
})();
