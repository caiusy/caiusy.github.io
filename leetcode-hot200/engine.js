"use strict";
const LABEL={hash:'哈希与计数',pointer:'双指针',window:'滑动窗口',prefix:'前缀和',array:'数组与模拟',intervals:'区间合并',list:'链表',stack:'栈',tree:'二叉树',graph:'图与搜索',backtrack:'回溯',binary:'二分查找',heap:'堆与选择',dp:'动态规划',greedy:'贪心',bits:'位运算与数学',trie:'字典树',design:'数据结构设计'};
const BOOK=(FIRST.trim()+'\n'+SECOND.trim()).split('\n').map((line,i)=>{
  const [id,key,desc,input,out,good,bad]=line.split('|');
  if(!LABEL[key]||!bad||CATALOG[i].id!==+id)throw Error('题库需要校验：'+id);
  return {...CATALOG[i],i,key,desc,input,out,good,bad};
});
const byId=new Map(BOOK.map(q=>[q.id,q]));
const diff=['','简单','中等','困难'];
const dim=['样例推演','技能实操','方案排错'];
const route='启明星港 流光带 脉冲礁 引力峡谷 赤砂平原 月背天梯 银翼回廊 海王之眼 碎冰云团 星尘尽头 极昼之海 琥珀双星 涟漪边界 巡游轨道 海蓝深井 全息森林 逆光环 薄暮信标 白夜风暴 远星归航'.split(' ');
function shuffle(a,rand=Math.random){
  a=a.slice();
  for(let i=a.length-1;i>0;i--){let j=Math.floor(rand()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a
}
function die(seed){return ()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296)}
const range=n=>Array.from({length:n},(_,i)=>i);
function task(q,step,seed){
  const {id,key,good,bad,out}=q,rand=die(seed),pick=a=>a[Math.floor(rand()*a.length)];
  function tokens(title,ask,cells,chosen,note,extra={}){return {title,ask,cells:cells.map(String),chosen,note,...extra}}
  function choose(title,ask,right,wrongs,note){
    const cells=shuffle([right,...wrongs],rand);
    return tokens(title,ask,cells,[cells.indexOf(right)],note,{mode:'one'})
  }
  if(step===2){
    const check=pick([true,false]),a=good.split('；').filter((v,i)=>!i||!v.includes('O(')).join('；').replace(/，平均 O\(1\) 操作、O\(n\) 空间$/,'');
    return choose('代码审查',check?'哪条策略可以保留？':'哪条说法有漏洞？',check?a:bad,[check?bad:a],`可靠思路：${good}。\n误区：${bad}。`)
  }
  if(step===1)return practice(key,rand,tokens,pick);
  if(id===1)return tokens('锁定一对','点选两个数，让它们相加等于 8。',[4,7,1,5],[1,2],'7 + 1 = 8。从 0 数，选中位置 1 与 2。',{set:true,index:true});
  if(id===167)return tokens('锁定一对','点选两个数，让它们相加等于 7。',[-2,1,6,10],[1,2],'1 + 6 = 7。从 1 数，选中位置 2 与 3。',{set:true,index:true,start:1});
  const u=out.split('（')[0],ex='本例结果：'+out;
  const special={
    76:['BBA','CABBA','ABB'],160:['a','b','不相交'],142:['a','b','无环'],138:['B','A′','null'],394:['ababbb','ababb','aabbbb'],5:['bb','bab','aba'],
    12:['MMCDLXVII','MMDCXVIII','MMCCCCLXVIII'],14:['“plu”','“pla”','“p”'],151:['“blue map stone”','“pam eulb enots”','“map  blue stone”'],6:['“ADGBECF”','“AEBDFGC”','“ABCFEDG”'],
    68:['[“red on   ”,“map      ”]','[“red   on ”,“map      ”]','[“red     ”,“on map   ”]'],71:['“/data/x/grid”','“/grid”','“/data/grid/”'],
    117:['5.next=null，7.next=null','5.next=3，7.next=null','5.next=7，7.next=5'],130:['[“XXXX”,“XOOX”,“XXOX”,“XOXX”]','[“XXXX”,“XXXX”,“XXXX”,“XXXX”]','[“XXXX”,“XXXX”,“XXOX”,“XOXX”]'],
    133:['仅克隆 1，克隆节点继续指向原来的 2','复用两个原节点','两个全新节点，只连接 1 到 2'],212:['[“ac”,“aba”]','[“abd”]','[“ac”,“abd”,“aba”]'],427:['根为值 1 的叶节点','根分四块，均为 0','根分四块，均为 1'],
    67:['“10010”','“10101”','“11011”'],1768:['“xcyat”','“cxyat”','“cxaty”'],1071:['“XYZXYZ”','“X”','“YZ”'],345:['“edoC”','“Code”','“Cdeo”']
  };
  if(special[id])return choose('预判输出',id===68?'选两行都恰好宽 9 的标准排版。点号 · 代表空格。':'哪一个是本例的结果？',id===68?u.replaceAll(' ','·'):u,id===68?special[id].map(x=>x.replaceAll(' ','·')):special[id],ex);
  if(['true','false'].includes(u))return choose('判断结果','本例满足条件吗？',u,[String(u!=='true')],ex);
  const n=u.match(/^(?:k=|长度 |起点 |最少 |下标 )?(-?\d+(?:\.\d+)?)(?:$|，前缀)/);
  if(n){
    const answer=n[1],cols=['1','2','3','4','5','6','7','8','9','−','0','.'];
    return tokens('输入结果',({27:'保留后 k 是多少？',26:'保留后 k 是多少？',80:'保留后 k 是多少？',443:'压缩后长度是多少？',190:'填写无符号十进制结果。',135:'最少要发几颗糖？',162:'填峰顶的下标，从 0 起。',724:'填最靠左的下标，从 0 起。'})[id]||'填入一个数值。',cols,[...answer.replace('-','−')].map(c=>cols.indexOf(c)),ex,{mode:'num',cols:3,answer})
  }
  const rex=/-?\d+(?:\.\d+)?|true|false|null/g,ans=u.match(rex);
  if(!ans)throw Error(id+' no tokens');
  const options=new Set(ans);
  if(options.has('true')||options.has('false')){options.add('true');options.add('false')}
  if(ans.some(c=>/^\-?[0-9]/.test(c))){
    const nums=q.input.match(/-?\d+(?:\.\d+)?/g)||[];
    for(let v of shuffle([...nums,'0','1','2','3','4','5','6','7'],rand))if(options.size<Math.max(6,new Set(ans).size+1))options.add(v)
  }
  const cells=shuffle([...options],rand);
  return tokens('拼出结果',({2215:'每组从小到大，按组点选。',373:'按数对的和从小到大，依次填每一对。',347:'按频次从高到低填。',228:'按段拼出端点，箭头无需点选。'})[id]||'按结果顺序点选，可重复使用。',cells,ans.map(c=>cells.indexOf(c)),ex,{mode:'slots',pieces:u.split(rex)})
}
function practice(key,rand,make,pick){
  const a=range(7),s=v=>shuffle(v,rand),b=s(a.map(i=>i+1)),m=pick([1,2,3,4,5]),base=m+1;
  const set={set:true},ix={index:true};
  switch(key){
    case 'hash':{
      const arr=s([1,2,3,5,7,11].map(i=>i+m)),goal=pick([4,7,10,12+7]); 
      const pairs=[];for(let i=0;i<6;i++)for(let j=i+1;j<6;j++)pairs.push([i,j,arr[i]+arr[j]]);
      const [l,r,x]=pick(pairs.filter(p=>pairs.filter(y=>y[2]===p[2]).length===1));
      return make('补数配对',`选出两个不同的格子，和为 ${x}。`,arr,[l,r],`扫描到 ${arr[r]}，查表找 ${x} − ${arr[r]} = ${arr[l]}。`,set)
    }
    case 'pointer':{
      const v=s([1,2,0,0,3,4]),ans=a.slice(0,6).filter(i=>v[i]);
      return make('原地压缩','模拟快慢指针，按写入顺序选出所有非零格。',v,ans,'读指针跳过零。保留的元素顺序始终不变。',ix)
    }
    case 'window':case 'prefix':{
      const k=pick([2,3,4]),arr=b.map(i=>i-3),sum=range(8-k).map(i=>arr.slice(i,i+k).reduce((s,v)=>s+v,0)),x=Math.max(...sum),l=sum.indexOf(x);
      return make(key==='window'?'移动窗口':'前缀求和',`找左起第一个和最大的连续 ${k} 格，按从左到右的顺序选中。`,arr,range(k).map(i=>l+i),`各段之和：${sum.join('、')}。最大值为 ${x}。${key==='window'?'滑动时先减出窗值，再加进窗值。':'用右侧前缀减去左侧前缀。'}`,ix)
    }
    case 'array':{
      const cells=s(range(9).map(i=>i+1)),n=pick([0,1,2]);
      return make('矩阵旋转',`顺时针转 90° 后，第 ${n+1} 行从左到右是什么？在原图依次选中。`,cells,[6+n,3+n,n],`原来第 ${n+1} 列从下往上读，就是新矩阵第 ${n+1} 行。`,{cols:3})
    }
    case 'intervals':{
      const ends=s([[1,3],[3,4],[5,8],[8,9],[11,12],[1,2]]),v=pick([2,5]),list=ends.map(([l,r])=>`[${l+m},${r+m}]`);
      return make('区间接力',`选出与闭区间 [${v+m},${v+m+1}] 有公共点的所有区间。`,list,range(6).filter(i=>ends[i][0]<=v+1&&ends[i][1]>=v),'闭区间只接触端点也算相交。用较大的左端点与较小的右端点比较。',{...set,cols:3})
    }
    case 'list':{
      const j=pick([1,2,3]);return make('局部逆链',`原链从左到右。反转下标 ${j} 到 ${j+2} 的节点后，依次点出整条新链。`,b,a.slice(0,j).concat([j+2,j+1,j],a.slice(j+3)),'反转区间内部的连接，再让原前驱指向新段头，旧段头接回后继。',ix)
    }
    case 'stack':{
      const list=s('ABCDEF'.split('')),cnt=pick([1,2,3]);
      return make('后进先出',`按显示顺序入栈，弹出 ${cnt} 次。请按出栈顺序取完剩余项。`,list,range(6-cnt).reverse(),'最后入栈的最先出来，先跳过已经弹出的尾部。',ix)
    }
    case 'tree':{
      const [label,ord,tip]=pick([['前序',[0,1,3,4,2,5,6],'根、左、右'],['中序',[3,1,4,0,5,2,6],'左、根、右'],['后序',[3,4,1,5,6,2,0],'左、右、根']]);
      return make('遍历信标',`按${label}依次点亮这棵树的节点。`,b,ord,`对每棵子树重复「${tip}」。`,{tree:true})
    }
    case 'graph':{
      const v=s([0,1,2,3,4]),edges=s(range(4).map(i=>`${v[i]}→${v[i+1]}`).concat(`${v[0]}→${v[3]}`));
      return make('拓扑排程',`箭头起点必须先完成。按可行顺序点选所有任务：${edges.join('，')}。`,range(5),v,'每次处理当前入度为零的节点，并删除它发出的约束。')
    }
    case 'backtrack':case 'bits':{
      const vals=key==='bits'?[32,16,8,4,2,1]:s([1,2,4,8,16,32]),chosen=s(range(6)).slice(0,pick([2,3,4])),total=chosen.reduce((n,i)=>n+vals[i],0);
      return make(key==='bits'?'二进制灯阵':'子集组装',`只用一次每个格子，点亮需要相加得到 ${total} 的数。`,vals,chosen,key==='bits'?`${total} 的二进制为 ${total.toString(2).padStart(6,'0')}。`:'每个位置只有选与不选两种分支，剩余目标一旦为负就回退。',set)
    }
    case 'binary':{
      const v=a.map(i=>i*2+m),goal=pick([0,2,4,6]),steps=[];let l=0,r=6;
      while(l<=r){let j=(l+r)>>1;steps.push(j);if(j===goal)break;if(j<goal)l=j+1;else r=j-1}
      return make('二分探针',`在闭区间查 ${v[goal]}。依次点击每次探测的中点，向下取整，直到命中。`,v,steps,'每次比较后排除中点和不可能的一半。',ix)
    }
    case 'heap':{
      const high=pick([true,false]),n=pick([2,3,4]);
      return make('堆顶出列',`将下方值建成${high?'大':'小'}根堆。依次取出 ${n} 个堆顶，点选它们的值。`,b,a.sort((i,j)=>high?b[j]-b[i]:b[i]-b[j]).slice(0,n),'堆顶是当前极值，每次弹出后恢复堆序。')
    }
    case 'dp':{
      const v=s([1,3,4,6,8,12]);let ans=[],sum=0,tied=false;
      for(let x=1;x<64;x++)if(!(x&(x>>1))){let c=range(6).filter(i=>x&(1<<i)),total=c.reduce((t,i)=>t+v[i],0);if(total>sum){sum=total;ans=c;tied=false}else if(total===sum)tied=true}
      if(tied)return practice(key,rand,make,pick);
      return make('间隔采集','相邻两格不能同时取。点选让总和最大的若干格。',v,ans,`每格取「不选，沿用前一格最优」和「选，加前两格最优」中更大的值。最大和为 ${sum}。`,set)
    }
    case 'greedy':{
      const segments=s([[0,2],[1,6],[3,5],[5,8],[2,7],[6,9]]);
      const ans=[];let t=-1;
      for(let j of range(6).sort((i,j)=>segments[i][1]-segments[j][1]))if(segments[j][0]>=t){ans.push(j);t=segments[j][1]}
      return make('日程贪心','每次选可用且结束最早的任务。按顺序排满，前一项结束时可立即开工。',segments.map(([l,r])=>`${l+m}–${r+m}`),ans,'早点结束给后续任务留出更多空间。',{cols:3})
    }
    case 'trie':{
      const words=s(['star','starry','stair','start','stone','store','stop']),prefix=pick(['sta','sto','star']);
      return make('前缀检索',`沿 Trie 走到 ${prefix}。选出该节点及其子树下的所有完整单词。`,words,a.filter(i=>words[i].startsWith(prefix)),'前缀后的分支不受限制。节点本身也可能是单词终点。',{...set,cols:3})
    }
    case 'design':{
      const [x,y,z,w]=s([0,1,2,3]),h=pick([x,y,z]),o=[x,y,z].filter(i=>i!==h);
      return make('缓存置换',`LRU 容量 3。依次写 ${x}、${y}、${z}，读 ${h}，再写 ${w}。从最近到最久点出剩下的键。`,range(4),[w,h,o[1]],`读命中让 ${h} 变新，写 ${w} 时淘汰 ${o[0]}。`)
    }
  }
}
function correct(t,selected){
  if(t.mode==='num'){
    const s=selected.map(i=>t.cells[i]).join('').replace('−','-');
    return /^-?(?:\d+(?:\.\d*)?|\.\d+)$/.test(s)&&Number(s)===Number(t.answer)
  }
  return selected.length===t.chosen.length&&t.chosen.every((j,i)=>t.set?selected.includes(j):selected[i]===j)
}
