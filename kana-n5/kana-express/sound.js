"use strict";
const Sounds=(()=>{
  const syllables=Guide.all.reduce((acc,id)=>{const key=Guide.hira(id);acc[id]=KANA_AUDIO[key]||KANA_SYNTH.clip[key];return acc},{});
  function wordFile(key){
    const matched=COURSE.words.filter(w=>w.read===key||w.j===key);
    const n=matched.find(w=>KANA_WORD_AUDIO[w.j+"|"+w.read]);
    const s=matched.find(w=>KANA_SYNTH.word[w.j+"|"+w.read]);
    return (n&&KANA_WORD_AUDIO[n.j+"|"+n.read])||KANA_SYNTH.clip[key]||(s&&KANA_SYNTH.word[s.j+"|"+s.read])||syllables[key]||null;
  }
  const file=(key,word=false)=>word?wordFile(key):syllables[key]||wordFile(key);
  const audioList=()=>[...new Set([...Object.values(syllables),...Guide.songs.map(x=>wordFile(x.word)),...Guide.scenes.map(x=>wordFile(x.word)),...Guide.all.map(k=>wordFile(Guide.by[k].word))].filter(Boolean))].map(f=>"../"+f);
  let ctx=null, a=null, serial=0, musicTimer=0, notes=0, notify=()=>{}, config={volume:.8,music:false,sfx:true};
  function unlock(){
    const Cls=window.AudioContext||window.webkitAudioContext;
    try{if(!ctx&&Cls)ctx=new Cls();if(ctx&&ctx.state==="suspended")ctx.resume().catch(()=>{})}catch{}
    if(config.music&&!musicTimer)music();
  }
  function tone(freq=590,ms=130,volume=.035,offset=0){
    if(!ctx||ctx.state!=="running")return;
    const t=ctx.currentTime+offset, o=ctx.createOscillator(), g=ctx.createGain();
    o.type="sine";o.frequency.value=freq;
    g.gain.setValueAtTime(.0001,t);g.gain.exponentialRampToValueAtTime(Math.max(.0001,volume*config.volume),t+.014);
    g.gain.exponentialRampToValueAtTime(.0001,t+ms/1000);
    o.connect(g);g.connect(ctx.destination);o.start(t);o.stop(t+ms/1000+.05);
  }
  function fx(kind){
    if(!config.sfx)return;
    const keys={pass:[659,831,988],miss:[392,330],finish:[523,659,784,1046,1318],tap:[620],beat:[880]};
    (keys[kind]||keys.tap).forEach((n,i)=>tone(n,kind==="tap"?95:330,kind==="beat"?.1:.045,i*.09));
  }
  function music(){
    clearInterval(musicTimer);musicTimer=0;
    if(config.music&&ctx)musicTimer=setInterval(()=>{
      if(document.hidden||a&&!a.paused)return;
      const melody=[392,493,587,0,659,587,493,0,440,523,659,0,587,493,392,0];
      const f=melody[notes++%melody.length];if(f)tone(f,980,.014);
    },585);
  }
  function configure(prefs,messenger){
    config=prefs;notify=messenger;
    if(a)a.volume=config.volume;
    music();
  }
  function stop(){
    serial++;
    if(a){a.onended=null;a.onerror=null;a.pause()}
    if("speechSynthesis"in window)speechSynthesis.cancel();
  }
  function nativeFallback(text,after){
    const voice=window.speechSynthesis?.getVoices?.().find(v=>/^ja[-_]/.test(v.lang)&&v.localService);
    if(!voice){
      if(text.length>1&&!file(text)){
        const tokens=Guide.hira(text).match(/.[ゃゅょ]?/gu)||[], list=[];
        for(const x of tokens){
          if(x==="っ")list.push("·");
          else if(x==="ー"){
            const vowel=Guide.by[list.at(-1)]?.rom.slice(-1);
            const kana={a:"あ",i:"い",u:"う",e:"え",o:"お"}[vowel];
            if(!kana)break;
            list.push(kana);
          }else if(syllables[x])list.push(x);
          else break;
        }
        if(list.length===tokens.length&&tokens.length>1){
          notify("本机没有日语语音，改听逐拍拆读（非连读）。");
          play(list);return;
        }
      }
      notify("声音暂时不可用，请检查本地音频或日语系统语音。");return
    }
    const u=new SpeechSynthesisUtterance(text);u.voice=voice;u.lang="ja-JP";u.rate=.85;u.volume=config.volume;
    u.onend=after;u.onerror=()=>{};speechSynthesis.speak(u);
  }
  function play(keys,word=false){
    stop();unlock();
    const ticket=serial,list=Array.isArray(keys)?keys:[keys];
    function next(i){
      if(ticket!==serial||i>=list.length)return;
      const k=list[i],path=file(k,word),end=()=>{if(ticket===serial&&i+1<list.length)setTimeout(()=>next(i+1),90)};
      if(k==="·"){setTimeout(end,310);return}
      if(!path){nativeFallback(k,end);return}
      if(!a)a=new Audio();
      let failed=false;
      const fallback=()=>{if(failed||ticket!==serial)return;failed=true;nativeFallback(k,end)};
      a.onended=end;a.onerror=fallback;
      a.volume=config.volume; a.src="../"+path;
      a.play().catch(err=>{if(ticket!==serial)return;if(err.name==="NotAllowedError"){notify("轻点扬声器，播放一次。");return}if(err.name!=="AbortError")fallback()});
    }
    next(0);
  }
  return {tone,fx,play,unlock,stop,configure,file,audioList};
})()
