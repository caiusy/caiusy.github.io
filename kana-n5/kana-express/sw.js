"use strict";
// r1 already contains downloaded audio. Reuse those entries unchanged; replace
// only the shell so this upgrade does not download or erase any sound packs.
const CACHE="kana-express-r2",MEDIA_CACHE="kana-express-r1";
const shell=["./","./index.html","./island.css","./island.js","./art.js","./guide.js","./fsrs-core.js","./fsrs-license.txt","./progress.js","./sound.js","./island.webp","./manifest.webmanifest","./stamp-192.png","./stamp-512.png","../words.js","../course.js","../pictures.js","../memory.js","../word-audio-map.js","../synth-map.js","../audio-map.js"];
const files=shell.map(f=>new URL(f,self.location.href).href);
const mediaRoot=new URL("../audio/",self.location.href).href;
self.addEventListener("install",e=>e.waitUntil((async()=>{
  const c=await caches.open(CACHE);
  await c.addAll(files.map(u=>new Request(u,{cache:"reload"})));
  await self.skipWaiting();
})()));
self.addEventListener("activate",e=>e.waitUntil((async()=>{
  // Keep legacy audio; remove just the obsolete shell after the new one is complete.
  const old=await caches.open(MEDIA_CACHE);
  await Promise.all(files.map(url=>old.delete(url)));
  await self.clients.claim();
})()));
async function slice(r,range){
  if(!range)return r;
  const m=/^bytes=(\d*)-(\d*)$/.exec(range);
  if(!m||!m[1]&&!m[2])return r;
  const buffer=await r.arrayBuffer(),size=buffer.byteLength;
  const first=m[1]?Number(m[1]):Math.max(0,size-Number(m[2])),last=m[1]&&m[2]?Math.min(Number(m[2]),size-1):size-1;
  if(first>last||first>=size)return new Response(null,{status:416,headers:{"Content-Range":`bytes */${size}`}});
  const headers=new Headers({"Content-Range":`bytes ${first}-${last}/${size}`,"Content-Length":String(last-first+1),"Accept-Ranges":"bytes","Content-Type":r.headers.get("Content-Type")||"audio/mpeg"});
  return new Response(buffer.slice(first,last+1),{status:206,headers});
}
self.addEventListener("fetch",e=>{
  const req=e.request;if(req.method!=="GET")return;
  const url=new URL(req.url);url.hash="";url.search="";
  const media=url.href.startsWith(mediaRoot);
  if(!media&&!files.includes(url.href))return;
  e.respondWith((async()=>{
    const c=await caches.open(media?MEDIA_CACHE:CACHE);
    const cached=await c.match(url.href);
    if(media&&cached)return slice(cached,req.headers.get("Range"));
    try{
      const r=await fetch(media?new Request(url.href,{credentials:"same-origin"}):req);
      if(r.status===200){try{await c.put(url.href,r.clone())}catch{}}
      return media&&r.status===200?slice(r,req.headers.get("Range")):r;
    }catch{return cached||Response.error()}
  })());
});
