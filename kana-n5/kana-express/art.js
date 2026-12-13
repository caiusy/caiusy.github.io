"use strict";
const Ink=(()=>{
  const icons={
    music:"M8 18V5l12-3v13M8 18a3 3 0 1 1-6 0 3 3 0 0 1 6 0Zm12-3a3 3 0 1 1-6 0 3 3 0 0 1 6 0ZM8 9l12-3",
    sound:"M3 9h4l5-5v16l-5-5H3zM16 8q4 4 0 8m3-11q7 7 0 14",
    settings:"M4 6h7m4 0h5M4 18h2m4 0h10M4 12h12m4 0h0M15 6a2 2 0 1 1-4 0 2 2 0 0 1 4 0Zm-5 12a2 2 0 1 1-4 0 2 2 0 0 1 4 0Zm10-6a2 2 0 1 1-4 0 2 2 0 0 1 4 0Z",
    map:"M2 5l7-3 6 3 7-3v17l-7 3-6-3-7 3zM9 2v17m6-14v17",
    practice:"M9 3h6M10 3v6L4 18q-2 3 2 3h12q4 0 2-3l-6-9V3M8 14q3-2 5 0t4 0",
    book:"M3 5q5-3 9 0 4-3 9 0v15q-5-3-9 0-4-3-9 0zM12 5v15",
    report:"M5 4h15v17H5zM3 8h4m-4 4h4m-4 4h4M10 9h6m-6 4h5m-5 4h3",
    mail:"M2 5h20v14H2zM2 5l10 8L22 5M2 19l7-8m13 8-7-8",
    ear:"M4 10a8 8 0 1 1 14 5l-3 3c-2 6-9 4-9-1M8 10a4 4 0 0 1 8 0c0 4-4 2-4 6",
    glass:"M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0Zm-2 5 6 6M7 10a3 3 0 0 1 3-3",
    knot:"M4 4c7 18 14 18 16 10s-16-8-17 0 8 5 13-12m-1 15q4 2 7 5",
    back:"M15 5l-7 7 7 7",
    close:"M5 5l14 14M19 5 5 19",
    check:"M4 13l5 5L20 6",
    write:"M4 15 17 2l5 5L9 20l-7 2zM14 5l5 5M4 15l5 5",
    bolt:"M14 2 4 14h7l-1 8 10-13h-7z",
    bubble:"M16 14a7 7 0 1 1-14 0 7 7 0 1 1 14 0ZM5 14a4 4 0 0 1 4-4M22 5a3 3 0 1 1-6 0 3 3 0 0 1 6 0ZM19 17h2m-1-1v2",
    merge:"M15 12a6 6 0 1 1-12 0 6 6 0 1 1 12 0Zm6 0a6 6 0 1 1-12 0 6 6 0 1 1 12 0Z",
    train:"M5 17V6q0-4 7-4t7 4v11q0 2-2 2H7q-2 0-2-2ZM5 11h14M12 5v6M8 15h1m6 0h1m-8 4-3 3m11-3 3 3",
    wind:"M2 8h12a3 3 0 1 0-3-3M2 12h17a2 2 0 1 0-2-2M4 16h10a3 3 0 1 1-3 3",
    flower:"M12 7C10-1 1 5 7 10c-9 0-4 10 2 5-3 8 8 8 6 0 7 5 10-6 2-5 6-6-3-11-5-3ZM14 11a2 2 0 1 1-4 0 2 2 0 1 1 4 0Z",
    replay:"M3 11a9 9 0 1 1 2 7M3 4v7h7",
    eye:"M2 12Q12-2 22 12 12 26 2 12Zm13 0a3 3 0 1 1-6 0 3 3 0 0 1 6 0Z",
    star:"m12 2 3 7 7 .5-5.5 5 1.8 7L12 18l-6.3 3.5 1.8-7L2 9.5 9 9z",
    save:"M4 15v6h16v-6M12 3v12M7 10l5 5 5-5", restore:"M4 15v6h16v-6M12 15V3M7 8l5-5 5 5",
    clock:"M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM12 6v6l4 2",
    home:"M2 11 12 3l10 8M5 9v12h14V9M9 21v-7h6v7",
    shop:"M4 10v11h16V10M4 3h16l2 6q-2 4-5 1-3 3-5 0-2 3-5 0-3 3-5-1zM8 21v-6h4v6",
    play:"M7 4v16l13-8z"
  };
  const icon=(name,n=22)=>`<svg aria-hidden="true" width="${n}" height="${n}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="${icons[name]||icons.star}"/></svg>`;
  const sprite=(mood="normal",body="#fff9ea")=>`<svg class="sprite ${mood}" viewBox="0 0 140 138" aria-hidden="true"><g stroke="#263f48" stroke-width="3.1" stroke-linejoin="round" stroke-linecap="round">
  <ellipse cx="70" cy="127" rx="37" ry="5" stroke="none" fill="#203c481e"/>
  <g class="idle"><path fill="#e89532" d="m51 111-8 9q10 4 19-1v-9m18 1 4 10q11 3 16-1l-9-12"/>
  <path fill="${body}" d="M36 48Q40 18 71 22q28-2 35 27l4 30q9 37-33 39-50 3-47-33z"/>
  <path fill="#406b75" d="M36 53q3-30 34-31 33 0 36 30-7-14-20-13-11-1-16 12-5-13-17-12-10 0-17 14z"/>
  <path d="M35 72q33 17 69-2l1 10q-35 17-72 1z" fill="#dc5c41"/><path fill="#e56743" d="m38 76-17-5-10 7 22 4-12 10 15-2z"/>
  <path d="M46 81q18 18 47 28" fill="none" stroke="#965621" stroke-width="5"/>
  <path d="m74 94 32-9 6 23-32 9z" fill="#f0aa44"/><path d="m74 94 19 8 13-17" fill="none"/>
  <path d="M47 92q-21 22-24 8-2-9 10-19M104 81q25 9 24-12-9 1-17 4" fill="${body}"/>
  <g class="blink" fill="none" stroke-width="4">${mood==="happy"?"<path d='M46 59q5-9 11 0m24 0q6-9 11 0'/>":mood==="oops"?"<path d='M47 54l8 4m26 0 8-4'/>":"<path d='M52 54v5m35-5v5'/>"}</g>
  <path d="m63 61 7-5 8 5-8 6z" fill="#ffbb43"/>
  <path d="M42 65h9m37 0h9" stroke="#f19a83" stroke-width="5"/>
  <g transform="rotate(-10 70 28)"><path fill="#df5e47" d="M37 29Q19 17 47 9q20-7 47 0 18 5 6 21z"/><path fill="#345464" d="M37 24h65v8H37z"/><path d="M48 32h55q-15 14-55 0z" fill="#467785"/><path fill="#ffca62" d="M61 15h16v10H61zm0 0 8 6 8-6"/></g>
  </g></g></svg>`;
  const mono=(body,view="0 0 64 64")=>`<svg viewBox="${view}" class="motif" aria-hidden="true"><g stroke="#324c53" stroke-linecap="round" stroke-linejoin="round" stroke-width="2.5" fill="#ffdb85">${body}</g></svg>`;
  const drawing=(name)=>{
    const shape=(d,c="#ffdc89")=>`<path d="${d}" fill="${c}"/>`,line=d=>shape(d,"none"),dot=(x,y,r=2,c="#334e52")=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${c}"/>`;
    const red="#e66b56",sea="#8ac9cc",cream="#fffaf0",green="#86b76f",brown="#d49969",purple="#b498ca";
    const face=line('M24 31v2m16-2v2m-11 7q3 4 6 0');
    const things={
      bean:shape("M9 29Q13 16 27 20q13 5 20-5 13-4 10 12-8 26-32 23-19-2-16-21Z",green)+line("M15 33q20 10 35-6"),
      school:shape("M5 55V26h15V15L32 6l12 9v11h15v29Z",cream)+dot(32,21,7,"#fff7e7")+line("M32 17v5h4M12 34h3m35 0h3M12 43h3m35 0h3M27 54V37h10v17"),
      fridge:shape("M17 6h30q4 0 4 4v45H13V10q0-4 4-4Z",sea)+line("M13 24h38M21 13v6m0 12v10M18 55v3m28-3v3"),
      candle:shape("M23 28h18v28H23Z",cream)+shape("M32 23q-12-4-1-20 12 13 1 20Z",red)+line("M32 27v-5M14 56h36M23 34q8-4 10 0t8 0"),
      carrot:shape("M18 23 48 22 30 56Z",red),
      croc:shape("M6 37Q15 20 24 28q6-18 15 0l17-3 3 17-20 3-25-1Z",green)+dot(32,24)+dot(53,30,1.3)+line("M30 35h27M36 35l4 5 5-5 5 4 3-4"),
      dragon:shape("M9 17 21 21q13-7 23 3l13 2-4 14-24 4q8 6 1 12L9 50q5-8 3-15Z",green)+dot(31,28)+line("M21 19 16 9m19 10 6-13m-9 29 17-1m-29 4 4 6m-12-9-3-5"),
      elephant:dot(16,29,12,sea)+dot(48,29,12,sea)+shape("M15 28q0-17 17-17 17 0 17 17 0 11-12 12v9q3 6 11-2l5 5q-26 15-27-6v-6Q15 39 15 28Z",sea)+dot(25,28)+dot(40,28),
      doll:shape("M7 40Q10 7 32 8q22 1 25 32 3 17-25 17T7 40Z",red)+shape("M14 29q2-13 18-13t18 13q0 9-18 9t-18-9Z",cream)+dot(24,26)+dot(40,26)+line("M21 44l6 6m5-6v7m5-1 6-6"),
      butterfly:shape("M31 35Q2-16 6 28q0 8 9 9-12 21 4 17 7 0 12-19ZM33 35Q62-16 58 28q0 8-9 9 12 21-4 17-7 0-12-19Z",purple)+line("M32 20v24M25 14l7 8 7-8"),
      bagTag:shape("M20 24h23v32H20Z",cream),
      cucumber:shape("M8 44Q35 34 42 12q6-12 13-2 7 9-8 25T10 56Q2 52 8 44Z",green)+line("M20 45l7-4m8-5 6-7m6-6 3-6"),
      potato:shape("M8 37q0-18 18-22 21-5 27 8t-6 23q-27 19-39-9Z",brown)+line("M19 34v1m15-12v1m6 13v1"),
      robot:shape("M8 16h48v33H8Zm8 33v7m32-7v7M32 16V8",sea)+dot(32,7,3,red)+dot(21,28,4,cream)+dot(43,28,4,cream)+line("M20 40h24m-17-3v6m10-6v6"),
      custard:shape("M8 46h48q1 9-24 9T8 46Z",cream)+shape("M15 46 22 16h20l7 30Z")+shape("M20 24 22 15h20l2 9Z",brown)+dot(32,11,5,red),
      cake:shape("M7 49V30l33-13 17 13v19Z",cream)+shape("M7 35v5h50v-5Z",red)+line("M7 30h50")+dot(36,16,7,red)+line("M36 10V5"),
      tie:shape("M18 10h28l-8 10 4 29-10 9-10-9 4-29Z",red)+line("M26 20h12M25 33l13-8m-14 19 15-9"),
      chair:shape("M13 40V18q1-8 9-8h20q10 0 10 8v22Z",sea)+shape("M6 44V29h10l2 9h28l2-9h10v15q0 7-10 7H16Q6 51 6 44Z",green)+line("M15 51v5m34-5v5M32 14v22"),
      knife:shape("M13 51 28 32 53 8Q58 24 34 38l-13 18Z",cream)+shape("M12 51 27 32 34 38 20 57Z",brown),
      spoon:shape("M28 32Q7 18 23 8q9-6 18 0t-5 24l2 22H26Z",cream)+line("M25 16q0 7 4 8"),
      piano:shape("M5 15h54v34H5Z",cream)+line("M16 16v32m11-32v32m11-32v32m11-32v32")+shape("M13 16h6v18h-6Zm11 0h6v18h-6Zm22 0h6v18h-6Z","#35444a"),
      shoe:shape("M7 21q10 8 20 0L39 34l15 2q6 2 4 14H5Z",sea)+line("M5 44h53M29 26l-5 4m11 0-6 5"),
      sushi:shape("M11 33h42v12q-3 9-21 9T11 45Z",cream)+shape("M5 33Q6 14 32 14q27 0 27 19-27-5-54 0Z",red)+line("M16 20l7 10m5-14 9 13m2-13 9 14"),
      meat:shape("M8 36Q8 16 27 12q13-1 18 10l11 15q7 15-13 14L15 46Q8 45 8 36Z","#f08973")+dot(27,28,6,cream)+line("M15 37q20 8 33 6"),
      mitten:shape("M13 31V19q0-13 14-13 12 0 12 13v8q13-15 16-2 2 7-14 21H17Z",red)+shape("M15 46h29v10H15Z",cream),
      map:shape("M6 14 23 8l18 6 17-6v42l-16 6-18-6-18 6Z",cream)+line("M23 8v42m18-36v42M10 29q7-8 19 1t21-4")+dot(50,26,4,red),
      yarn:dot(32,32,22,"#d4a9c6")+line("M16 19 45 48M23 14l24 23M10 30l23 23M40 20 19 42m20-8L25 50m26-6q-4 10 9 9"),
      lemon:shape("M6 39q0-21 34-25l12-2 5 9Q53 43 18 51q-10 5-12-12Z","#ffd964")+line("M17 36q9-12 24-13"),
      orange:dot(32,34,21,"#ffac48")+shape("M32 13Q36 1 51 7q-7 11-19 6Z",green)+line("M21 30v1m5-6v1"),
      fruit:dot(32,35,21,green)+line("M11 34h42m-39-9h36M15 44h34M24 19q-6 17 0 33m16-33q6 17 0 33M32 14V6m-8 0h16"),
      cookie:dot(32,32,24,brown)+[[-9,-10],[-11,5],[4,13],[12,-6],[3,-3]].map(([x,y])=>dot(32+x,32+y,2.7,"#664730")).join(""),
      wine:shape("M26 7h12v16l7 9v23H19V32l7-9Z","#86617b")+shape("M19 35h26v14H19Z",cream)+line("M26 14h12"),
      motor:shape("M15 17h34v30H15ZM6 27h9v10H6Zm43 0h10v10H49Z",sea)+line("M23 24v16m9-16v16m9-16v16"),
      noodle:shape("M7 31h50q-7 24-25 24T7 31Z",red)+line("M22 13q-5 8 0 18m7-19q-5 8 0 18m7-19q-5 8 0 18M14 13l40-6M14 17l40-6")
      ,
      cat:shape("M10 31 12 8l13 9q7-2 14 0L52 8l2 26q4 20-22 20T10 31Z")+face+line("m17 38-11-2m10 6L5 45m42-7 11-2m-10 6 11 3M32 17v6"),
      dog:shape("M12 30Q12 12 32 12t20 18v7q-3 18-20 18T12 37Z",cream)+shape("M19 15q-6-6-13 6L4 39q4 10 11-1ZM45 15q6-6 13 6l2 18q-4 10-11-1Z",brown)+face+shape("M28 36h8l-4 4z","#324c53"),
      fish:shape("M8 32Q24 9 45 27l11-8v26l-11-8Q24 55 8 32Z",red)+dot(20,30)+line("M28 22q7 10 0 20m6-10 6 2"),
      ice:shape("M17 29H47L32 58Z")+line("m23 34 16 8m0-8-11 11")+shape("M18 34q-9-2-3-12 1-14 17-14t17 14q6 10-3 12l-6-3q-4 7-9 2-8 4-13 1z","#f2aaa3")+line("m23 21 4 2m9-7 2-3m-3 12 4 1"),
      camera:shape("M9 20h11l5-7h14l5 7h11q4 0 4 4v24q0 4-4 4H9q-4 0-4-4V24q0-4 4-4Z",sea)+dot(33,35,13,cream)+dot(33,35,8,"#5b8391")+dot(13,26,2,red),
      coffee:shape("M14 25h30v10q0 14-15 14T14 35ZM44 28q16-2 11 8-2 5-12 5",cream)+line("M7 51q22 7 44 0M24 18q-6-6 0-11m10 11q-6-6 0-11")+shape("M18 27h22q-11 7-22 0",brown),
      tea:shape("M12 25h40q-4 26-20 26T12 25Z",sea)+shape("M13 26q19-7 38 0-19 8-38 0",green)+line("M27 18q-6-6 0-12m10 12q-6-6 0-12"),
      car:shape("M5 39q-1-8 10-8l7-12h21l8 12q9 0 9 8v6H5Z")+shape("M18 31l6-10h17l6 10Z",sea)+dot(17,46,6,cream)+dot(48,46,6,cream)+line("M32 21v10M28 18v-4h9v4"),
      hotel:shape("M12 55V10h40v45Z",cream)+shape("M22 6h20v14H22Z",red)+line("M29 10v6m6-6v6m-6-3h6M19 27h5m5 0h5m5 0h5M19 36h5m5 0h5m5 0h5M27 55V43h10v12"),
      train:shape("M13 42V19q0-10 19-10t19 10v23q0 7-7 7H20q-7 0-7-7Z",red)+shape("M18 19h28v13H18Z",sea)+dot(21,40,3,cream)+dot(43,40,3,cream)+line("M32 19v13M23 49l-8 8m26-8 8 8"),
      tree:shape("M27 54V28h10v26Z",brown)+shape("M23 40Q0 32 16 20q1-14 16-14t16 14q16 12-7 20Z",green)+line("M32 49V25m0 9-7-6m7 11 8-7"),
      mail:shape("M7 15h50v35H7Z",cream)+line("M7 15l25 21 25-21M7 50l19-19m31 19L38 31")+dot(32,36,5,red),
      book:shape("M6 16q12-6 26 0 14-6 26 0v35q-14-6-26 0-14-6-26 0Z",cream)+line("M32 16v35M12 24h13m-13 7h10m17-7h12m-12 7h10"),
      egg:shape("M13 38Q14 17 32 7q18 8 19 31 0 19-19 19T13 38Z",cream)+dot(32,38,10),
      rice:shape("M12 49q-9-3-3-15L23 14q9-12 18 0l14 20q6 12-3 15Z",cream)+shape("M23 35h18v16H23Z","#40726a"),
      bread:shape("M16 53V31Q5 21 14 14q7-7 18-3 11-4 18 3 9 7-2 17v22Z",brown)+shape("M20 48V29q-6-8-2-12 8-4 14-2 8-2 14 2 4 4-2 12v19Z","#ffe1ac"),
      moon:shape("M43 8Q23 31 54 44 17 66 10 31 7 8 43 8Z")+line("M48 13v15m-7-8h14"),
      drop:shape("M32 6Q3 38 18 50t28 0T32 6Z",red),heart:shape("M32 55C-11 30 16-4 32 20 48-4 75 30 32 55Z",red),
      flower:Array.from({length:5},(_,i)=>`<g transform="rotate(${72*i} 32 32)">${dot(32,17,11,"#ef9b94")}</g>`).join("")+dot(32,32,7),
      sun:dot(32,32,15)+Array.from({length:8},(_,i)=>`<path d="M32 5v5" transform="rotate(${45*i} 32 32)"/>`).join(""),
      star:shape("M32 5 40 23 59 26 45 39 48 58 32 48 15 58 19 39 5 26 24 23Z"),
      cloud:shape("M14 43Q-2 36 12 26q1-10 12-8 9-15 20-1 11-1 11 11 13 13-7 15Z",cream),
      wave:shape("M3 43q14 0 20-16 9-24 32-8-20-2-14 13 5 11 19 10v12H3Z",sea)+line("M6 51q15 2 22-10m3 6 4-6"),
      wind:line("M5 25h32q15 0 9-12-5-8-11 1M13 33h36q12 0 9-8-1-5-6-4M6 41h29q12 0 7 10-3 4-8 2"),
      mountain:shape("M3 52 24 19 34 32 44 14 61 52Z",green)+shape("M35 30 44 14 51 30 44 27Z",cream),
      apple:shape("M32 18Q8 6 10 32t22 20q22 6 22-20t-22-14Z",red)+shape("M33 17q3-12 14-9-3 12-14 9Z",green)+line("M32 19 29 8"),
      bottle:shape("M23 8h18v11l7 8v27H16V27l7-8Z",sea)+shape("M16 30h32v17H16Z",cream)+line("M23 14h18"),
      umbrella:shape("M5 31q25-43 54 0l-9-3-9 3-9-3-9 3-9-3Z",red)+line("M32 7v4m0 17v22q-5 12-11 3M32 11q-12 7-10 19m10-19q12 7 10 19"),
      boat:shape("M5 41h54l-9 12H14Z",red)+shape("M31 36V8L12 36Z",cream)+shape("M35 14v21h16Z",sea),
      eye:shape("M4 32Q32 0 60 32 32 64 4 32Z",cream)+dot(32,32,10,sea)+dot(32,32,4),
      house:shape("M12 30h40v25H12Z",cream)+shape("M5 31 32 7 59 31Z",red)+shape("M26 38h12v17Z",brown),
      music:shape("M20 18 47 8v33h-4V19l-20 6v23h-3Z",purple)+dot(15,48,7,sea)+dot(40,41,7,sea),
      coin:dot(32,32,23)+dot(32,32,17,"#fff0b8")+line("M24 22l8 10 8-10M24 32h16m-16 5h16m-8-5v11"),
      calendar:shape("M9 13h46v40H9Z",cream)+shape("M9 13h46v10H9Z",red)+line("M20 8v10M44 8v10M17 31h5m8 0h5m7 0h5M17 41h5m8 0h5"),
      pen:shape("M11 55l4-14L44 9l11 10-30 31Z")+line("m15 41 10 9m13-34 11 10"),
      ruler:shape("M6 40 49 10l10 15-43 29Z")+line("M17 33l4 6m5-12 5 7m5-14 4 6"),
      rabbit:shape("M19 24Q5-3 20 6l11 17 8-17q18-10 7 19 17 27-14 30T19 24Z",cream)+face,
      cap:shape("M10 36Q10 13 32 13t22 23l5 9H35L22 37Z",red)+line("M12 33h40M33 14q-9 11-7 18"),
      bug:dot(32,36,18,red)+dot(32,15,8)+line("M31 19v34M13 29l-7-4m7 13-7 1m9 8-4 7m40-25 7-4m-7 13 7 1m-9 8 4 7")+dot(22,32)+dot(41,42),
      bird:shape("M9 41Q23 12 32 26q7-21 21-10l5 6-5 4q0 30-38 25l4-6Z",sea)+dot(45,20)+line("M20 29q0 24 17 9"),
      bag:shape("M7 19h50v32H7Zm15 0v-7h20v7",brown)+line("M16 19v32m32-32v32M7 34h50"),
      cheese:shape("M5 31 36 12l23 14v20L5 52Z")+line("M5 31l54-5")+dot(19,40,4,brown)+dot(42,34,3,brown),
      snow:Array.from({length:6},(_,i)=>`<path d="M32 32V7M24 14l8 7 8-7" transform="rotate(${60*i} 32 32)" fill="none"/>`).join(""),
      grape:[[21,19],[34,19],[46,19],[27,31],[40,31],[34,43]].map(([x,y])=>dot(x,y,8,purple)).join("")+line("M34 13V6l11-1"),
      peach:shape("M32 52Q3 40 13 22q8-11 19-2 15-8 20 4 7 15-20 28Z","#edaaa1")+shape("M32 16Q18 18 17 6q14-2 15 10Z",green)+line("M32 20q7 7 4 17"),
      shirt:shape("M20 10q12 9 24 0l16 10-7 12-8-4v27H19V28l-8 4-7-12Z",sea),
      tv:shape("M5 17h54v35H5Z",brown)+shape("M10 22h34v25H10Z",sea)+dot(51,30)+line("M32 17 22 7m10 10 9-9"),
      face:dot(32,32,22,cream)+face+shape("M11 24q8-26 36-12l7 12q-15 1-23-6-10 8-20 6Z",brown),
      food:shape("M7 30h50q-4 23-25 23T7 30Z",red)+line("M13 30q2-10 9-7 3-9 10-3 10-6 11 5 5-4 9 5M35 26 55 8M41 27 60 13"),
      hospital:shape("M10 54V13h44v41Z",cream)+shape("M28 20h8v7h7v8h-7v7h-8v-7h-7v-8h7Z",red),
      sign:shape("M8 12h38l11 8-11 8H8ZM56 36H18L7 44l11 8h38Z",sea)+line("M32 6v6m0 16v8m0 16v7")
    };
    if(name==="rain")return mono(things.cloud+line("M20 49l-2 5m15-5-2 5m15-5-2 5"));
    return mono(things[name]||things.mail);
  };
  return {icon,sprite,drawing,mono};
})();
