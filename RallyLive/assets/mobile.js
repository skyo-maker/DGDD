const $=id=>document.getElementById(id);
const text=(id,value)=>$(id).textContent=value;
const buttons=query=>Array.from(document.querySelectorAll(query));
const fmt=v=>Number.isFinite(v)?v.toFixed(1):'—';
const pct=(count,n)=>n?Math.round(100*count/n)+'%':'';
const pad=n=>String(n).padStart(2,'0');
let revision=-1, data, times=[], groups=[], ranges=[], edits=[], score;
let idx=-1, pinned=null, single=false, reviewing=false, pos=0, timer, notice, follow=true;
const historyList=[];
function note(s) {
  text('msg',s);$('msg').hidden=false;clearTimeout(notice);
  notice=setTimeout(()=>$('msg').hidden=true,2300);
}
function frameIndex(frame) {
  let l=0,r=times.length;
  while(l<r) {let k=(l+r)>>>1; if(times[k][0]<frame) l=k+1;else r=k;}
  return Math.min(l,times.length-1);
}
function save() {
  Phone.save(JSON.stringify({id:data.id, locked:!data.live, ranges}));
}
function refresh() {
  const raw=Phone.read(revision);
  if (!raw) return;
  const update=JSON.parse(raw);
  revision=update.revision;
  data=update.data;
  times=data.times;
  data.events.sort((a,b)=>a.frame-b.frame);
  data.watch={flights:data.events.map(e=>e.flight).filter(Boolean)};
  const sessionEdits=Phone.restore();
  const stored=sessionEdits?JSON.parse(sessionEdits):null;
  const valid=stored?.id===data.id && validRanges(stored.ranges,times.at(-1)?.[0]??-1);
  ranges=valid && stored.locked?stored.ranges:automaticRanges(times,data.events);
  if (valid && !stored.locked)
    ranges.forEach((r,i)=>r.result=stored.ranges[i]?.result??null);
  if (follow) idx=ranges.length-1;
  idx=Math.min(idx,ranges.length-1);
  if(!reviewing && idx<0 && ranges.length) idx=0;
  if(!data.live && valid) save();
  if(!data.live) clearInterval(poll);
  rebuild();
}

function rebuild() {
  groups=review(data,ranges);
  score=scoreMatch(ranges);
  const s=$('rally');
  s.replaceChildren();
  if (idx<0) s.add(new Option(groups.length?'回合间隙':'暂无回合',-1));
  groups.forEach((g,i)=>{
    const result=g.result==='skip'?'不计':g.result?g.result+' 得分':'';
    s.add(new Option('回合 '+pad(i+1)+(result?' · '+result:''),i));
  });
  s.value=idx;
  s.disabled=!ranges.length;
  text('source',(data.demo?'样片':'实拍')+(data.live?' · 直播中':''));
  $('export').disabled=data.live;
  $('toReview').disabled=!times.length;
  $('one').disabled=idx<0;
  $('undo').disabled=!historyList.length;
  text('score','A '+score.a+' ∶ '+score.b+' B');
  text('games','局 '+score.gamesA+' – '+score.gamesB);
  if (reviewing) showFrame(pos); else drawOverview();
  controls();
}
function controls() {
  const current=ranges[idx];
  $('rally').value=idx;
  const neighbors=reviewing?locate(ranges,times[pos][0]):{previous:idx-1,next:idx+1};
  $('prev').disabled=neighbors.previous<0;
  $('next').disabled=neighbors.next>=ranges.length;
  for (const b of buttons('[data-score]')) {
    b.disabled=!current;
    b.classList.toggle('sel',current?.result===b.dataset.score);
  }
  const marked=current?.result;
  const status=marked==='skip'?'不计':marked?marked+' 得分':'未记分';
  text('footer-info',current?'回合 '+pad(idx+1)+' / '+ranges.length+' · '+status:'暂无选中回合');
}
function drawOverview() {
  const stats=distribution(single?(groups[idx]?[groups[idx]]:[]):groups);
  const heat=heatView(stats,pinned);
  const peak=Math.max(...heat.counts);
  $('all').classList.toggle('sel',!single);$('one').classList.toggle('sel',single);
  $('reset').hidden=pinned===null;
  text('heatName',pinned===null?'落点热力图':'下一球去向');
  text('total',pinned===null?'台内 '+heat.total+' 次   ·   近 '+heat.near+'   远 '+(heat.total-heat.near):heat.total+' 对有效线路');
  const grid=$('heat');grid.replaceChildren();
  heat.counts.forEach((n,k)=>{
    if(k%6===0) {
      const label=document.createElement('label');
      label.textContent=lanes[k/6];grid.append(label);
    }
    const b=document.createElement('button');
    const f=peak?n/peak:0;
    b.style.background=n?'rgb('+[26+60*f,98+136*f,100+87*f].map(Math.round).join(',')+')':'#1d3a44';
    b.style.color=n?(f>=.49?'#061b20':'#f2fffc'):'#78959f';
    b.textContent=n||'·';
    b.classList.toggle('net',k%6===2);b.classList.toggle('pinned',pinned===k);
    b.setAttribute('aria-label',zoneName(k)+' '+n+' 次');
    if(n && pinned!==null) {
      const portion=document.createElement('span');portion.textContent=pct(n,heat.total);b.append(portion);
    }
    b.onclick=()=>{
      if (pinned===k) pinned=null;
      else if (!stats.counts[k]) return note(zoneName(k)+'没有落点');
      else pinned=k;
      drawOverview();
    };
    grid.append(b);
  });
  const paths=[];
  stats.transitions.forEach((row,from)=>{
    if (pinned===null || pinned===from) row.forEach((n,to)=>{ if(n) paths.push({from,to,n}); });
  });
  paths.sort((a,b)=>b.n-a.n);
  const sum=paths.reduce((s,p)=>s+p.n,0);
  text('hint',pinned===null?(sum?'常见线路 · '+sum+' 对   /   点格子查看下一球':'暂无有效配对 · 点有落点的格子查看下一球'):
    zoneName(pinned)+' · '+stats.counts[pinned]+' 次落点'+(sum?'':' · 无有效下一球'));
  const list=$('paths');list.replaceChildren();
  for (const p of pinned===null?paths.slice(0,3):paths) {
    const row=document.createElement('div');
    row.textContent=(pinned===null?zoneName(p.from)+' → ':'')+zoneName(p.to);
    const bar=document.createElement('i'),fill=document.createElement('b');
    fill.style.width=pct(p.n,sum);bar.append(fill);row.append(bar,p.n+' 次  '+pct(p.n,sum));list.append(row);
  }
  const speeds=stats.landings.filter(p=>p.flight).map(p=>p.flight.speed_kmh);
  const max=speeds.length?Math.max(...speeds):null;
  text('avg',fmt(speeds.reduce((a,b)=>a+b,0)/speeds.length));
  text('top',fmt(max));
  text('caption',speeds.length+' / '+stats.landings.length+' 个候选可估速  ·  触台前后段均速  ·  点按回看');
  const rows=$('rows'),scroll=rows.scrollTop;
  const pending=new Set(data.live?data.events.filter(e=>e.pending).map(e=>e.frame):[]);
  rows.replaceChildren();
  if(!stats.landings.length) rows.textContent=single && groups[idx]?.result==='skip'?'本回合已设为不计':'当前范围暂无触台记录';
  for(const p of stats.landings.slice().reverse()) {
    const f=p.flight, tr=document.createElement('button');tr.className='rec';
    const names=['#'+pad(p.number),fmt(f?.speed_kmh),p.zone===null?'台外':zoneName(p.zone),
      f?(f.quality==='sensitive'?'深度敏感':'落点约束'):(pending.has(p.frame)?'计算中':'无拟合')];
    names.forEach((v,i)=>{
      const cell=document.createElement('span');cell.textContent=v;
      if(i===0) cell.className='green';
      if(i===1) {cell.className='speed';cell.style.setProperty('--pct',f?pct(f.speed_kmh,max):'0%');}
      if(i===3) cell.className=f?.quality==='sensitive'?'warn':'muted';
      tr.append(cell);
    });
    tr.onclick=()=>openReview(p.frame);
    rows.append(tr);
  }
  rows.scrollTop=scroll;
}
function edit(action) {
  const structural=!['A','B','skip'].includes(action);
  if(structural && data.live) return note('结束采集后可校正回合');
  const frame=structural?times[pos][0]:ranges[idx]?.start_frame;
  if(frame==null) return;
  try {
    const changed=editRanges(ranges,frame,action,times.at(-1)[0]);
    historyList.push({ranges,live:data.live});
    if(historyList.length>100) historyList.shift();
    ranges=changed;follow=false;pinned=null;
    if(reviewing) idx=locate(ranges,times[pos][0]).current;
    save();rebuild();
  } catch(e){ note(e.message); }
}
function selectGroup(i) {
  if(!ranges[i]) return;
  idx=i;follow=i===ranges.length-1;pinned=null;
  if(reviewing) {pause();showFrame(frameIndex(ranges[i].start_frame));}
  else {single=true;rebuild();}
}
function showFrame(index) {
  pos=Math.max(0,Math.min(times.length-1,index));
  const [frame,ms]=times[pos];
  $('seek').max=times.length-1;$('seek').value=pos;
  const jpeg=Phone.jpeg(frame);
  $('still').hidden=!jpeg;
  if(jpeg) $('still').src='data:image/jpeg;base64,'+jpeg;
  text('expired',jpeg?'':'此帧已不在内存缓存中，统计和记分仍可查看');
  const at=locate(ranges,frame);
  idx=at.current;
  const r=ranges[idx];
  text('frameInfo','F'+frame+'   ·   '+(ms/1000).toFixed(2)+' s');
  text('range',r?'回合 '+pad(idx+1):'回合间隙');
  text('bounds',r?'F'+r.start_frame+' – F'+r.end_frame:'可添加或延长回合');
  text('explain',data.live?'直播中 · 停止分析后可调整范围':'定位到目标帧再校正 · 截断的球段不计速');
  const can={start:r||ranges[at.next],end:r||ranges[at.previous],add:!r,
    split:r&&frame>r.start_frame,merge:r&&ranges[at.next]};
  for(const b of buttons('[data-edit]')) b.disabled=data.live || !can[b.dataset.edit];
  controls();
}
function pause() {
  clearTimeout(timer);timer=null;text('play','播放');
}
function play() {
  if(timer) return pause();
  function step() {
    const [frame,ms]=times[pos];
    const mode=$('mode').value;
    let next=pos+1;
    if(mode!=='all') {
      const win=playWindow(ranges,locate(ranges,frame),mode);
      if(!win) {pause();note('没有可播放的回合');return;}
      if(frame<win.start || frame>win.end) next=frameIndex(win.start);
      else if(next>=times.length || times[next][0]>win.end) {
        if(win.next==null) return pause();
        next=frameIndex(win.next);
      }
    }
    if(next>=times.length) return pause();
    const wait=next===pos+1?times[next][1]-ms:40;
    timer=setTimeout(()=>{showFrame(next);step();},Math.max(8,wait/Number($('rate').value)));
  }
  if(pos===times.length-1) showFrame(0);
  text('play','暂停');step();
}
function switchPage(value) {
  reviewing=value;
  $('overview').hidden=value;$('review').hidden=!value;
  $('scope').hidden=value;$('toReview').hidden=value;
  text('title',value?'回看与校正':'观赛统计');
  text('back',value?'‹ 统计':'‹ 返回');
}
function openReview(frame) {
  if(!times.length) return;
  follow=false;switchPage(true);showFrame(frameIndex(frame));
}
function closeReview() {
  pause();switchPage(false);pinned=null;
  if(idx<0) single=false;
  rebuild();
}
$('back').onclick=()=>reviewing?closeReview():Phone.back();
$('toReview').onclick=()=>openReview(ranges[idx]?.start_frame??times[0][0]);
$('overviewBtn').onclick=closeReview;
$('seek').oninput=e=>{ pause();showFrame(+e.target.value); };
$('play').onclick=play;
$('minus').onclick=()=>{pause();showFrame(pos-1);};
$('plus').onclick=()=>{pause();showFrame(pos+1);};
for(const b of buttons('[data-edit]')) b.onclick=()=>{pause();edit(b.dataset.edit);};
for(const b of buttons('[data-score]')) b.onclick=()=>{pause();edit(b.dataset.score);};
$('undo').onclick=()=>{
  pause();
  const last=historyList.pop();
  if(!last) return;
  ranges=last.live?ranges.map((r,i)=>({...r,result:last.ranges[i]?.result??null})):last.ranges;
  idx=Math.min(idx,ranges.length-1);pinned=null;save();rebuild();
};
$('all').onclick=()=>{single=false;follow=true;idx=ranges.length-1;pinned=null;rebuild();};
$('one').onclick=()=>{single=true;pinned=null;drawOverview();};
$('reset').onclick=()=>{pinned=null;drawOverview();};
$('prev').onclick=()=>selectGroup(reviewing?locate(ranges,times[pos][0]).previous:idx-1);
$('next').onclick=()=>selectGroup(reviewing?locate(ranges,times[pos][0]).next:idx+1);
$('rally').onchange=e=>selectGroup(+e.target.value);
$('export').onclick=()=>{
  const {landings,...stats}=distribution(groups);
  const report={version:2,session:String(data.id),title:data.demo?'WTT 样片':'手机实拍',
    score,rallies:groups,zones:stats.counts.map((_,i)=>zoneName(i)),...stats};
  Phone.download(JSON.stringify(report,null,2));
};
const poll=setInterval(refresh,450);
refresh();
