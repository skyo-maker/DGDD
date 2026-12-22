// Same shot, time gap and "ended" thresholds as Rally3D watch._rallies.
// The input clock is the phone capture timestamp in integer milliseconds.
export function automaticRanges(times, events) {
  const ids=new Set(events.map(e=>e.frame)), groups=[];
  let previous=null, ended=false, shotStart=0;
  for(let i=0; i<times.length; i++) {
    const [frame,t,shot,phase]=times[i];
    if (i && (shot!==times[i-1][2] || t-times[i-1][1]>140)) {
      if (previous) previous.hi=i;
      shotStart=i;
      previous=null;
      ended=false;
    }
    ended ||= phase===1;
    if(!ids.has(frame)) continue;
    if(!previous || t-times[previous.last][1]>(ended?1150:1800)) {
      const next={first:i,last:i,lo:shotStart,hi:times.length,result:null};
      if(previous) {
        const mid=(times[previous.last][1]+t)/2;
        let pos=i;
        while(pos>previous.last+1 && times[pos-1][1]>=mid) pos--;
        previous.hi=next.lo=pos;
      }
      groups.push(next);previous=next;
    } else previous.last=i;
    ended=false;
  }
  return groups.map(g=>{
    let a=g.first,b=g.last;
    while(a>g.lo && times[a-1][1]>=times[g.first][1]-1000) a--;
    while(b+1<g.hi && times[b+1][1]<=times[g.last][1]+1250) b++;
    return {start_frame:times[a][0],end_frame:times[b][0],result:null};
  });
}
