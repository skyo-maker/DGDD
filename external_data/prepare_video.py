"""Convert selected OpenTTGames clips to project manifest and JSONL format."""
from pathlib import Path
from fractions import Fraction
import csv, json, sys, zipfile
root = Path(__file__).resolve().parent
sys.path.append(str(root.parent / "out/pydeps"))
import av

def nearest(i, src, dst):
    return (i*dst + src//2)//src

def convert(src, dst):
    with av.open(str(src)) as c, av.open(str(dst.with_suffix('.tmp.mp4')), 'w') as out:
        v = c.streams.video[0]
        assert (v.width,v.height,v.average_rate)==(1920,1080,120)
        v.thread_type = "AUTO"
        v.thread_count = 6
        w = out.add_stream("libx264", rate=25)
        w.width,w.height,w.pix_fmt=1920,1080,'yuv420p'
        w.options={'preset':'veryfast','crf':'16','threads':'5'}
        n = 0
        for i, frame in enumerate(c.decode(video=0)):
            if i==0: base=frame.pts
            assert abs(float((frame.pts-base)*frame.time_base)*120-i)<0.01
            if i!=nearest(n,25,120): continue
            frame.pts=n
            frame.time_base=Fraction(1,25)
            frame.pict_type=0
            for packet in w.encode(frame): out.mux(packet)
            n+=1
            if n%1000==0: print(src.stem,n,flush=True)
        for packet in w.encode(): out.mux(packet)
        assert i+1 == v.frames and n == (v.frames*25+119)//120
    dst.with_suffix('.tmp.mp4').replace(dst)

def process(split, ids):
    d=root/'landing25'/split
    (d/'videos').mkdir(parents=True,exist_ok=True)
    videos,labels,trace=[],[],[]
    for name in ids:
        src=root/'openttgames'/(name+'.mp4')
        dst=d/'videos'/src.name
        if not dst.exists(): convert(src,dst)
        with av.open(str(src)) as c: count=c.streams.video[0].frames
        with av.open(str(dst)) as c:
            v=c.streams.video[0]
            assert v.average_rate==25 and v.frames==(count*25+119)//120
            n=v.frames
        with zipfile.ZipFile(src.with_suffix('.zip')) as z:
            events=json.loads(z.read('events_markup.json'))
            balls=json.loads(z.read('ball_markup.json'))
        valid=0
        for key, kind in sorted(events.items(),key=lambda kv:int(kv[0])):
            if kind!='bounce':continue
            b=balls.get(key,dict(x=-1,y=-1))
            f=nearest(int(key),120,25)
            ok=0<=b['x']<1920 and 0<=b['y']<1080
            assert 0<=f<n
            trace.append([name,key,f,nearest(f,25,120),b['x'],b['y'],int(ok)])
            if ok:
                valid+=1
                labels.append(dict(video_id=name,frame_id=f,x=float(b['x']),y=float(b['y']),valid=True))
        videos.append(dict(video_id=name,path='videos/'+src.name,angle='90度',fps=25,width=1920,height=1080,n_frames=n,n_valid_landings=valid))
    (d/'manifest.json').write_text(json.dumps(dict(name='OpenTTGames_'+split,videos=videos),ensure_ascii=False,indent=2),encoding='utf8')
    (d/'gt_public.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in labels),encoding='utf8')
    with (d/'mapping.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('video_id,event120,frame_id,decoded120,x,y,has_xy'.split(','))
        writer.writerows(trace)
    print(videos)

if __name__=='__main__':
    for split,names in [('validation',['test_2','test_3']),('train',['game_4'])]:
        if len(sys.argv)==1 or split in sys.argv:
            process(split,names)
