"""A stretch of a surah aligned as one, for a reciter who goes back over several ayahs: align_ayahs times each ayah in its own window, where only
that ayah may be heard again, so ayahs read again after it are pressed into its words.

    python dataset/rejoin.py ALIGNED.json AUDIO SURAH RIWAYAH FIRST LAST [OUT.json]

FIRST..LAST: the ayahs from the one gone back to (or before it) to one past where the reciter was."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent.parent))
from quran_word_align.align import CONTEXT,FRAME,Model,Recording,align,letters,mushaf_words,voice_end

def rejoin(d,rec,words,s,first,last):
    """`d` with ayahs first..last timed anew, from the start of `first` to the end of `last`."""
    own=[(a,*w) for a in range(first,last+1) for w in words[s,a]]
    before=words.get((s,first-1),[])[-CONTEXT:]; after=words.get((s,last+1),[])[:CONTEXT]
    lo=max(0,min(w[1] for a in range(first,last+1) for w in d[str(a)])/1000-1)      # the first ayah itself may have been put too late
    hi=min(rec.seconds,max(w[2] for a in range(first,last+1) for w in d[str(a)])/1000+1)
    f0,f1=int(lo/FRAME),int(hi/FRAME)
    heard=align(rec.lp[f0:f1],[letters(t) for _,t in before]+[letters(o[2]) for o in own]+[letters(t) for _,t in after],repeat_from=len(before),repeat_to=len(before)+len(own))
    end=f1
    for h in heard:
        if h.word>=len(before)+len(own): end=f0+h.start; break
    heard=[h for h in heard if len(before)<=h.word<len(before)+len(own)]
    starts=[f0+h.start for h in heard]+[end]; out={str(a):[] for a in range(first,last+1)}
    for i,h in enumerate(heard):
        near=sorted(rec.db[max(0,starts[i]-250):starts[i]+250]); loud=float(near[int(len(near)*.9)])
        e=voice_end(rec.db,f0+h.end+1,max(starts[i+1],f0+h.end+1),loud); a,k,_=own[h.word-len(before)]
        out[str(a)].append([k,round(starts[i]*FRAME*1000),round(max(e,starts[i]+1)*FRAME*1000),h.confidence])
    return {**d,**out}

if __name__=='__main__':
    f,audio,s,r,a,b=sys.argv[1:7]; d=json.loads(Path(f).read_text()); d=rejoin(d,Recording.hear(Path(audio),Model()),mushaf_words(r),int(s),int(a),int(b))
    Path(sys.argv[7] if len(sys.argv)>7 else f).write_text(json.dumps(d,separators=(',',':')))
