"""Is an aligned surah whole and sane? Every ayah and word there, times in order and inside the recording, and few words doubtful. A surah file: check_surah.py ALIGNED.json AUDIO SURAH RIWAYAH"""
import json,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent.parent))
sys.path.insert(0,str(Path(__file__).parent))
from mend import seconds as at_once
from quran_word_align.align import mushaf_words
def problems(d,surah,riwayah,seconds):
    out=[]; words=mushaf_words(riwayah) if callable(mushaf_words) else mushaf_words
    want={a:len(w) for (s,a),w in words.items() if s==surah}
    last=-1; again=0; total=0
    for a,n in sorted(want.items()):
        got=d.get(str(a),[]); miss=set(range(1,n+1))-{w[0] for w in got}
        if miss: out.append(f'{surah}:{a} lacks words {sorted(miss)}')
        extra=len(got)-len({w[0] for w in got}); again+=extra; total+=len(got)
        if extra>max(12,1.5*n) and sum(w[3]<.4 for w in got)>=8: out.append(f'{surah}:{a} is said {len(got)/n:.0f} times over, doubtfully: other ayahs read again there? (rejoin.py)')
        for w in got:
            if w[2]<=w[1]: out.append(f'{surah}:{a}:{w[0]} has no length')
            if w[1]<last-600 and again<1: out.append(f'{surah}:{a}:{w[0]} begins {last-w[1]} ms before the word ahead of it, and nothing is said twice')
            if w[2]>seconds*1000+100: out.append(f'{surah}:{a}:{w[0]} ends after the recording')
            last=w[1]
    first={int(a):min(w[1] for w in v) for a,v in d.items() if v}
    out+=[f'{surah}:{a} is first heard after {surah}:{a+1}: its own reading was missed (rejoin.py)' for a in sorted(first) if a+1 in first and first[a]>first[a+1]]
    if at_once(d)>=1: out.append(f'words of two ayahs run at the same moment for {at_once(d):.0f} s (mend.py)')
    if again>max(12,.2*total): out.append(f'{again} of {total} words are repeats: false ones, or a long tail that is not this surah')
    low=[w[3] for v in d.values() for w in v]; low=sum(x<.3 for x in low)/max(1,len(low))
    if low>.02: out.append(f'{low:.0%} of words hardly heard')
    return out,again,total
if __name__=='__main__':
    f,audio,s,r=sys.argv[1:5]; d=json.load(open(f)); d=d.get('ayahs',d)
    sec=float(subprocess.run(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',audio],capture_output=True,text=True).stdout)
    p,again,total=problems(d,int(s),r,sec); print(f'{total} words, {again} repeats:','ok' if not p else ''); print(*p[:12],sep='\n',end='\n' if p else ''); sys.exit(bool(p))
