"""Two ayahs timed at the same moment: the reciter went back over the end of one into the next, and each ayah, timed in its own window, took
the other's words for its own said again. Two ways to put it right:
- mend(d, rec, words, surah): with the recording; each group of such ayahs is timed anew as one (rejoin.py).
- choose(d): from the timings alone; where two ayahs contend, the reading whose words were heard best and run on in order is kept.
  A word is never left without a time: `lost` tells those that would be, for which the recording is needed."""
import sys
from bisect import bisect,insort
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
MOMENT=300      # ms two words may share: a word's end is not exact

def clashes(d,moment=MOMENT):
    """[(ayah, ayah, ms)] for words of two ayahs that run at once"""
    out=[]; act=[]
    for s,e,a in sorted((w[1],w[2],int(a)) for a,v in d.items() for w in v):
        act=[z for z in act if z[1]>s]
        out+=[(min(a,z[2]),max(a,z[2]),min(e,z[1])-s) for z in act if z[2]!=a and min(e,z[1])-s>moment]
        act.append((s,e,a))
    return out

def seconds(d): return sum(c[2] for c in clashes(d))/1000

def groups(d,last):
    out=[]
    for a,b in sorted({(max(1,a-1),min(last,b+1)) for a,b,_ in clashes(d)}):
        if out and a<=out[-1][1]: out[-1][1]=max(b,out[-1][1])
        else: out.append([a,b])
    return out

def mend(d,rec,words,surah):
    from rejoin import rejoin
    last=max(n for s,n in words if s==surah)
    for _ in range(3):
        g=[x for x in groups(d,last) if all(d.get(str(a)) for a in range(x[0],x[1]+1))]
        if not g: break
        for a,b in g:
            new=rejoin(d,rec,words,surah,a,b)
            if all(new[str(n)] for n in range(a,b+1)): d=new
    return d

def choose(d):
    w=sorted((x[1],x[2],int(a),x[0],x[3]) for a,v in d.items() for x in v); size={int(a):max(x[0] for x in v) for a,v in d.items() if v}
    n=len(w); best=[0.]*n; frm=[-1]*n
    for i,(s,e,a,k,c) in enumerate(w):
        b,f=-1.,-1
        for j in range(i-1,max(-1,i-60),-1):
            S,E,A,K,_=w[j]
            on=(A==a and k==K+1) or (A==a-1 and k==1 and K==size[A]); over=min(e,E)-s>MOMENT and A!=a
            # the word ahead may be cut short where this one begins: its end was sought too far, up to its own ayah's next word
            if over and s-S<(200 if on else 500): continue
            x=best[j]-(0 if on else 1.0)-(.2 if over else 0)
            if x>b: b,f=x,j
        best[i]=c+b if f>=0 else c-(0 if i==0 else 5); frm[i]=f
    i=max(range(max(0,n-30),n),key=lambda i:best[i]); keep=set()
    while i>=0: keep.add(i); i=frm[i]
    out={a:[] for a in d}; keep=sorted(keep)
    for i,j in zip(keep,keep[1:]+[None]):
        s,e,a,k,c=w[i]; nxt=w[j][0] if j is not None else e
        out[str(a)].append([k,s,min(e,nxt) if nxt>s else e,c])
    had={(int(a),x[0]) for a,v in d.items() for x in v}; heard=lambda:{(int(a),x[0]) for a,v in out.items() for x in v}
    # a word left out though nothing else is said there goes back
    for a,k in sorted(had-heard()):
        free=[x for x in d[str(a)] if x[0]==k and all(min(x[2],y[2])-max(x[1],y[1])<=MOMENT for b,v in out.items() if b!=str(a) for y in v)]
        if free:
            x=max(free,key=lambda x:x[3]); v=out[str(a)]
            for y in v:
                if y[1]<x[1]<y[2]: y[2]=x[1]
            v.append(list(x)); v.sort(key=lambda y:y[1])
    # so does one said again, where the reciter is in its ayah and no other word has that moment
    kept=sorted((y[1],y[2],int(b)) for b,v in out.items() for y in v); at={(a,k,s) for a,v in out.items() for k,s,*_ in v}
    for s,e,a,k,c in w:
        if c<.4 or (str(a),k,s) in at: continue
        i=bisect(kept,(s,e,a)); near=kept[max(0,i-1):i+1]
        if any(z[2]==a for z in near) and all(min(e,z[1])-max(s,z[0])<=0 for z in kept[max(0,i-3):i+3]): insort(kept,(s,e,a)); out[str(a)].append([k,s,e,c])
    for v in out.values(): v.sort(key=lambda y:y[1])
    has=heard()
    return out,sorted(had-has)
