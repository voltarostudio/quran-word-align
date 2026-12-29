"""A new version of the dataset where only some surahs changed: mp3quran replaced their files, or their timings were put right.
Everything else is kept as published, so the other 950 hours of audio are not needed.

    python dataset/patch.py OLD CHANGED.json OUT --version V --mp3quran DIR

OLD: the last published folder. CHANGED.json: [{"read", "surah", "timings": aligned json, "audio": the new mp3, "openings": {field: value}}].
"audio" only for a file mp3quran replaced: its fingerprint is taken anew, and its ayahs are no longer compared with mp3quran's timings, made
on the old file. Without "timings" only the fingerprint changes. The dataset's page and zip are written as build.py writes them.
Refuses a surah that check_surah.py finds wanting, where OLD was not so already, and one that loses a word."""
import argparse,csv,json,re,shutil,statistics,subprocess,sys
from pathlib import Path
sys.path[:0]=[str(Path(__file__).parent),str(Path(__file__).parent.parent)]
from build import HERE,against_mp3quran,corrections,mp3quran_rows,sha256,write_card
from check_surah import problems
from quran_word_align.align import mushaf_words

def table(p):
    with p.open(encoding='utf-8',newline='') as f: r=csv.DictReader(f); rows=list(r); return r.fieldnames,rows
def spoken(d): return {(int(a),w[0]) for a,ws in d.items() for w in ws}
def kinds(ps): return {re.sub(r'\d+(\.\d+)?','#',p) for p in ps}
def wanting(new,old,surah,riwayah,seconds,replaced,looked_at=()):
    """What stops a surah: any problem in a replaced file's; else a kind of problem it did not have, or a word it had"""
    bad=problems(new,surah,riwayah,seconds)[0]
    if not replaced:
        had=problems(old,surah,riwayah,seconds)[0]; k=kinds(had); bad=[b for b in bad if b not in had and (kinds([b])-k or 'lacks words' in b or 'same moment' in b or 'first heard' in b)]
        lost=spoken(old)-spoken(new); bad+=[f'loses {sorted(lost)[:8]}'] if lost else []
    return [b for b in bad if b not in looked_at]

def main():
    a=argparse.ArgumentParser(); a.add_argument('old',type=Path); a.add_argument('changed',type=Path); a.add_argument('out',type=Path); a.add_argument('--version',required=True); a.add_argument('--mp3quran',type=Path,required=True); a=a.parse_args()
    if a.out.exists(): shutil.rmtree(a.out)
    shutil.copytree(a.old,a.out)
    T={n:table(a.out/f'{n}.csv') for n in ('words','ayah-timings','audio-sha256','quality','differs-from-mp3quran','openings','basmala_words','reciters')}
    who={int(r['read_id']):r for r in T['reciters'][1]}; at=lambda x:(x['reciter'],int(x['surah'])); prints={at(f):f for f in T['audio-sha256'][1]}; opens={at(o):o for o in T['openings'][1]}
    compared={q['reciter']:int(q['ayahs_compared']) for q in T['quality'][1]}; new={}; differ={}; refused=[]
    for c in json.loads(a.changed.read_text()):
        r=who[int(c['read'])]; slug,riwayah,s=r['reciter'],r['riwayah'],int(c['surah']); mp3=c.get('audio') and Path(c['audio']); i=(slug,s); sec=1e9
        if mp3:
            prints[i].update(bytes=mp3.stat().st_size,sha256=sha256(mp3))
            sec=float(subprocess.run(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(mp3)],capture_output=True,text=True).stdout)
        if not c.get('timings'): continue
        d=json.loads(Path(c['timings']).read_text()); f=a.out/'timings'/slug/f'{s:03d}.json'; old=json.loads(f.read_text())
        bad=wanting(d,old,s,riwayah,sec,bool(mp3),c.get('looked_at',[]))
        if bad: refused.append(f'{slug} {s}: {bad}'); continue
        f.write_text(json.dumps(d,separators=(',',':')),encoding='utf-8'); new[i]=(riwayah,d)
        o=opens.get(i); first=lambda d:min(w[1] for w in d['1']) if d.get('1') else None
        if o and not mp3 and o['first_word_ms'] and first(d)!=int(o['first_word_ms'])==first(old): o['first_word_ms']=first(d)
        if o: o.update({k:'' if v is None else v for k,v in c.get('openings',{}).items()})
        if 'basmala_words' in c:
            f,b=T['basmala_words']; n=next((n for n,x in enumerate(b) if at(x)==i),len(b)); own=c['openings'].get('basmala_own_voice'); own='' if own is None else own
            T['basmala_words']=(f,b[:n]+[dict(zip(f,(slug,s,*w,own))) for w in c['basmala_words']]+[x for x in b[n:] if at(x)!=i])
        differ[i]=[]
        if compared[slug]:
            rows={int(x['ayah']):x for x in mp3quran_rows(a.mp3quran,int(c['read']),s) if int(x['ayah'])>=1}; n,off=against_mp3quran(d,rows)
            if mp3: compared[slug]-=against_mp3quran(old,rows)[0]
            else: differ[i]=[dict(reciter=slug,read_id=c['read'],surah=s,**x) for x in off]
    if refused: print(*refused,sep='\n'); sys.exit(f'{len(refused)} surahs refused')

    def swap(name,rows_of):
        """the changed surahs' rows, each where the surah's old ones were (or would have been)"""
        f,w=T[name]; by={}
        for x in w: by.setdefault(at(x),[]).append(x)
        for i in new:
            by[i]=[dict(zip(f,z)) if isinstance(z,tuple) else z for z in rows_of(i)]
        order=sorted(prints) if name=='ayah-timings' else list(prints); assert set(by)<=set(order); T[name]=(f,[x for i in order for x in by.get(i,[])])
    swap('words',lambda i:[(i[0],new[i][0],i[1],int(y),*z) for y,ws in new[i][1].items() for z in ws])
    swap('ayah-timings',lambda i:[(i[0],i[1],int(y),min(z[1] for z in ws),max(z[2] for z in ws)) for y,ws in new[i][1].items() if ws])
    swap('differs-from-mp3quran',lambda i:differ[i])
    per={i[0]:[] for i in new}; off={}
    for x in T['words'][1]:
        if x['reciter'] in per: per[x['reciter']].append(x)
    for x in T['differs-from-mp3quran'][1]: off[x['reciter']]=off.get(x['reciter'],0)+1
    for q in T['quality'][1]:
        if q['reciter'] not in per: continue
        w=per[q['reciter']]; conf=[float(x['confidence']) for x in w]; M=mushaf_words(q['riwayah']); S={int(x['surah']) for x in w}
        want=sum(len(v) for (s,_),v in M.items() if s in S); got=len({(int(x['surah']),int(x['ayah']),int(x['word'])) for x in w}); n=compared[q['reciter']]
        q.update(words=len(w),words_timed_pct=round(100*got/want,2),median_confidence=round(statistics.median(conf),2),confident_pct=round(100*sum(c>=.7 for c in conf)/len(conf),1),
                 ayahs_compared=n,agree_with_mp3quran_pct=round(100*(n-off.get(q['reciter'],0))/n,2) if n else '')
    for n,(f,rows) in T.items():
        with (a.out/f'{n}.csv').open('w',encoding='utf-8',newline='') as g: x=csv.DictWriter(g,f); x.writeheader(); x.writerows(rows)
    write_card(a.out,a.version,T['quality'][1],T['reciters'][1],T['differs-from-mp3quran'][1],len(T['words'][1]),sum(len(v) for v in corrections(HERE/'corrections').values()))
    print(a.version,'surahs changed',len(new))
if __name__=='__main__': main()
