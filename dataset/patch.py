"""A new version of the dataset where only some surahs changed: mp3quran replaced their files. Everything else is kept as published, so
the other 950 hours of audio are not needed.

    python dataset/patch.py OLD CHANGED.json OUT --version V [--mp3quran DIR]

OLD: the last published folder. CHANGED.json: [{"read", "surah", "timings": aligned json, "audio": the new mp3, "openings": {field: value}}];
without "timings" only the file's fingerprint changes. Ayahs of a re-timed surah are no longer compared with mp3quran's ayah timings,
which were made on the old file: --mp3quran is needed only to take them out of the count.
Refuses a surah that check_surah.py finds wanting."""
import argparse,csv,json,shutil,statistics,subprocess,sys
from pathlib import Path
sys.path[:0]=[str(Path(__file__).parent),str(Path(__file__).parent.parent)]
from build import sha256
from check_surah import problems
from quran_word_align.align import mushaf_words

def table(p):
    with p.open(encoding='utf-8',newline='') as f: r=csv.DictReader(f); rows=list(r); return r.fieldnames,rows
def main():
    a=argparse.ArgumentParser(); a.add_argument('old',type=Path); a.add_argument('changed',type=Path); a.add_argument('out',type=Path); a.add_argument('--version',required=True); a.add_argument('--mp3quran',type=Path); a=a.parse_args()
    if a.out.exists(): shutil.rmtree(a.out)
    shutil.copytree(a.old,a.out)
    T={n:table(a.out/f'{n}.csv') for n in ('words','ayah-timings','audio-sha256','quality','differs-from-mp3quran','openings','basmala_words','reciters')}
    who={int(r['read_id']):r for r in T['reciters'][1]}; new={}; gone={}
    for c in json.loads(a.changed.read_text()):
        r=who[c['read']]; slug,riwayah,s=r['reciter'],r['riwayah'],c['surah']; mp3=Path(c['audio'])
        for f in T['audio-sha256'][1]:
            if (f['reciter'],int(f['surah']))==(slug,s): f['bytes'],f['sha256']=mp3.stat().st_size,sha256(mp3)
        if not c.get('timings'): continue
        d=json.loads(Path(c['timings']).read_text()); sec=float(subprocess.run(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(mp3)],capture_output=True,text=True).stdout)
        bad,_,_=problems(d,s,riwayah,sec); bad=[b for b in bad if b not in c.get('looked_at',[])]
        if bad: sys.exit(f'{slug} {s}: {bad}')
        (a.out/'timings'/slug/f'{s:03d}.json').write_text(json.dumps(d,separators=(',',':')),encoding='utf-8'); new[slug,s]=(riwayah,d)
        for o in T['openings'][1]:
            if (o['reciter'],int(o['surah']))==(slug,s): o.update({k:'' if v is None else v for k,v in c.get('openings',{}).items()})
        if 'basmala_words' in c:
            f,b=T['basmala_words']; at=next((i for i,x in enumerate(b) if (x['reciter'],int(x['surah']))==(slug,s)),len(b)); own=c['openings'].get('basmala_own_voice'); own='' if own is None else own
            T['basmala_words']=(f,b[:at]+[dict(zip(f,(slug,s,*w,own))) for w in c['basmala_words']]+[x for x in b[at:] if (x['reciter'],int(x['surah']))!=(slug,s)])
        rows=a.mp3quran and a.mp3quran/'timing'/str(c['read'])/f'{s:03}.json'
        had=len([x for x in json.loads(rows.read_text()) if int(x['ayah'])>=1]) if rows and rows.exists() else 0
        off=sum((x['reciter'],int(x['surah']))==(slug,s) for x in T['differs-from-mp3quran'][1]); g=gone.setdefault(slug,[0,0]); g[0]+=had; g[1]+=had-off
    k=lambda x:(x['reciter'],int(x['surah'])) in new
    f,w=T['words']; out=[]; done=set()
    for x in w:
        if not k(x): out.append(x); continue
        i=(x['reciter'],int(x['surah']))
        if i in done: continue
        done.add(i); riwayah,d=new[i]; out+=[dict(zip(f,(i[0],riwayah,i[1],int(y),*z))) for y,ws in d.items() for z in ws]
    assert done==set(new),set(new)-done; T['words']=(f,out)
    f,w=T['ayah-timings']; T['ayah-timings']=(f,sorted([x for x in w if not k(x)]+[dict(zip(f,(i[0],i[1],int(y),min(z[1] for z in ws),max(z[2] for z in ws)))) for i,(_,d) in new.items() for y,ws in d.items() if ws],key=lambda x:(x['reciter'],int(x['surah']),int(x['ayah']))))
    f,w=T['differs-from-mp3quran']; T['differs-from-mp3quran']=(f,[x for x in w if not k(x)])
    slugs={i[0] for i in new}; per={s:[] for s in slugs}
    for x in out:
        if x['reciter'] in per: per[x['reciter']].append(x)
    for q in T['quality'][1]:
        if q['reciter'] not in per: continue
        w=per[q['reciter']]; conf=[float(x['confidence']) for x in w]; M=mushaf_words(q['riwayah']); S={int(x['surah']) for x in w}
        want=sum(len(v) for (s,_),v in M.items() if s in S); got=len({(int(x['surah']),int(x['ayah']),int(x['word'])) for x in w})
        q.update(words=len(w),words_timed_pct=round(100*got/want,2),median_confidence=round(statistics.median(conf),2),confident_pct=round(100*sum(c>=.7 for c in conf)/len(conf),1))
        if q['agree_with_mp3quran_pct'] and gone.get(q['reciter'],[0])[0]:
            n=int(q['ayahs_compared']); ok=n-sum(x['reciter']==q['reciter'] for x in T['differs-from-mp3quran'][1])-(gone[q['reciter']][0]-gone[q['reciter']][1]); n2=n-gone[q['reciter']][0]; ok2=ok-gone[q['reciter']][1]
            q.update(ayahs_compared=n2,agree_with_mp3quran_pct=round(100*ok2/n2,2))
    for n,(f,rows) in T.items():
        with (a.out/f'{n}.csv').open('w',encoding='utf-8',newline='') as g: x=csv.DictWriter(g,f); x.writeheader(); x.writerows(rows)
    print(a.version,'surahs re-timed',len(new))
if __name__=='__main__': main()
