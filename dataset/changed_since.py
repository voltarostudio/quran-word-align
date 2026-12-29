"""Which surahs' timings changed between two versions, and where a reciter goes back: for an app that packs the timings.

    python dataset/changed_since.py OLD NEW OUT.csv

One row a surah of NEW: `changed` (1: its timings are not OLD's), `timings_sha256` of its file, `goes_back`: how many times the reciter returns
from an ayah to an earlier one, `at_ms`: the moments, `ayahs_back`: from>to for each; `words_again`: words said again inside their ayah.
It also counts, over all of NEW: words of two ayahs at one moment (mend.py), and ayahs that end after the ayah two places on begins, where
neither is read twice."""
import csv,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from build import sha256
from mend import seconds

def back(d):
    """[(ms, from ayah, to ayah)]: each return to an earlier ayah"""
    w=sorted((x[1],int(a)) for a,ws in d.items() for x in ws)
    return [(t,a,b) for (_,a),(t,b) in zip(w,w[1:]) if b<a]
def two_on(d):
    """ayahs that end after the ayah two places on begins: (all, those the reciter does not go back over)"""
    s={int(a):min(x[1] for x in ws) for a,ws in d.items() if ws}; e={int(a):max(x[2] for x in ws) for a,ws in d.items() if ws}; b=back(d)
    hit=[a for a in s if a+2 in s and e[a]>s[a+2]]
    return hit,[a for a in hit if not any(y<=a<x for _,x,y in b)]

if __name__=='__main__':
    old,new,out=map(Path,sys.argv[1:4]); ids={r['reciter']:r['read_id'] for r in csv.DictReader((new/'reciters.csv').open(encoding='utf-8'))}; rows=[]; n=[0,0,0,0]
    for f in sorted(new.glob('timings/*/*.json')):
        d=json.loads(f.read_text()); g=old/f.relative_to(new); b=back(d); s=seconds(d); t,u=two_on(d); n[0]+=s>0; n[1]+=s; n[2]+=len(t); n[3]+=len(u)
        rows.append(dict(reciter=f.parent.name,read_id=ids[f.parent.name],surah=int(f.stem),changed=int(not g.exists() or json.loads(g.read_text())!=d),timings_sha256=sha256(f),goes_back=len(b),
                         at_ms=' '.join(str(x[0]) for x in b),ayahs_back=' '.join(f'{x}>{y}' for _,x,y in b),words_again=sum(len(v)-len({w[0] for w in v}) for v in d.values())))
    with out.open('w',encoding='utf-8',newline='') as h: x=csv.DictWriter(h,rows[0]); x.writeheader(); x.writerows(rows)
    print(f"{len(rows)} surahs, changed {sum(r['changed'] for r in rows)} in {len({r['reciter'] for r in rows if r['changed']})} recitations; the reciter goes back to an earlier ayah in {sum(r['goes_back']>0 for r in rows)}")
    print(f"words of two ayahs at one moment: {n[0]} surahs, {n[1]:.0f} s; ayahs ending after the ayah two on begins: {n[2]}, of them where nobody goes back: {n[3]}")
