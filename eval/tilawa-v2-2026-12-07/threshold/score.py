import json, subprocess, sys, os
H=os.path.dirname(os.path.abspath(__file__))+"/.."
P={(d['set'],d['id']):d for d in map(json.loads,open(H+'/planted.jsonl'))}
C={(d['set'],d['id']):d for d in map(json.loads,open(H+'/items.jsonl')) if not d['marked']}
def run(src, items, T, omit):
    out=subprocess.run([H+'/exp/tracker'],stdin=open(H+'/'+src),capture_output=True,text=True,env={**os.environ,'CONFIRM_AT':str(T)}).stdout
    hit=fal=n=cf=0
    for l in out.splitlines():
        d=json.loads(l);k=(d['set'],d['id'])
        if k not in items: continue
        it=items[k];fl={int(m['word']) for m in d['mistakes']}&set(range(it['from'],it['to']+1));n+=1
        if omit: hit+=it['omitted'] in fl; fal+=len(fl-{it['omitted']})
        else: fal+=len(fl); cf+=bool(fl)
    return (100*hit/n, fal/n) if omit else (100*cf/n, fal/n)
for ear,p,c in [('tiny','planted.jsonl','items.jsonl'),('ear','j5-planted.jsonl','j5-clean.jsonl')]:
    for T in [float(x) for x in os.environ.get("TS","1,0.85,0.75,0.6,0.5").split(",")]:
        a=run(p,P,T,True); b=run(c,C,T,False)
        print(f"{ear} T={T}: caught {a[0]:.0f}%  other/planted {a[1]:.2f} | clean flagged {b[0]:.0f}%  flags/clean {b[1]:.2f}")
