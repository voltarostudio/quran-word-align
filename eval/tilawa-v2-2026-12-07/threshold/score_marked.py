import json, subprocess, sys, os
H=os.path.dirname(os.path.abspath(__file__))+"/.."
src=sys.argv[1]
M={(d['set'],d['id']):d for d in map(json.loads,open(H+'/items.jsonl')) if d['marked']}
for T in [1,0.85,0.75,0.6,0.5]:
    out=subprocess.run([H+'/exp/tracker'],stdin=open(H+'/'+src),capture_output=True,text=True,env={**os.environ,'CONFIRM_AT':str(T)}).stdout
    s={'letter':0,'letter_hit':0,'haraka':0,'haraka_hit':0,'false':0,'utt':0}
    for l in out.splitlines():
        d=json.loads(l);k=(d['set'],d['id'])
        if k not in M: continue
        it=M[k];fl={int(m['word']) for m in d['mistakes']}&set(range(it['from'],it['to']+1));s['utt']+=1
        mk={int(w):v for w,v in it['marked'].items()}
        for w,v in mk.items(): s[v]+=1; s[v+'_hit']+=w in fl
        s['false']+=len(fl-set(mk))
    print(f"T={T}: letter mistakes flagged {100*s['letter_hit']/s['letter']:.0f}%  haraka-only {100*s['haraka_hit']/s['haraka']:.0f}%  false/utt {s['false']/s['utt']:.2f}  (n={s['utt']})")
