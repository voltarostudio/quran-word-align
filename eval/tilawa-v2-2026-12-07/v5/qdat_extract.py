import pyarrow.parquet as pq, soundfile as sf, numpy as np, io, json, glob
meta = open('meta.jsonl', 'w'); n = 0
for f in sorted(glob.glob('data/*.parquet')):
    t = pq.read_table(f).to_pylist()
    for r in t:
        a, sr = sf.read(io.BytesIO(r['audio']['bytes']), dtype='float32')
        if a.ndim > 1: a = a.mean(1)
        assert sr == 16000, sr
        p = f"clips/{r['id']}.f32"; a.astype('<f4').tofile(p)
        m = {k: r[k] for k in ('separate_tide', 'the_tight_noon', 'concealment', 'target', 'age', 'gender', 'id', 'original_id')}
        m.update(clip=p, secs=round(len(a)/sr, 2), file=r['audio'].get('path')); meta.write(json.dumps(m) + '\n'); n += 1
print(n)
