"""Which mp3quran files are no longer the ones our published timings were made on: their size now against audio-sha256.csv. Asks for headers only."""
import csv,os,sys,time,collections,urllib.request as u
from concurrent.futures import ThreadPoolExecutor
D=sys.argv[1]; rows=list(csv.DictReader(open(D+'/audio-sha256.csv')))
size=next(k for k in rows[0] if k in('bytes','size')); link=next((k for k in rows[0] if 'url' in k),None)
rec={r[next(k for k in r if k in('read_id','id','read'))]:r for r in csv.DictReader(open(D+'/reciters.csv'))}
rid=next(k for k in rows[0] if k in('read_id','read','id'))
def url(r):
    if link: return r[link]
    m=rec[r[rid]]; return m[next(k for k in m if 'url' in k or 'server' in k)].rstrip('/')+'/%03d.mp3'%int(r['surah'])
def go(r):
    e=''
    for k in range(4):
        try:
            h=u.urlopen(u.Request(url(r),method='HEAD',headers={'User-Agent':'Mozilla/5.0'}),timeout=30).headers
            return r,int(h.get('Content-Length') or 0),h.get('Last-Modified','')
        except Exception as x: e=str(x)[:60]; time.sleep(1+2*k)
    return r,-1,e
with ThreadPoolExecutor(6) as ex: out=list(ex.map(go,rows))
w=csv.writer(open((sys.argv[2] if len(sys.argv)>2 else 'changed.csv'),'w')); w.writerow(['read','surah','published','now','modified'])
g=collections.defaultdict(list)
for r,n,m in out:
    if n!=int(r[size]): w.writerow([r[rid],r['surah'],r[size],n,m]); g[r[rid]].append((r['surah'],int(r[size]),n,m[5:16]))
print('checked',len(out),'differ',sum(len(v) for v in g.values()),'no answer',sum(n<=0 for _,n,_ in out))
for i,l in sorted(g.items(),key=lambda x:-len(x[1])): print(i,len(l),[(s,f'{(n-a)/a*100:+.2f}%' if n>0 else m,m) for s,a,n,m in l][:12])
