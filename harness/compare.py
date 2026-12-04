#!/usr/bin/env python3
"""compare.py PY_DIR RUST_DIR : per-phase diff counts between upstream Python and Rust export dirs."""
import json,sys,difflib
def L(d,n): return json.load(open(f'{d}/{n}.json'))
def leaf(a,b,skip=('recovery_time_seconds',)):
    n=0
    if isinstance(a,dict):
        if not isinstance(b,dict): return 1
        for k in set(a)|set(b):
            if k in skip: continue
            n+= 1 if (k not in a or k not in b) else leaf(a[k],b[k])
    elif isinstance(a,list):
        if not isinstance(b,list): return 1
        n+=abs(len(a)-len(b))
        for x,y in zip(a,b): n+=leaf(x,y)
    elif a!=b: n=1
    return n
def schema(o,p=''):
    s=set()
    if isinstance(o,dict):
        for k,v in o.items(): s.add(p+'/'+k); s|=schema(v,p+'/'+k)
    elif isinstance(o,list) and o: s|=schema(o[0],p+'[]')
    return s
def main(py,rs):
    r={}
    a,b=L(py,'raw_transcription'),L(rs,'raw_transcription')
    pa,pb=a['pause_intervals'],b['pause_intervals']
    r['P1 VAD pauses (py/rust count)']=f"{len(pa)}/{len(pb)}"
    r['P1 VAD cut_point diffs']=sum(1 for x,y in zip(pa,pb) if x!=y)+abs(len(pa)-len(pb))
    ta=[t['phoneme'] for t in a['phoneme_tokens']];tb=[t['phoneme'] for t in b['phoneme_tokens']]
    sm=difflib.SequenceMatcher(None,ta,tb,autojunk=False)
    add=rem=chg=0
    for op,i1,i2,j1,j2 in sm.get_opcodes():
        if op=='insert':add+=j2-j1
        elif op=='delete':rem+=i2-i1
        elif op=='replace':chg+=max(i2-i1,j2-j1)
    r['P2 phonemes py/rust']=f"{len(ta)}/{len(tb)}"
    r['P2 added/removed/different']=f"{add}/{rem}/{chg}"
    r['P2 phoneme time diffs (aligned seq)']=sum(1 for x,y in zip(a['phoneme_tokens'],b['phoneme_tokens']) if x!=y) if len(ta)==len(tb) else 'n/a (length differs)'
    oa,ob=L(py,'output'),L(rs,'output')
    def words(o):
        w={};rep=[]
        for s in o['surahs']:
            for ay in s['ayahs']:
                rep.append((ay['ayah'],ay['matched_ref'],tuple(ay.get('repeated_ranges',[]))))
                for sg in ay['segments']:
                    for x in sg['words']: w.setdefault(x['location'],[]).append(x['word'])
        return w,rep
    wa,ra=words(oa);wb,rb=words(ob)
    r['P4 ayahs matched_ref/repeats differing']=sum(1 for x,y in zip(ra,rb) if x!=y)+abs(len(ra)-len(rb))
    r['P4 words missing/extra']=f"{len(set(wa)-set(wb))}/{len(set(wb)-set(wa))}"
    r['P5 ctc_aligned_phonemes value diffs']=leaf(L(py,'ctc_aligned_phonemes'),L(rs,'ctc_aligned_phonemes'))
    r['P5 output.json value diffs (final timing+scheme)']=leaf(oa,ob)
    r['P5 qurancaption_segments diffs']=leaf(L(py,'qurancaption_segments'),L(rs,'qurancaption_segments'))
    r['P5 recovered_speech diffs']=leaf(L(py,'recovered_speech'),L(rs,'recovered_speech'))
    sch=0
    for n in ['output','raw_transcription','ctc_aligned_phonemes','qurancaption_segments','recovered_speech']:
        sch+=len(schema(L(py,n))^schema(L(rs,n)))
    r['P5 schema/key differences (all 5 files)']=sch
    for k,v in r.items(): print(f'{k:52s} {v}')
if __name__=='__main__': main(sys.argv[1],sys.argv[2])
