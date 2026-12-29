"""Recalculate the trial from request timings and cross-check output identities."""
from pathlib import Path
import csv,math

root=Path(__file__).parent
if not __debug__:raise RuntimeError('Assertions must be enabled')
def load(name):
    with (root/name).open() as f:return list(csv.DictReader(f))

def check(source,expected,placements,recorded):
    assert set(r['mode'] for r in source)==set(expected)
    assert len(source)==12*len(expected)
    assert len({r['engine_sha256'] for r in source})==1
    assert len({r['scores_sha256'] for r in source})==1
    assert len(recorded)==9*len(expected)
    for r in source:
        a=placements[r['run']]
        assert a['scores_sha256']==r['scores_sha256']
        assert a['engine_sha256']==r['engine_sha256']
        assert (a['primary_slots'],a['helper_slots'])==('2929','4263')
        assert a.get('side',a['lazy'])==r['mode']
        assert r['reused_tokens']=='0' and r['generated']=='1200'
        assert (r['input_sha256'],r['token_sha256'])==refs[(r['task'],r['seed'])]
        assert abs(float(r['decode_tokens_s'])-1200000/float(r['decode_ms']))<1e-6
    for m in expected:
        for order in ['r','t']:
            part=[r for r in source if r['order']==order and r['mode']==m]
            assert len(part)==len(refs)==6
            assert [(r['seed'],r['task']) for r in part]==[(s,t) for s in (['1','211','3'] if order=='r' else ['3','211','1']) for t in ['conv','prose']]
    for result in recorded:
        s=[x for x in source if result['mode']==x['mode'] and result['order'] in ('all',x['order']) and result['task'] in ('both',x['task'])]
        tot=lambda k:sum(float(x[k]) for x in s)
        rate=1000*tot('generated')/tot('decode_ms')
        assert math.isclose(rate,float(result['tps']))
        assert math.isclose(tot('decode_ms')/tot('windows'),float(result['ms_per_window']))
        assert math.isclose(tot('verify_total_ms')/tot('windows'),float(result['verify_ms']))
        if result['order']=='all':
            print(result['mode'],result['task'],round(rate,3),'t/s',round(1000*tot('windows')/tot('decode_ms'),3),'passes/s')

refpath=root.parent/'compact-reduction'/'requests.csv'
if not refpath.exists():refpath=root.parent/'Nano-short-projection'/'requests.csv'
if refpath.exists():
    with refpath.open() as f:
        refs={(r['case'].split('-')[-1],r['seed']):(r['input_hash'],r['token_hash']) for r in csv.DictReader(f) if r['build']=='63' and r['mode']=='1'}
else:
    refs={(r['task'],r['seed']):(r['input_sha256'],r['token_sha256']) for r in load('requests.csv') if r['run']=='p01r0'}
assert len(refs)==6
for build,stem,modes in [(66,'','01'),(67,'side-','013')]:
    if build==67 and not (root/'side-rates.csv').exists():continue
    print('R'+str(build))
    check(load(stem+'requests.csv'),modes,{r['run']:r for r in load('modes'+str(build)+'.csv')},load(stem+'rates.csv'))
c=load('checks.csv')
assert all(int(x['wrong'])==0 and 0<int(x['skipped'])<int(x['windows']) for x in c)
assert int(c[-1]['required'])>0
print('Gate audit through',c[-1]['rows'],'rows')
if (root/'side-rates.csv').exists():
    study=load('verification.csv')
    for s in load('verification-summary.csv'):
        r=[x for x in study if (x['mode'],x['width'])==(s['mode'],s['width'])]
        assert len(r)==int(s['count'])
        ms=sum(float(x['verify_ms']) for x in r)/len(r)
        assert math.isclose(ms,float(s['mean_verify_ms']))
        assert math.isclose(.8*ms,float(s['required_at_800']))
    c=load('side-checks.csv')
    assert all(int(x['wrong'])==0 for x in c)
    assert int(c[-1]['windows'])>=256
    assert {x['scores_sha256'] for x in load('requests.csv')+load('side-requests.csv')}=={load('modes66.csv')[0]['scores_sha256']}
    print('Side audit through',c[-1]['rows'],'rows')
if (root/'direct.csv').exists():
    rs=load('direct.csv')
    modes={r['run']:r for r in load('modes67.csv')}
    assert len(rs)==16 and {r['run'] for r in rs}=={'p01l3','p01l0'}
    refs_long={}
    for r in rs:
        mode=modes[r['run']]
        assert mode['side']==r['run'][-1] and mode['lazy']==str(int(mode['side']=='3'))
        assert r['reused_tokens']=='0' and mode['scores_sha256']==r['scores_sha256']
        assert math.isclose(1000*int(r['generated'])/float(r['decode_ms']),float(r['decode_tokens_s']),rel_tol=1e-8)
        pair=r['input_sha256'],r['token_sha256']
        if r['task'].startswith('sample'):
            assert refs[(r['task'].split('-')[-1],r['seed'])]==pair
        else:
            assert int(r['prompt_tokens'])=={'long':261888,'long-chat':260888}[r['task']]
            if r['task']=='long':
                assert int(r['generated'])==76 and pair[1]=='00e0e38947dbede0196ca0718b9ae62fb194fb970b8335007d63261395f7d836'
            assert refs_long.setdefault(r['task'],pair)==pair
    for name in ('p01l3','p01l0'):
        for label in ('sample-conv','sample-prose','long','long-chat'):
            xs=[r for r in rs if (r['task'],r['run'])==(label,name)]
            print(name,label,'%.3f t/s'%(1000*sum(int(r['generated']) for r in xs)/sum(float(r['decode_ms']) for r in xs)))
if (root/'combined.csv').exists():
    xs=load('combined.csv')
    assert len(xs)==44
    assert len({(r['engine_sha256'],r['scores_sha256']) for r in xs})==1
    assert all(r['reused_tokens']=='0' for r in xs)
    for name in ['p01l3','p01l0','p02q0','p02q3']:
        role=modes[name]
        assert role['side']==name[-1] and role['lazy']==str(int(name[-1]=='3'))
        batch=[r for r in xs if r['run']==name]
        assert len(batch)==(8 if name[3]=='l' else 14)
        keys=['1','211','3'] if name[3]=='l' else ['3','211','1']
        assert [(a['seed'],a['task']) for a in batch[:6]]==[(s,k) for s in keys for k in ('sample-conv','sample-prose')]
        assert all(r['engine_sha256']==role['engine_sha256'] and r['scores_sha256']==role['scores_sha256'] for r in batch)
    assert [r for r in xs if r['run'][3]=='l']==rs
    inputs={t['task']:t['input_sha256'] for t in load('tasks.csv')}
    assert len(inputs)==8
    for r in xs:
        pair=r['input_sha256'],r['token_sha256']
        if r['task'].startswith('hold'):
            assert r['input_sha256']==inputs[r['task']]
            assert refs_long.setdefault(r['task'],pair)==pair
        elif r['task'].startswith('sample'):
            assert refs[(r['task'].split('-')[-1],r['seed'])]==pair
    assert len(refs_long)==10
    for case in ('sample-conv','sample-prose','sample','hold'):
        def rate(key):
            rows=[r for r in xs if r['task'].startswith(case) and r['run'][-1]==key]
            return sum(int(r['generated']) for r in rows)*1000/sum(float(r['decode_ms']) for r in rows)
        print(case,'%.3f to %.3f t/s, %+.2f%%'%(rate('0'),rate('3'),100*(rate('3')/rate('0')-1)))
