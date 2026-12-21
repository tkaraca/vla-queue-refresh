"""Recalculate reported summaries from the accompanying CSV files. Python 3.9+.
No downloads, fitting, simulation, or writes. Run python reproduce.py.
"""
import csv, itertools, json
from collections import defaultdict
from statistics import mean, median
from pathlib import Path

BASE = Path(__file__).resolve().parent
TAU = 0.04490921460092068

def data(name):
    with (BASE / (name + '.csv')).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def group(rows, *keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return g

def branch(r, policy):
    if callable(policy):
        return policy(r)
    if policy == 'image':
        return 'refresh' if float(r['score']) > TAU else 'keep'
    if policy.startswith('oof_'):
        return 'refresh' if int(r[policy]) else 'keep'
    return policy

def value(r, policy, measure='cost', w=5):
    k = branch(r, policy)
    f, c, g = [int(r[k+'_'+key]) for key in ('failure','steps','calls')]
    return {'cost':576*f+c+w*g,'steps':c,'calls':g,'success':1-f}[measure]

def report(rows, policy):
    # Equal weighting by initial state, context within state, and seed within context.
    def avg(key):
        return mean(mean(mean(value(r,policy,key) for r in cell)
                         for cell in group(st,'condition').values())
                    for st in group(rows,'initial').values())
    cells = group(rows, 'initial', 'condition')
    refreshes = {key: {branch(row, policy) for row in cell} for key, cell in cells.items()}
    assert all(len(actions) == 1 for actions in refreshes.values())
    return dict(n=len(rows), successes=sum(value(r,policy,'success') for r in rows),
                contexts=len(cells),
                refresh_contexts=sum('refresh' in actions for actions in refreshes.values()),
                refresh_rollouts=sum(branch(row,policy)=='refresh' for row in rows),
                **{k:avg(k) for k in ('success','steps','calls','cost')})

def repeated_summary(rows, bowl):
    """Table 10 counts from task input 0, including the initial prediction."""
    keys = ('initial', 'condition', 'seed')
    paired = group(bowl, *keys)
    observed = group(rows, *keys)
    if len(rows) != 16 or len(observed) != 16 or observed.keys() != paired.keys():
        raise ValueError("Expected the 16 unique bowl cases in repeated.csv")
    methods = ('fixed', 'single', 'repeated')
    totals = {m: dict(successes=0, steps=0, calls=0, cost=0) for m in methods}
    for key, (r,) in observed.items():
        b, = paired[key]
        if int(r['prefix_seed']) != 199100 + int(r['initial']) - 37:
            raise ValueError("Incorrect prefix seed for %s" % (key,))
        if int(r['design_case']) != int(key == ('39', 'MINUS_Y', '199201')):
            raise ValueError("Incorrect design-case flag")
        for method in methods:
            success, steps, calls = (int(r[method + '_' + k])
                                     for k in ('success', 'steps', 'calls'))
            if success not in (0, 1) or not 1 <= steps <= 300 or not 1 <= calls <= (steps + 4)//5:
                raise ValueError("Invalid episode counts for %s" % (key,))
            if method != 'repeated':
                # The fixed and single schedules share 25 controls and 5 calls
                # before the one decision in bowl.csv. The extension can diverge earlier.
                rule = 'refresh' if method == 'fixed' else 'image'
                expected = (value(b, rule, 'success'), 25 + value(b, rule, 'steps'),
                            5 + value(b, rule, 'calls'))
                if (success, steps, calls) != expected:
                    raise ValueError("Baseline differs from bowl.csv for %s" % (key,))
            t = totals[method]
            t['successes'] += success
            t['steps'] += steps
            t['calls'] += calls
            t['cost'] += 576 * (1 - success) + steps + 5 * calls
    out = {}
    n = len(rows)
    fixed = totals['fixed']
    for method, t in totals.items():
        out[method] = dict(
            n=n, **t, success_pct=100*t['successes']/n, mean_steps=t['steps']/n,
            mean_calls=t['calls']/n, mean_cost=t['cost']/n,
            call_reduction_pct=None if method == 'fixed' else 100*(1-t['calls']/fixed['calls']),
            cost_reduction_pct=100*(1-t['cost']/fixed['cost']),
            step_change_pct=100*(t['steps']/fixed['steps']-1))
    return out


def calculate():
    bowl, drawer, dev = map(data,('bowl','drawer','development'))
    assert (len(bowl),len(drawer),len(dev)) == (16,8,108)
    assert len(group(dev,'initial'))==20 and len(group(dev,'initial','condition'))==38
    assert set(group(dev,'initial')).isdisjoint(group(bowl,'initial'))
    for ds in [bowl,drawer,dev]:
        for cell in group(ds,'initial','condition').values():
            assert len({x['score'] for x in cell})==1 and len({x['seed'] for x in cell})==len(cell)
            assert all((branch(x,'image')=='refresh')==(x['decision']=='refresh') for x in cell)
    results={}
    def compare(rows):
        return {p:report(rows,p) for p in ('image','keep','refresh')}
    results['bowl']=compare(bowl)
    results['drawer']={k[0]:compare(v) for k,v in group(drawer,'condition').items()}
    restored=lambda r:'refresh' if r['condition']=='BLACKOUT' else 'keep'
    for name,ds in [('bowl',bowl),('drawer',drawer)]:
        results[name+'_restoration']={'agreement':sum(branch(r,'image')==restored(r) for r in ds),**report(ds,restored)}
    results['drawer_restoration_by_condition']={
        key[0]: dict(agreement=sum(branch(r,'image')==restored(r) for r in subset),
                     **report(subset,restored))
        for key, subset in group(drawer,'condition').items()}
    results['development']={k:report(dev,'oof_'+k) for k in ('image_change','ridge_global6','ridge_spatial36')}
    levels=sorted({float(z['score']) for z in dev})
    assert len(levels)==38 and TAU in [(a+b)/2 for a,b in zip(levels,levels[1:])]
    assert abs(report(dev,'image')['cost'] - 9413/48)<1e-9
    results['omit_state']={i[0]:compare([x for x in bowl if x['initial']!=i[0]]) for i in group(bowl,'initial')}
    cells=group(bowl,'initial','condition')
    assert len(cells)==8 and all(len(v)==2 for v in cells.values())
    assignments=[]
    for chosen in itertools.combinations(cells,2):
        assignments.append(report(bowl,lambda r:'refresh' if (r['initial'],r['condition']) in chosen else 'keep'))
    ref=results['bowl']['image']['cost']
    results['matched_budget']=dict(n=len(assignments),mean_cost=mean(v['cost'] for v in assignments),
        mean_successes=mean(v['successes'] for v in assignments),perfect=sum(v['successes']==16 for v in assignments),
        cheaper=sum(v['cost']<ref for v in assignments),equal=sum(v['cost']==ref for v in assignments))
    diff=lambda r:value(r,'image')-value(r,'refresh')
    results['bowl_by_state']={}
    for (initial,), subset in group(bowl,'initial').items():
        delta = [diff(row) for row in subset]
        results['bowl_by_state'][initial] = dict(
            image=report(subset, 'image')['cost'], refresh=report(subset, 'refresh')['cost'],
            difference=mean(delta), lower=sum(x<0 for x in delta),
            tied=delta.count(0), higher=sum(x>0 for x in delta))
    ds=[diff(r) for r in bowl]
    totals=[sum(diff(r) for r in st) for st in group(bowl,'initial').values()]
    results['diagnostics']=dict(net_saving=-sum(ds),largest_saving=-min(ds),
        lower=sum(x<0 for x in ds),equal=ds.count(0),higher=sum(x>0 for x in ds),
        mean_difference=mean(ds),median_pair_difference=median(ds),state_differences=[n/4 for n in totals],
        state_mean_median=median([n/4 for n in totals]),
        cutoff_lower_inclusive=max(float(r['score']) for r in bowl if r['decision']=='continue'),
        cutoff_upper_exclusive=min(float(r['score']) for r in bowl if r['decision']=='refresh'))
    assert sum(ds)==-121 and min(ds)==-98 and results['matched_budget']['cheaper']==6
    results['call_weight_sensitivity']={w:mean(value(z,'image',w=w)-value(z,'refresh',w=w) for z in bowl) for w in (0,1,5,10)}
    results['costs_by_call_weight'] = {
        w: {p: mean(value(row, p, w=w) for row in bowl) for p in ('image','refresh')}
        for w in results['call_weight_sensitivity']}
    panel={}
    for (name,),rows in group(data('episodes'),'panel').items():
        pairs=group(rows,'initial','condition','policy_seed')
        assert all(len(p)==2 and {r['method'] for r in p}=={'threshold','aac'} for p in pairs.values())
        def summarize(rows):
            out={}
            for (m,),sub in group(rows,'method').items():
                out[m]={k:sum(float(z[k]) for z in sub) for k in ['task_steps','calls','candidates','model_seconds']}
                out[m]['successes']=sum(z['success']=='True' for z in sub)
            out['time_saved_pct']=100*(1-out['threshold']['model_seconds']/out['aac']['model_seconds'])
            out['steps_saved_by_aac_pct']=100*(1-out['aac']['task_steps']/out['threshold']['task_steps'])
            return out
        panel[name]=summarize(rows)
        panel[name]['pairs']=len(pairs)
        panel[name]['per_state']={k[0]:summarize(v) for k,v in group(rows,'initial').items()}
        panel[name]['faster_threshold']=sum(summarize(p)['time_saved_pct']>0 for p in pairs.values())
        panel[name]['shorter_aac']=sum(summarize(p)['steps_saved_by_aac_pct']>0 for p in pairs.values())
    results['episodes']=panel
    tech=data('encoder')
    t0,t1=[sum(float(r[k+'_seconds']) for r in tech) for k in ('initial','shared')]
    results['encoder']=dict(n=len(tech),initial=t0,shared=t1,reduction_pct=100*(1-t1/t0),
        matched_horizons=sum(r['original_steps']==r['shared_steps'] for r in tech),
        grip_changes=sum(int(r['prefix_grip_changes']) for r in tech),
        max_position_mm=max(float(r['max_prefix_translation_mm']) for r in tech),
        max_angle_deg=max(float(r['max_prefix_rotation_deg']) for r in tech))
    assert panel['shared']['pairs']==8 and panel['initial']['pairs']==16
    assert abs(panel['shared']['time_saved_pct']-22.7)<0.01
    assert abs(panel['initial']['time_saved_pct']-31.9)<0.05
    results['table10'] = repeated_summary(data('repeated'), bowl)
    return results

if __name__=='__main__':
    print(json.dumps(calculate(),indent=2))
