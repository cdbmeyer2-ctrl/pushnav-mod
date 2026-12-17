import json, sys, glob, os, math
from collections import defaultdict
from datetime import datetime

def newest():
    return max(glob.glob(os.path.expanduser('~/Downloads/PushNav_Telemetry_*.jsonl')), key=os.path.getmtime)

def sep(ra1, d1, ra2, d2):
    r = math.radians
    h = math.sin(r(d2 - d1) / 2) ** 2 + math.cos(r(d1)) * math.cos(r(d2)) * math.sin(r(ra2 - ra1) / 2) ** 2
    return math.degrees(2 * math.asin(min(1.0, math.sqrt(h)))) * 60

def pct(v, q):
    v = sorted(v)
    return v[int(round(q * (len(v) - 1)))] if v else float('nan')

def row(name, v, extra=''):
    if not v:
        print('  %-22s n=0' % name); return
    print('  %-22s n=%-4d p50=%7.2f p90=%7.2f p99=%7.2f max=%8.2f %s' % (name, len(v), pct(v, .5), pct(v, .9), pct(v, .99), max(v), extra))

paths = sys.argv[1:] or [newest()]
E, rej, ts, nlines = {}, defaultdict(int), [], 0
for si, p in enumerate(paths):
    for line in open(p, encoding='utf-8-sig'):
        if not line.strip(): continue
        try: rec = json.loads(line)
        except ValueError: continue
        nlines += 1
        try: ts.append(datetime.fromisoformat(rec['timestamp_utc']))
        except Exception: pass
        ia = (rec.get('payload') or {}).get('imu_alignment') or {}
        for e in ia.get('tracking_error_history') or []:
            E.setdefault((si, e['frame_id'], e['previous_anchor_frame_id']), dict(e, src=si))
        for k in ('imu_tracking_last_rejection', 'plate_solve_anchor_rejection'):
            if ia.get(k): rej[(k, json.dumps(ia[k], sort_keys=True)[:100])] += 1

L = sorted(E.values(), key=lambda e: (e['src'], e['frame_id']))
if not L:
    print('no tracking_error_history found'); sys.exit()
solved = {(e['src'], e['frame_id']): (e['solved_ra_j2000_deg'], e['solved_dec_j2000_deg']) for e in L}
for e in L:
    e['err'] = float(e['angular_error_arcmin'])
    e['el'] = max(float(e['elapsed_device_time_s']), 1e-6)
    pr = solved.get((e['src'], e['previous_anchor_frame_id']))
    e['trav'] = sep(pr[0], pr[1], e['solved_ra_j2000_deg'], e['solved_dec_j2000_deg']) if pr else None
    e['sid'] = 0.2507 * math.cos(math.radians(e['solved_dec_j2000_deg'])) * e['el']

print('files: ' + ', '.join(os.path.basename(p) for p in paths))
span = (max(ts) - min(ts)).total_seconds() if ts else 0
print('lines=%d wall=%.0f s comparisons=%d frames %s..%s' % (nlines, span, len(L), L[0]['frame_id'], L[-1]['frame_id']))
print('timing_basis:', {k: sum(1 for e in L if e.get('timing_basis') == k) for k in set(e.get('timing_basis') for e in L)})

print('\nERROR (arcmin) by time since last anchor  [drift = median err/elapsed (arcmin/s); sid = median err / sidereal drift]')
for lo, hi in [(0, .15), (.15, .5), (.5, 2), (2, 10), (10, 60), (60, 300), (300, 1e9)]:
    g = [e for e in L if lo <= e['el'] < hi]
    ex = ''
    if g:
        ex = 'drift=%.2f/s sid=%.2f' % (pct([e['err'] / e['el'] for e in g], .5), pct([e['err'] / e['sid'] for e in g], .5))
    row('%g-%g s' % (lo, hi) if hi < 1e9 else '>=%g s' % lo, [e['err'] for e in g], ex)

print('\nERROR (arcmin) by travel between the two solves')
for name, f in (('stationary (<0.3)', lambda t: t is not None and t < .3),
                ('slow (0.3-5)', lambda t: t is not None and .3 <= t < 5),
                ('fast (>=5)', lambda t: t is not None and t >= 5),
                ('no prev solve', lambda t: t is None)):
    row(name, [e['err'] for e in L if f(e['trav'])])
mv = [100 * e['err'] / e['trav'] for e in L if e['trav'] and e['trav'] >= 2]
if mv: print('  error as %% of travel (travel>=2 arcmin): n=%d p50=%.0f%% p90=%.0f%%' % (len(mv), pct(mv, .5), pct(mv, .9)))

print('\nPER CONTINUITY SEGMENT')
for c in sorted(set(e['continuity_id'] for e in L)):
    v = [e['err'] for e in L if e['continuity_id'] == c]
    s = sorted(v)[:-1] or v
    print('  id=%s n=%d rms=%.4f deg (excluding worst: %.4f) max=%.1f arcmin' % (c, len(v), math.sqrt(sum(x * x for x in v) / len(v)) / 60, math.sqrt(sum(x * x for x in s) / len(s)) / 60, max(v)))

print('\nWORST 10')
print('  frame  cont  elapsed_s  travel  err_arcmin  err/sidereal')
for e in sorted(L, key=lambda e: -e['err'])[:10]:
    tr = '%.1f' % e['trav'] if e['trav'] is not None else '-'
    print('  %-6s %-5s %9.2f %7s %10.1f %12.1f' % (e['frame_id'], e['continuity_id'], e['el'], tr, e['err'], e['err'] / e['sid'] if e['sid'] > 0 else 0))

ch = [(a['frame_id'], a['continuity_id'], b['continuity_id']) for a, b in zip(L, L[1:]) if a['continuity_id'] != b['continuity_id'] and a['src'] == b['src']]
print('\nCONTINUITY CHANGES (frame, from, to):', ch or 'none')
print('REJECTIONS seen:', dict(rej) if rej else 'none')
