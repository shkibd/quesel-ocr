"""run.py CLI MODEL_ROOT [PROFILE] : does every line of the test pages reach the reader for its script, and is it read right? Exit 77 (skipped) without the models."""
import collections, json, os, re, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); cli, models = sys.argv[1:3]; prof = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, '../../profiles/fast.txt')
if not os.path.isdir(os.path.join(models, 'v6_tiny_det_fg')): print('no models in', models); sys.exit(77)
cases = json.load(open(f'{HERE}/cases.json')); bad = n = 0
with tempfile.TemporaryDirectory() as t:
    img = os.path.join(t, 'img'); os.mkdir(img); [os.symlink(f'{HERE}/{c}.png', f'{img}/{c}.png') for c in cases]
    r = subprocess.run([cli, '--profile', prof, '--model-root', models, '--images', img, '--out', f'{t}/o.jsonl', '--warmup', '0', '--threads', '3'], stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, env={**os.environ, 'QUESEL_OCR_DEBUG_LINES': '1'}, text=True, errors='replace')
    if r.returncode: print(r.stderr[-800:]); sys.exit(1)
    out = {os.path.splitext(d['image'])[0]: [l['text'] for l in d['lines']] for d in map(json.loads, open(f'{t}/o.jsonl'))}
got, cur = {}, []   # page: [(reader, text)] of the lines that were kept
for l in r.stderr.splitlines():
    if m := re.match(r'line box=\d+ pass=1 .*? reader=(\S+) .*? text=(.*)', l): cur.append((os.path.basename(m[1]), m[2]))
    elif m := re.match(r'\[\d+/\d+\] (\w+)\.png', l): got[m[1]] = cur; cur = []
bag = lambda s: collections.Counter(re.sub(r'[\s\u200c\u200e\u200f]', '', s))
def close(a, b): x, y = bag(a), bag(b); return 2 * sum((x & y).values()) / max(1, sum(x.values()) + sum(y.values()))
for c, lines in cases.items():
    for want, text in lines:
        n += 1; k = max(got.get(c, []), key=lambda q: close(q[1], text), default=('none', '')); final = max(out.get(c, []), key=lambda q: close(q, text), default='')
        if close(k[1], text) < .8 or close(final, text) < .9 or not re.match(want, k[0]): bad += 1; print(f'{c}: "{text}" expected from {want}, got "{final}" from {k[0]}')
print(f'{n - bad} of {n} lines right'); sys.exit(bad > 0)
