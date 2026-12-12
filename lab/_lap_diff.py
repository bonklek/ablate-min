import json, sys, hashlib
pa, pb = sys.argv[1], sys.argv[2]
ha = hashlib.sha256(open(pa,'rb').read()).hexdigest()
hb = hashlib.sha256(open(pb,'rb').read()).hexdigest()
print('sha256 A', ha)
print('sha256 B', hb)
print('BYTE-IDENTICAL' if ha==hb else 'DIFFER')
a, b = json.load(open(pa)), json.load(open(pb))
print('keysets equal:', set(a)==set(b))
for k in sorted(set(a)|set(b)):
    if a.get(k) != b.get(k):
        print('DIFF key:', k, '| A=', a.get(k), '| B=', b.get(k))
ra, rb = a.get('rounds', []), b.get('rounds', [])
print('rounds n:', len(ra), len(rb))
for x, y in zip(ra, rb):
    if x != y:
        print('ROUND DIFF:', json.dumps(x), '!=', json.dumps(y))
for r in ra:
    print('row:', json.dumps(r))
print('bake A:', a.get('bake'), '| bake B:', b.get('bake'))
print('topconf A:', a.get('topconf'), '| B:', b.get('topconf'))
