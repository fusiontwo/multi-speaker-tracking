"""Print a JSON file's structure with truncated leaves (read-only helper)."""
import json, sys
def walk(x, pre='', depth=0, maxd=3, w=300):
    if isinstance(x, dict) and depth < maxd:
        for k, v in x.items():
            if isinstance(v, (dict, list)) and depth + 1 < maxd and len(json.dumps(v)) > w:
                print(f'{pre}{k}:'); walk(v, pre + '  ', depth + 1, maxd, w)
            else:
                print(f'{pre}{k}: {json.dumps(v, ensure_ascii=False)[:w]}')
    elif isinstance(x, list) and depth < maxd:
        print(f'{pre}[list len={len(x)}]')
        for v in x[:int(sys.argv[3]) if len(sys.argv) > 3 else 3]:
            walk(v, pre + '  - ', depth + 1, maxd, w)
    else:
        print(pre + json.dumps(x, ensure_ascii=False)[:w])
walk(json.load(open(sys.argv[1])), maxd=int(sys.argv[2]) if len(sys.argv) > 2 else 3)
