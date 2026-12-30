"""Score class-aware NMS implementations on fixed edge cases."""
import argparse, json, math, statistics, time
from importlib import import_module
from pathlib import Path

def iou(a,b):
    w,h = [max(0,min(a[i+2],b[i+2])-max(a[i],b[i])) for i in (0,1)]
    area = lambda r: (r[2]-r[0])*(r[3]-r[1])
    return w*h/(area(a)+area(b)-w*h)

def nms(rows, threshold=.5):
    kept = []
    eligible = [i for i, r in enumerate(rows)
                if all(map(math.isfinite, r)) and r[2] > r[0] and r[3] > r[1]]
    for i in sorted(eligible, key=lambda i: -rows[i][4]):
        r = rows[i]
        if all(rows[j][5] != r[5] or iou(rows[j], r) <= threshold for j in kept):
            kept.append(i)
    return kept


# These fixtures are shared with the actual JavaScript browser NMS tests.
# "NaN" is a string because JSON does not support non-finite numbers.
cases = [(case["name"], [tuple(float("nan") if x == "NaN" else x for x in row)
                         for row in case["rows"]], case["expected"])
         for case in json.loads(Path(__file__).with_name("nms_cases.json").read_text())]

def evaluate(fn):
    failures={}
    for name,rows,expected in cases:
        try:
            actual=list(fn(rows.copy(),.5))
            if actual!=expected:
                failures[name]=dict(expected=expected,actual=repr(actual))
        except Exception as exc:
            failures[name]=str(exc)
    return dict(passed=len(cases)-len(failures),total=len(cases),failures=failures)

def measure(fn,rows):
    times=[]
    for i in range(33):
        batch=rows.copy()
        start=time.perf_counter_ns()
        result=list(fn(batch,.5))
        if i>=3:
            times.append((time.perf_counter_ns()-start)/1e6)
    return dict(boxes=len(rows),kept=len(result),runs=30,
                median_ms=statistics.median(times),p95_ms=sorted(times)[28])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--candidate',help='local Python module exposing nms')
    args=p.parse_args()
    fn=import_module(args.candidate).nms if args.candidate else nms
    report=evaluate(fn)
    if not report['failures']:
        report['synthetic_nms']=measure(fn,[(x,y,x+10,y+10,.9,3)
            for x in range(15) for y in range(15)])
    print(json.dumps(report,indent=2))
    raise SystemExit(int(bool(report['failures'])))
