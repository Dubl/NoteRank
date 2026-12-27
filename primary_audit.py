"""Independent numerical checks on the primary release. No network or model fit."""
import csv
import hashlib
import math
import struct
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "primary"
REPLAY = ROOT / "work"
MANIFEST = "ef9b3c70498468bf3ee67669cd135fb11d1cdc1e51aa56429921610ffdd54870"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify():
    manifest = BASE / "SHA256SUMS"
    check(hashlib.sha256(manifest.read_bytes()).hexdigest() == MANIFEST, "Unknown release")
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        check(hashlib.sha256((BASE/name).read_bytes()).hexdigest() == digest, name)


def rows(name):
    with (BASE/"evidence"/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def reference():
    # Read the pinned little-endian float64 NPY files without importing the engine.
    with zipfile.ZipFile(BASE/"reference.npz") as f:
        def read(name, size):
            raw = f.read(name+".npy")
            offset = 10 + int.from_bytes(raw[8:10], "little")
            return struct.unpack(f"<{size}d", raw[offset:])
        return read("note", 7168), read("iam", 657)


def bootstrap_interval(changes):
    # Exact distribution of the mean of n draws from the observed -1,0,+1 outcomes.
    n = len(changes)
    counts = [changes.count(i) for i in (-1,0,1)]
    weights = [1]
    for _ in range(n):
        updated = [0]*(len(weights)+2)
        for i,w in enumerate(weights):
            for j,c in enumerate(counts):
                updated[i+j] += c*w
        weights = updated
    from itertools import accumulate
    cumulative = list(accumulate(weights))
    return [(next(i for i,w in enumerate(cumulative) if 40*w>=q*n**n)-n)/n for q in (1,39)]


def audit():
    verify()
    for line in (BASE/"evidence/inputs.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        target = REPLAY/name
        data = ((ROOT/"legacy/study"/name.removeprefix("fixtures/")).read_bytes()
                if name.endswith(".png") else (BASE/"evidence"/target.name).read_bytes())
        check(hashlib.sha256(data).hexdigest()==digest, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_bytes(data)
        check(target.read_bytes()==data, name)
    print("PASS release and replay inputs")
    note, gallery = reference()
    for part in (note[:1024], note[1024:]):
        check(abs(math.fsum(x*x for x in part)-.5)<1e-6, "Branch weight")
    hist = {r["id"]:float(r["similarity"]) for r in rows("historical-ranks") if r["model"]=="primary"}
    check(len(hist)==10, "Missing candidates")
    for r in rows("historical-ranks"):
        if r["model"]!="primary":
            continue
        s = hist[r["id"]]
        check(1+sum(x>s for x in gallery)==int(r["rank_of_658"]), r["id"])
        check(max(gallery)==float(r["highest_IAM"]), "Gallery maximum")
        parts = [float(c["contribution"]) for c in rows("components")
                 if c["model"]=="primary" and c["id"]==r["id"]]
        check(abs(sum(parts)-s)<1e-6, r["id"])
    del hist["R0101 print"]
    for key,s in sorted(hist.items(),key=lambda pair:-pair[1]):
        print(key, round(s,6), "separate",1+sum(x>s for x in gallery),
              "combined",1+sum(x>s for x in [*gallery,*hist.values()]))
    dev = rows("development")
    threshold = max(int(r["full_correct"]) for r in dev)-2
    eligible = [r for r in dev if int(r["full_correct"])>=threshold]
    winner = max(eligible,key=lambda r:(int(r["full_correct"])+int(r["two_lines_correct"]),
                                        float(r["mean_reciprocal_rank"])))
    model = winner["method"]
    check(model=="two_view_50", "Selection")
    groups = defaultdict(dict)
    for r in rows("paired"):
        group = groups[r["condition"],r["scorer"]]
        key = int(r["row"]),int(r["query_index"])
        rank,a,b = int(r["rank"]),float(r["genuine_cosine"]),float(r["nearest_other_cosine"])
        check(key not in group and 1<=rank<=657 and (rank==1)==(a>=b), r)
        group[key] = rank,a,b
    check(len(groups)==len(rows("results"))==36, "Group count")
    for r in rows("results"):
        group = groups[r["condition"],r["scorer"]]
        writers = defaultdict(list)
        for (_,writer),(rank,_,_) in group.items():
            writers[writer].append(rank==1)
        ranks,positive,negative = zip(*group.values())
        auc = sum((a>b)+.5*(a==b) for a in positive for b in negative)/len(group)**2
        metrics = [len(group),ranks.count(1),mean(map(mean,writers.values())),
                   sum(k<=5 for k in ranks),mean(1/k for k in ranks),auc]
        for name,value in zip(list(r)[2:],metrics,strict=True):
            check(abs(value-float(r[name]))<1e-12,(name,value,r))
    print("PASS",sum(map(len,groups.values())),"records, 36 metric sets")
    for r in rows("effects"):
        mode = r["condition"]
        old,new = groups[mode,"original"],groups[mode,model]
        check(old.keys()==new.keys(),mode)
        by_writer = defaultdict(list)
        for key in old:
            by_writer[key[1]].append((new[key][0]==1)-(old[key][0]==1))
        changes = sum(by_writer.values(),[])
        wins,losses = changes.count(1),changes.count(-1)
        check((wins,losses,len(by_writer))==tuple(int(r[k]) for k in ("page_gains","page_losses","writers")),mode)
        check(abs(mean(map(mean,by_writer.values()))-float(r["mean_gain"]))<1e-12,mode)
        if mode!="middle":
            check(len(changes)==len(by_writer)==151,mode)
            lo,hi = bootstrap_interval(changes)
            print("Exact bootstrap %", round(100*lo,2),round(100*hi,2))
            n = wins+losses
            p = 2*sum(math.comb(n,j) for j in range(min(wins,losses)+1))/2**n
            check(math.isclose(p,float(r["exact_p"]),rel_tol=1e-10),mode)
        print(mode, "correct before/after",*[sum(v[0]==1 for v in g.values()) for g in (old,new)],
              "gains/losses",wins,losses)
    for key in ("right","writing exercise"):
        g = groups["standard",model].values()
        print(key, "of",len(g),"at or above score, genuine",sum(a>=hist[key] for _,a,b in g),
              "best different writer",sum(b>=hist[key] for _,a,b in g))
    for r in rows("calibration"):
        if r["scorer"]=="augmented":
            continue
        g = groups[r["condition"],r["scorer"]].values()
        t = float(r["exclusive_cutoff"])
        if r["feature"]=="margin":
            check(sum(a-b>t for _,a,b in g)==int(r["present_correct_accepted"]),r)
            continue  # Wrong winners need the runner-up wrong score, absent from paired.csv.
        check(sum(b>t for _,a,b in g)==int(r["absent_accepted"]),r)
        check(sum(a>=b and a>t for _,a,b in g)==int(r["present_correct_accepted"]),r)
        check(sum(a<b and b>t for _,a,b in g)==int(r["present_incorrect_accepted"]),r)
    with (ROOT/"legacy/thresholds/searches.csv").open() as f:
        archive = list(csv.DictReader(f))
    matched = set()
    for rank,a,b in groups["standard","original"].values():
        hits = [r["query_index"] for r in archive if int(r["rank"])==rank and
                abs(1-float(r["true_distance"])**2-a)<1e-10 and abs(1-float(r["closest_wrong"])**2-b)<1e-10]
        if len(hits)==1:
            matched.update(hits)
    print("Previous archive baseline matches",len(matched),"/151")
    check(len(matched)==151,"Baseline discrepancies")


if __name__=="__main__":
    audit()
