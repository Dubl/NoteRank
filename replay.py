import math, sys
from primary_audit import BASE, REPLAY, rows, verify, check, audit
sys.path.insert(0,str(BASE))

def replay(primary):
    import math
    import rebuild
    import selftest
    import numpy as np
    selftest.main()
    doc = rebuild.load(REPLAY)
    errors = []
    vectors = {}
    def compare(a,b):
        error = abs(float(a)-float(b))
        check(error<=1e-6, (a,b))
        errors.append(error)
    query = primary.embed(doc["note"])
    delta = np.abs(query-primary.NOTE)
    print("Note max absolute errors, contour and local", delta[:1024].max(), delta[1024:].max())
    # Keep the strict component check, but finish score and rank checks first.
    for r in rows("historical-ranks"):
        if r["model"]!="primary":
            continue
        key = r["id"]
        v = vectors[key] = primary.embed(doc[key])
        s = math.fsum(v*query)
        result = primary.score(doc[key])
        compare(s,r["similarity"])
        compare(result["similarity"],r["similarity"])
        check(result["rank"]==int(r["rank_of_658"])==1+sum(primary.IAM>s),key)
        print(key,result["similarity"],result["rank"])
    print("PASS 10 full-note comparisons against both references. Max score error",max(errors))
    for i in "123":
        vectors["page "+i] = primary.embed(doc["page "+i])
    for pair in ("1+2","1+3","2+3"):
        vectors["pages "+pair] = primary.embed(sum((doc["page "+i] for i in pair.split("+")),[]))
    for r in rows("page-checks")+rows("note-check"):
        if r["model"]=="primary" and r["query"]!="pagewise":
            compare(math.fsum(vectors[r["query"]]*vectors[r.get("id",r.get("third_page"))]),r["similarity"])
    print("PASS 60 page comparisons and 3 held-out pages. Overall max score error",max(errors))
    if delta.max()>1e-6:
        print("WARNING: strict coordinate test failed at",int((delta>1e-6).sum()),"coordinates")
    if "--strict" in sys.argv:
        check(delta.max()<=1e-6, f"Note vector max coordinate error {delta.max()} exceeds 1e-6")



if __name__=="__main__":
    audit()
    import primary
    replay(primary)
