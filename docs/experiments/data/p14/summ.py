import csv,sys,statistics as s,collections
d=collections.defaultdict(list); sha=collections.defaultdict(set); labs=[]
for r in csv.DictReader(open(sys.argv[1])):
  d[(r['case'],r['label'])].append(float(r['train_ms'])); sha[r['case']].add(r['sha256'])
  if r['label'] not in labs: labs.append(r['label'])
base=sys.argv[2] if len(sys.argv)>2 else labs[0]
cases=list(dict.fromkeys(c for c,_ in d))
print("case n "+" ".join(labs)+"  shas")
for c in cases:
  b=s.median(d[(c,base)])
  print(c, len(d[(c,base)]), " ".join(f"{s.median(d[(c,l)]):.0f}[{min(d[(c,l)]):.0f}-{max(d[(c,l)]):.0f}]({100*(s.median(d[(c,l)])/b-1):+.1f}%)" for l in labs if d[(c,l)]), len(sha[c]))
