import sys,csv
r=list(csv.reader(l for l in sys.stdin if l[:1].isdigit()))
for x in r[:12]: print(f"{x[0]:>5}% {float(x[1])/20/1e6:8.2f} ms/step n/step={int(x[2])/20:6.1f} {x[8][:90]}")
