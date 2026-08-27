with open('logs/goose_trace_after_fix.log') as f:
    lines = f.readlines()

for idx, l in enumerate(lines[:140]):
    print(l.strip())
