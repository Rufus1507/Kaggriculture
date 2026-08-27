with open('logs/goose_trace_after_fix.log') as f:
    lines = f.readlines()

print(f"Total lines in log: {len(lines)}")
for idx, l in enumerate(lines):
    if any(k in l for k in ["BUILD_COOP", "BUILD_PASTURE", "PICKUP", "PLACE", "DROP", "BUY_ANIMAL"]) or idx < 5:
        print(l.strip())
