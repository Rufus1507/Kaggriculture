from pathlib import Path
code = Path("submission.py").read_text()
env = {}
exec(compile(code, "submission.py", "exec"), env)
callables = [(k, v) for k, v in env.items() if callable(v)]
print("All callables in env:")
for k, v in callables:
    print(f"  {k}: {v}")
print(f"\nLast callable: {callables[-1]}")
