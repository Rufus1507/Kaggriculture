import subprocess

cmd = "git log -n 6 --oneline"
out = subprocess.check_output(cmd, shell=True).decode()
print("=== RECENT COMMITS ===")
print(out)

# Diffs between commits
cmd2 = "git diff 2d11717 46cebbb agent/planner.py"
print("=== DIFF planner.py (2d11717 -> 46cebbb) ===")
print(subprocess.check_output(cmd2, shell=True).decode())

cmd3 = "git diff 46cebbb 508d977 agent/planner.py"
print("=== DIFF planner.py (46cebbb -> 508d977) ===")
print(subprocess.check_output(cmd3, shell=True).decode())
