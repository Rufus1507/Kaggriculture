import time
from kaggle_environments import make
import submission

env = make("kaggriculture", configuration={"episodeSteps": 720, "seed": 42})
env.reset()
print("Starting turn loop directly with submission.agent...", flush=True)
t0 = time.time()
for step in range(720):
    obs = env.state[0].observation
    action = submission.agent(obs)
    opp_action = env.agents["random"](env.state[1].observation)
    env.step([action, opp_action])
    if env.done:
        break
print(f"Direct loop finished in {time.time()-t0:.2f}s, Final Money = ${env.state[0].reward:,.2f}", flush=True)
