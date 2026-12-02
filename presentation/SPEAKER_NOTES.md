# Speaker notes: Coin-Collector Gridworld presentation

Taher Awad · ID 21100797 · AIE322 Advanced Machine Learning

The notes below match the slides in `AIE322_RL_Gridworld_Slides.pdf`, one section per slide.

## 1. Learning to Play a Coin-Collector Gridworld

Hello, I’m Taher Awad. This project designs a small game, frames it as a reinforcement-learning problem, and compares five learning methods on it, all written from scratch in NumPy. On the right is the game map: the agent starts top-left, the goal is bottom-right, and on the way there are coins to collect, traps to avoid and walls that block movement.

## 2. One game, five learners, one fair comparison

The project has four parts. First, the environment: a slippery 8 by 8 gridworld. Second, five algorithms covering the three required families: Dynamic Programming, Temporal Difference and Policy Gradient. Third, a careful evaluation with 20 independent training runs per method, held-out test episodes and proper statistical tests. Fourth, the deliverables: the report, a live demo, training videos and the public repository.

## 3. Reach the goal, grab coins, don’t fall in

This is the game. The agent starts in the top-left corner and must reach the goal in the bottom-right. The requirements asked for obstacles, collectibles and a goal: walls and traps are the obstacles, coins are the collectibles. A small step cost rewards short paths, and the slippery floor makes it stochastic, so a good policy has to keep a safe distance from traps, not just find the shortest route. A key question for the agent is whether a coin is worth the detour.

## 4. The game as a Markov Decision Process

Here is the formal specification. The state is the agent’s row and column plus a three-bit coin mask, one bit per coin. That gives 512 state indices, of which 416 are reachable. There are four actions. Transitions are stochastic: the intended move happens 90 percent of the time, and the agent slips to each side 5 percent of the time. The episode terminates at the goal or a trap, and is truncated after 100 steps. The coin mask is the important design decision: without it, stepping on a coin cell would sometimes pay and sometimes not, depending on hidden history, and the problem would not be Markov.

## 5. One function drives both play and planning

The flowchart shows one call to step: sample the actual direction with the slip, apply the step cost, then check wall, coin, goal and trap, then the time limit. The interface is Gymnasium-style: reset and step, returning the next observation, the reward, and separate terminated and truncated flags. The same internal function is used to build the exact transition model as arrays, which Value Iteration needs. Because both come from one function, the model and the real game can never disagree, and a unit test checks that sampled transitions match the model’s probabilities.

## 6. Three families, five methods

The requirements ask for one Dynamic Programming method, one Temporal Difference method and one Policy Gradient method. I implemented Value Iteration, Q-learning and REINFORCE for those, and added SARSA and a one-step Actor-Critic so that each family has an interesting comparison: off-policy versus on-policy TD, and Monte Carlo versus bootstrapped policy gradient. Everything is tabular: one number per state or state-action pair, implemented with NumPy only.

## 7. Value Iteration: optimal in 72 sweeps

Value Iteration uses the known model. Each sweep applies the Bellman optimality backup to all 512 states at once. On the left, the maximum change per sweep falls geometrically, by roughly a factor gamma each sweep, and reaches the threshold of 10 to the minus 8 after 72 sweeps, which takes about 4 milliseconds. On the right is an interesting detail: the greedy policy is already optimal after about 20 sweeps. The values only need to be accurate enough to rank the actions correctly, not to converge fully.

## 8. Q-learning vs SARSA: one word apart

Both methods learn a table of action values from single transitions, without a model. The only difference is the target. Q-learning is off-policy: it uses the maximum over next actions, so it learns the value of the greedy policy. SARSA is on-policy: it uses the action the epsilon-greedy policy actually takes next, so it learns the value of the policy it follows, exploration included. Both explore with epsilon-greedy, decaying from 1 to 0.05. One subtle point: when an episode is cut off by the 100-step limit, that state is not really terminal, so the update still bootstraps from the next state.

## 9. REINFORCE vs Actor-Critic: same policy, different feedback

Both policy-gradient methods use exactly the same parameterisation: a softmax over action preferences theta, and a table w of state values. For a tabular softmax, the gradient of log pi is simply one-hot of the action minus the policy. REINFORCE waits until the episode ends and uses the Monte Carlo return minus the baseline as the advantage; I also added an entropy bonus because it kept collapsing early. The Actor-Critic updates after every step and uses the critic’s TD error delta as the advantage. Keep this difference in mind: it explains the biggest result of the project.

## 10. A fair, repeatable comparison

To compare fairly, every method plays the same game with the same rewards, discount and time limit, and each learning method gets the same 3,000 training episodes. Each method is trained 20 times with different seeds. Hyperparameters were tuned on three separate seeds, and every trained agent is tested on the same 200 held-out episodes it has never seen. The unit of analysis is one training run, so I report the mean with a 95% confidence interval over runs and compare methods with Welch’s t-test, correcting for multiple comparisons with Holm–Bonferroni.

## 11. Four methods near the optimum, one far behind

Here are the main results on the 200 held-out test episodes. Value Iteration is optimal: average reward 12.85 and 97.5 percent success. The 2.5 percent it misses are slips into traps that no policy can fully avoid. Q-learning, SARSA and the Actor-Critic are all within a few tenths of that, and all 20 of their runs learn to reach the goal. REINFORCE is far behind: only 9 of its 20 runs solve the task, which is why its confidence interval is so wide. Value Iteration needs no environment steps at all because it uses the model; among the learners, the Actor-Critic uses the fewest steps.

## 12. Q-learning, SARSA and Actor-Critic are statistically tied. REINFORCE is significantly worse.

This is the main conclusion. On final performance, Q-learning, SARSA and the Actor-Critic cannot be told apart: none of the pairwise differences is significant after the Holm correction, and none is significantly different from the optimal Value Iteration policy. REINFORCE is significantly worse than all of them, with p below 0.001. One lesson for me: in my first run with only 5 seeds, Q-learning seemed to beat SARSA. With 20 runs and proper statistical tests, that difference vanished, so I would have reported a false result.

## 13. Actor-Critic learns fastest

These are the learning curves, averaged over 20 runs with 95 percent confidence bands. On the left is the return during training, which includes exploration; on the right is the exact value of the current greedy policy, computed from the model so there is no sampling noise. The dashed line is the optimum from Value Iteration. The Actor-Critic, in pink, rises almost immediately: its median run reaches 95 percent of optimal after 450 episodes, against 700 for Q-learning and 1,450 for SARSA. REINFORCE, in yellow, flattens out far below.

## 14. Why REINFORCE walks into a trap

This figure shows every single run. On the left, REINFORCE: 9 runs reach the goal, but 11 get stuck in the dashed lines, at a policy that walks straight into a trap. The reason is the reward structure combined with Monte Carlo returns. Early on, almost every episode is a long random walk that scores minus 20 to minus 50, while an episode that ends in the nearest trap scores only about minus 10. So the actions that lead into a trap look better than average and get reinforced, and once the softmax is nearly deterministic the gradient vanishes. On the right, the Actor-Critic: all 20 runs succeed. Its critic learns that trap cells are worth minus 10, so stepping into one gives a clearly negative TD error immediately, while moves toward the goal get positive feedback as the goal’s value propagates backwards.

## 15. Different algorithms, same route

Here are the learned policies. The arrows show the greedy action in each cell before any coin is collected, and the line shows the route the policy takes without slipping. Value Iteration, Q-learning, SARSA and the Actor-Critic all discover the same route: down the left side through coin 2, through coin 3, along row 4 and down the right edge to the goal. Interestingly, the optimal policy skips coin 1 in the top-right corner: the detour costs more in step penalties and discounting than the +3 it pays. The failed REINFORCE run, bottom right, goes directly into a trap.

## 16. What the design choices change

The requirements ask how reward design, state representation and hyperparameters affect performance, so I ran ablations, each with 20 runs. Panel a: if the agent only sees its position, the problem is no longer Markov, because a coin cell looks the same before and after the coin is taken. Q-learning drops from 12.8 to 8.2 and the Actor-Critic from 12.7 to 3.7, because its critic has to give one value to two very different situations. Panel b: if coins give no reward, the agents mostly ignore them, showing that the reward terms directly set the behaviour. Panel c: more slip hurts every method; the Actor-Critic stays closest to the optimum, while Q-learning becomes unstable because its learning rate was tuned for slip 0.1. Hyperparameter sensitivity is in the report: REINFORCE fails without the entropy bonus, while the Actor-Critic works for every setting I tried.

## 17. Five trained agents, one test episode

This animation shows the five trained agents playing the same held-out test episode. Because the episode seed is the same, the random slips are identical for every agent, so any difference comes from the policies. Here all five reach the goal with two coins; the REINFORCE agent shown is its best run. If there is time, I can also run the live Pygame demo with python play.py, or let someone play the game with the arrow keys using the human flag.

## 18. The Actor-Critic over its lifetime

To show how an agent advances over its lifetime, I saved the policy at 14 checkpoints during training and replayed each one on the same held-out episode. At episode 0 the policy is uniform and the agent wanders; within a few hundred episodes it finds the goal, then the route settles through the two coins. The chart on the right tracks the exact value of the policy at each checkpoint against the optimum. The repository has the same video for every method, including a REINFORCE run that ends up in the trap.

## 19. What the project taught me

Four lessons. First, for policy gradient the advantage estimate matters more than anything: REINFORCE with Monte Carlo returns fell into the trap optimum, and switching to the critic’s TD error fixed it. Second, few runs can mislead: with 5 seeds I would have claimed Q-learning beats SARSA, which is not true with 20 runs and proper tests. Third, the state must be Markov, which required the coin mask. Fourth, an implementation detail: when an episode is cut off by the time limit, the learner must still bootstrap, otherwise it learns that running out of time is worth zero.

## 20. Three takeaways

To conclude. With the model, Value Iteration solves the game optimally in milliseconds. Without the model, Q-learning, SARSA and the Actor-Critic all learn near-optimal policies and are statistically tied, with the Actor-Critic learning fastest and being the least sensitive to its settings. REINFORCE fails in 11 of 20 runs, and the comparison with the Actor-Critic shows that the problem is the high-variance Monte Carlo advantage estimate, not the policy itself. The main limitation is that everything is tabular, which only works for a small state space; a bigger or randomised map would need function approximation.

## 21. Questions?

Thank you. Everything is in the public repository: the code, the report, every figure and the training videos. I’m happy to take questions, or to run the live demo.
