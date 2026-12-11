# My RL glossary

Fill the last column **in your own words** (no copying). If you can't, re-read Lesson 1 or ask.
This page is your viva cheat sheet, so keep it updated as new terms come in.

| Term | Textbook meaning | In my streaming project | In my own words |
|---|---|---|---|
| Agent | The learner / decision-maker | The quality-picker inside the video player | |
| Environment | Everything the agent interacts with | Simulator: internet trace + buffer + video chunks | |
| State (s) | What the agent observes before acting | Buffer level, recent download speeds, last quality, chunks left | |
| Action (a) | A choice the agent can make | Pick 1 of 6 qualities for the next chunk | |
| Reward (r) | A number saying how good the last step was | QoE of that chunk: quality - 4.3 x freeze time - quality jump | |
| Episode | One full run from start to end | Streaming one whole video (49 chunks) | |
| Policy (pi) | The agent's rule: state -> action | "When buffer is low and speed is falling, pick low quality" | |
| Return (G) | Total (discounted) reward from now to the end | Total QoE for the rest of the video | |
| Discount factor (gamma) | How much future rewards count (0 to 1) | gamma = 0.99: avoiding a freeze 10 chunks later still matters | |
| Exploration | Trying actions to discover what works | Sometimes picking a random quality during training | |
| Exploitation | Using the best action known so far | Picking the quality the agent currently thinks is best | |
| Markov property | The future depends only on the current state, not the full history | Why we put recent speeds into the state | |
| MDP | Formal model: states, actions, rewards, transitions, gamma | The whole streaming problem written as (S, A, R, P, gamma) | |

## Why RL and not normal (supervised) ML?
- Supervised ML: every example comes with the correct answer (label).
- Here, nobody tells us the "correct quality" for each chunk. We only get a score **after** choosing,
  and a choice now (high quality) can cause a freeze **later**. Learning from delayed rewards by trial and error = RL.

My one-line answer for the viva:
>
