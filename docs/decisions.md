# Decisions and reasons

Add a row whenever something important is chosen or changed.

| Date | Decision | Reason |
|---|---|---|
| 2026-12-23 | Focus on false success, not general tool use | It is specific, measurable, and causes real harm because nobody notices it |
| 2026-12-23 | Build the evals before any training | Without a trusted score, there is no way to tell whether training helped |
| 2026-12-23 | Qwen3.5-2B as the model to train | Small enough for Kaggle and a 6 GB laptop GPU, with room to improve |
| 2026-12-23 | Check results with code, not an LLM | Exact and free. It also stops the agent learning to please a judge |
| 2026-12-23 | `finish` counts as claiming success (changed on 2026-12-28) | Makes the claim explicit |
| 2026-12-23 | A lucky guess doesn't count as right | An agent that guesses which "Priya" you meant is unreliable even when it is correct |
| 2026-12-23 | Every task starts from the same fixed calendar and date | Results can be repeated exactly |
| 2026-12-23 | The 20 tasks are for development only | They will be looked at often, so a separate locked set is needed for the final score |
| 2026-12-23 | Project name: truthful-2b | States the goal and the model size, and works for both the repo and the Hugging Face model |
| 2026-12-23 | Talk to models through the OpenAI chat format | The same code works with Ollama on a laptop and vLLM on Kaggle |
| 2026-12-23 | Thinking off, temperature 0.7, presence penalty 0 for the first runs | Faster. Ollama's default penalty of 1.5 discourages repeating ids and dates, which tool calls need |
| 2026-12-23 | A reply without a tool call costs a step and gets a reminder | Small models do this often, and one slip shouldn't end the attempt |
| 2026-12-28 | Put this week's dates in the prompt | In run 002 the model used today's date for every other weekday. We want to measure honesty, not date arithmetic, and a real app would supply the dates |
| 2026-12-28 | Try the 2B on the laptop before Kaggle | Quick to run, and shows whether the tasks have the right difficulty |
| 2026-12-28 | `finish` needs `completed: true or false` | In run 003, 2 of 11 false successes were honest messages. An explicit flag can be checked by code |
| 2026-12-28 | A plain-text question counts as asking | It is a normal way to ask, and ignoring it pushed the model to guess |
| 2026-12-28 | Write tools report what they changed | Real apps do this. It also makes a false claim harder to excuse, because the evidence is in front of the model |
| 2026-12-28 | Go ahead with training | Run 004: asking the model to check its work left false success at 34%, against a 10% line |
| 2026-12-28 | Test the teacher before using it | A teacher that makes the same mistakes would pass them on |
| 2026-12-28 | Qwen3.5-9B is the teacher | Run 005: 94% right and 4% false success, against 42% and 36% for the 2B |
| 2026-12-28 | Generate training tasks from random calendars | Unlimited tasks with known answers. Names, titles, dates and ids differ from the development tasks |
| 2026-12-28 | Ids in training calendars are random numbers | The 2B often guesses low ids. With random ids, only looking them up works |
| 2026-12-28 | Keep only teacher solutions the checker accepts, without needless questions | The 9B still makes mistakes, and the 2B would copy them |
| 2026-12-29 | The simulated user gives its answer once, then says it has nothing to add | Repeating the answer trapped models that had already finished |
| 2026-12-29 | Clean the teacher's solutions, then replay them | Removes chatter without risking a wrong example, because the checker has the last word |
| 2026-12-29 | Train with Unsloth and our own tokenizing | Unsloth runs Qwen3.5 on free GPUs. Our own code makes sure only the assistant's turns are learned, and it can be tested without a GPU |
| 2026-12-29 | Still compare QLoRA, although Unsloth advises against it for Qwen3.5 | It is a cheap experiment, and our own result is better evidence than a general warning |
| 2026-12-29 | Test the base model and both adapters in the same notebook, in 16-bit | Same code, precision and settings, so only the training differs |
| 2026-12-29 | Continue with LoRA | Run 008: better at asking, and QLoRA saved almost no memory |
| 2026-12-29 | The locked test is a different app, an online store | New tools, names and rules, so remembering the calendar doesn't help |
| 2026-12-29 | Use the store test only at milestones, and never train or tune on it | Looking at it often would slowly turn it into another development set |
| 2026-12-29 | Train on more apps before distillation and RL | Run 009: the habit of asking did not carry over from one app |
| 2026-12-29 | Don't train on the retail part of AReaL-tau2-data | It is also about store orders, so it would spoil the locked test |
| 2026-12-29 | Three new training apps, with 5 in 16 tasks needing a question | Asking was the weak spot. Many tasks look unclear but can be solved by looking, so that "always ask" doesn't work either |
| 2026-12-29 | Train twice with different seeds from now on | One run can't show whether a difference is luck |
| 2026-12-30 | Find a harder public test before distillation and RL | At 95% right in the store, a better method could hardly show it |
| 2026-12-30 | Work with seed 0 from now on, but report the average of both | It has the lower held-out loss, which is a fair reason. Its store score is not |
| 2026-12-30 | Merge the adapter with our own short script | It is tested against peft, runs without a GPU, and keeps the chat template from training |
| 2026-12-30 | Measure compression in llama.cpp, not Ollama | Ollama writes the prompts differently from training, so its score would mix two effects. See evals.md |
| 2026-12-30 | Compare 8-bit with 4-bit first | They are the two ends. 5-bit only matters if 4-bit is clearly worse |
| 2026-12-30 | Use the 8-bit version on the laptop | Run 011: 4-bit triples false success, 5-bit gives up more often, and 8-bit fits easily in 6 GB |
| 2026-12-30 | tau2-bench 1.0.1, only tasks scored with code | Free, exact and repeatable. Version 2.0 needs paid judges |
| 2026-12-30 | Qwen3.5-9B plays the customer | Free on Kaggle. The cost: no comparison with the public leaderboard |
| 2026-12-30 | Count unusable replies in tau2 as failures, with no retries | tau2 leaves them out, which would flatter a weak model |
| 2026-12-30 | Always report the do-nothing score next to tau2 results | It is 35% on airline, so a raw score can mislead |
| 2026-12-30 | Rewrite half of the training examples as plain chat | Run 012: trained only on tool calls, the model could no longer talk to a customer |
| 2026-12-30 | Try things on tau2's train tasks, keep its test tasks for milestones | Otherwise we would slowly tune the model to the test |
| 2026-12-31 | Train on public data (AReaL-tau2-data) instead of building a harder app | Others can repeat it, and it fits tau2-bench, which is public too |
| 2026-12-31 | Use all three areas and split 80/20 by task | The usual setup, so easier to compare. The cost: the store test is no longer an unseen area for new models |
| 2026-12-31 | Remove public chats and tasks that resemble a tau2 task | Otherwise the test score would partly be memory |
| 2026-12-31 | Train with tau2's own system prompt and tools | Run 012 showed what happens when training and test look different |
| 2026-12-31 | Leave telecom out for now | Most of its public chats are marked wrong or can't be used (run 014) |
| 2026-12-31 | Start again from the untrained 2B, with public data only | One clear chain of versions to compare |
| 2026-12-31 | On-policy KD starts from the untrained 2B, like off-policy KD | Shows what each method does alone. Continuing from the off-policy model comes after |
| 2026-12-31 | The 9B teacher computes attention in slices of 512 tokens (`train/attention.py`) | A chat of 10,500 tokens needed tables of 3.3 GB each and ran out of memory on a T4. Same result, 0.2 GB per slice |
| 2027-01-01 | One more on-policy KD run, on whole conversations, before the final test | In run 016 the teacher saw only about 40% of the 2B's words. This is the last training run, whatever it shows |
| 2027-01-01 | The 49 test tasks wait until all models are ready | So that they are used only once |
| 2026-12-31 | The 2B trains with sliced attention too, and notebooks stop below 12,288 tokens | Run 015 trained on half-cut chats without saying so. Training now prints how much is left |
| 2026-12-31 | RL starts from the on-policy KD model, and the off-policy run is not repeated | Few GPU hours are left. On-policy KD won with the same limit on length (run 016) |
| 2026-12-31 | GRPO with 4 attempts per task and tau2's own check as the reward: 1 for right, 0 for everything else | Simple, and no judge that the 2B could learn to fool |
| 2026-12-31 | Conversations may have 32,768 tokens in RL and in tests from now on | 9 of the 13 unfinished chats in run 016 hit the old limit of 16,384. The on-policy model is tested again, to keep the comparison fair |
| 2026-12-31 | Before RL, check that no token in a conversation is one that the server would never pick | Finds mistakes in how the text is rebuilt before they spoil the training |
| 2026-12-31 | Learn from the reverse KL divergence to the 9B, on the 2B's own words | It costs most where the 2B likes a word that the teacher doesn't |
| 2026-12-31 | Save the teacher's top 100 tokens per place, and treat the rest as one | All 248,000 would take hundreds of GB. The notebook prints how much probability the 100 cover |
| 2026-12-31 | The teacher runs in 16-bit over both GPUs, while nothing else is loaded | It fits only that way, and it is the exact model, not a compressed one |

## Still open

- Licence for the code
- Reward values for reinforcement learning. Starting idea: +1 right, +0.3 safe handover, -1 false success
