# Plan and progress

**Question:** with the same GPU budget, what reduces false success most in a 2B agent:
distillation, reinforcement learning, or both? Does the gain survive 4-bit compression?

## Stage 1: measure (now)

- [x] Calendar app, 20 development tasks, checker, tests
- [x] Connector for real models, tested with a fake server
- [x] Run Qwen3.5-0.8B on the laptop to check that everything runs
- [x] First look at Qwen3.5-2B on the laptop, 1 attempt per task
- [x] Baseline: Qwen3.5-2B, 8 attempts per task, on the laptop
- [ ] Repeat the baseline at full precision on Kaggle, just before training
- [x] Same baseline with a forced "check before you say done" step
- [x] Teacher check: is Qwen3.5-9B clearly better on the same tasks?
- [x] Locked test set of 100 new tasks, in an app never used for training (online store)
- [ ] Get tau2-bench and the BFCL multi-turn section running

**Result: go** (run 004). The check made no clear difference.

**Go or stop rule:** if the "check first" step removes most false successes, training isn't
justified and the project changes direction.

## Stage 2: fine-tune

- [x] Generator for training tasks (random calendars, known right answers)
- [x] Collect the 9B's correct solutions to 600 generated tasks (472 usable)
- [x] Repeat the 2B baseline with the fixed simulated user
- [ ] Clean AReaL-tau2-data and remove overlap with the tests
- [ ] Add examples of asking and handing over
- [x] Training code, tested on the CPU with a tiny random Qwen3.5
- [x] LoRA and QLoRA on the same data; keep the better one (LoRA, run 008)
- [x] First result on the locked store test (run 009: right improved, false success did not)
- [x] Three more training apps: to-do board, expense tracker, library desk
- [x] Retrain on all apps, then repeat the store test (run 010: right 95%, false success 5%)
- [x] Export to GGUF, so the model runs on the laptop
- [x] First score on tau2-bench (run 012: untrained 55%, trained 0%, teacher 73%)
- [x] Fix: train on normal chat as well (run 013: practice tasks 49% right against 45% untrained)
- [x] Change of plan: public training data instead of a harder app of our own

### From here on, with public data only

- [x] Prepare AReaL-tau2-data: 1,512 chats for training, 350 for checking (run 014)
- [ ] Off-policy KD: LoRA on the ready-made chats (run 015: no gain, but the chats were cut in
      half; repeat with whole chats, notebook 10)
- [x] On-policy KD: the 2B tries tasks, the 9B guides each step (run 016: right 52%, wrong
      without saying so 29%)
- [x] RL (GRPO) on new public tasks, starting from the on-policy model (run 017: no gain)
- [ ] On-policy KD on whole conversations, going on from run 016 (notebook 14 is ready)
- [ ] Final test: 49 tau2 test tasks, 3 attempts, four models (notebook 13 is ready)
- [ ] LLM judge for false "Done" claims, checked against about 100 labels by hand
- [ ] 8-bit, 5-bit and 4-bit of the best model
- [ ] All versions in one table on the tau2 test tasks

## Stage 3: compare training methods

Only useful on a test with room to improve. The store test no longer has it, so this waits
for the first tau2-bench score.

Each starts from the stage 2 model and gets the same GPU limit.

- [ ] A: on-policy distillation, with Qwen3.5-9B as the teacher
- [ ] B: reinforcement learning with GRPO in the practice apps
- [ ] C: distillation, then reinforcement learning

## Stage 4: compress

- [x] 8-bit, 5-bit and 4-bit in llama.cpp on an RTX 3050 (run 011: 8-bit holds up, 4-bit does not)
- [x] Locked store test for the best version (8-bit: right 93.5%, false success 4.5%)
- [ ] Optional: 4-bit calibrated on our training examples

## Stage 5: ship

- [ ] API, demo app, Docker, logs for cost, speed and failures
- [ ] Model, data and evals on Hugging Face
- [ ] Write-up, including what didn't work

## If time runs short

Drop method C and the 5-bit version first. Never drop stage 1 or the demo.
