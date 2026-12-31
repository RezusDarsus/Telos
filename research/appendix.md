# Technical appendix

This appendix gives the details needed to check or repeat the studies. Every table of results is generated from the saved per-seed data by `python -m research.contrasts`. Appendices G to J cover the later studies, which are kept apart from the original ones. Differences are in percentage points of success unless stated.

## A. The simulated task

**World.** Each map is a 14 × 10 m room with walls, moving obstacles and patches of different ground. A map is fully determined by its environment type and an integer seed. The robot is a disc of radius 0.27 m. One control step lasts 0.18 s and an attempt lasts at most 140 steps.

**Commands.** Each of the seven primitive commands sets a throttle and a turn: brake (0, 0), forward (1, 0), reverse (−0.62, 0), left (0, 1), right (0, −1), arc left (0.70, 0.65) and arc right (0.70, −0.65).

**Observation.** The policy reads 24 numbers: goal direction as cosine and sine, and goal distance; the same three for the charger and for a lift; speed and turn rate; battery; floor difference; damage; a flag for missing range readings; the mobility reading; the change in forward clearance; and seven range rays at 0, ±0.43, ±0.85 and ±1.28 radians. Rays carry noise and sometimes drop out together.

**Mobility reading.** Before each stage the robot drives forward for three steps from four start positions. A least-squares fit gives its acceleration, and the median of the four is the reading. It enters the network divided by two and capped at 1. It is constant within a stage. Learners return to the warehouse with the reading from their first warehouse stage.

**Reward.** The reward for one step is

$$r = 0.86\,\Delta d - 0.034 - 1.65\,e - 0.62\,c + 0.9\,g + 10\,h,$$

where $\Delta d$ is the progress toward the goal in metres, $e$ the battery charge used, $g$ the charge gained, $c$ equals 1 on contact and $h$ equals 1 on reaching the goal. The discount is 0.98 per step.

**Dynamics in the training simulator.** Speed moves toward its target by at most $0.18\,b\mu/m$ per step, where $\mu$ is the grip, $m$ the mass and the constant $b$ is 2.7, or 3.9 when braking. Grip is the traction times the square root of gravity, limited to 0.12 to 1. Low grip also weakens turning and adds sideways slip. Table 9 lists the six stages.

**Table 9.** The six training stages, in order.

| Stage | Traction | Drag | Gravity | Distinctive features |
|---|---:|---:|---:|---|
| Warehouse | 0.93 | 1.00 | 1.00 | Three narrow gaps, two moving machines, added payload |
| Hospital | 0.93 | 1.00 | 1.00 | Two doorways, five pedestrians |
| Forest | 0.74 | 1.00 | 1.00 | Five obstacles, patches of rough ground |
| Ice | 0.43 | 0.89 | 1.00 | Three strips with still lower traction |
| Disaster | 0.93 | 1.00 | 1.00 | Closing gates, debris, noisier sensing, more wear |
| Low gravity | 0.56 to 0.83 | 1.20 | 0.56 | One slippery area, short range, frequent dropouts |

## B. The learner

Table 10 lists the settings shared by all learners.

**Table 10.** Settings of the learner.

| Setting | Value |
|---|---|
| Network | 24 inputs, two hidden layers of 72 ReLU units, 15 outputs (7 commands, 8 skill slots) |
| Algorithm | Double deep Q-learning, Huber loss, gradient norm clipped at 3 |
| Optimizer | Adam, learning rate 0.0008, batches of 64 |
| Target network | Copied every 120 updates |
| Replay | 24,000 transitions in the five-arm study, 40,000 afterwards, never cleared between stages |
| Exploration | Random action with probability falling from 0.55 to 0.15 within each stage |
| Skill transitions | One transition with the discounted reward of the whole sequence |

**Update schedule.** In the tuning and final studies every learner has made $L(\lfloor n/5 \rfloor - 12)$ updates after $n$ non-calibration steps, where $L$ is the tuned level. Search steps count toward $n$. This gives 4,266 updates at 10,800 steps ($L = 2$) and 6,453 at 32,400 ($L = 1$) for every arm.

**Not tuned.** The learning rate, network size, exploration schedule, target interval, discount and all search settings kept their initial values in every arm.

## C. Finding and using skills

1. **Collect.** After each training episode, windows of 2, 3 and 5 executed commands are scored by mean reward. Those above 0.032 are candidates, at most eleven per episode, and the latest 1,600 are kept.
2. **Propose.** Halfway through a stage, up to ten distinct windows are sampled from the best 76. Four more are made by joining halves of two windows and changing one command at random.
3. **Compare.** The current primitive policy drives two maps, and copies of the simulator are saved every eight steps. From each eligible copy, the candidate and the primitive policy run for the same number of steps. The score is the difference in total reward over that short horizon.
4. **Select.** The best candidate with no extra contacts goes forward.
5. **Validate.** It is compared again on two other maps. It is accepted if the mean gain exceeds 0.06, it adds no contacts and it wins at least two comparisons by more than 0.015.
6. **Screen.** On entering each later stage, every skill is retested. It is blocked for that stage if it loses more than 0.13 on average or adds more than two contacts. Blocks from the last stage stay in force during the warehouse test.

**When a skill may start.** Each skill stores seven observed values from where it was found: goal direction (two values), battery, speed and the three central range rays. It is eligible when the squared distance to the current values is at most 1.15. The mobility reading is not among them.

**Limits on search.** Screening may use 420 steps per stage and discovery 780. Each comparison uses at most four starting states. A skill is therefore accepted on the evidence of four short comparisons, which is weak evidence that it helps in general.

**Table 11.** Outcomes of the skill searches in the final study.

<!-- search -->

| Outcome of a search | 10,800 steps | 32,400 steps |
| --- | ---: | ---: |
| Accepted | 23.6% | 19.0% |
| Gain of 0 to 0.06, below the bar | 36.1% | 39.7% |
| Negative gain | 22.5% | 26.6% |
| Fewer than four eligible starts | 10.7% | 8.3% |
| Other (duplicate, contacts, few wins, no candidate) | 7.1% | 6.5% |
| Mean skills per learner after six searches | 1.42 | 1.14 |
| Learners with 0 / 1 / 2 / 3 or more skills | 61 / 170 / 121 / 48 | 92 / 191 / 91 / 26 |

<!-- end -->

Table 11 counts all 2,400 searches per budget by the final study's discovery learners. Most searches found nothing that cleared the bar, so most learners finished with zero, one or two skills.

**What the skills were.** The most common skills were repeats of the forward command. The commands of every skill are saved with its learner. Table 12 summarizes them.

**Table 12.** Contents of the accepted skills in the final study.

<!-- skills -->

| Accepted skills, final study | 10,800 steps | 32,400 steps |
| --- | ---: | ---: |
| Accepted skills | 566 | 455 |
| Only the forward command | 60% | 70% |
| Forward, five times | 36% | 42% |
| Forward, three times | 19% | 20% |
| Five commands long | 65% | 65% |
| Blocked after the last training stage | 5% | 2% |
| Learners with a usable skill | 333 | 300 |

<!-- end -->

Skills blocked on entry to the low-gravity stage stayed blocked in the warehouse test. This affected few skills.

Table 13 splits the learners by the skills they could use at the end of training. It is exploratory, with unadjusted 95% intervals, and uses the warehouse maps of the MuJoCo comparison.

**Table 13.** Effect of running skills by the skills a learner could use, with unadjusted 95% intervals (exploratory).

<!-- skill types -->

| Usable skills of a learner | Steps | Learners | Skills on − off, training simulator | Skills on − off, MuJoCo |
| --- | --- | ---: | ---: | ---: |
| Only forward repeats | 10,800 | 168 | +2.6 (+1.0 to +4.2) | −3.8 (−5.7 to −1.9) |
| At least one other | 10,800 | 165 | +2.7 (+0.8 to +4.7) | −2.2 (−4.2 to −0.2) |
| Only forward repeats | 32,400 | 196 | +2.4 (+1.0 to +3.8) | −3.9 (−5.4 to −2.5) |
| At least one other | 32,400 | 104 | +0.9 (−1.6 to +3.3) | −3.7 (−6.2 to −1.2) |

<!-- end -->

## D. Step budgets and seeds

Table 14 shows how each learner spent its steps, and Table 15 lists the seeds of every study.

**Table 14.** Simulator steps and training episodes in the final study, as means per run.

| Learner | Screening | Discovery | All steps | Training episodes |
|---|---:|---:|---:|---:|
| Primitive, 10,800 | 0 | 0 | 10,800 | 120 |
| Discovery, 10,800 | 547 | 3,130 | 10,800 | 84 |
| Primitive, 32,400 | 0 | 0 | 32,400 | 389 |
| Discovery, 32,400 | 474 | 3,239 | 32,400 | 359 |

Calibration takes 12 steps per stage in every arm. Search took 34% of the smaller budget and 11.5% of the larger one.

**Seeds.** *Planned later* means after the original MuJoCo results were known. Rows with the same training seeds use the same policies, except that the search cost study added two learners to seeds from earlier studies. No other training seed is shared between studies.

**Table 15.** Training seeds and test maps of every study.

| Study | Training seeds | Maps per seed | Role |
|---|---|---:|---|
| Matched comparison | 100 to 145 | 10 | Planned |
| Five arms | 200 to 279 | 50 | Planned |
| Tuning | 500 to 529 | 50 | Choosing settings only |
| Final comparison | 600 to 999 | 50 | Planned |
| MuJoCo comparison | 600 to 999 | 50 new | Planned, same policies |
| Skills switched off | 600 to 999 | Same as MuJoCo | Exploratory |
| Retest | 600 to 999 | Same as MuJoCo | Planned later |
| Speed and stopping | 600 to 999 | Same as MuJoCo | Planned later |
| Other environments | 600 to 999 | 20 new per environment | Planned later |
| Forward repeats | 1000 to 1399 | 50 | Planned later, new learners |
| Search cost | 600 to 1399 | Same as before | Planned later, new and saved learners |
| Reverse test | 1400 to 1799 | 50 | Planned later, new learners |

Development seeds 96 to 99 are excluded. Training, selection, validation, screening, calibration and test maps come from separate ranges of map seeds.

## E. The MuJoCo robot

The robot is a 0.50 × 0.41 × 0.15 m box with two driven wheels of radius 0.15 m and two low-friction casters. Velocity-controlled motors (gain 1.3, torque limit 3.2) drive the wheels. The integrator is `implicitfast` with a 5 ms step, 36 of which make one control step. Floor friction is 1.12 × traction, or 0.45 × traction on ice. The command set, observations, range sensing, map generator, contact limit and reward weights are shared with the training simulator. Motion, contacts and energy use come from MuJoCo.

The two robots differ most in how fast they gain speed. From rest in the warehouse, three forward commands covered 0.30 m in the training simulator and 0.65 m in MuJoCo (means over 24 maps, an exploratory measurement).

## F. Statistical methods and full results

**Unit of analysis.** The training seed. The 50 attempts of one policy are averaged first, because they share a network and are not independent evidence about a learning method.

**Intervals.** Percentile intervals from 20,000 bootstrap samples of whole seeds. The adjusted interval divides 5% by the number of planned contrasts in that study. The protocols fixed both choices. Table 16 lists the contrasts planned before the MuJoCo results were known.

**Table 16.** Contrasts planned before the MuJoCo results were known.

<!-- contrasts -->

| Study | Planned contrast | Steps | Seeds | Difference | 95% interval | Adjusted interval |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Five arms | Search only − primitive | 10,800 | 80 | −12.0 | −17.4 to −6.5 | −18.5 to −5.3 |
| Five arms | Search steps stored − discovery | 10,800 | 80 | +11.0 | +6.2 to +15.7 | +5.1 to +16.7 |
| Five arms | Updates restored − discovery | 10,800 | 80 | +10.7 | +5.7 to +15.7 | +4.6 to +16.8 |
| Final | Discovery − primitive | 10,800 | 400 | −1.4 | −3.8 to +1.0 | −4.4 to +1.6 |
| Final | Discovery − primitive | 32,400 | 400 | 0.0 | −1.7 to +1.8 | −2.2 to +2.2 |
| Final | Running − never running | 10,800 | 400 | +2.4 | +0.6 to +4.2 | +0.1 to +4.7 |
| Final | Running − never running | 32,400 | 400 | +1.3 | 0.0 to +2.7 | −0.4 to +3.1 |
| MuJoCo | Discovery − primitive | 10,800 | 400 | −6.7 | −9.3 to −4.0 | −10.1 to −3.3 |
| MuJoCo | Discovery − primitive | 32,400 | 400 | −5.9 | −7.9 to −4.0 | −8.4 to −3.5 |
| MuJoCo | Running − never running | 10,800 | 400 | −1.9 | −4.0 to +0.1 | −4.5 to +0.6 |
| MuJoCo | Running − never running | 32,400 | 400 | −2.9 | −4.3 to −1.4 | −4.8 to −1.0 |

<!-- end -->

Table 17 lists the contrasts of the later studies. *Speed*, *Stopping* and *Environments* are the three tests of Appendix H and, like the retest, reuse the final policies. *Repeats* is the study of Appendix I and *Search cost* and *Reverse test* are the two parts of the study in Appendix J. These studies trained new learners. *Both* means the average of the two budgets.

**Table 17.** Planned contrasts of the later studies.

<!-- later contrasts -->

| Study | Planned contrast | Steps | Seeds | Difference | 95% interval | Adjusted interval |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Retest | Discovery − primitive, corrected | 10,800 | 400 | −7.0 | −9.7 to −4.2 | −10.7 to −3.1 |
| Retest | Discovery − primitive, change | 10,800 | 400 | −0.3 | −1.6 to +1.1 | −2.1 to +1.6 |
| Retest | Discovery − primitive, corrected | 32,400 | 400 | −5.5 | −7.4 to −3.6 | −8.2 to −2.8 |
| Retest | Discovery − primitive, change | 32,400 | 400 | +0.4 | −0.7 to +1.6 | −1.2 to +2.0 |
| Retest | Skills on − off, corrected | 10,800 | 400 | −1.8 | −2.9 to −0.6 | −3.3 to −0.2 |
| Retest | Skills on − off, change | 10,800 | 400 | +0.7 | −0.2 to +1.7 | −0.6 to +2.1 |
| Retest | Skills on − off, corrected | 32,400 | 400 | −2.8 | −3.8 to −1.8 | −4.1 to −1.4 |
| Retest | Skills on − off, change | 32,400 | 400 | +0.1 | −0.7 to +0.9 | −1.1 to +1.2 |
| Speed | Skills on − off, slowed MuJoCo | 10,800 | 400 | −1.1 | −2.2 to +0.1 | −2.7 to +0.5 |
| Speed | Skills on − off, slowed MuJoCo, change | 10,800 | 400 | +1.4 | +0.3 to +2.4 | −0.1 to +2.9 |
| Speed | Skills on − off, slowed MuJoCo | 32,400 | 400 | −1.4 | −2.3 to −0.4 | −2.7 to −0.1 |
| Speed | Skills on − off, slowed MuJoCo, change | 32,400 | 400 | +1.5 | +0.5 to +2.5 | +0.2 to +2.8 |
| Speed | Skills on − off, faster training simulator | 10,800 | 400 | +0.6 | −0.4 to +1.6 | −0.8 to +1.9 |
| Speed | Skills on − off, faster training simulator, change | 10,800 | 400 | −1.6 | −2.6 to −0.8 | −2.9 to −0.4 |
| Speed | Skills on − off, faster training simulator | 32,400 | 400 | +0.9 | +0.1 to +1.8 | −0.3 to +2.2 |
| Speed | Skills on − off, faster training simulator, change | 32,400 | 400 | −0.4 | −1.3 to +0.4 | −1.7 to +0.8 |
| Stopping | Stoppable − full skills, MuJoCo | 10,800 | 400 | +1.3 | +0.9 to +1.8 | +0.8 to +1.9 |
| Stopping | Stoppable − full skills, MuJoCo | 32,400 | 400 | +1.1 | +0.7 to +1.5 | +0.6 to +1.6 |
| Stopping | Stoppable − no skills, MuJoCo | 10,800 | 400 | −1.1 | −2.2 to −0.1 | −2.5 to +0.2 |
| Stopping | Stoppable − no skills, MuJoCo | 32,400 | 400 | −1.8 | −2.7 to −0.8 | −3.0 to −0.6 |
| Environments | Discovery − primitive, training simulator | 10,800 | 400 | +0.5 | −1.5 to +2.6 | −2.0 to +3.1 |
| Environments | Discovery − primitive, training simulator | 32,400 | 400 | −1.8 | −3.4 to −0.2 | −3.8 to +0.2 |
| Environments | Discovery − primitive, MuJoCo | 10,800 | 400 | −2.8 | −4.7 to −0.9 | −5.2 to −0.4 |
| Environments | Discovery − primitive, MuJoCo | 32,400 | 400 | −2.8 | −4.1 to −1.6 | −4.5 to −1.2 |
| Repeats | Given repeats − discovery, training simulator | 10,800 | 400 | +10.1 | +8.1 to +12.2 | +7.5 to +12.8 |
| Repeats | Given repeats − discovery, training simulator | 32,400 | 400 | +5.6 | +3.7 to +7.6 | +3.2 to +8.1 |
| Repeats | Given repeats − discovery, MuJoCo | 10,800 | 400 | +8.3 | +6.1 to +10.6 | +5.5 to +11.2 |
| Repeats | Given repeats − discovery, MuJoCo | 32,400 | 400 | +1.7 | −0.5 to +3.9 | −1.1 to +4.5 |
| Repeats | Given repeats − primitive, training simulator | 10,800 | 400 | +8.2 | +6.1 to +10.3 | +5.5 to +10.9 |
| Repeats | Given repeats − primitive, training simulator | 32,400 | 400 | +4.0 | +2.2 to +5.8 | +1.7 to +6.4 |
| Repeats | Given repeats − primitive, MuJoCo | 10,800 | 400 | +1.6 | −0.7 to +3.8 | −1.3 to +4.4 |
| Repeats | Given repeats − primitive, MuJoCo | 32,400 | 400 | −5.4 | −7.3 to −3.5 | −7.8 to −3.0 |
| Repeats | Discovery − primitive, training simulator | 10,800 | 400 | −1.9 | −4.3 to +0.5 | −5.0 to +1.2 |
| Repeats | Discovery − primitive, training simulator | 32,400 | 400 | −1.6 | −3.5 to +0.2 | −4.0 to +0.7 |
| Repeats | Discovery − primitive, MuJoCo | 10,800 | 400 | −6.8 | −9.3 to −4.2 | −10.0 to −3.5 |
| Repeats | Discovery − primitive, MuJoCo | 32,400 | 400 | −7.0 | −9.2 to −5.0 | −9.7 to −4.3 |
| Search cost | Search, steps stored − primitive | both | 400 | −4.8 | −6.4 to −3.1 | −6.9 to −2.7 |
| Search cost | Discovery, skills off − search, steps stored | both | 400 | +1.1 | −0.1 to +2.3 | −0.5 to +2.6 |
| Search cost | Search, steps discarded − primitive | both | 800 | −5.4 | −6.5 to −4.2 | −6.8 to −3.9 |
| Search cost | Search, steps stored − steps discarded | both | 800 | +1.0 | −0.1 to +2.2 | −0.5 to +2.5 |
| Reverse test | Fewer updates − primitive | 10,800 | 400 | −11.3 | −13.4 to −9.1 | −13.7 to −8.8 |
| Reverse test | Search, steps discarded − fewer updates | 10,800 | 400 | −0.6 | −2.8 to +1.7 | −3.1 to +2.0 |

<!-- end -->

**Robustness checks added later.** The checks in Tables 18 and 19 were not in the protocols and did not replace any planned reading. *SD* is the standard deviation of the paired differences. *Detectable* is the true difference that study could find with 80% power at its adjusted level, given that SD. The *t interval* does not rely on resampling. *Middle half* is the mean of the central 50% of paired differences, which ignores extreme seeds. *p* comes from 100,000 random sign flips of the paired differences. *Holm p* corrects it for all 53 planned contrasts together, across the original and later studies.

**Table 18.** Robustness checks for the contrasts in Table 16.

<!-- robustness -->

| Study | Planned contrast | Steps | SD | Detectable | t interval, 95% | Middle half, 95% | p | Holm p |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Five arms | Search only − primitive | 10,800 | 24.8 | 9.0 | −17.5 to −6.5 | −13.6 (−19.5 to −7.3) | <0.001 | 0.003 |
| Five arms | Search steps stored − discovery | 10,800 | 21.7 | 7.8 | +6.2 to +15.8 | +11.8 (+6.4 to +17.2) | <0.001 | 0.001 |
| Five arms | Updates restored − discovery | 10,800 | 22.8 | 8.3 | +5.6 to +15.8 | +10.7 (+5.2 to +16.2) | <0.001 | 0.003 |
| Final | Discovery − primitive | 10,800 | 24.5 | 4.1 | −3.8 to +1.0 | −1.3 (−3.7 to +1.0) | 0.269 | 1.000 |
| Final | Discovery − primitive | 32,400 | 17.8 | 3.0 | −1.7 to +1.8 | +0.4 (−1.3 to +2.1) | 0.995 | 1.000 |
| Final | Running − never running | 10,800 | 18.4 | 3.1 | +0.6 to +4.2 | +1.8 (+0.3 to +3.3) | 0.010 | 0.233 |
| Final | Running − never running | 32,400 | 14.1 | 2.4 | −0.1 to +2.7 | +1.0 (+0.1 to +2.0) | 0.061 | 1.000 |
| MuJoCo | Discovery − primitive | 10,800 | 27.1 | 4.5 | −9.3 to −4.0 | −6.7 (−9.6 to −3.8) | <0.001 | <0.001 |
| MuJoCo | Discovery − primitive | 32,400 | 19.9 | 3.3 | −7.9 to −4.0 | −5.5 (−7.4 to −3.7) | <0.001 | <0.001 |
| MuJoCo | Running − never running | 10,800 | 21.0 | 3.5 | −4.0 to +0.1 | −1.2 (−2.9 to +0.5) | 0.064 | 1.000 |
| MuJoCo | Running − never running | 32,400 | 14.9 | 2.5 | −4.3 to −1.4 | −1.6 (−2.6 to −0.6) | <0.001 | 0.007 |

<!-- end -->

**Table 19.** Robustness checks for the contrasts in Table 17.

<!-- later robustness -->

| Study | Planned contrast | Steps | SD | Detectable | t interval, 95% | Middle half, 95% | p | Holm p |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Retest | Discovery − primitive, corrected | 10,800 | 27.8 | 5.0 | −9.7 to −4.2 | −7.2 (−10.2 to −4.3) | <0.001 | <0.001 |
| Retest | Discovery − primitive, change | 10,800 | 13.6 | 2.4 | −1.6 to +1.0 | 0.0 (−1.3 to +1.3) | 0.662 | 1.000 |
| Retest | Discovery − primitive, corrected | 32,400 | 19.9 | 3.6 | −7.4 to −3.5 | −4.5 (−6.4 to −2.7) | <0.001 | <0.001 |
| Retest | Discovery − primitive, change | 32,400 | 11.6 | 2.1 | −0.7 to +1.6 | +0.7 (−0.5 to +1.9) | 0.442 | 1.000 |
| Retest | Skills on − off, corrected | 10,800 | 11.7 | 2.1 | −2.9 to −0.6 | −0.8 (−1.6 to 0.0) | 0.003 | 0.080 |
| Retest | Skills on − off, change | 10,800 | 9.5 | 1.7 | −0.2 to +1.7 | +0.4 (−0.3 to +1.1) | 0.137 | 1.000 |
| Retest | Skills on − off, corrected | 32,400 | 9.9 | 1.8 | −3.7 to −1.8 | −1.1 (−1.8 to −0.4) | <0.001 | <0.001 |
| Retest | Skills on − off, change | 32,400 | 8.4 | 1.5 | −0.7 to +0.9 | 0.0 (−0.5 to +0.5) | 0.820 | 1.000 |
| Speed | Skills on − off, slowed MuJoCo | 10,800 | 11.8 | 2.1 | −2.2 to +0.1 | −0.2 (−0.9 to +0.4) | 0.069 | 1.000 |
| Speed | Skills on − off, slowed MuJoCo, change | 10,800 | 10.7 | 1.9 | +0.3 to +2.5 | +1.2 (+0.3 to +2.0) | 0.010 | 0.233 |
| Speed | Skills on − off, slowed MuJoCo | 32,400 | 9.6 | 1.7 | −2.3 to −0.4 | −0.6 (−1.1 to 0.0) | 0.005 | 0.113 |
| Speed | Skills on − off, slowed MuJoCo, change | 32,400 | 10.0 | 1.8 | +0.5 to +2.5 | +0.7 (+0.1 to +1.4) | 0.003 | 0.080 |
| Speed | Skills on − off, faster training simulator | 10,800 | 10.2 | 1.8 | −0.4 to +1.6 | +0.7 (+0.1 to +1.3) | 0.267 | 1.000 |
| Speed | Skills on − off, faster training simulator, change | 10,800 | 9.3 | 1.7 | −2.5 to −0.7 | −0.8 (−1.4 to −0.1) | <0.001 | 0.016 |
| Speed | Skills on − off, faster training simulator | 32,400 | 8.8 | 1.6 | +0.1 to +1.8 | +0.7 (+0.2 to +1.3) | 0.032 | 0.679 |
| Speed | Skills on − off, faster training simulator, change | 32,400 | 8.9 | 1.6 | −1.3 to +0.4 | −0.1 (−0.7 to +0.5) | 0.324 | 1.000 |
| Stopping | Stoppable − full skills, MuJoCo | 10,800 | 4.5 | 0.7 | +0.9 to +1.8 | +0.5 (+0.3 to +0.9) | <0.001 | <0.001 |
| Stopping | Stoppable − full skills, MuJoCo | 32,400 | 4.0 | 0.7 | +0.7 to +1.5 | +0.3 (+0.2 to +0.6) | <0.001 | <0.001 |
| Stopping | Stoppable − no skills, MuJoCo | 10,800 | 11.0 | 1.8 | −2.2 to −0.1 | −0.2 (−0.9 to +0.5) | 0.040 | 0.799 |
| Stopping | Stoppable − no skills, MuJoCo | 32,400 | 9.7 | 1.6 | −2.7 to −0.8 | −0.7 (−1.4 to −0.1) | <0.001 | 0.011 |
| Environments | Discovery − primitive, training simulator | 10,800 | 20.8 | 3.5 | −1.5 to +2.6 | +0.3 (−1.7 to +2.3) | 0.606 | 1.000 |
| Environments | Discovery − primitive, training simulator | 32,400 | 16.1 | 2.7 | −3.4 to −0.2 | −2.3 (−3.6 to −0.8) | 0.025 | 0.557 |
| Environments | Discovery − primitive, MuJoCo | 10,800 | 19.4 | 3.2 | −4.7 to −0.9 | −3.2 (−4.7 to −1.6) | 0.004 | 0.111 |
| Environments | Discovery − primitive, MuJoCo | 32,400 | 12.9 | 2.2 | −4.1 to −1.6 | −2.3 (−3.3 to −1.2) | <0.001 | <0.001 |
| Repeats | Given repeats − discovery, training simulator | 10,800 | 21.1 | 3.5 | +8.1 to +12.2 | +9.7 (+7.5 to +11.9) | <0.001 | <0.001 |
| Repeats | Given repeats − discovery, training simulator | 32,400 | 19.8 | 3.3 | +3.7 to +7.6 | +5.7 (+3.6 to +7.8) | <0.001 | <0.001 |
| Repeats | Given repeats − discovery, MuJoCo | 10,800 | 23.0 | 3.8 | +6.1 to +10.6 | +8.2 (+5.7 to +10.7) | <0.001 | <0.001 |
| Repeats | Given repeats − discovery, MuJoCo | 32,400 | 22.5 | 3.8 | −0.5 to +3.9 | +1.8 (−0.2 to +3.9) | 0.141 | 1.000 |
| Repeats | Given repeats − primitive, training simulator | 10,800 | 21.9 | 3.7 | +6.1 to +10.4 | +6.9 (+4.7 to +9.1) | <0.001 | <0.001 |
| Repeats | Given repeats − primitive, training simulator | 32,400 | 18.8 | 3.1 | +2.2 to +5.9 | +4.2 (+2.3 to +6.2) | <0.001 | 0.003 |
| Repeats | Given repeats − primitive, MuJoCo | 10,800 | 23.1 | 3.9 | −0.7 to +3.8 | +0.5 (−1.9 to +3.0) | 0.179 | 1.000 |
| Repeats | Given repeats − primitive, MuJoCo | 32,400 | 19.2 | 3.2 | −7.3 to −3.5 | −4.8 (−6.7 to −2.9) | <0.001 | <0.001 |
| Repeats | Discovery − primitive, training simulator | 10,800 | 24.9 | 4.2 | −4.4 to +0.5 | −2.5 (−5.0 to 0.0) | 0.125 | 1.000 |
| Repeats | Discovery − primitive, training simulator | 32,400 | 18.5 | 3.1 | −3.4 to +0.2 | −1.7 (−3.5 to +0.1) | 0.084 | 1.000 |
| Repeats | Discovery − primitive, MuJoCo | 10,800 | 26.2 | 4.4 | −9.4 to −4.2 | −7.2 (−10.0 to −4.2) | <0.001 | <0.001 |
| Repeats | Discovery − primitive, MuJoCo | 32,400 | 21.4 | 3.6 | −9.1 to −4.9 | −7.5 (−9.6 to −5.4) | <0.001 | <0.001 |
| Search cost | Search, steps stored − primitive | both | 17.0 | 2.8 | −6.4 to −3.1 | −4.5 (−6.3 to −2.7) | <0.001 | <0.001 |
| Search cost | Discovery, skills off − search, steps stored | both | 12.5 | 2.1 | −0.1 to +2.3 | +0.8 (−0.5 to +2.0) | 0.085 | 1.000 |
| Search cost | Search, steps discarded − primitive | both | 16.8 | 2.0 | −6.5 to −4.2 | −5.8 (−7.0 to −4.6) | <0.001 | <0.001 |
| Search cost | Search, steps stored − steps discarded | both | 17.0 | 2.0 | −0.1 to +2.2 | +1.0 (−0.2 to +2.2) | 0.086 | 1.000 |
| Reverse test | Fewer updates − primitive | 10,800 | 21.8 | 3.4 | −13.4 to −9.1 | −12.2 (−14.5 to −9.9) | <0.001 | <0.001 |
| Reverse test | Search, steps discarded − fewer updates | 10,800 | 22.7 | 3.5 | −2.8 to +1.7 | −0.4 (−2.9 to +2.1) | 0.620 | 1.000 |

<!-- end -->

The middle half is often closer to zero than the mean for skill effects. In the original MuJoCo condition, running skills changed nothing for 28% of discovery learners at 10,800 steps and 32% at 32,400, because they held no skill, never used one or gained as often as they lost. The average loss comes mainly from a minority of learners with large losses. Table 20 gives the success rate of every arm.

**Table 20.** Success rates on the warehouse maps of the final and MuJoCo studies.

<!-- rates -->

| Test | Controller | 10,800 steps | 32,400 steps |
| --- | --- | ---: | ---: |
| Final maps, training simulator | Primitive | 43.6% (41.9 to 45.4) | 52.0% (50.7 to 53.3) |
| Final maps, training simulator | Discovery | 42.3% (40.6 to 43.9) | 52.0% (50.7 to 53.3) |
| Final maps, training simulator | Discovery, skills never run | 39.9% (38.2 to 41.6) | 50.7% (49.4 to 52.0) |
| Final maps, training simulator | Hand-written | 58.5% (57.9 to 59.2) | 58.5% (57.9 to 59.2) |
| Cross-check maps, training simulator | Primitive | 42.9% (41.2 to 44.5) | 52.0% (50.7 to 53.3) |
| Cross-check maps, training simulator | Discovery | 41.6% (40.0 to 43.2) | 51.8% (50.5 to 53.1) |
| Cross-check maps, training simulator | Discovery, skills never run | 38.9% (37.2 to 40.6) | 50.3% (48.9 to 51.6) |
| Cross-check maps, training simulator | Hand-written | 59.0% (58.3 to 59.7) | 59.0% (58.3 to 59.7) |
| Cross-check maps, MuJoCo | Primitive | 53.3% (51.4 to 55.1) | 66.8% (65.5 to 68.1) |
| Cross-check maps, MuJoCo | Discovery | 46.6% (44.8 to 48.5) | 60.9% (59.4 to 62.4) |
| Cross-check maps, MuJoCo | Discovery, skills never run | 48.6% (46.6 to 50.5) | 63.8% (62.3 to 65.2) |
| Cross-check maps, MuJoCo | Hand-written | 73.3% (72.7 to 73.9) | 73.3% (72.7 to 73.9) |
| Cross-check maps, MuJoCo, corrected reading | Primitive | 51.6% (49.6 to 53.5) | 65.5% (64.2 to 66.9) |
| Cross-check maps, MuJoCo, corrected reading | Discovery | 44.6% (42.7 to 46.5) | 60.1% (58.5 to 61.6) |
| Cross-check maps, MuJoCo, corrected reading | Discovery, skills never run | 45.6% (43.6 to 47.6) | 62.1% (60.7 to 63.5) |

<!-- end -->

Success rates in Table 20 are means over seeds with 95% bootstrap intervals. The hand-written controller has no training budget, so its rate is repeated.

## G. Retest with a corrected physics reading

This study came after the original results and used the same policies and maps. Its [protocol](../RETEST.md) was committed before any policy ran with a corrected reading.

**Question.** The MuJoCo comparison gave each policy the mobility reading measured in the training simulator. In the warehouse that reading averaged 1.56, against 3.37 in MuJoCo. Every MuJoCo reading exceeded 2, the value at which the network input reaches its cap, and no training-simulator reading in the warehouse did.

**Conditions.** *Corrected* uses the reading measured in MuJoCo with the normal cap, and is the primary condition. *Cap removed* passes the same reading without the cap. *Wrong reading* gives the MuJoCo reading to policies in the training simulator, which shows whether they use the input.

**Check before the run.** The original condition was repeated for 20 seeds in both engines. Every saved field of every episode matched.

**Conclusions fixed in advance.** The outdated reading would account for the loss if the change was clear and positive and the corrected gap was no longer clearly negative. It would account for part of the loss if the change was clear and positive but the corrected gap was still clearly negative. Any other result would give no support to the explanation. The adjusted intervals are at 99.375%, for eight primary quantities. Table 21 gives the results.

**Table 21.** Differences in MuJoCo with the original and the corrected mobility reading.

<!-- retest gaps -->

| Gap in MuJoCo | Steps | Original reading (95%) | Corrected (adjusted) | Change (adjusted) |
| --- | --- | ---: | ---: | ---: |
| Discovery gap | 10,800 | −6.7 (−9.3 to −4.0) | −7.0 (−10.7 to −3.1) | −0.3 (−2.1 to +1.6) |
| Discovery gap | 32,400 | −5.9 (−7.9 to −4.0) | −5.5 (−8.2 to −2.8) | +0.4 (−1.2 to +2.0) |
| Skill effect | 10,800 | −2.5 (−3.6 to −1.3) | −1.8 (−3.3 to −0.2) | +0.7 (−0.6 to +2.1) |
| Skill effect | 32,400 | −2.9 (−3.9 to −1.9) | −2.8 (−4.1 to −1.4) | +0.1 (−1.1 to +1.2) |

<!-- end -->

All four gaps led to the same planned conclusion: no support for the explanation, and any contribution is at most small. The discovery gap is discovery minus primitive learning. The skill effect is the same discovery policies with skills on minus off.

Table 22 gives the change in success from the original reading in the same engine, an unadjusted 95% interval, and the share of attempts whose outcome changed.

**Table 22.** Change in success from the original reading, with a 95% interval and the share of attempts whose outcome changed.

<!-- retest arms -->

| Controller | Steps | Corrected, MuJoCo | Cap removed, MuJoCo | Wrong reading, training simulator |
| --- | --- | ---: | ---: | ---: |
| Primitive | 10,800 | −1.7 (−2.7 to −0.8), 28% | −14.4 (−16.3 to −12.4), 41% | −1.5 (−2.3 to −0.8), 24% |
| Primitive | 32,400 | −1.3 (−2.1 to −0.5), 26% | −9.9 (−11.6 to −8.2), 38% | −0.6 (−1.4 to +0.2), 22% |
| Discovery | 10,800 | −2.0 (−2.9 to −1.1), 29% | −16.1 (−18.0 to −14.2), 40% | −3.2 (−4.1 to −2.3), 27% |
| Discovery | 32,400 | −0.8 (−1.6 to 0.0), 28% | −10.1 (−11.8 to −8.4), 40% | −1.3 (−2.1 to −0.6), 24% |
| Discovery, skills off | 10,800 | −2.7 (−3.6 to −1.8), 30% | −20.4 (−22.4 to −18.2), 42% | −3.5 (−4.4 to −2.7), 25% |
| Discovery, skills off | 32,400 | −0.9 (−1.8 to −0.1), 28% | −11.3 (−13.0 to −9.7), 39% | −1.0 (−1.8 to −0.2), 24% |
| Discovery, skills never run | 10,800 | −3.0 (−4.0 to −2.1), 29% | −18.2 (−20.2 to −16.2), 41% | −2.3 (−3.2 to −1.4), 25% |
| Discovery, skills never run | 32,400 | −1.6 (−2.5 to −0.8), 27% | −10.7 (−12.5 to −8.9), 39% | −1.1 (−1.9 to −0.3), 23% |

<!-- end -->

The network input reached its cap in about 14% of training stages, so the corrected value was familiar to the learners. Inputs above the cap were not. The large losses with the cap removed therefore cannot show whether learners would benefit from training with an uncapped reading.

With the cap removed, discovery trailed primitive learning by 8.3 points at 10,800 steps (95% interval 5.3 to 11.4) and 6.1 at 32,400 (3.6 to 8.6). The skill effect was +1.8 (+0.6 to +3.0) and −1.6 (−2.5 to −0.8). The positive value is the only case in which running discovered skills clearly helped in the MuJoCo warehouse. It is a secondary result from policies that had lost 16 to 20 points of success.

## H. Later tests: speed, stopping and other environments

This study came after the retest and used the same 400 seeds and policies. Its [protocol](../DIAGNOSIS.md) was committed before any policy ran under these conditions on the main seeds. Nothing was retrained. The episode loop was first checked against the original warehouse records of 20 seeds in both engines, and every saved field matched.

**Speed conditions.** In *MuJoCo, slowed*, forward and reverse commands follow the training simulator's top speed and rate of speed change. In *Training simulator, faster*, they follow MuJoCo's. One gain per condition was set on 100 calibration maps, without any policy, so that the mean mobility reading matched the other simulator. Turning, contact and friction kept each simulator's own rules. The adjusted intervals are at 99.375%, for eight primary quantities. Table 23 gives the results.

**Table 23.** Effect of running skills at the original and the changed robot speed.

<!-- speed -->

| Condition | Steps | Planned reading | Original speed (95%) | Changed speed (adjusted) | Change (adjusted) |
| --- | --- | --- | ---: | ---: | ---: |
| MuJoCo, slowed | 10,800 | No support | −2.5 (−3.6 to −1.3) | −1.1 (−2.7 to +0.5) | +1.4 (−0.1 to +2.9) |
| MuJoCo, slowed | 32,400 | Accounts for part of the loss | −2.9 (−3.9 to −1.9) | −1.4 (−2.7 to −0.1) | +1.5 (+0.2 to +2.8) |
| Training simulator, faster | 10,800 | Reduces the benefit of skills | +2.2 (+1.2 to +3.3) | +0.6 (−0.8 to +1.9) | −1.6 (−2.9 to −0.4) |
| Training simulator, faster | 32,400 | No support | +1.4 (+0.5 to +2.3) | +0.9 (−0.3 to +2.2) | −0.4 (−1.7 to +0.8) |

<!-- end -->

The protocol would have called speed the main cause only if slowing MuJoCo had accounted for the loss at both budgets and the faster training simulator had shown a clear negative change at both. Its overall reading is that speed contributes to the loss. Discovery still trailed primitive learning in the slowed MuJoCo by 5.6 points at 10,800 steps (95% interval 3.0 to 8.2) and 4.6 at 32,400 (2.7 to 6.6).

**Stopping rules.** *Close to an obstacle* ends a skill after any command that leaves the front range reading below 0.24 of sensor range (1.25 m in the warehouse) or leaves no reading. The hand-written controller already used this threshold, and it was not tuned. *After every command* ends every skill after one command. The policy may choose the same skill again. The primary contrasts are the first two differences for the first rule in MuJoCo, listed as *Stopping* in Appendix F. All intervals in Table 24 are unadjusted 95% intervals.

**Table 24.** Differences in success for discovery policies under each stopping rule. The last column is the share of skill runs that ended early.

<!-- stopping -->

| Skills end | Simulator | Steps | Minus full skills | Minus no skills | Minus primitive | Ended early |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Close to an obstacle | Training simulator | 10,800 | −0.5 (−0.9 to −0.1) | +1.7 (+0.6 to +2.7) | −1.8 (−4.1 to +0.6) | 18% |
| Close to an obstacle | Training simulator | 32,400 | −0.4 (−0.8 to −0.1) | +0.9 (+0.1 to +1.8) | −0.7 (−2.4 to +1.1) | 13% |
| Close to an obstacle | MuJoCo | 10,800 | +1.3 (+0.9 to +1.8) | −1.1 (−2.2 to −0.1) | −5.3 (−8.0 to −2.7) | 19% |
| Close to an obstacle | MuJoCo | 32,400 | +1.1 (+0.7 to +1.5) | −1.8 (−2.7 to −0.8) | −4.8 (−6.8 to −2.9) | 14% |
| After every command | Training simulator | 10,800 | −0.7 (−1.5 to +0.1) | +1.5 (+0.7 to +2.4) | −1.9 (−4.3 to +0.4) | 99% |
| After every command | Training simulator | 32,400 | −1.1 (−1.8 to −0.4) | +0.3 (−0.5 to +1.0) | −1.3 (−3.1 to +0.4) | 99% |
| After every command | MuJoCo | 10,800 | +2.4 (+1.6 to +3.2) | −0.1 (−1.1 to +0.9) | −4.3 (−6.8 to −1.7) | 99% |
| After every command | MuJoCo | 32,400 | +2.2 (+1.5 to +3.0) | −0.6 (−1.4 to +0.2) | −3.7 (−5.6 to −1.8) | 99% |

<!-- end -->

In the training simulator both rules lowered success slightly. Following a sequence to its end was worth a little there, which fits the way the skills were selected.

**Five other environments.** Each policy ran on 20 new maps per environment and seed. All five environments were part of training. Policies received the mobility reading from their own training stage in that environment. Skills blocked in the last training stage stayed blocked. The primary quantity is the mean difference over the five environments, listed as *Environments* in Appendix F. The intervals in Table 25 are unadjusted, and no correction covers the comparison of single environments.

**Table 25.** Success in the five other training environments, with unadjusted 95% intervals.

<!-- environments -->

| Environment | Simulator | Steps | Primitive | Discovery | Hand-written | Discovery − primitive | Skills on − off |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hospital | Training simulator | 10,800 | 43.2% | 39.6% | 59.9% | −3.6 (−6.1 to −1.2) | +0.7 (−0.6 to +1.9) |
| Hospital | Training simulator | 32,400 | 54.3% | 52.5% | 59.9% | −1.8 (−3.9 to +0.4) | +0.1 (−1.1 to +1.2) |
| Hospital | MuJoCo | 10,800 | 42.4% | 34.7% | 52.5% | −7.7 (−10.1 to −5.3) | −2.5 (−3.8 to −1.2) |
| Hospital | MuJoCo | 32,400 | 55.6% | 50.9% | 52.5% | −4.7 (−6.9 to −2.6) | −3.8 (−5.0 to −2.6) |
| Forest | Training simulator | 10,800 | 68.5% | 68.2% | 90.8% | −0.3 (−2.9 to +2.4) | −1.7 (−3.0 to −0.4) |
| Forest | Training simulator | 32,400 | 82.4% | 78.9% | 90.8% | −3.5 (−5.5 to −1.4) | −2.1 (−3.3 to −1.0) |
| Forest | MuJoCo | 10,800 | 78.1% | 78.1% | 94.4% | 0.0 (−2.5 to +2.5) | +0.4 (−0.9 to +1.8) |
| Forest | MuJoCo | 32,400 | 89.5% | 88.1% | 94.4% | −1.5 (−3.1 to +0.1) | −1.2 (−2.1 to −0.4) |
| Ice | Training simulator | 10,800 | 68.9% | 74.5% | 100.0% | +5.6 (+1.2 to +9.9) | +4.3 (+2.0 to +6.6) |
| Ice | Training simulator | 32,400 | 86.6% | 86.3% | 100.0% | −0.2 (−3.5 to +3.1) | +1.4 (−0.3 to +3.3) |
| Ice | MuJoCo | 10,800 | 83.2% | 81.9% | 99.7% | −1.2 (−4.8 to +2.3) | +1.8 (0.0 to +3.6) |
| Ice | MuJoCo | 32,400 | 94.5% | 94.1% | 99.7% | −0.3 (−2.4 to +1.6) | +0.5 (−0.5 to +1.6) |
| Disaster | Training simulator | 10,800 | 21.0% | 16.9% | 11.4% | −4.1 (−5.8 to −2.3) | −0.4 (−1.5 to +0.7) |
| Disaster | Training simulator | 32,400 | 26.5% | 21.7% | 11.4% | −4.8 (−6.5 to −3.0) | −1.0 (−1.9 to 0.0) |
| Disaster | MuJoCo | 10,800 | 32.4% | 26.2% | 27.0% | −6.2 (−8.3 to −4.1) | −0.9 (−2.1 to +0.3) |
| Disaster | MuJoCo | 32,400 | 42.9% | 35.7% | 27.0% | −7.2 (−9.3 to −5.1) | −2.7 (−3.8 to −1.6) |
| Low gravity | Training simulator | 10,800 | 52.1% | 57.1% | 99.7% | +5.1 (+1.3 to +8.8) | +1.9 (−0.2 to +4.0) |
| Low gravity | Training simulator | 32,400 | 64.3% | 65.5% | 99.7% | +1.2 (−2.1 to +4.5) | +2.7 (+0.8 to +4.7) |
| Low gravity | MuJoCo | 10,800 | 74.1% | 75.1% | 99.1% | +1.0 (−2.0 to +4.0) | +0.5 (−1.3 to +2.3) |
| Low gravity | MuJoCo | 32,400 | 83.1% | 82.7% | 99.1% | −0.4 (−2.9 to +2.0) | +0.5 (−1.0 to +2.0) |
| Mean of five | Training simulator | 10,800 | 50.7% | 51.3% | 72.4% | +0.5 (−1.5 to +2.6) | +0.9 (0.0 to +1.9) |
| Mean of five | Training simulator | 32,400 | 62.8% | 61.0% | 72.4% | −1.8 (−3.4 to −0.2) | +0.2 (−0.6 to +1.0) |
| Mean of five | MuJoCo | 10,800 | 62.0% | 59.2% | 74.5% | −2.8 (−4.7 to −0.9) | −0.1 (−1.0 to +0.7) |
| Mean of five | MuJoCo | 32,400 | 73.1% | 70.3% | 74.5% | −2.8 (−4.1 to −1.6) | −1.3 (−2.0 to −0.7) |

<!-- end -->

## I. Later study: two given skills on new learners

This study came after the others and trained new learners on seeds 1000 to 1399. Its [protocol](../REPEAT.md) was committed and published before the run.

**Learners.** Primitive learning and discovery are those of the final study. The third learner, *given repeats*, holds two skills from the first step: forward three times and forward five times. They may start in any state and are never screened, replaced or blocked. This learner spends every step after calibration on ordinary training. All learners at a given budget made the same number of updates: 4,266 at 10,800 steps and 6,453 at 32,400.

**What the comparison covers.** Given repeats differ from discovery in three ways: the skills themselves, the states in which they may start and the absence of search. The study compares the two procedures as wholes and does not separate these parts.

**Check before the run.** Primitive learning and discovery were retrained for seeds 600, 733 and 866 at both budgets. Their training records, and their tests in both simulators, matched the saved ones exactly. Table 26 gives the success rates.

**Table 26.** Success rates in the study on new learners, with 95% bootstrap intervals. The last two columns give the share of test steps spent inside a skill.

<!-- repeat rates -->

| Controller | Steps | Training simulator | MuJoCo | Inside skills, training simulator | Inside skills, MuJoCo |
| --- | --- | ---: | ---: | ---: | ---: |
| Primitive | 10,800 | 44.8% (43.0 to 46.5) | 54.3% (52.5 to 56.2) | 0% | 0% |
| Primitive | 32,400 | 52.1% (50.9 to 53.4) | 67.1% (65.8 to 68.4) | 0% | 0% |
| Discovery | 10,800 | 42.9% (41.2 to 44.5) | 47.6% (45.8 to 49.3) | 20% | 18% |
| Discovery | 32,400 | 50.5% (49.1 to 51.8) | 60.1% (58.5 to 61.7) | 23% | 22% |
| Given repeats | 10,800 | 53.0% (51.6 to 54.4) | 55.9% (54.5 to 57.3) | 48% | 44% |
| Given repeats | 32,400 | 56.1% (54.8 to 57.4) | 61.8% (60.3 to 63.2) | 43% | 39% |
| Hand-written | none | 58.4% (57.7 to 59.1) | 72.8% (72.2 to 73.4) | none | none |

<!-- end -->

**Conclusions fixed in advance.** Given repeats would be worth more than discovery if the adjusted interval of their difference lay above zero, and worth less if it lay below. An interval that included zero and stayed within ±5 points would mean no more than a small difference. The earlier results would count as repeated if discovery clearly trailed primitive learning in MuJoCo and the difference in the training simulator stayed within ±5 points. Each question has four contrasts, so the adjusted intervals are at 98.75%. They are listed as *Repeats* in Appendix F.

Given repeats were worth more than discovery in three of the four settings. In MuJoCo at 32,400 steps the difference was no more than small. The earlier results repeated in all four settings.

**Inside the policies.** Table 27 is secondary, with unadjusted intervals. The first difference switches skills off in the same policies, as the protocol planned. The second compares those policies, without skills, with primitive learners. It was added after the results were read and is exploratory.

**Table 27.** Effects inside the policies of the study on new learners.

<!-- repeat effects -->

| Policies | Simulator | Steps | Skills on − off | Skills off − primitive |
| --- | --- | ---: | ---: | ---: |
| Discovery | Training simulator | 10,800 | +1.0 (0.0 to +2.0) | −2.9 (−5.4 to −0.4) |
| Discovery | MuJoCo | 10,800 | −3.9 (−5.0 to −2.8) | −2.9 (−5.5 to −0.2) |
| Discovery | Training simulator | 32,400 | +1.8 (+1.0 to +2.6) | −3.4 (−5.3 to −1.6) |
| Discovery | MuJoCo | 32,400 | −2.6 (−3.7 to −1.5) | −4.5 (−6.6 to −2.4) |
| Given repeats | Training simulator | 10,800 | +10.8 (+9.4 to +12.3) | −2.6 (−5.1 to −0.1) |
| Given repeats | MuJoCo | 10,800 | +3.7 (+1.9 to +5.4) | −2.1 (−4.7 to +0.5) |
| Given repeats | Training simulator | 32,400 | +3.6 (+2.7 to +4.5) | +0.4 (−1.5 to +2.3) |
| Given repeats | MuJoCo | 32,400 | −2.4 (−3.4 to −1.5) | −2.9 (−5.0 to −1.0) |

<!-- end -->

Discovery accepted 539 skills at 10,800 steps and 486 at 32,400. Of these, 58% and 74% contained only the forward command, close to the 60% and 70% of the final study.

## J. Later study: the cost of searching

This study came last. Its [protocol](../GAP.md) was committed and published before the main run.

**What was known.** Saved MuJoCo tests of the final study's seeds, averaged over the two budgets, already gave a gap of −3.9 points (95% interval −5.5 to −2.3) between the learner that searched without running skills and primitive learning. Discovery with skills off differed from that learner by +0.3 (−0.9 to +1.5). The protocol reports this look at the data. The first two contrasts therefore use only seeds 1000 to 1399, for which that learner had not been trained.

**The remaining gap.** Four learners are compared, all at the tuned settings and all tested with single commands only. *Search, steps stored* is the arm called "Discovery, skills never run" in Table 2. *Search, steps discarded* is the same learner, except that its search steps never enter the replay memory. All four made 4,266 updates at 10,800 steps and 6,453 at 32,400. The policies of primitive learning and discovery come from the earlier studies, and every policy was tested on the maps already used for its seed. The adjusted intervals are at 98.75%, for four contrasts.

**The reverse test.** Three learners were trained on seeds 1400 to 1799 in the setting of the five-arm study. *Fewer updates* is a primitive learner that practices on every step but makes only as many updates in each stage as the paired learner that searches and discards its steps, spread evenly over the stage. The adjusted intervals are at 97.5%, for two contrasts. Both sets of contrasts are listed as *Search cost* and *Reverse test* in Appendix F.

**Check before the run.** Primitive learning and the search learner were retrained for seeds 600 and 866 at both budgets, and two arms of the five-arm study for seeds 200 and 279. All training records and tests matched the saved ones exactly.

**Conclusions fixed in advance.** The gap would be attributed to searching if the first contrast was clearly negative and the adjusted interval of the second stayed within ±2.5 points without being clearly negative. The cost of searching would be attributed to lost practice by the same rule applied to the third and fourth contrasts. Any other pattern without a second clear loss would leave the reading unresolved. The first and third contrasts were clearly negative. The intervals of the second and fourth ended at +2.6 and +2.5, both just outside the limit before rounding, so both readings are unresolved.

Tables 28 and 29 use all 800 seeds. They are secondary, with unadjusted 95% intervals, and include the results that were known before the protocol was written.

**Table 28.** Success with single commands only over 800 training seeds, with 95% bootstrap intervals.

<!-- gap rates -->

| Learner | Steps | Training simulator | MuJoCo |
| --- | --- | ---: | ---: |
| Primitive | 10,800 | 43.8% (42.6 to 45.0) | 53.8% (52.5 to 55.1) |
| Primitive | 32,400 | 52.1% (51.1 to 53.0) | 67.0% (66.0 to 67.9) |
| Discovery, skills off | 10,800 | 40.6% (39.4 to 41.8) | 50.3% (48.9 to 51.6) |
| Discovery, skills off | 32,400 | 49.6% (48.6 to 50.5) | 63.2% (62.1 to 64.3) |
| Search, steps stored | 10,800 | 40.2% (39.0 to 41.4) | 49.1% (47.7 to 50.4) |
| Search, steps stored | 32,400 | 49.6% (48.6 to 50.6) | 63.1% (62.0 to 64.1) |
| Search, steps discarded | 10,800 | 36.4% (35.1 to 37.7) | 45.4% (44.0 to 46.7) |
| Search, steps discarded | 32,400 | 50.8% (49.9 to 51.7) | 64.7% (63.7 to 65.7) |

<!-- end -->

**Table 29.** Differences between the learners of Table 28 by budget and simulator.

<!-- gap effects -->

| Contrast | Simulator | 10,800 steps | 32,400 steps | Mean |
| --- | --- | ---: | ---: | ---: |
| Search, steps stored − primitive | Training simulator | −3.6 (−5.3 to −2.0) | −2.5 (−3.7 to −1.2) | −3.0 (−4.1 to −2.0) |
| Search, steps stored − primitive | MuJoCo | −4.7 (−6.5 to −2.9) | −3.9 (−5.3 to −2.6) | −4.3 (−5.5 to −3.2) |
| Discovery, skills off − search, steps stored | Training simulator | +0.5 (−0.7 to +1.6) | 0.0 (−1.1 to +1.0) | +0.2 (−0.6 to +1.0) |
| Discovery, skills off − search, steps stored | MuJoCo | +1.2 (−0.2 to +2.5) | +0.2 (−0.9 to +1.2) | +0.7 (−0.2 to +1.5) |
| Search, steps discarded − primitive | Training simulator | −7.4 (−9.1 to −5.7) | −1.3 (−2.5 to 0.0) | −4.3 (−5.4 to −3.3) |
| Search, steps discarded − primitive | MuJoCo | −8.5 (−10.3 to −6.6) | −2.3 (−3.6 to −0.9) | −5.4 (−6.5 to −4.2) |
| Search, steps stored − steps discarded | Training simulator | +3.8 (+2.1 to +5.5) | −1.2 (−2.5 to +0.1) | +1.3 (+0.2 to +2.3) |
| Search, steps stored − steps discarded | MuJoCo | +3.7 (+1.8 to +5.6) | −1.7 (−3.1 to −0.2) | +1.0 (−0.1 to +2.2) |

<!-- end -->

The budgets disagree about the stored search steps. In MuJoCo their effect was 5.4 points higher at 10,800 steps than at 32,400 (95% interval 3.0 to 7.8), and in the training simulator 5.0 higher (2.8 to 7.1). These two differences were computed after the results were read.

## K. Computation and reproduction

All studies ran on one laptop with a six-core AMD Ryzen 5 7535HS processor. Learners trained on the CPU with one Torch thread each. A learner took about 20 seconds at 10,800 steps and 40 at 32,400. The final study used 19.8 CPU hours of training and the tuning study 9.9. The retest took 2.2 hours on six processes and the study in Appendix H about 3.5. The study in Appendix I trained 2,400 learners in 18.5 CPU hours and took 4.8 hours on six processes. The study in Appendix J trained 3,600 learners in 24.3 CPU hours and took 5.3 hours on six processes.

The software was Python 3.14.7, PyTorch 2.14.0, NumPy 2.5.2, Gymnasium 1.3.0 and MuJoCo 3.8.0 on Windows. The file `research/environment.txt` lists exact versions. Results were reproduced exactly on this machine. We have not tested whether another processor or operating system gives identical trajectories.

Each study folder holds a manifest with SHA-256 hashes of the protocol and code recorded before its run. Commit `0dbc74c` preserves the project as it stood before the retest, with all 2,400 final policies. The retest protocol calls it `part-1-original`.

- **Verify the tables:** `python -m research.contrasts --check`
- **Rebuild a report:** `python -m embodied.final results/final --report-only`
- **Repeat a study:** give its command a new output folder, as its protocol shows.

## L. What could undermine these results

- **One algorithm, one kind of skill.** Skills are fixed sequences of at most five commands. Skills with feedback may behave differently.
- **Mostly forward repeats.** Most accepted skills repeat the forward command, so the results say little about richer sequences.
- **Weak skill selection.** Four short comparisons per decision admit some skills by luck. Better selection could change the value of skills, at a higher search cost.
- **Little training.** Success was still rising between the two budgets, and the learners stayed below a simple controller in the warehouse.
- **Untuned search.** The update rate was tuned for both learners. The search settings were not, which may understate discovery.
- **One return task.** The planned studies measured success only on returning to the warehouse. The later test in other environments reused environments from training.
- **A bundled comparison.** Given repeats avoid the search, start in any state and are chosen by hand. The study cannot say how much each of these contributed.
- **Shared parts.** The simulators share sensing and map code. Agreement between them would not rule out errors there.
- **Policies were chosen by neither engine, but questions were.** The skills-off test, the retest and the tests in Appendix H were designed after seeing the MuJoCo results, on the same policies. The studies in Appendices I and J were also designed after them, with new learners.

## M. Departures from the protocols and earlier experiments

The protocols were written before their runs but were not entered in a public registry, and the repository's history confirms this order only in part. The five-arm, final and MuJoCo protocols first appear in the same commit as their results, and the tuning protocol was committed during its run. The protocols in Sections 5.7 and 5.8 were committed before their runs. The protocols in Sections 5.9 and 5.10 were committed and also published in the online repository before their runs. Departures from the written protocols and later additions were:

- In the five-arm study, an integrity check stopped the report because 7 of 80 learners had made one update too many (2,134 instead of 2,133). We relaxed that check before reading outcomes. No run was repeated or removed.
- The final study was planned with 200 seeds. We raised this to 400 before any final seed ran, because the chosen settings trained quickly. Differences at the smaller budget varied more than tuning suggested (a standard deviation of 24.5 points, not 17.7), so precision there was lower than planned.
- A computer shutdown interrupted the MuJoCo run after 241 of 400 seeds. It resumed with the code, policies and saved records unchanged. Outcomes were not read in between.
- The test with skills switched off was added after the MuJoCo results were known, and the retest in Section 5.7 after the first version of this paper. The protocol of the retest was committed before any policy ran with the corrected reading.
- The robustness checks in Appendix F were added with the retest and did not replace any planned reading.
- The study in Section 5.8 was added after the retest. Its protocol was committed before any policy ran under its conditions on the main seeds. The run stopped twice, after 590 and 1,141 of 1,200 records, and resumed from the saved records with unchanged code. Results were first read after the last record.
- The study in Section 5.9 was added after an inspection showed that most discovered skills only repeat the forward command. One test of its 2,800 jobs stopped because the computer ran out of memory. The learner had already been trained and saved, and only its test was run again, with unchanged code. Results were first read after the last record.
- The study in Section 5.10 was added last, after a look at saved results had suggested its first answer. A computer shutdown stopped its run after 2,516 of 2,800 jobs, and it resumed from the saved records with unchanged code. Results were first read after the last record.

**Earlier experiments.** This project began with a separate grid study of evolving skills, described in the [grid paper](../PAPER.md). There, the full agent beat ordinary reinforcement learning by 8.9 points and trailed a fixed skill library by 9.9. An early five-seed version of the continuous study was too small to settle the question studied here. Both are recorded in the [figure notes](figures/README.md). Their rates should not be pooled with those above.
