# Why did skill discovery look harmful? Search cost, learning updates and transfer in simulated robot navigation

**Rezo Darsavelidze** · Telos I · Working paper, December 2026 · Not peer reviewed

## Abstract

A robot that searches for reusable motion sequences spends simulator time it could have used for practice. In a six-stage navigation curriculum, a learner that discovered sequences returned to its first environment 12.5 percentage points less often than a learner using primitive commands alone, under the same step budget (80 paired training seeds). We ask why. A learner that paid for the search but never ran a sequence lost just as much. Restoring the gradient updates that search had displaced, with no extra experience, recovered 10.7 of the points. We then tuned the update rate for both learners and trained 400 new seeds. The deficit fell to −1.4 points at the original budget and 0.0 at three times that budget, and discovery showed no overall advantage. In MuJoCo, however, the same frozen policies trailed primitive learners by 6.7 and 5.9 points. Later tests explained part of this loss: robot speed contributed, and most of the cost of running a skill came from following a fixed sequence without choosing again. About half of the deficit remained with skills switched off, and its cause is open. Most discovered skills only repeated the forward command. We therefore trained learners on 400 further seeds and gave some of them two forward repeats from the start, without any search. These learners beat discovery in three of four settings, by 5.6 to 10.1 points, and the earlier results repeated. They also beat primitive learning in the training simulator, yet trailed it by 5.4 points in MuJoCo at the larger budget. A simple hand-written controller beat every learner in the warehouse. Comparing methods at equal simulator steps can therefore misjudge skill discovery, a trivial set of skills is a useful baseline for it, and results from the training simulator alone can hide a transfer cost.

## 1. Introduction

Reinforcement learning methods are often compared at equal numbers of environment steps. The comparison seems fair when one method must also search for skills, because the search is charged to the same budget. Many learners, however, update their networks once per fixed number of decisions. Steps spent testing candidate skills then reduce learning twice: they yield no practice, and they trigger no updates. A skill method can lose for that reason even if its skills are sound.

This paper makes four contributions:

- A controlled account of why one discovery method lost, separating the cost of search, lost updates and the use of skills.
- A test of the same method after both learners were tuned with equal effort, on 400 new training seeds.
- A check of all 2,400 final policies in a second physics engine, which changed the conclusion, followed by four later tests of possible reasons and of other environments.
- A comparison of discovery with two trivial skills that need no search, on 400 further seeds, which also repeats the main results on new learners.

## 2. Related work

The options framework describes actions that last several time steps [1]. Such actions have sped up learning in some Atari games [2]. The closest work to ours is by Jong, Hester and Stone [3]. In a grid world, an agent that learned options through experience replay beat Q-learning. An agent that spent the same number of replay updates on its ordinary value function, with no options, improved just as much. They concluded that the benefit of options is easily conflated with the benefit of the technique used to obtain them. Kielak made a similar case for Atari, where gains credited to new data-efficient methods came from more updates per sample [4], and Fedus and colleagues measured the effect of that ratio directly [5]. The need to match updates is therefore already known.

Our case runs in the opposite direction. In their study, learning options brought extra updates, which could make options look better than they were. In ours, searching for sequences takes updates away, which makes discovery look worse. We are not aware of an earlier study that isolates this effect, though our search of the literature was limited.

Nachum and colleagues attributed most of the benefit of hierarchy in their tasks to exploration [6]. Liu and Jing found that gains from adding options in option-critic did not come from temporal abstraction [7]. More updates are not always better either. Nikishin and colleagues showed that deep agents can overfit to early experience, a problem that grows with the number of updates per step [8].

Fixed sequences have been used in deep reinforcement learning before. Christodoulou and colleagues extracted action sequences from an agent partway through training and added them to double deep Q-learning [9]. Their agent could abandon a sequence when a primitive action looked better. Interrupting a skill when switching has the higher value was proposed much earlier, with a proof that it does not reduce performance when the values are correct [10]. Other methods learn how long to repeat a single action [11, 12], and random repeats alone can improve exploration [13]. These comparisons matter here because most of our discovered skills turned out to be repeats of one command (Section 5.4).

Policies often fail when the dynamics change. Training under randomized dynamics is one established remedy [14]. We compare two simulators and use no such training.

Continual World measures transfer across a sequence of robot tasks [15]. We measure success on returning to the first task, which combines retention with any benefit of later training.

## 3. Task and learners

**Task.** A wheeled robot must reach a goal in a 2D world with walls, moving obstacles, a battery and variable traction. It observes range readings, its own motion, the bearing to the goal and a mobility reading, which is its acceleration measured in a short test drive. An attempt succeeds if the robot comes within 0.66 m of the goal before it runs out of time or battery or reaches 12 contacts. Training visits a warehouse, hospital, forest, ice field, disaster area and low-gravity environment, in that order. Each learner then returns to the warehouse with its policy frozen. The outcome is success over 50 warehouse maps that were not used in training.

**Primitive learner.** Every learner is a double deep Q-network [16] with seven primitive commands and experience replay. It keeps its network and replay memory across all six stages. By default it makes one gradient update per five decisions.

**Discovery learner.** This learner also builds a library of up to eight skills. A skill is a fixed sequence of two to five primitive commands, taken from rewarding stretches of earlier episodes or recombined from them. Once started, it runs without steering corrections. Each stage includes one search. Candidates are compared with the current primitive policy from the same starting states, and the best one must also pass a check on separate maps. Existing skills are screened on entry to each new environment.

**Budget.** Every simulator step counts, including both sides of each candidate test. A stage has 1,800 steps in the original budget, so each learner gets 10,800 in total. Search and screening take about a third of that. Appendices A to D give the full specification.

## 4. Experimental design

We ran four planned studies in sequence. Each had a written protocol before its main run, and each used new training seeds unless stated. Section 8 says what the repository can and cannot show about their timing.

| Study | Seeds | Question |
|---|---|---|
| Five arms | 80 | Which cost explains the loss? |
| Tuning | 30 | How many updates should each learner make? |
| Final comparison | 400 | Does discovery help once updates are matched and tuned? |
| MuJoCo comparison | Same 400 | Do the final results hold under other physics? |

The training seed is the unit of analysis. Arms that share a seed also share network initialization, training map streams and test maps. We report paired differences in percentage points, with percentile intervals from 20,000 bootstrap samples of whole seeds, following advice to show uncertainty across training runs [17]. Planned contrasts also carry intervals adjusted for the number of contrasts in their study. An effect is called clear when its adjusted interval excludes zero, and small when that interval lies within ±5 points.

Four further studies followed the MuJoCo results. The first three reuse the same policies. The first switched skills off and is exploratory. The second, a retest with a corrected physics reading, and the third, which tested robot speed, early stopping and other environments, each had a written protocol. The fourth trained new learners on 400 new seeds, also under a written protocol, and compares discovery with two skills given from the start. All four are reported separately from the planned studies, and none changes an original result.

## 5. Results

### 5.1 The initial loss

In our first matched comparison, 46 paired seeds each received 10,800 steps. Discovery reached 21.5% success on ten maps per seed and primitive learning reached 37.6%, a difference of −16.1 points (95% interval −23.9 to −8.3). The discovery arm made 1,416 gradient updates on average against 2,133. That design could not say whether search, lost updates or the skills themselves caused the deficit.

### 5.2 Separating the causes

We trained five arms on 80 new seeds. The protocol fixed three primary contrasts before the run.

Search alone reproduced the loss. A learner that paid for search but never ran a skill trailed primitive learning by 12.0 points (adjusted interval −18.5 to −5.3). Full discovery trailed by 12.5, which repeats the earlier result. Being able to run skills changed success by −0.5 points (95% interval −4.7 to +3.7).

Restoring the lost updates recovered most of that cost. Raising the update count to the primitive learner's schedule, while resampling only existing experience, gained 10.7 points (adjusted +4.6 to +16.8). Storing search steps as ordinary experience gained 11.0 (adjusted +5.1 to +16.7). The second change adds data and updates together, so it does not show a separate benefit from the data. We did not run the reverse test, which would remove updates from a primitive learner.

![Figure 1. Warehouse return in the five-arm study. The two arms with restored learning updates sit close to the primitive learner.](figures/mechanism.png)

Neither repaired arm beat primitive learning. Their differences from it were −1.7 and −1.4 points, with intervals too wide to establish equality.

### 5.3 Tuning both learners

If updates matter this much, the primitive learner may have been undertrained too. We therefore compared one, two, four and eight updates per five steps, at the original budget and at three times that budget. Both learners followed the same update schedule. Discovery stored its search steps for learning. The 30 tuning seeds served only to choose settings.

Both learners did best at the same rate: two updates per five steps at 10,800 steps, and one at 32,400. Eight updates harmed both. Each learner therefore ran at its own best tested rate. At the larger budget that was the lowest rate we tried, so a lower one might do better. Other settings were not tuned.

Discovery led by 4.7 and 3.6 points at the chosen settings, but neither lead was clear, and neither survived on the new seeds of the final study. Reporting the tuning runs as a result would have been misleading.

![Figure 2. Success by update rate. Both learners preferred the same setting at each budget.](figures/tuning.png)

### 5.4 The final comparison

We trained three arms on 400 new seeds at the tuned settings. A third arm searched and stored its search steps in the same way but never ran a skill. Comparing it with discovery isolates the effect of using skills. All arms at a given budget made the same number of updates.

| Learner | 10,800 steps | 32,400 steps |
|---|---:|---:|
| Primitive only | 43.6% | 52.0% |
| Discovery | 42.3% | 52.0% |
| Discovery, skills never run | 39.9% | 50.7% |
| Hand-written controller | 58.5% | 58.5% |

| Planned contrast, in points | Difference | 95% interval | Adjusted interval |
|---|---:|---:|---:|
| Discovery − primitive, 10,800 steps | −1.4 | −3.8 to +1.0 | −4.4 to +1.6 |
| Discovery − primitive, 32,400 steps | 0.0 | −1.7 to +1.8 | −2.2 to +2.2 |
| Running − never running skills, 10,800 | +2.4 | +0.6 to +4.2 | +0.1 to +4.7 |
| Running − never running skills, 32,400 | +1.3 | 0.0 to +2.7 | −0.4 to +3.1 |

With updates matched and tuned, the large deficit disappeared and no overall advantage took its place. All four adjusted intervals lie within ±5 points, so any effect in the training simulator is small.

**What the skills were.** Most accepted skills only repeated the forward command: 60% of 566 at the smaller budget and 70% of 455 at the larger one. The most common was forward five times. The search ranks candidates by mean reward, and reward pays for progress toward the goal, which favors driving straight ahead. The study therefore tests mostly a learned choice between single commands and repeated forward motion. It says little about richer skills. Appendix C lists the contents, and Section 5.9 asks whether the search was worth more than such repeats given for free.

Running skills helped slightly at the smaller budget, but this result is fragile. It only just met the adjusted threshold. A stricter correction, applied later across all studies, gives p = 0.05 over the eleven original planned contrasts and p = 0.20 once the 36 from the later studies are included (Appendix F). Search cost about as much as the skills returned: the learner that searched without running skills trailed primitive learning by 3.7 points there (unadjusted 95% interval −6.0 to −1.4).

### 5.5 A second simulator

Skills chosen in one simulator may rely on its particular dynamics. We ran all 2,400 final policies in MuJoCo [18], where wheel joints, contact and friction determine motion. Each training seed received 50 new warehouse maps, used in both engines. The policies kept the mobility reading taken in the training simulator, a choice that Section 5.7 examines. We wrote this protocol before reading any result of the final comparison.

![Figure 3. The four planned contrasts in each simulator. None led to the same conclusion in both.](figures/transfer.png)

None of the four contrasts carried over. In MuJoCo, discovery trailed primitive learning by 6.7 points at the smaller budget (adjusted −10.1 to −3.3) and 5.9 at the larger one (−8.4 to −3.5). The small gain from running skills turned into a loss of 2.9 points at the larger budget (−4.8 to −1.0). At the smaller budget the loss was 1.9 points and not clear.

Every learner succeeded more often in MuJoCo than in the simulator it trained in, but discovery improved least. At 32,400 steps, primitive learning rose from 52.0% to 66.8% and discovery from 51.8% to 60.9%.

### 5.6 Exploratory test: the same policies with skills off

The planned contrasts compare policies that were trained differently. After seeing them, we tested the same discovery policies, on the same maps, with their skills switched off.

| Skills on − off, same policies | Training simulator | MuJoCo |
|---|---:|---:|
| 10,800 steps | +2.2 | −2.5 |
| 32,400 steps | +1.4 | −2.9 |

All four 95% intervals exclude zero. The same sequences helped a little where they were discovered and hurt under different dynamics. This fits their design, since a fixed sequence cannot correct for motion that differs from what it was selected on. Section 5.8 tests this explanation. The pattern was the same for learners whose usable skills were only forward repeats (Appendix C).

Skills explain only part of the MuJoCo deficit. With skills off, these policies still trailed primitive learners there by 4.2 points (1.6 to 6.8) and 3.1 (1.1 to 5.0). In the training simulator the matching gaps were 3.5 (1.1 to 5.9) and 1.6 (−0.2 to 3.4). That remainder reflects the cost of training with search and skills.

### 5.7 Later study: a corrected physics reading

In MuJoCo the robot gains speed about twice as fast, so the mobility reading used in Section 5.5 was wrong there. In the warehouse it averaged 1.56 in the training simulator and 3.37 in MuJoCo. We therefore asked whether the outdated reading had caused discovery's loss. A new protocol, committed before the run, fixed eight primary intervals and the conclusion that each outcome would support. All 2,400 policies were tested again on the same maps with the reading measured in MuJoCo.

![Figure 4. Gaps in MuJoCo with the original and the corrected reading. The correction moved none of them clearly.](figures/retest.png)

| Gap in MuJoCo, in points | Original | Corrected (adjusted interval) | Change (adjusted interval) |
|---|---:|---:|---:|
| Discovery − primitive, 10,800 steps | −6.7 | −7.0 (−10.7 to −3.1) | −0.3 (−2.1 to +1.6) |
| Discovery − primitive, 32,400 steps | −5.9 | −5.5 (−8.2 to −2.8) | +0.4 (−1.2 to +2.0) |
| Skills on − off, 10,800 steps | −2.5 | −1.8 (−3.3 to −0.2) | +0.7 (−0.6 to +2.1) |
| Skills on − off, 32,400 steps | −2.9 | −2.8 (−4.1 to −1.4) | +0.1 (−1.1 to +1.2) |

The outdated reading does not explain the loss. Discovery still clearly trailed primitive learning at both budgets, and running skills still clearly hurt. None of the four changes was clear, and each was small. The evidence is weakest for the skill effect at the smaller budget, where the interval for the change allows up to 2.1 points of a 2.5-point loss.

The policies did respond to the reading. Correcting it changed the outcome of 26% to 30% of attempts, yet success fell by 0.8 to 3.0 points in every group of learners. We did not test why. The network input is capped, and every MuJoCo reading exceeded the cap, so the corrected input could not show how much faster the robot was. Whether learners trained with an uncapped reading would transfer better is a separate question. Appendix G reports the secondary conditions.

### 5.8 Later study: speed, stopping and other environments

A second protocol, committed before its run, fixed three more tests of the same policies. The first two ask why skills hurt in MuJoCo. The third asks whether discovery's deficit appears outside the warehouse. Warehouse tests reused the same maps, and nothing was retrained.

**Robot speed.** A sequence chosen on a robot that gains speed slowly may carry a faster robot too far. We gave the MuJoCo robot the training simulator's speed, and the training robot MuJoCo's speed.

| Skills on − off, in points | Original | Changed speed (adjusted interval) | Change (adjusted interval) |
|---|---:|---:|---:|
| Slower MuJoCo robot, 10,800 steps | −2.5 | −1.1 (−2.7 to +0.5) | +1.4 (−0.1 to +2.9) |
| Slower MuJoCo robot, 32,400 steps | −2.9 | −1.4 (−2.7 to −0.1) | +1.5 (+0.2 to +2.8) |
| Faster training robot, 10,800 steps | +2.2 | +0.6 (−0.8 to +1.9) | −1.6 (−2.9 to −0.4) |
| Faster training robot, 32,400 steps | +1.4 | +0.9 (−0.3 to +2.2) | −0.4 (−1.7 to +0.8) |

All four changes went in the predicted direction, but only two were clear, one in each simulator and at different budgets. Under the planned rules, speed contributes to the loss and is not its main cause. The effect of skills differed between simulators by 4.7 points at the smaller budget and 4.3 at the larger one. By point estimates, changing the speed accounted for between 10% and 35% of that difference. These shares are uncertain, with unadjusted 95% intervals that together span −12% to 54%. The evidence is moderate: the reading rests on the slower MuJoCo robot at 32,400 steps, whose change has p = 0.07 after correction over all 47 planned contrasts.

**Skills that can stop.** A skill now ended when the range reading straight ahead fell below the distance at which the hand-written controller starts to avoid obstacles. In MuJoCo this gained 1.3 points at 10,800 steps (adjusted +0.8 to +1.9) and 1.1 at 32,400 (+0.6 to +1.6). By the planned rules it repaired the loss at the smaller budget and part of it at the larger one. It did not make skills useful. Stoppable skills still trailed the same policies without skills by 1.1 points (adjusted −2.5 to +0.2) and 1.8 (−3.0 to −0.6).

![Figure 5. The effect of running skills in each condition of the first two tests. Ending every skill after one command left the smallest loss in MuJoCo.](figures/diagnosis.png)

A secondary rule ended every skill after a single command. It gained 2.4 points in MuJoCo at 10,800 steps (95% interval 1.6 to 3.2) and 2.2 at 32,400 (1.5 to 3.0). The remaining difference from running no skills was −0.1 (−1.1 to +0.9) and −0.6 (−1.4 to +0.2). In the warehouse, most of the loss from running skills therefore came from the commands after the first, which the robot follows without choosing again. A skill cut to one command is close to an ordinary command, so a small remaining difference is what this explanation predicts. The result does not explain the larger gap to primitive learning, which stayed at 4.3 and 3.7 points under this rule. Choosing again after every command helped more than choosing again only near obstacles. This was a secondary comparison with unadjusted intervals, so the explanation still needs a planned test.

**Other environments.** Each policy also ran on 20 new maps in each of the other five training environments. Averaged over the five, discovery trailed primitive learning in MuJoCo by 2.8 points at both budgets (adjusted −5.2 to −0.4 and −4.5 to −1.2). In the training simulator the differences were +0.5 and −1.8 points, small and not clear. The MuJoCo deficit is therefore not specific to the warehouse, although it is smaller elsewhere. Running skills explains little of it there: the average skill effect in MuJoCo was −0.1 and −1.3 points. It also varies. In MuJoCo, discovery trailed by 4.7 to 7.7 points in the hospital and the disaster area. On ice and in low gravity the differences ranged from −1.2 to +1.0, and every interval included zero. In the disaster area discovery also trailed in the training simulator, by 4.1 and 4.8 points, so not every deficit is specific to MuJoCo. Appendix H gives every environment.

### 5.9 Later study: is the search worth more than two given skills?

If discovery mostly finds repeated forward motion, a learner could be given such repeats at no cost. We trained three learners on 400 new seeds: primitive learning, discovery, and a learner that held forward three times and forward five times from its first step and never searched. Settings were those of the final comparison, and all learners at a given budget made the same number of updates. Every policy was tested on 50 new warehouse maps per seed in both simulators. The protocol was published before the run and fixed three questions, with adjusted intervals for the four contrasts of each.

| Learner | Training simulator, 10,800 | Training simulator, 32,400 | MuJoCo, 10,800 | MuJoCo, 32,400 |
|---|---:|---:|---:|---:|
| Primitive only | 44.8% | 52.1% | 54.3% | 67.1% |
| Discovery | 42.9% | 50.5% | 47.6% | 60.1% |
| Given repeats | 53.0% | 56.1% | 55.9% | 61.8% |

![Figure 6. The planned contrasts of the study on new learners. Given repeats did better than discovery, and their lead over primitive learning in the training simulator did not carry over to MuJoCo.](figures/repeat.png)

**The search was not worth its cost.** The given skills beat discovery by 10.1 points (adjusted +7.5 to +12.8) and 5.6 (+3.2 to +8.1) in the training simulator, and by 8.3 (+5.5 to +11.2) in MuJoCo at the smaller budget. At the larger budget in MuJoCo the difference was +1.7 (−1.1 to +4.5), at most small. The given skills differ from the discovered ones in their content, in being allowed to start in any state and in needing no search. The study compares the two procedures as wholes and does not say which of these mattered most.

**The gain over primitive learning did not carry over.** The given skills beat primitive learning there by 8.2 points (adjusted +5.5 to +10.9) and 4.0 (+1.7 to +6.4), the only clear advantage of a skill learner over primitive learning in our planned contrasts. In MuJoCo the advantage was +1.6 at the smaller budget and not clear. At the larger budget it became a loss of 5.4 points (−7.8 to −3.0). At that budget, an evaluation in the training simulator alone would have recommended a learner that did worse under other physics.

**The earlier results repeated.** Discovery trailed primitive learning in MuJoCo by 6.8 points (adjusted −10.0 to −3.5) and 7.0 (−9.7 to −4.3), against 6.7 and 5.9 before. In the training simulator the differences were −1.9 and −1.6, again small. Discovery again found mostly forward repeats: 58% of 539 skills and 74% of 486.

Tests with skills switched off also gave a similar picture. Running discovered skills cost 3.9 and 2.6 points in MuJoCo. Running the given skills added 3.7 points there at the smaller budget and cost 2.4 at the larger one. Without skills, the same policies still trailed primitive learners there by 2.9 and 4.5 points, which is 43% and 63% of the deficit, compared with 63% and 52% in the first set of learners. Learners with given skills never searched, but with their skills switched off they too trailed primitive learners in MuJoCo, by 2.1 points (95% interval −4.7 to +0.5) and 2.9 (−5.0 to −1.0). Search may therefore not be the only source of the remaining deficit. This last comparison is exploratory (Appendix I).

### 5.10 A simple controller wins in the warehouse

The hand-written controller turns toward the goal and steers away from close obstacles. It has no memory and learns nothing. On the final study's maps it reached 58.5%, ahead of the best learner by 6.5 points (95% interval 5.2 to 7.8). In MuJoCo it reached 73.3% against 66.8% for the best learner. On the new seeds of Section 5.9 it again led every learner, including those with given skills: 58.4% against 56.1% in the training simulator and 72.8% against 67.1% in MuJoCo.

The study in Section 5.8 shows where this ordering holds. The controller also led every learner in the forest, on ice and in low gravity. In the disaster area it reached only 11.4% in the training simulator and 27.0% in MuJoCo, against 26.5% and 42.9% for primitive learners at 32,400 steps. In the hospital it led in the training simulator, but in MuJoCo it reached 52.5% against 55.6% for those learners. Our results compare ways of spending a training budget. They do not show that these learners are good controllers for this task.

## 6. Discussion

Equal steps did not mean equal learning. When updates are tied to decisions, a method that spends steps on search also gives up updates. Studies of skill discovery should report update counts, keep search experience where possible and tune the update rate for every arm.

They should also compare the search with skills that cost nothing to find. Discovery drew level with primitive learning in the training simulator, which might suggest that skills have little to offer in this task. Two repeats of the forward command showed otherwise: they gave a clear gain there without any search. Earlier work found that simple repeats can be strong on their own [11, 13], and our result supports using them as a baseline.

Matching and tuning the updates removed the warehouse deficit in the training simulator but revealed no net benefit. Matching simulator steps and matching updates answer different questions, since search has a real cost in steps. Skills that are cheap to run still have to repay the cost of finding them, and here they did not. The final learners held few skills, 1.4 on average at the smaller budget and 1.1 at the larger one, so these results describe a small library made mostly of repeated forward motion.

Validation in the training simulator was not enough. Every skill had passed checks against the primitive policy on separate maps, yet running those skills hurt under different physics. The given skills told the same story, with a clear gain in one simulator and a clear loss in the other at the larger budget. The later tests narrow down the reason. An outdated physics reading did not explain the loss. The robot's speed explains part of it. Most of the loss from running skills disappeared when the robot chose again after every command, so the main cost of running them appears to be commitment to a sequence chosen under other dynamics.

Removing that cost does not make these skills worthwhile. No stopping rule gave a gain over running no skills in MuJoCo, and with every rule discovery still trailed primitive learning there. About half of the MuJoCo deficit remained with skills switched off, between 43% and 63% across budgets and both sets of learners. It must come from how these policies were trained. Search replaced part of the ordinary practice and changed what the replay memory held. Having skills available also gave the network extra outputs to learn and left fewer decisions for single commands. The exploratory result in Section 5.9 suggests that the second group matters even without search. We did not separate these possibilities, and this is the largest question the study leaves open. Screening skills under varied dynamics, and learning when to stop, are next steps that we have not tested.

## 7. Limitations

These are simulation results from one learning algorithm, one style of skill and one order of environments. The main outcome is one return task. The later test in five other environments used environments seen in training, so it does not measure success in unfamiliar ones. The skills are short, open loop and mostly repeats of one command, so the findings may not extend to richer skills or to skills with feedback. Each decision to accept a skill rested on at most four short comparisons, so some accepted skills may have passed by luck. Tuning covered the update rate and training budget but not the learning rate, network size or search limits.

The learners had little training. Primitive learning was still improving between the two budgets, from 43.6% to 52.0%, and stayed below the hand-written controller in the warehouse. The return task also mixes learning the warehouse with remembering it after five other environments. Learners trained to convergence, or in one environment, could give a different answer.

Both engines share map generation, range sensing and the goal bearing, so agreement between them would say nothing about sensing errors. No physical robot was tested.

The skills-off test, the retest and the study in Section 5.8 were designed after the MuJoCo results were known. They reuse the same policies and, in the warehouse, the same maps. They help explain those results but do not replicate them. The study in Section 5.9 was also designed after those results. It does replicate the main comparison, because it trained new learners on new seeds and maps, but with the same code, task and simulators. It covers one hand-picked pair of skills and only the warehouse.

The tests on finished policies changed how those policies were run and retrained nothing, so learners trained with stoppable skills could behave differently. The speed test matched forward motion only. Contact, turning and friction still differed between the engines.

## 8. Changes to the plans

The protocols were written before their runs but were not entered in a public registry, and the repository's history confirms this order only in part. The five-arm, final and MuJoCo protocols first appear in the same commit as their results, and the tuning protocol was committed during its run. The protocols in Sections 5.7 and 5.8 were committed before their runs. The protocol in Section 5.9 was committed and also published in the online repository before its run.

Departures from the written protocols and later additions were:

- In the five-arm study, an integrity check stopped the report because 7 of 80 learners had made one update too many (2,134 instead of 2,133). We relaxed that check before reading outcomes. No run was repeated or removed.
- The final study was planned with 200 seeds. We raised this to 400 before any final seed ran, because the chosen settings trained quickly. Differences at the smaller budget varied more than tuning suggested (a standard deviation of 24.5 points, not 17.7), so precision there was lower than planned.
- A computer shutdown interrupted the MuJoCo run after 241 of 400 seeds. It resumed with the code, policies and saved records unchanged. Outcomes were not read in between.
- The test with skills switched off was added after the MuJoCo results were known.
- The retest in Section 5.7 was added after the first version of this paper. Its protocol was committed before any policy ran with the corrected reading.
- The robustness checks in Appendix F were added with the retest and did not replace any planned reading.
- The study in Section 5.8 was added after the retest. Its protocol was committed before any policy ran under its conditions on the main seeds. The run stopped twice, after 590 and 1,141 of 1,200 records, and resumed from the saved records with unchanged code. Results were first read after the last record.
- The study in Section 5.9 was added after an inspection showed that most discovered skills only repeat the forward command. One test of its 2,800 jobs stopped because the computer ran out of memory. The learner had already been trained and saved, and only its test was run again, with unchanged code. Results were first read after the last record.

**Earlier experiments.** This project began with a separate grid study of evolving skills, described in the [grid paper](../PAPER.md). There, the full agent beat ordinary reinforcement learning by 8.9 points and trailed a fixed skill library by 9.9. An early five-seed version of the continuous study was too small to settle the question studied here. Both are recorded in the [figure notes](figures/README.md). Their rates should not be pooled with those above.

## 9. Data and code

Code, protocols, trained policies and per-seed results are at [github.com/RezusDarsus/Telos](https://github.com/RezusDarsus/Telos). Appendix J explains how to verify the tables and repeat each study.

The protocols are the [matched study](../MATCHED.md), [five arms](../MECHANISM.md), [tuning](../TUNING.md), [final comparison](../FINAL.md), [MuJoCo](../CROSSCHECK.md), [retest](../RETEST.md), [speed, stopping and other environments](../DIAGNOSIS.md) and [given repeats](../REPEAT.md). The full reports are the [five arms](../results/mechanism/REPORT.md), [tuning](../results/tuning/REPORT.md), [final comparison](../results/final/REPORT.md), [MuJoCo](../results/crosscheck/REPORT.md), [skills switched off](../results/masked-transfer/REPORT.md), [retest](../results/retest/REPORT.md), [speed, stopping and other environments](../results/diagnosis/REPORT.md) and [given repeats](../results/repeat/REPORT.md).

## References

[1] Sutton, R. S., Precup, D. & Singh, S. (1999). [Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning](https://doi.org/10.1016/S0004-3702%2899%2900052-1). Artificial Intelligence, 112(1–2), 181–211.

[2] Durugkar, I. P., Rosenbaum, C., Dernbach, S. & Mahadevan, S. (2016). [Deep reinforcement learning with macro-actions](https://arxiv.org/abs/1606.04615). arXiv:1606.04615.

[3] Jong, N. K., Hester, T. & Stone, P. (2008). [The utility of temporal abstraction in reinforcement learning](https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/AAMAS08-jong.pdf). Seventh International Conference on Autonomous Agents and Multiagent Systems (AAMAS).

[4] Kielak, K. (2020). [Importance of using appropriate baselines for evaluation of data-efficiency in deep reinforcement learning for Atari](https://arxiv.org/abs/2003.10181). arXiv:2003.10181.

[5] Fedus, W., Ramachandran, P., Agarwal, R., Bengio, Y., Larochelle, H., Rowland, M. & Dabney, W. (2020). [Revisiting fundamentals of experience replay](https://proceedings.mlr.press/v119/fedus20a.html). International Conference on Machine Learning (ICML), 3061–3071.

[6] Nachum, O., Tang, H., Lu, X., Gu, S., Lee, H. & Levine, S. (2019). [Why does hierarchy (sometimes) work so well in reinforcement learning?](https://arxiv.org/abs/1909.10618) arXiv:1909.10618.

[7] Liu, B. & Jing, Y. (2026). [When do options help? Policy necrosis and redundant coverage in option-critic](https://arxiv.org/abs/2609.05508). arXiv:2609.05508.

[8] Nikishin, E., Schwarzer, M., D'Oro, P., Bacon, P.-L. & Courville, A. (2022). [The primacy bias in deep reinforcement learning](https://arxiv.org/abs/2205.07802). International Conference on Machine Learning (ICML).

[9] Christodoulou, P., Lange, R. T., Shafti, A. & Faisal, A. A. (2019). [Reinforcement learning with structured hierarchical grammar representations of actions](https://arxiv.org/abs/1910.02876). arXiv:1910.02876.

[10] Sutton, R. S., Singh, S., Precup, D. & Ravindran, B. (1998). [Improved switching among temporally abstract actions](https://proceedings.neurips.cc/paper/1998/hash/9597353e41e6957b5e7aa79214fcb256-Abstract.html). Advances in Neural Information Processing Systems 11.

[11] Sharma, S., Srinivas, A. & Ravindran, B. (2017). [Learning to repeat: Fine grained action repetition for deep reinforcement learning](https://arxiv.org/abs/1702.06054). arXiv:1702.06054.

[12] Biedenkapp, A., Rajan, R., Hutter, F. & Lindauer, M. (2021). [TempoRL: Learning when to act](https://proceedings.mlr.press/v139/biedenkapp21a.html). International Conference on Machine Learning (ICML), 914–924.

[13] Dabney, W., Ostrovski, G. & Barreto, A. (2020). [Temporally-extended ε-greedy exploration](https://arxiv.org/abs/2006.01782). arXiv:2006.01782.

[14] Peng, X. B., Andrychowicz, M., Zaremba, W. & Abbeel, P. (2017). [Sim-to-real transfer of robotic control with dynamics randomization](https://arxiv.org/abs/1710.06537). arXiv:1710.06537.

[15] Wołczyk, M., Zając, M., Pascanu, R., Kuciński, Ł. & Miłoś, P. (2021). [Continual World: A robotic benchmark for continual reinforcement learning](https://papers.nips.cc/paper/2021/hash/ef8446f35513a8d6aa2308357a268a7e-Abstract.html). Advances in Neural Information Processing Systems 34.

[16] van Hasselt, H., Guez, A. & Silver, D. (2016). [Deep reinforcement learning with double Q-learning](https://doi.org/10.1609/aaai.v30i1.10295). Proceedings of the AAAI Conference on Artificial Intelligence, 30(1).

[17] Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A. & Bellemare, M. G. (2021). [Deep reinforcement learning at the edge of the statistical precipice](https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html). Advances in Neural Information Processing Systems 34.

[18] Todorov, E., Erez, T. & Tassa, Y. (2012). [MuJoCo: A physics engine for model-based control](https://doi.org/10.1109/IROS.2012.6386109). IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 5026–5033.
