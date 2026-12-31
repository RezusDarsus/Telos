# Why did skill discovery look harmful? Search cost, learning updates and transfer in simulated robot navigation

**Rezo Darsavelidze**

Working paper, December 2026. Part I of the Telos project. Not peer reviewed.

## Abstract

Reinforcement learning methods are often compared at equal simulator steps. A method that searches for skills spends steps on the search and, when gradient updates are tied to decisions, also loses updates. We study this effect in a simulated robot navigation curriculum of six environments. Under a shared step budget, a learner that discovered motion sequences returned to its first environment 12.5 percentage points less often than a learner with primitive commands alone (80 paired training seeds). A learner that paid for the search but never ran a sequence lost just as much. Restoring the lost updates, with no new experience, recovered 10.7 points, and in a later test on 400 new seeds, taking those updates from a primitive learner reproduced 95% of the loss. After both learners were tuned and trained on 400 new seeds, the difference was −1.4 points at the original budget and 0.0 at three times that budget. The same frozen policies nevertheless trailed primitive learners by 6.7 and 5.9 points in a second simulator, MuJoCo. Robot speed and commitment to fixed sequences explained part of this loss, and about half of it remained with skills switched off. A learner that searched but never ran a skill showed a similar gap, which points to the search itself. Most discovered skills only repeated the forward command. On 400 further seeds, two such repeats given without any search beat discovery in three of four settings, by 5.6 to 10.1 points. They also beat primitive learning in the training simulator but trailed it by 5.4 points in MuJoCo at the larger budget. A hand-written controller beat every learner in the warehouse. Studies of skill discovery should therefore match learning updates, include trivial skills as a baseline and test policies outside the training simulator.

## 1. Introduction

Reinforcement learning methods are often compared at equal numbers of environment steps. The comparison seems fair when one method must also search for skills, because the search is charged to the same budget. Many learners, however, update their networks once per fixed number of decisions. Steps spent testing candidate skills then reduce learning twice: they yield no practice, and they trigger no updates. A skill method can lose for that reason even if its skills are sound.

This paper makes four contributions:

- A controlled account of why one discovery method lost, separating the cost of search, lost updates and the use of skills, with a reverse test on new seeds.
- A test of the same method after both learners were tuned with equal effort, on 400 new training seeds.
- A check of all 2,400 final policies in a second physics engine, which changed the conclusion, followed by later tests of possible reasons and of other environments.
- A comparison of discovery with two trivial skills that need no search, on 400 further seeds, which also repeats the main results on new learners.

## 2. Related work

The options framework describes actions that last several time steps [1]. Such actions have sped up learning in some Atari games [2]. The closest work to ours is by Jong, Hester and Stone [3]. In a grid world, an agent that learned options through experience replay beat Q-learning. An agent that spent the same number of replay updates on its ordinary value function, with no options, improved just as much. They concluded that the benefit of options is easily conflated with the benefit of the technique used to obtain them. Kielak made a similar case for Atari, where gains credited to new data-efficient methods came from more updates per sample [4], and Fedus and colleagues measured the effect of that ratio directly [5]. The need to match updates is therefore already known.

Our case runs in the opposite direction. In their study, learning options brought extra updates, which could make options look better than they were. In ours, searching for sequences takes updates away, which makes discovery look worse. We are not aware of an earlier study that isolates this effect, though our search of the literature was limited.

Nachum and colleagues attributed most of the benefit of hierarchy in their tasks to exploration [6]. Liu and Jing found that gains from adding options in option-critic did not come from temporal abstraction [7]. More updates are not always better either. Nikishin and colleagues showed that deep agents can overfit to early experience, a problem that grows with the number of updates per step [8].

Fixed sequences have been used in deep reinforcement learning before. Christodoulou and colleagues extracted action sequences from an agent partway through training and added them to double deep Q-learning [9]. Their agent could abandon a sequence when a primitive action looked better. Interrupting a skill when switching has the higher value was proposed much earlier, with a proof that it does not reduce performance when the values are correct [10]. Other methods learn how long to repeat a single action [11, 12], and random repeats alone can improve exploration [13]. These comparisons matter here because most of our discovered skills turned out to be repeats of one command (Section 5.4).

Policies often fail when the dynamics change. Training under randomized dynamics is one established remedy [14]. We compare two simulators and use no such training.

Continual World measures transfer across a sequence of robot tasks [15]. We measure success on returning to the first task, which combines retention with any benefit of later training.

## 3. Task and learners

**Task.** A wheeled robot must reach a goal in a 2D world with walls, moving obstacles, a battery and variable traction. It observes range readings, its own motion, the bearing to the goal and a mobility reading, which is its acceleration measured in a short test drive. An attempt succeeds if the robot comes within 0.66 m of the goal before it runs out of time or battery or reaches 12 contacts. Training visits a warehouse, hospital, forest, ice field, disaster area and low-gravity environment, in that order. Figure 1 shows an example map of each. Each learner then returns to the warehouse with its policy frozen. The outcome is success over 50 warehouse maps that were not used in training.

![Figure 1. One example map of each training environment, drawn from the map generator at the start of an attempt. The robot drives from the start to the goal. Training visits the environments in the order (a) to (f), and the warehouse is also the test environment.](figures/environments.png)

**Primitive learner.** Every learner is a double deep Q-network [16] with seven primitive commands and experience replay. It keeps its network and replay memory across all six stages. By default it makes one gradient update per five decisions.

**Discovery learner.** This learner also builds a library of up to eight skills. A skill is a fixed sequence of two to five primitive commands, taken from rewarding stretches of earlier episodes or recombined from them. Once started, it runs without steering corrections. Each stage includes one search. Candidates are compared with the current primitive policy from the same starting states, and the best one must also pass a check on separate maps. Existing skills are screened on entry to each new environment.

**Learning target.** A command lasts one step and a skill lasts up to five. For an action that starts in state $s_t$ and lasts $k$ steps, the network with parameters $\theta$ is trained toward

$$y_t = \sum_{i=0}^{k-1} \gamma^i r_{t+i} + \gamma^k \, Q_{\bar\theta}\Bigl(s_{t+k}, \operatorname*{arg\,max}_{a \in \mathcal{A}(s_{t+k})} Q_\theta(s_{t+k}, a)\Bigr),$$

where $\bar\theta$ are the parameters of the target network, $\gamma = 0.98$ and $\mathcal{A}(s)$ contains the seven commands and the skills that may start in $s$. The second term is dropped if the attempt ended in success, an empty battery or too many contacts.

**Budget.** Every simulator step counts, including both sides of each candidate test. A stage has 1,800 steps in the original budget, so each learner gets 10,800 in total. Search and screening take about a third of that. Appendices A to D give the full specification.

## 4. Experimental design

We ran the four planned studies in Table 1 in sequence. Each had a written protocol before its main run, and each used new training seeds unless stated. Appendix M lists every departure from the protocols and says what the repository can and cannot show about their timing.

**Table 1.** The four planned studies.

| Study | Seeds | Question |
|---|---|---|
| Five arms | 80 | Which cost explains the loss? |
| Tuning | 30 | How many updates should each learner make? |
| Final comparison | 400 | Does discovery help once updates are matched and tuned? |
| MuJoCo comparison | Same 400 | Do the final results hold under other physics? |

The training seed is the unit of analysis. Arms that share a seed also share network initialization, training map streams and test maps. We report paired differences in percentage points, with percentile intervals from 20,000 bootstrap samples of whole seeds, following advice to show uncertainty across training runs [17]. Planned contrasts also carry intervals adjusted for the number of contrasts in their study. An effect is called clear when its adjusted interval excludes zero, and small when that interval lies within ±5 points.

Five further studies followed the MuJoCo results. The first three reuse the same policies. The first switched skills off and is exploratory. The second, a retest with a corrected physics reading, and the third, which tested robot speed, early stopping and other environments, each had a written protocol. The fourth trained new learners on 400 new seeds, also under a written protocol, and compares discovery with two skills given from the start. The fifth trained 3,600 more learners, also under a written protocol, to find what the search itself costs. All five are reported separately from the planned studies, and none changes an original result.

## 5. Results

### 5.1 Initial comparison

In our first matched comparison, 46 paired seeds each received 10,800 steps. Discovery reached 21.5% success on ten maps per seed and primitive learning reached 37.6%, a difference of −16.1 points (95% interval −23.9 to −8.3). The discovery arm made 1,416 gradient updates on average against 2,133. That design could not say whether search, lost updates or the skills themselves caused the deficit.

### 5.2 Separating search, updates and skill use

We trained five arms on 80 new seeds. The protocol fixed three primary contrasts before the run. Figure 2 shows the success of each arm.

Search alone reproduced the loss. A learner that paid for search but never ran a skill trailed primitive learning by 12.0 points (adjusted interval −18.5 to −5.3). Full discovery trailed by 12.5, which repeats the earlier result. Being able to run skills changed success by −0.5 points (95% interval −4.7 to +3.7).

Restoring the lost updates recovered most of that cost. Raising the update count to the primitive learner's schedule, while resampling only existing experience, gained 10.7 points (adjusted +4.6 to +16.8). Storing search steps as ordinary experience gained 11.0 (adjusted +5.1 to +16.7). The second change adds data and updates together, so it does not show a separate benefit from the data. Section 5.10 reports the reverse test, which removes updates from a primitive learner.

![Figure 2. Success on return to the warehouse in the five-arm study, in the training simulator. Each point is a mean over 80 training seeds with 50 maps each, and bars are 95% bootstrap intervals over seeds. The right-hand column gives the mean number of gradient updates per learner. The arms were trained on the same seeds, so their differences are more precise than the bars suggest.](figures/mechanism.png)

Neither repaired arm beat primitive learning. Their differences from it were −1.7 and −1.4 points, with intervals too wide to establish equality.

### 5.3 Tuning both learners

If updates matter this much, the primitive learner may have been undertrained too. We therefore compared one, two, four and eight updates per five steps, at the original budget and at three times that budget. Both learners followed the same update schedule. Discovery stored its search steps for learning. The 30 tuning seeds served only to choose settings.

Figure 3 shows the results. Both learners did best at the same rate: two updates per five steps at 10,800 steps, and one at 32,400. Eight updates harmed both. Each learner therefore ran at its own best tested rate. At the larger budget that was the lowest rate we tried, so a lower one might do better. Other settings were not tuned.

Discovery led by 4.7 and 3.6 points at the chosen settings, but neither lead was clear, and neither survived on the new seeds of the final study. Reporting the tuning runs as a result would have been misleading.

![Figure 3. Success on return to the warehouse by update rate, for 30 tuning seeds with 50 maps each. Bars are 95% bootstrap intervals over seeds. Both learners make the same number of updates at each setting. Points are shifted slightly sideways for legibility.](figures/tuning.png)

### 5.4 The final comparison

We trained three arms on 400 new seeds at the tuned settings. A third arm searched and stored its search steps in the same way but never ran a skill. Comparing it with discovery isolates the effect of using skills. All arms at a given budget made the same number of updates. Table 2 gives the success rates and Table 3 the planned contrasts.

**Table 2.** Success on return to the warehouse in the final comparison, in the training simulator (400 seeds, 50 maps each).

| Learner | 10,800 steps | 32,400 steps |
|---|---:|---:|
| Primitive only | 43.6% | 52.0% |
| Discovery | 42.3% | 52.0% |
| Discovery, skills never run | 39.9% | 50.7% |
| Hand-written controller | 58.5% | 58.5% |

**Table 3.** Planned contrasts of the final comparison in percentage points. Adjusted intervals account for the four contrasts.

| Planned contrast | Difference | 95% interval | Adjusted interval |
|---|---:|---:|---:|
| Discovery − primitive, 10,800 steps | −1.4 | −3.8 to +1.0 | −4.4 to +1.6 |
| Discovery − primitive, 32,400 steps | 0.0 | −1.7 to +1.8 | −2.2 to +2.2 |
| Running − never running skills, 10,800 | +2.4 | +0.6 to +4.2 | +0.1 to +4.7 |
| Running − never running skills, 32,400 | +1.3 | 0.0 to +2.7 | −0.4 to +3.1 |

With updates matched and tuned, the large deficit disappeared and no overall advantage took its place. All four adjusted intervals lie within ±5 points, so any effect in the training simulator is small.

**What the skills were.** Most accepted skills only repeated the forward command: 60% of 566 at the smaller budget and 70% of 455 at the larger one. The most common was forward five times. The search ranks candidates by mean reward, and reward pays for progress toward the goal, which favors driving straight ahead. The study therefore tests mostly a learned choice between single commands and repeated forward motion. It says little about richer skills. Appendix C lists the contents, and Section 5.9 asks whether the search was worth more than such repeats given for free.

Running skills helped slightly at the smaller budget, but this result is fragile. It only just met the adjusted threshold. A stricter correction, applied later across all studies, gives p = 0.05 over the eleven original planned contrasts and p = 0.23 once the 42 from the later studies are included (Appendix F). Search cost about as much as the skills returned: the learner that searched without running skills trailed primitive learning by 3.7 points there (unadjusted 95% interval −6.0 to −1.4).

### 5.5 Transfer to a second simulator

Skills chosen in one simulator may rely on its particular dynamics. We ran all 2,400 final policies in MuJoCo [18], where wheel joints, contact and friction determine motion. Each training seed received 50 new warehouse maps, used in both engines. The policies kept the mobility reading taken in the training simulator, a choice that Section 5.7 examines. We wrote this protocol before reading any result of the final comparison. Figure 4 compares the two simulators.

![Figure 4. The four planned contrasts in each simulator, for the same 400 seeds, frozen policies and 50 new maps per seed. Bars are unadjusted 95% bootstrap intervals over seeds. Below zero, the first-named learner did worse.](figures/transfer.png)

None of the four contrasts carried over. In MuJoCo, discovery trailed primitive learning by 6.7 points at the smaller budget (adjusted −10.1 to −3.3) and 5.9 at the larger one (−8.4 to −3.5). The small gain from running skills turned into a loss of 2.9 points at the larger budget (−4.8 to −1.0). At the smaller budget the loss was 1.9 points and not clear.

Every learner succeeded more often in MuJoCo than in the simulator it trained in, but discovery improved least. At 32,400 steps, primitive learning rose from 52.0% to 66.8% and discovery from 51.8% to 60.9%.

### 5.6 Exploratory test with skills switched off

The planned contrasts compare policies that were trained differently. After seeing them, we tested the same discovery policies, on the same maps, with their skills switched off (Table 4).

**Table 4.** Effect of running skills in the same discovery policies, in percentage points of success (exploratory).

| Skills on − off, same policies | Training simulator | MuJoCo |
|---|---:|---:|
| 10,800 steps | +2.2 | −2.5 |
| 32,400 steps | +1.4 | −2.9 |

All four 95% intervals exclude zero. The same sequences helped a little where they were discovered and hurt under different dynamics. This fits their design, since a fixed sequence cannot correct for motion that differs from what it was selected on. Section 5.8 tests this explanation. The pattern was the same for learners whose usable skills were only forward repeats (Appendix C).

Skills explain only part of the MuJoCo deficit. With skills off, these policies still trailed primitive learners there by 4.2 points (1.6 to 6.8) and 3.1 (1.1 to 5.0). In the training simulator the matching gaps were 3.5 (1.1 to 5.9) and 1.6 (−0.2 to 3.4). That remainder reflects the cost of training with search and skills, which Section 5.10 separates.

### 5.7 Later study: corrected mobility reading

In MuJoCo the robot gains speed about twice as fast, so the mobility reading used in Section 5.5 was wrong there. In the warehouse it averaged 1.56 in the training simulator and 3.37 in MuJoCo. We therefore asked whether the outdated reading had caused discovery's loss. A new protocol, committed before the run, fixed eight primary intervals and the conclusion that each outcome would support. All 2,400 policies were tested again on the same maps with the reading measured in MuJoCo. Figure 5 and Table 5 give the results.

![Figure 5. Differences in MuJoCo with the original and the corrected mobility reading, for the same 400 seeds, policies and maps. Bars are unadjusted 95% bootstrap intervals over seeds.](figures/retest.png)

**Table 5.** Differences in MuJoCo with the original and the corrected mobility reading, in percentage points. Adjusted intervals account for eight primary quantities.

| Difference in MuJoCo | Original | Corrected (adjusted interval) | Change (adjusted interval) |
|---|---:|---:|---:|
| Discovery − primitive, 10,800 steps | −6.7 | −7.0 (−10.7 to −3.1) | −0.3 (−2.1 to +1.6) |
| Discovery − primitive, 32,400 steps | −5.9 | −5.5 (−8.2 to −2.8) | +0.4 (−1.2 to +2.0) |
| Skills on − off, 10,800 steps | −2.5 | −1.8 (−3.3 to −0.2) | +0.7 (−0.6 to +2.1) |
| Skills on − off, 32,400 steps | −2.9 | −2.8 (−4.1 to −1.4) | +0.1 (−1.1 to +1.2) |

The outdated reading does not explain the loss. Discovery still clearly trailed primitive learning at both budgets, and running skills still clearly hurt. None of the four changes was clear, and each was small. The evidence is weakest for the skill effect at the smaller budget, where the interval for the change allows up to 2.1 points of a 2.5-point loss.

The policies did respond to the reading. Correcting it changed the outcome of 26% to 30% of attempts, yet success fell by 0.8 to 3.0 points in every group of learners. We did not test why. The network input is capped, and every MuJoCo reading exceeded the cap, so the corrected input could not show how much faster the robot was. Whether learners trained with an uncapped reading would transfer better is a separate question. Appendix G reports the secondary conditions.

### 5.8 Later study: robot speed, early stopping and other environments

A second protocol, committed before its run, fixed three more tests of the same policies. The first two ask why skills hurt in MuJoCo. The third asks whether discovery's deficit appears outside the warehouse. Warehouse tests reused the same maps, and nothing was retrained.

**Robot speed.** A sequence chosen on a robot that gains speed slowly may carry a faster robot too far. We gave the MuJoCo robot the training simulator's speed, and the training robot MuJoCo's speed (Table 6).

**Table 6.** Effect of running skills with the original and the changed robot speed, in percentage points. Adjusted intervals account for eight primary quantities.

| Skills on − off | Original | Changed speed (adjusted interval) | Change (adjusted interval) |
|---|---:|---:|---:|
| Slower MuJoCo robot, 10,800 steps | −2.5 | −1.1 (−2.7 to +0.5) | +1.4 (−0.1 to +2.9) |
| Slower MuJoCo robot, 32,400 steps | −2.9 | −1.4 (−2.7 to −0.1) | +1.5 (+0.2 to +2.8) |
| Faster training robot, 10,800 steps | +2.2 | +0.6 (−0.8 to +1.9) | −1.6 (−2.9 to −0.4) |
| Faster training robot, 32,400 steps | +1.4 | +0.9 (−0.3 to +2.2) | −0.4 (−1.7 to +0.8) |

All four changes went in the predicted direction, but only two were clear, one in each simulator and at different budgets. Under the planned rules, speed contributes to the loss and is not its main cause. The effect of skills differed between simulators by 4.7 points at the smaller budget and 4.3 at the larger one. By point estimates, changing the speed accounted for between 10% and 35% of that difference. These shares are uncertain, with unadjusted 95% intervals that together span −12% to 54%. The evidence is moderate: the reading rests on the slower MuJoCo robot at 32,400 steps, whose change has p = 0.08 after correction over all 53 planned contrasts.

**Skills that can stop.** A skill now ended when the range reading straight ahead fell below the distance at which the hand-written controller starts to avoid obstacles. In MuJoCo this gained 1.3 points at 10,800 steps (adjusted +0.8 to +1.9) and 1.1 at 32,400 (+0.6 to +1.6). By the planned rules it repaired the loss at the smaller budget and part of it at the larger one. It did not make skills useful. As Figure 6 shows, stoppable skills still trailed the same policies without skills by 1.1 points (adjusted −2.5 to +0.2) and 1.8 (−3.0 to −0.6).

![Figure 6. Effect of running skills in the speed and stopping tests. Each condition compares the same discovery policies with skills on and off, over 400 seeds. Bars are unadjusted 95% bootstrap intervals over seeds. The last condition is a secondary comparison.](figures/diagnosis.png)

A secondary rule ended every skill after a single command. It gained 2.4 points in MuJoCo at 10,800 steps (95% interval 1.6 to 3.2) and 2.2 at 32,400 (1.5 to 3.0). The remaining difference from running no skills was −0.1 (−1.1 to +0.9) and −0.6 (−1.4 to +0.2). In the warehouse, most of the loss from running skills therefore came from the commands after the first, which the robot follows without choosing again. A skill cut to one command is close to an ordinary command, so a small remaining difference is what this explanation predicts. The result does not explain the larger gap to primitive learning, which stayed at 4.3 and 3.7 points under this rule. Choosing again after every command helped more than choosing again only near obstacles. This was a secondary comparison with unadjusted intervals, so the explanation still needs a planned test.

**Other environments.** Each policy also ran on 20 new maps in each of the other five training environments. Averaged over the five, discovery trailed primitive learning in MuJoCo by 2.8 points at both budgets (adjusted −5.2 to −0.4 and −4.5 to −1.2). In the training simulator the differences were +0.5 and −1.8 points, small and not clear. The MuJoCo deficit is therefore not specific to the warehouse, although it is smaller elsewhere. Running skills explains little of it there: the average skill effect in MuJoCo was −0.1 and −1.3 points. It also varies. In MuJoCo, discovery trailed by 4.7 to 7.7 points in the hospital and the disaster area. On ice and in low gravity the differences ranged from −1.2 to +1.0, and every interval included zero. In the disaster area discovery also trailed in the training simulator, by 4.1 and 4.8 points, so not every deficit is specific to MuJoCo. Appendix H gives every environment.

### 5.9 Later study: two given skills without search

If discovery mostly finds repeated forward motion, a learner could be given such repeats at no cost. We trained three learners on 400 new seeds: primitive learning, discovery, and a learner that held forward three times and forward five times from its first step and never searched. Settings were those of the final comparison, and all learners at a given budget made the same number of updates. Every policy was tested on 50 new warehouse maps per seed in both simulators. The protocol was published before the run and fixed three questions, with adjusted intervals for the four contrasts of each. Table 7 gives the success rates and Figure 7 the contrasts.

**Table 7.** Success on return to the warehouse for learners trained on 400 new seeds.

| Learner | Training simulator, 10,800 | Training simulator, 32,400 | MuJoCo, 10,800 | MuJoCo, 32,400 |
|---|---:|---:|---:|---:|
| Primitive only | 44.8% | 52.1% | 54.3% | 67.1% |
| Discovery | 42.9% | 50.5% | 47.6% | 60.1% |
| Given repeats | 53.0% | 56.1% | 55.9% | 61.8% |

![Figure 7. Planned contrasts of the study on new learners, for 400 new training seeds and 50 maps per seed. Bars are unadjusted 95% bootstrap intervals over seeds. Below zero, the first-named learner did worse.](figures/repeat.png)

**The search was not worth its cost.** The given skills beat discovery by 10.1 points (adjusted +7.5 to +12.8) and 5.6 (+3.2 to +8.1) in the training simulator, and by 8.3 (+5.5 to +11.2) in MuJoCo at the smaller budget. At the larger budget in MuJoCo the difference was +1.7 (−1.1 to +4.5), at most small. The given skills differ from the discovered ones in their content, in being allowed to start in any state and in needing no search. The study compares the two procedures as wholes and does not say which of these mattered most.

**The gain over primitive learning did not carry over.** The given skills beat primitive learning there by 8.2 points (adjusted +5.5 to +10.9) and 4.0 (+1.7 to +6.4), the only clear advantage of a skill learner over primitive learning in our planned contrasts. In MuJoCo the advantage was +1.6 at the smaller budget and not clear. At the larger budget it became a loss of 5.4 points (−7.8 to −3.0). At that budget, an evaluation in the training simulator alone would have recommended a learner that did worse under other physics.

**The earlier results repeated.** Discovery trailed primitive learning in MuJoCo by 6.8 points (adjusted −10.0 to −3.5) and 7.0 (−9.7 to −4.3), against 6.7 and 5.9 before. In the training simulator the differences were −1.9 and −1.6, again small. Discovery again found mostly forward repeats: 58% of 539 skills and 74% of 486.

Tests with skills switched off also gave a similar picture. Running discovered skills cost 3.9 and 2.6 points in MuJoCo. Running the given skills added 3.7 points there at the smaller budget and cost 2.4 at the larger one. Without skills, the same policies still trailed primitive learners there by 2.9 and 4.5 points, which is 43% and 63% of the deficit, compared with 63% and 52% in the first set of learners. Learners with given skills never searched, but with their skills switched off they too trailed primitive learners in MuJoCo, by 2.1 points (95% interval −4.7 to +0.5) and 2.9 (−5.0 to −1.0). Search may therefore not be the only source of the remaining deficit. This last comparison is exploratory (Appendix I). Section 5.10 examines the source of the deficit for discovery.

### 5.10 Later study: the cost of searching

Two questions remained. Why did discovery trail primitive learning in MuJoCo even with its skills switched off? And would a primitive learner lose as much if it only gave up updates? Our last study addressed both, with a protocol published before the run. Saved results had already hinted at the first answer: in the final study, the learner that searched but never ran a skill showed about the same gap in MuJoCo. We tested this on 400 seeds for which that learner had not been trained. Table 8 gives the planned contrasts.

**Table 8.** Planned contrasts on the cost of searching, in percentage points. The first four use the tuned settings, with tests in MuJoCo using single commands only and results averaged over both budgets. The last two use the setting of the five-arm study, with tests in the training simulator. Adjusted intervals account for four and two contrasts.

| Planned contrast | Seeds | Difference | 95% interval | Adjusted interval |
|---|---:|---:|---:|---:|
| Search, steps stored − primitive | 400 | −4.8 | −6.4 to −3.1 | −6.9 to −2.7 |
| Discovery, skills off − search, steps stored | 400 | +1.1 | −0.1 to +2.3 | −0.5 to +2.6 |
| Search, steps discarded − primitive | 800 | −5.4 | −6.5 to −4.2 | −6.8 to −3.9 |
| Search, steps stored − steps discarded | 800 | +1.0 | −0.1 to +2.2 | −0.5 to +2.5 |
| Fewer updates − primitive | 400 | −11.3 | −13.4 to −9.1 | −13.7 to −8.8 |
| Search, steps discarded − fewer updates | 400 | −0.6 | −2.8 to +1.7 | −3.1 to +2.0 |

**Where the remaining gap comes from.** All learners at a given budget made the same number of updates. Searching without ever running a skill left a clear gap of 4.8 points. Training with skills added no clear loss to it. Our planned rule would have attributed the gap to searching only if the adjusted interval of this second contrast had stayed within ±2.5 points. It ended at +2.6, so the formal reading is *unresolved*. The interval crossed the limit on the side of a benefit, however, and allows a further loss of only about half a point. The evidence points to the search and not to training with skills.

Most of this gap is not specific to MuJoCo. Over all 800 seeds, the learner that searched trailed by 4.3 points in MuJoCo and by 3.0 in the training simulator. The difference between the two was 1.3 points (unadjusted 95% interval 0.5 to 2.1).

**What the search costs.** A search takes steps away from practice and, when its steps are stored, also changes the contents of the replay memory. To separate these, one learner searched but threw its search steps away. It trailed primitive learning by 5.4 points, so lost practice alone leaves a clear gap. Storing the steps changed success by +1.0 point, which again just missed the ±2.5 limit and leaves the formal reading unresolved. This average hides a difference between the budgets, shown by the planned secondary comparisons. At 10,800 steps the lost practice cost 8.5 points and the stored steps returned 3.7 (unadjusted 95% interval 1.8 to 5.6). At 32,400 steps the lost practice cost 2.3 points and the stored steps cost another 1.7 (0.2 to 3.1). Appendix J gives both budgets and simulators.

**The reverse test.** For the second question we returned to the setting of the five-arm study with 400 new seeds. One primitive learner kept all its practice but made only as many updates as its paired learner that searched and discarded the steps, 1,444 on average instead of 2,133. Its success fell from 39.6% to 28.3%. The learner that searched reached 27.7%. Lost updates alone therefore reproduced 95% of the loss from searching (unadjusted 95% interval 78% to 116%). With updates equal, the lost practice added no clear cost.

The two parts give different answers about lost practice, and the update rate may explain why. In the five-arm setting updates were scarce, and practicing on about a third fewer steps made little difference. At the tuned rate for the same budget, where learners made twice as many updates per step, lost practice cost 7.4 points in the training simulator. This comparison across settings was not planned.

### 5.11 Comparison with a hand-written controller

The hand-written controller turns toward the goal and steers away from close obstacles. It has no memory and learns nothing. On the final study's maps it reached 58.5%, ahead of the best learner by 6.5 points (95% interval 5.2 to 7.8). In MuJoCo it reached 73.3% against 66.8% for the best learner. On the new seeds of Section 5.9 it again led every learner, including those with given skills: 58.4% against 56.1% in the training simulator and 72.8% against 67.1% in MuJoCo.

The study in Section 5.8 shows where this ordering holds. The controller also led every learner in the forest, on ice and in low gravity. In the disaster area it reached only 11.4% in the training simulator and 27.0% in MuJoCo, against 26.5% and 42.9% for primitive learners at 32,400 steps. In the hospital it led in the training simulator, but in MuJoCo it reached 52.5% against 55.6% for those learners. Our results compare ways of spending a training budget. They do not show that these learners are good controllers for this task.

## 6. Discussion

Equal steps did not mean equal learning. When updates are tied to decisions, a method that spends steps on search also gives up updates. The effect holds in both directions: returning the updates to discovery recovered most of its loss, and taking them from a primitive learner reproduced almost all of it. Studies of skill discovery should report update counts, keep search experience where possible and tune the update rate for every arm.

They should also compare the search with skills that cost nothing to find. Discovery drew level with primitive learning in the training simulator, which might suggest that skills have little to offer in this task. Two repeats of the forward command showed otherwise: they gave a clear gain there without any search. Earlier work found that simple repeats can be strong on their own [11, 13], and our result supports using them as a baseline.

Matching and tuning the updates removed the warehouse deficit in the training simulator but revealed no net benefit. Matching simulator steps and matching updates answer different questions, since search has a real cost in steps. Skills that are cheap to run still have to repay the cost of finding them, and here they did not. The final learners held few skills, 1.4 on average at the smaller budget and 1.1 at the larger one, so these results describe a small library made mostly of repeated forward motion.

Validation in the training simulator was not enough. Every skill had passed checks against the primitive policy on separate maps, yet running those skills hurt under different physics. The given skills told the same story, with a clear gain in one simulator and a clear loss in the other at the larger budget. The later tests narrow down the reason. An outdated physics reading did not explain the loss. The robot's speed explains part of it. Most of the loss from running skills disappeared when the robot chose again after every command, so the main cost of running them appears to be commitment to a sequence chosen under other dynamics.

Removing that cost does not make these skills worthwhile. No stopping rule gave a gain over running no skills in MuJoCo, and with every rule discovery still trailed primitive learning there. About half of the MuJoCo deficit remained with skills switched off, between 43% and 63% across budgets and both sets of learners. It must come from how these policies were trained, and Section 5.10 points to the search. A learner that searched without ever running a skill showed a similar gap, and training with skills added no clear loss, although the planned rule left this reading unresolved. Most of the gap was already present in the training simulator. It is therefore largely a cost of lost practice and only partly a failure of transfer.

One exploratory result does not fit this account. Learners given two repeats never searched, yet they also trailed primitive learners in MuJoCo when their skills were switched off (Section 5.9). They spent 39% to 48% of their test steps inside skills, against 18% to 23% for discovery, so they may have learned less about single commands. We did not test this. Screening skills under varied dynamics, and learning when to stop, are next steps that we have not tested.

## 7. Limitations

These are simulation results from one learning algorithm, one style of skill and one order of environments. The main outcome is one return task. The later test in five other environments used environments seen in training, so it does not measure success in unfamiliar ones. The skills are short, open loop and mostly repeats of one command, so the findings may not extend to richer skills or to skills with feedback. Each decision to accept a skill rested on at most four short comparisons, so some accepted skills may have passed by luck. Tuning covered the update rate and training budget but not the learning rate, network size or search limits.

The learners had little training. Primitive learning was still improving between the two budgets, from 43.6% to 52.0%, and stayed below the hand-written controller in the warehouse. The return task also mixes learning the warehouse with remembering it after five other environments. Learners trained to convergence, or in one environment, could give a different answer.

Both engines share map generation, range sensing and the goal bearing, so agreement between them would say nothing about sensing errors. No physical robot was tested.

The skills-off test, the retest and the study in Section 5.8 were designed after the MuJoCo results were known. They reuse the same policies and, in the warehouse, the same maps. They help explain those results but do not replicate them. The study in Section 5.9 was also designed after those results. It does replicate the main comparison, because it trained new learners on new seeds and maps, but with the same code, task and simulators. It covers one hand-picked pair of skills and only the warehouse. The study in Section 5.10 was prompted by saved results and reused earlier primitive and discovery policies. Its two contrasts on the source of the gap avoid the seeds that prompted it, but the two on stored steps include them. Its planned averages combine two budgets that turned out to differ.

The tests on finished policies changed how those policies were run and retrained nothing, so learners trained with stoppable skills could behave differently. The speed test matched forward motion only. Contact, turning and friction still differed between the engines.

## 8. Conclusion

One skill discovery method lost to ordinary reinforcement learning in our first comparison mainly because its search displaced learning updates. Taking the same updates from a primitive learner reproduced almost the whole loss. With updates matched and tuned, the loss disappeared in the training simulator, but discovery brought no overall advantage there and trailed in a second simulator. Two skills that only repeat the forward command, given without any search, did better than discovery in most settings. They also showed that a clear gain in the training simulator can become a clear loss under other physics. We draw three recommendations for similar studies: report and match learning updates, include trivial skills as a baseline, and evaluate policies in more than one simulator. What remains of discovery's deficit without its skills appears to come from the search, which takes the place of practice.

## Data and code availability

Code, protocols, trained policies and per-seed results are at [github.com/RezusDarsus/Telos](https://github.com/RezusDarsus/Telos). Appendix K explains how to verify the tables and repeat each study.

The protocols are [`MATCHED.md`](../MATCHED.md) for the matched study, [`MECHANISM.md`](../MECHANISM.md) for the five arms, [`TUNING.md`](../TUNING.md), [`FINAL.md`](../FINAL.md), [`CROSSCHECK.md`](../CROSSCHECK.md) for MuJoCo, [`RETEST.md`](../RETEST.md), [`DIAGNOSIS.md`](../DIAGNOSIS.md) for speed, stopping and other environments, [`REPEAT.md`](../REPEAT.md) for the given repeats, and [`GAP.md`](../GAP.md) for the cost of searching. The folder `results` holds a full report for each study: [`mechanism`](../results/mechanism/REPORT.md), [`tuning`](../results/tuning/REPORT.md), [`final`](../results/final/REPORT.md), [`crosscheck`](../results/crosscheck/REPORT.md), [`masked-transfer`](../results/masked-transfer/REPORT.md) for the test with skills switched off, [`retest`](../results/retest/REPORT.md), [`diagnosis`](../results/diagnosis/REPORT.md), [`repeat`](../results/repeat/REPORT.md) and [`gap`](../results/gap/REPORT.md).

## References

[1] R. S. Sutton, D. Precup, and S. Singh. [Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning](https://doi.org/10.1016/S0004-3702%2899%2900052-1). *Artificial Intelligence*, 112(1–2):181–211, 1999.

[2] I. P. Durugkar, C. Rosenbaum, S. Dernbach, and S. Mahadevan. [Deep reinforcement learning with macro-actions](https://arxiv.org/abs/1606.04615). *arXiv preprint arXiv:1606.04615*, 2016.

[3] N. K. Jong, T. Hester, and P. Stone. [The utility of temporal abstraction in reinforcement learning](https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/AAMAS08-jong.pdf). In *Seventh International Conference on Autonomous Agents and Multiagent Systems (AAMAS)*, 2008.

[4] K. Kielak. [Importance of using appropriate baselines for evaluation of data-efficiency in deep reinforcement learning for Atari](https://arxiv.org/abs/2003.10181). *arXiv preprint arXiv:2003.10181*, 2020.

[5] W. Fedus, P. Ramachandran, R. Agarwal, Y. Bengio, H. Larochelle, M. Rowland, and W. Dabney. [Revisiting fundamentals of experience replay](https://proceedings.mlr.press/v119/fedus20a.html). In *International Conference on Machine Learning (ICML)*, pages 3061–3071, 2020.

[6] O. Nachum, H. Tang, X. Lu, S. Gu, H. Lee, and S. Levine. [Why does hierarchy (sometimes) work so well in reinforcement learning?](https://arxiv.org/abs/1909.10618) *arXiv preprint arXiv:1909.10618*, 2019.

[7] B. Liu and Y. Jing. [When do options help? Policy necrosis and redundant coverage in option-critic](https://arxiv.org/abs/2609.05508). *arXiv preprint arXiv:2609.05508*, 2026.

[8] E. Nikishin, M. Schwarzer, P. D'Oro, P.-L. Bacon, and A. Courville. [The primacy bias in deep reinforcement learning](https://arxiv.org/abs/2205.07802). In *International Conference on Machine Learning (ICML)*, 2022.

[9] P. Christodoulou, R. T. Lange, A. Shafti, and A. A. Faisal. [Reinforcement learning with structured hierarchical grammar representations of actions](https://arxiv.org/abs/1910.02876). *arXiv preprint arXiv:1910.02876*, 2019.

[10] R. S. Sutton, S. Singh, D. Precup, and B. Ravindran. [Improved switching among temporally abstract actions](https://proceedings.neurips.cc/paper/1998/hash/9597353e41e6957b5e7aa79214fcb256-Abstract.html). In *Advances in Neural Information Processing Systems 11*, 1998.

[11] S. Sharma, A. Srinivas, and B. Ravindran. [Learning to repeat: Fine grained action repetition for deep reinforcement learning](https://arxiv.org/abs/1702.06054). *arXiv preprint arXiv:1702.06054*, 2017.

[12] A. Biedenkapp, R. Rajan, F. Hutter, and M. Lindauer. [TempoRL: Learning when to act](https://proceedings.mlr.press/v139/biedenkapp21a.html). In *International Conference on Machine Learning (ICML)*, pages 914–924, 2021.

[13] W. Dabney, G. Ostrovski, and A. Barreto. [Temporally-extended ε-greedy exploration](https://arxiv.org/abs/2006.01782). *arXiv preprint arXiv:2006.01782*, 2020.

[14] X. B. Peng, M. Andrychowicz, W. Zaremba, and P. Abbeel. [Sim-to-real transfer of robotic control with dynamics randomization](https://arxiv.org/abs/1710.06537). *arXiv preprint arXiv:1710.06537*, 2017.

[15] M. Wołczyk, M. Zając, R. Pascanu, Ł. Kuciński, and P. Miłoś. [Continual World: A robotic benchmark for continual reinforcement learning](https://papers.nips.cc/paper/2021/hash/ef8446f35513a8d6aa2308357a268a7e-Abstract.html). In *Advances in Neural Information Processing Systems 34*, 2021.

[16] H. van Hasselt, A. Guez, and D. Silver. [Deep reinforcement learning with double Q-learning](https://doi.org/10.1609/aaai.v30i1.10295). In *Proceedings of the AAAI Conference on Artificial Intelligence*, 30(1), 2016.

[17] R. Agarwal, M. Schwarzer, P. S. Castro, A. Courville, and M. G. Bellemare. [Deep reinforcement learning at the edge of the statistical precipice](https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html). In *Advances in Neural Information Processing Systems 34*, 2021.

[18] E. Todorov, T. Erez, and Y. Tassa. [MuJoCo: A physics engine for model-based control](https://doi.org/10.1109/IROS.2012.6386109). In *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, pages 5026–5033, 2012.
