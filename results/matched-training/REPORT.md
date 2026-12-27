# Warehouse return under equal interaction budgets

Across 46 fresh training pairs, option discovery minus primitive-only training was **-16.1 percentage points** in warehouse success (95% paired bootstrap interval -23.9 to -8.3).

| Policy | Goals / attempts | Success | Contacts per attempt | Option calls per attempt |
|---|---:|---:|---:|---:|
| Option discovery | 99/460 | 21.5% | 8.27 | 2.43 |
| Same weights, options disabled | 89/460 | 19.3% | 8.09 | 0.00 |
| Primitive-only training | 173/460 | 37.6% | 7.33 | 0.00 |

With the same trained weights, enabling options changed success by +2.2 points (-1.5 to +6.1). This secondary comparison isolates access at deployment. The primary comparison includes the cost of learning those options.

## Budget audit

Each policy received 10,800 training interactions. The discovery arm spent 3,352.0 on average on transfer checks and discovery, including candidate and baseline branches. It admitted 37 programs across 276 rounds. 25 of 46 learners used options in warehouse testing. 0 stages exhausted a search allowance.

Mean optimizer updates were 1,415.9 with discovery and 2,133.0 with primitive training. Mean training times were 10.03 and 11.87 seconds respectively, including initialization under concurrent CPU load. Map counts and gradient updates can differ. These results concern the specified budget and cannot identify the cause of a difference in training outcomes.

Ten frozen test maps were paired within each seed. Intervals resample 46 seed pairs 20,000 times with replacement. The analysis reconciles the seed table against every stage log, test seed and checkpoint identity. Development seeds 98 and 99 are excluded.

[Protocol](../../MATCHED.md) · [Manifest](manifest.json) · [Seed table](seeds.csv) · [Example pair with rejected warehouse proposal](100.json)
