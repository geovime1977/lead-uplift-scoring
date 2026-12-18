# Lead uplift scoring on a real randomized experiment

Who should be contacted, with which campaign, when capacity is limited? Several score layers, each answering one business question, evaluated on a real randomized experiment (Hillstrom MineThatData e-mail test, 2008: 64,000 past customers, two campaigns and a no-contact control).

This is a portfolio project. The customers stand in for leads, nothing here ran in production, and margin, contact cost and capacity are **assumptions** (40% margin, 0.10 per contact, 25% capacity per campaign, 40% in total).

## Score layers

| Layer | Business question | How |
|---|---|---|
| Propensity | Who will visit anyway? | Gradient boosting trained on the control arm |
| Uplift | Whose behavior does the contact change? | S, T, X and DR learners, out-of-fold |
| Value | What is that change worth? | Direct spend uplift, or visit uplift times spend per incremental visit |
| Priority | Whom do we contact, with what? | MILP under campaign and total capacity |

## Findings

1. **The experiment is sound.** SRM p = 0.90, largest standardized mean difference 0.014.
2. **Both campaigns work on average.** Visits: Mens +7.66 pp (95% CI 7.00 to 8.32), Womens +4.52 pp (3.89 to 5.16), base 10.6%. Spend per customer: +0.77 (0.49 to 1.05) and +0.42 (0.17 to 0.68). All six tests significant after Holm.
3. **Propensity is not uplift, for Womens.** Propensity ranking is no better than random (Qini −0.0003, CI −0.0020 to 0.0014). The DR learner reaches 0.0072 (0.0054 to 0.0088). Observed effect by predicted quintile: 6.8, 7.1, 6.1, 1.3, 1.3 pp.
4. **For Mens the opposite holds.** No uplift learner has a Qini interval that excludes zero, while plain propensity does (0.0032, CI 0.0011 to 0.0050). The effect is broadly uniform, so an uplift model adds nothing here.
5. **The economic gain of targeting is not proven.** Under capacity, the MILP earns 113 per 1,000 leads against 104 for random selection: difference +9 (CI −81 to +100). The MILP fed with direct spend uplift does worse (71). Conversion is under 1%, so spend is too noisy for 64,000 customers.
6. **What would prove it.** Detecting a gain of that size on margin needs about 6.6 million leads per arm. A 1 pp visit lift needs 15,510 per arm, so the next test should use visits as primary metric and margin as guardrail.
7. **Causal inference without randomization.** In a deliberately targeted subsample, the naive effect is 7.4 pp against the 4.5 pp experimental benchmark. Cross-fitted AIPW recovers 4.9 (SE 0.50). With the confounders hidden it gives 7.1, and nothing in the data warns you.

## Limits

- Bootstrap intervals resample customers but do not refit the models, so they understate training variance.
- Seven rankings were compared per campaign without multiplicity correction; the Womens result is robust across all five learners, the choice of best learner is not.
- 6,562 rows are exact duplicates. Without a customer id they cannot be told apart from distinct customers with equal coarse attributes, so they were kept.
- "Random" in the policy table still matches the campaign to the category bought before.

## Run

```bash
uv venv && uv pip install -r requirements.txt
curl -L -o data/hillstrom.csv http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv
.venv/bin/python -m pytest -q
PYTHONPATH=src .venv/bin/python -m leaduplift.executar
```

Output: `resultados/metricas.json`. The data file is not redistributed.

## Usage

```bash
uv venv && uv pip install -r requirements.txt
curl -L -o data/hillstrom.csv http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv
.venv/bin/python -m pytest -q
PYTHONPATH=src .venv/bin/python -m leaduplift.executar
```

The run writes `resultados/metricas.json` with the experiment checks, average effects, Qini per learner and the capacity-constrained policy comparison reported in Findings above.
