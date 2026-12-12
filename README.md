# T20 Squad Lab

[Try the live squad simulator](https://4p3ts9yqcpkqxpfpy8xwhk.streamlit.app/)

What changes if Virat Kohli takes David Warner’s 26 balls in the same synthetic XI? Using the included 2023 profiles, the model moves from **66.4% to 68.7% estimated season win rate**, or about **0.32 additional wins over 14 games**. The side faces fewer dots and lasts longer between wickets, even though boundaries come less frequently.

## Try the swap

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Keep the initial XI, select **DA Warner** under *Player out*, then **V Kohli** under *Player in*. Open the allocation panels to build another side. Six batting specialists share 120 balls and five bowlers deliver four overs each. These roles simplify the demo. A replacement inherits the outgoing player’s workload.

## Using it for squad construction

A recruitment analyst can compare two candidates for the same top-order vacancy, then repeat with fewer balls allocated to that slot. The feature table shows what the side trades away as well as what it gains. A bowling change holds the batting profile fixed. This is a way to shortlist role fits for scouting. A small predicted difference carries considerable uncertainty, and the historical evaluation measures team-season error rather than the accuracy of individual swaps.

## From deliveries to a synthetic XI

1. Aggregate deliveries by team and season. Compute balls per boundary, balls per wicket and dot-ball share separately for batting and bowling.
2. Join those six rates to the fraction of games won. The historical pipeline removes no-results and requires at least five games. Its join starts from observed winners, which can exclude winless team-seasons.
3. At inference time, replace the observed team with allocated player workloads. A player facing 20 balls at five balls per boundary contributes four expected boundaries. Divide total balls by the sum of expected boundaries. Apply the same harmonic aggregation to wickets and use a workload-weighted arithmetic mean for dots. Round the six features to two decimals as in the Excel calculator.
4. Average predictions across the 100 trees in the saved tuned forest. The portable model stores split features, thresholds, child links and leaf predictions. It runs directly from the repository.

## Model evaluation

The [original research notebook](original_pipeline.ipynb) covers feature construction, correlation analysis, tuning, residual diagnostics in the OLS summary, regularization and exploratory season/tier weighting. The following are recorded results from the historical run. The released player sample supports inference. Retraining needs the private delivery and match-result inputs.

| Experiment | Held-out MAE (win-rate points) | Held-out RMSE (points) | What was tested |
|---|---:|---:|---|
| Shallow random forest | 9.70 | 12.03 | 10 trees, depth 4 |
| Tuned random forest | 8.87 | 10.89 | 100 parameter combinations, four-fold randomized search |
| Linear regression | 8.95 | 10.97 | Robust scaling and five-fold intercept selection |

The tuned forest achieved held-out R² of 0.596. Its gain over linear regression was just 0.08 percentage points of MAE. RidgeCV reached R² of 0.590. The notebook section labeled Lasso actually fits RidgeCV and predicts with the ridge model, so it supplies no independent Lasso result. The full-sample OLS fit used 1,035 team-seasons and explained 62.4% of in-sample variation.

The shuffled split stratifies by season. Features and outcomes describe the same season, so the evaluation measures historical fit for unseen team-season rows. A preseason recruitment backtest would need player profiles frozen before roster selection and entire later seasons held out. Venue, opposition, batting position, salary and overseas-player limits are outside this model.

## Data included

The [sample](players.csv) contains 22 real player-role profiles from the original 2023 Tier 1 batting and bowling exports. The demo uses those season-specific rates directly. The source workbook, match records, delivery files and full feature tables stay outside this repository.
