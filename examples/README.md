# Examples

<!-- techlint: ste flavored -->

`first_forecast.py` is the place to start. It takes one chaotic system, looks at 400 moments of its noisy signal, and prints two tables. The first table gives the four conditions of each group of moments. The second table says how the two forecasts did. The page [docs/method.md](../docs/method.md) explains each term.

```bash
python examples/first_forecast.py                 # Lorenz-63, less than a minute on 4 CPU cores
python examples/first_forecast.py --system chua   # or rossler
```

This is the output for Lorenz-63. It comes from a development seed, which is a random seed for exploration. The numbers show how the method works, and they are not results of the study.

```text
lorenz63, development seed DEV-0, 400 moments, noise 1%. An example, not a result of the study.

The four conditions (median in each group, low is good)
                               recurrence    observability      instability      noise sens.
calm and familiar                    0.05             1.59             0.25             0.78
calm but unfamiliar                  0.09             1.83             0.20             0.41
sensitive but clear                  0.06             1.17             1.17             1.15
sensitive and unclear                0.06             2.12             1.36             0.90

The two forecasts (median in each group)
                              match lasts   equations last      match error  equations error        mix error      best weight
calm and familiar                    1.90             2.77             0.03             0.01             0.01             0.11
calm but unfamiliar                  1.77             3.22             0.05             0.01             0.01             0.02
sensitive but clear                  1.20             2.31             0.12             0.05             0.04             0.04
sensitive and unclear                1.20             2.61             0.06             0.02             0.01             0.02

Times are in Lyapunov times: in 1 Lyapunov time, a small error grows by a factor of about 2.7 on average.
Errors are 1 Lyapunov time ahead, as fractions of the typical spread of the signal.
The best weight is the share of the past match in the best mix. It needs the true errors, so it is known only afterward.
```

How to read it:

- **Sensitive moments fail sooner.** Compare the "last" columns of the calm groups with those of the sensitive groups.
- **The equations last longer than the match** in every group. Here they are exact, which is rare in practice.
- **The mix has the smallest error**, but only by a little. The best weight on the past match is close to 0.
- **The groups are not perfect.** The "sensitive but clear" group has the larger errors of the two sensitive groups in this run. One run with 400 moments cannot show if that is typical.

The last decimals can differ on another computer.

## Glossary of terms

The [method page](../docs/method.md#glossary-of-terms) defines the other terms.

| Term | Definition | First use |
|---|---|---|
| match | The past moment that looks most like the present one. | [Examples](#examples) |
| mix | The weighted mean of the two forecasts, with the best weight for each moment. | [Examples](#examples) |
| moment | One start point of a forecast. | [Examples](#examples) |
