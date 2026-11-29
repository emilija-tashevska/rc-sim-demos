| Room | Seats | Accepted / views | Prior median mm | Refined median / p95 / max mm | ≤0.5 mm / all views | Hex yaw median / p95 ° | CPU p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| industrial_bay | bore | 6 / 6 | 3.146 | 0.065 / 0.171 / 0.189 | 6 / 6 | — / — | 157.064 |
| industrial_bay | hex | 4 / 6 | 4.407 | 0.148 / 0.269 / 0.282 | 4 / 6 | 0.235 / 0.437 | 151.162 |
| industrial_bay | all | 10 / 12 | 4.202 | 0.094 / 0.243 / 0.282 | 10 / 12 | 0.235 / 0.437 | 160.150 |
| office | bore | 6 / 6 | 9.250 | 0.077 / 0.340 / 0.395 | 6 / 6 | — / — | 184.354 |
| office | hex | 6 / 6 | 9.617 | 0.143 / 0.336 / 0.351 | 6 / 6 | 0.238 / 0.573 | 67.911 |
| office | all | 12 / 12 | 9.528 | 0.108 / 0.371 / 0.395 | 12 / 12 | 0.238 / 0.573 | 172.765 |
| real_cell | bore | 6 / 6 | 4.412 | 0.064 / 0.148 / 0.168 | 6 / 6 | — / — | 127.911 |
| real_cell | hex | 5 / 6 | 4.418 | 0.204 / 0.263 / 0.268 | 5 / 6 | 0.140 / 0.449 | 127.357 |
| real_cell | all | 11 / 12 | 4.412 | 0.090 / 0.255 / 0.268 | 11 / 12 | 0.140 / 0.449 | 138.657 |
| workshop | bore | 6 / 6 | 4.014 | 0.070 / 0.139 / 0.149 | 6 / 6 | — / — | 164.093 |
| workshop | hex | 5 / 6 | 5.829 | 0.103 / 0.192 / 0.202 | 5 / 6 | 0.394 / 0.532 | 203.207 |
| workshop | all | 11 / 12 | 5.557 | 0.085 / 0.177 / 0.202 | 11 / 12 | 0.394 / 0.532 | 212.872 |
| all | bore | 24 / 24 | 4.014 | 0.065 / 0.187 / 0.395 | 24 / 24 | — / — | 181.245 |
| all | hex | 20 / 24 | 5.549 | 0.136 / 0.294 / 0.351 | 20 / 24 | 0.293 / 0.556 | 152.550 |
| all | all | 44 / 48 | 4.941 | 0.090 / 0.289 / 0.395 | 44 / 48 | 0.293 / 0.556 | 178.288 |

Errors are against simulator seat centres, in the robot base frame. None counts as rejected, not as an accurate result. Yaw is a flat normal modulo 60°. Fixture translation is sampled uniformly within ±50 mm per axis and yaw within ±25° of nominal. Each image uses a noisy fixture prior (3 mm axis-wise Gaussian translation, 1.5° yaw). Camera heights are 150/200/250 mm above the top face, optical axis vertical, target near (320,100). Images are 640×360, JPEG quality 90. Openings are empty; the real arm and its shadows remain. Lighting uses the public profile. This is a localization test, not an insertion trial.
