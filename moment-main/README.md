# MOMENT Small Main and Small V2 EMA Main experiments

This directory contains the native `momentfm` source and the two completed experiment implementations. The native source comes from the user's local MOMENT Main project; its MIT license is retained in LICENSE.

## Experiment entries

| Experiment | Training | Selected downstream evaluation | Five-seed evaluation |
| --- | --- | --- | --- |
| MOMENT Small Main | experiments/moment_small/run.sh | experiments/moment_small/evaluation/run.sh | experiments/moment_small/evaluation_repeats/run.sh |
| Small V2 EMA Main | experiments/small_v2_ema_main/run.sh | same complete suite in evaluation-seeds | experiments/small_v2_ema_main/evaluation-seeds/run.sh |

Both training experiments use the Main Small backbone configured with 6 layers, 8 heads and FFN2048 and a two-epoch training budget. The EMA variant retains its task codebooks, VQ-VAE and MoE modules. See each experiment's README, configs and verification records for the exact protocol.

The selected benchmark contains 21 jobs: ETTh1/ETTm1/Weather forecasts at horizons96/192/336/720, PenDigits/GunPoint/ArticularyWordRecognition classification, and three selected UCR anomaly datasets with zero-shot and linear-probe evaluation. Evaluation seeds13–17 share one pretrained checkpoint per model. Mean/sample standard deviation is computed within the same task/dataset/horizon/mode/metric, never across horizons.

The Main repetition entry preserves the original seed13 evaluation and adds seeds14–17. The EMA entry launches five complete serial suites concurrently. Each evaluator keeps its own source/cache/checkpoint binding and recovery state.

Deployment scripts retain the original `/hy-tmp/awei_moment_small_20261012` defaults and use the existing frozen cache. Follow the version-local README; publishing source does not reconstruct datasets or checkpoints.

This archive contains source/configuration/documentation and verification fixtures only. Weights, real datasets, environments, training logs and evaluation result exports are excluded. Historical verification documents describe what was checked when each component was released.

Component hashes are recorded in CODE_PACKAGE_MANIFEST.json. `.gitattributes` preserves source bytes because the experiments validate source hashes when loading checkpoints.
