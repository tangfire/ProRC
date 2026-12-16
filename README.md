# ProRC: Prototype Personalization with Reliability Calibration in Heterogeneous Federated Learning

Official implementation of **ProRC**, accepted as an **Oral** paper at **CIKM 2026**.

> Yanchao Tang, **Baoyao Yang\***, Yuhao Chen, Chenxiang Zhao.
> *ProRC: Prototype Personalization with Reliability Calibration in Heterogeneous Federated Learning.*
> In Proceedings of the 35th ACM International Conference on Information and Knowledge Management (CIKM '26), Rome, Italy, November 07–11, 2026.
> DOI: [10.1145/3799682.3840792](https://doi.org/10.1145/3799682.3840792)
>
> \* Corresponding author.

```bibtex
@inproceedings{tang2026prorc,
  title     = {ProRC: Prototype Personalization with Reliability Calibration in Heterogeneous Federated Learning},
  author    = {Tang, Yanchao and Yang, Baoyao and Chen, Yuhao and Zhao, Chenxiang},
  booktitle = {Proceedings of the 35th ACM International Conference on Information and Knowledge Management (CIKM '26)},
  year      = {2026},
  address   = {Rome, Italy},
  doi       = {10.1145/3799682.3840792},
  publisher = {ACM}
}
```

## Motivation

Prototype-based federated learning (FL) exchanges class prototypes instead of model parameters, which
provides class-level semantic guidance under non-IID data and naturally accommodates **heterogeneous
client backbones**. Under severely skewed label distributions, however, two coupled limitations emerge:

1. **Client semantic dilution** — the broadcast global prototype is a cross-client average, and
   adopting it directly overwrites client-specific semantics.
2. **Local margin erosion** — local prototypes of rare classes are estimated from only a few samples,
   so their margins against well-supported neighbours shrink.

## Method

ProRC is a prototype personalization framework grounded in **shrinkage estimation**. It replaces naive
alignment with a reliability-calibrated, margin-aware interpolation between global and local
prototypes, via two complementary client-side modules:

| Module | Full name | Role |
| --- | --- | --- |
| **RaPA** | Reliability-Calibrated Prototype Adaptation | Calibrates each global prototype by the reliability of its local counterpart, restoring client-specific semantics only to the extent the local data warrants. |
| **MaPR** | Margin-Aware Prototype Refinement | Audits the candidate prototype against the local true-class margin and attenuates steps that would reduce that margin. |

Both modules keep the prototype-exchange protocol and the per-round payload of prior methods unchanged.

### Personalized prototype

For each class `c`, the client maintains a local EMA prototype `μ_c^local` and receives the global
prototype `μ_c^global`. The personalized prototype is an interpolation gated by a reliability coefficient:

```
α_c     = sigmoid( (1 - cosine(μ_c^local, μ_c^global)) / T ) · conf(c)      # detached
μ_c^per = normalize( (1 - α_c) · μ_c^global + α_c · μ_c^local )
```

where `conf(c)` is a sample-count based reliability weight, and `T` is the temperature
(`--alpha_temperature`). Prototypes are used directly as a classifier: logits are the cosine similarity
between the feature and each class prototype, scaled by `--proto_scale`.

Training minimizes cross-entropy plus a prototype consistency loss:

```
L = CE(logits, y) + λ · ‖ f(x) - stopgrad(μ_c^per) ‖²        # λ = --lambda_proto
```

On the server, local EMA prototypes are aggregated by sample-count weighted averaging and normalized.

## Repository layout

```
ProRC/
├── system/
│   ├── main.py                     # entry point (algorithm dispatch + argument parsing)
│   ├── flcore/
│   │   ├── clients/
│   │   │   ├── clientbase.py       # base client: data loading, checkpointing, metrics
│   │   │   └── clientRPRL.py       # ProRC client — RaPA + MaPR (the proposed method)
│   │   ├── servers/
│   │   │   ├── serverbase.py       # base server: client selection, evaluation, result saving
│   │   │   └── serverRPRL.py       # ProRC server — prototype aggregation
│   │   └── trainmodel/             # heterogeneous backbone zoo (CNN / ResNet / LSTM / Transformer)
│   └── utils/
│       ├── data_utils.py           # reads per-client .npz shards
│       ├── result_utils.py         # result averaging across runs
│       └── mem_utils.py            # memory reporting
├── env.yaml                        # conda environment
└── LICENSE                         # Apache-2.0
```

## Installation

```bash
conda env create -f env.yaml
conda activate prorc
```

## Data

Data is stored as per-client shards, one `.npz` per client:

```
dataset/<DatasetName>/train/<client_id>.npz   # {'data': {'x': ..., 'y': ...}}
dataset/<DatasetName>/test/<client_id>.npz
```

The loader resolves paths relative to `system/`, i.e. `../dataset/<DatasetName>/`.

Any dataset prepared in the [PFLlib](https://github.com/TsingZ0/PFLlib) / [HtFLlib](https://github.com/TsingZ0/HtFLlib)
format works without code changes.

## Usage

```bash
cd system

python main.py \
    -data Cifar100_dir -ncl 100 \
    -nc 20 -m HtFE-img-8 -fd 512 \
    -algo FedRPRL \
    -lr 0.01 -lbs 10 -ls 1 -gr 200 -eg 20 \
    -dev cuda -did 0
```

Key arguments:

| Argument | Meaning | Default |
| --- | --- | --- |
| `-algo` | algorithm name, use `FedRPRL` for ProRC | `FedRPRL` |
| `-data` | dataset folder name under `dataset/` | `MNIST` |
| `-m` | heterogeneous model family (one backbone per client) | `HtFE-lab-5-v` |
| `-nc` / `-ncl` | number of clients / number of classes | `10` / `10` |
| `-fd` | feature (prototype) dimension | `512` |
| `--lambda_proto` | prototype consistency loss weight `λ` | `1.0` |
| `--proto_scale` | cosine-logit scaling factor | `30.0` |
| `--alpha_temperature` | reliability gating temperature `T` | `0.25` |
| `--use_confidence_weight` | enable sample-count reliability weighting | `True` |
| `-pem` | local prototype EMA momentum | `0.95` |

Results are written to the folder given by `-sfn` (default `temp/`), and printed accuracy is averaged
over `-t` repeated runs.

## Acknowledgments

This codebase builds on [HtFLlib](https://github.com/TsingZ0/HtFLlib) and
[PFLlib](https://github.com/TsingZ0/PFLlib). We thank their authors for releasing their frameworks.

## License

Released under the [Apache License 2.0](LICENSE).
