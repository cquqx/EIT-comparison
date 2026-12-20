# EIT benchmark

Choose a method in the [catalog](../README.md#methods) or browse a group.

| Group | Methods | Examples |
| --- | ---: | --- |
| [Regularization and classical inversion](baselines/regularization/) | 14 | [NOSER](baselines/regularization/noser/solver.py), [Gauss-Newton](baselines/regularization/gauss_newton/solver.py), [D-bar](baselines/regularization/d_bar/solver.py) |
| [Unsupervised](baselines/unsupervised/) | 11 | [NASDIP](baselines/unsupervised/nasdip/solver.py), [SULEIT](baselines/unsupervised/suleit/), [KAN](baselines/unsupervised/kan/solver.py) |
| [Supervised](baselines/supervised/) | 10 | [GREIT](baselines/supervised/greit/solver.py), [FNO](baselines/supervised/fno/), [Deep-D-bar](baselines/supervised/deep_d_bar/) |

## Run a baseline

[Install cpeit](../README.md#install) and run the following commands in a directory containing your `inputs/` folder. Without input files, the runner generates a two-target example.

```bash
python -m eit_benchmark --list
python -m eit_benchmark --method Gauss-Newton
python -m eit_benchmark --method NOSER SIREN FNO
python -m eit_benchmark --category supervised
```

The same options work with `python -m cpeit`. With no arguments both commands run all methods. Each output keeps its catalog number, such as `results/example/16_Gauss-Newton.npz`.

## Use the Python interface

```python
from eit_benchmark import example, get_method
from eit_benchmark.baselines.regularization.gauss_newton import reconstruct

frame, _ = example()
field = reconstruct(frame)
print(field["sampling"], field["conductivity"].shape)

for name in ("NOSER", "SIREN", "FNO"):
    result = get_method(name)(frame)
    print(name, result["xy"].shape)
```

## Where to find the code

- [baselines](baselines/) contains one package per method. Each exposes `reconstruct(frame)` from `solver.py`. Multi-file networks keep their model and helper code beside the solver.
- [models/model_loader.py](models/model_loader.py) maps names to packages and defines stable output IDs. Append a new method to the registry to preserve existing numbers.
- [data](data/inputs.py) reads the [input formats](../README.md#use-your-own-data) and generates the example.
- [common](common/) holds the complete electrode model, adjoint, mesh operations and linear solvers.
- [coordinate.py](baselines/unsupervised/coordinate.py) fits the coordinate networks. [training.py](baselines/supervised/training.py) creates synthetic training pairs, selects neural models on validation data and applies them to the observed frame.
- [cli.py](cli.py) runs the selected methods and saves each result.

The layout follows the baseline and loader organization in [CATCH's ts_benchmark](https://github.com/decisionintelligence/CATCH/tree/master/ts_benchmark). See [sources](../SOURCES.md) for the reconstruction algorithms and their adaptations.
