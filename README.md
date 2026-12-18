# gpsr

**gpsr** is a lean, C# dotnet based implementation of stack-based genetic programming for symbolic regression with a reverse polish notation candidate solution representation.

*Please note that although the core algorithm already produces feasible results, many things (e.g., gp operators) may be optimized and extended... this is work in progress.*

## Algorithms

| Class | Configuration | Purpose |
|---|---|---|
| `NSGAII` | `NSGAIIAlgorithmConfiguration` | multi-objective (accuracy, complexity, diversity) |
| `NSGAIILLM` | `NSGAIILLMAlgorithmConfiguration` | NSGA-II with population-level variation by an LLM |
| `GA` | `GAAlgorithmConfiguration` | single-objective |

All of them derive from `Algorithm` and run in parallel. The result depends on `Seed` only, not on `MaxDegreeOfParallelism`.
For `NSGAIILLM` this additionally requires `WaitForPopulationVariation = true` and an LLM that answers deterministically.

## Configuration

Algorithm, task and data source each have a configuration object, which can be created in code or read from a JSON or YAML file:

```csharp
// in code
var alg = new NSGAII(new NSGAIIAlgorithmConfiguration { Generations = 100, Seed = 1 });

// from a file
GpsrConfiguration config = Parser.ParseFile("experiment.yaml");
var task = new GPSR.Core.Task(config.Task);
var data = ProtoDataReader.ReadDataset((DataSetConfiguration)config.DataSource, task.VariableIndices.Keys);
var (training, test) = task.Partition(data);
var alg = Algorithm.Create(config.Algorithm);
await alg.Fit(task, training, CancellationToken.None);
```

```yaml
algorithm:
  type: NSGAII            # GA | NSGAII | NSGAIILLM
  generations: 100
  mutators: [MutateReplaceSubtree, MutateTerminateSubtree]   # method names in GPSR.Core.Operators
task:
  targetVariable: V
  inputVariables: [r, R]
  optimizationTargets: [Accuracy, Complexity]
  partitioning:
    training: { start: 0, count: 1000 }
    test: { start: 1000 }
dataSource:
  type: DataSet
  filePath: ../sample-data/geo-torus.csv                     # relative to the configuration file
```

Settings that are left out keep their default, unknown settings are errors. A single part can be read with e.g. `Parser.ParseFile<TaskConfiguration>(path)`.

## Demo

```sh
cd src/Demo
dotnet run -c Release                                                   # configured in code
dotnet run -c Release -- sample-configs/geo-torus-volume-nsgaii.yaml    # configured by a file
```

More examples are in [src/Demo/sample-configs](src/Demo/sample-configs).
