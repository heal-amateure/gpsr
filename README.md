# gpsr

**gpsr** is a lean, C# dotnet based implementation of stack-based genetic programming for symbolic regression with a reverse polish notation candidate solution representation.

*Please note that although the core algorithm already produces feasible results, many things (e.g., gp operators) may be optimized and extended... this is work in progress.*

## Algorithms

| Class | Configuration | Purpose |
|---|---|---|
| `NSGAII` | `NSGAIIAlgorithmConfiguration` | multi-objective (accuracy, complexity, diversity) |
| `NSGAIILLM` | `NSGAIILLMAlgorithmConfiguration` | NSGA-II with population-level variation by an LLM |
| `GA` | `GAAlgorithmConfiguration` | single-objective |

All of them derive from `Algorithm` and run in parallel. With `Seed >= 0` the result depends on the seed only, not on `MaxDegreeOfParallelism`; with `Seed < 0` every run draws a new random seed, which `Algorithm.EffectiveSeed` reports so that the run can be repeated.
For `NSGAIILLM` with `Seed >= 0` the main loop always waits for the LLM, so the result does not depend on how fast it answers. The answers themselves must also repeat: a seed is sent with every request, but whether the provider honours it is up to the provider.
The same rule applies to shuffling the data (`task.partitioning.shuffleSeed`, reported as `Task.EffectiveShuffleSeed`).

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

`optimizationTargets` takes `Accuracy` (the metric on `targetVariable`, also written as its name), `Complexity`, `Diversity` and the names of further numeric variables. NSGA-II then also scores the same program with the metric against each of them, e.g. `[V, R, Complexity]` with `targetVariable: V`; such a variable may even be an input. Evaluation, constant optimization, the reported best program and `Predict` always refer to `targetVariable`, and GA uses only the accuracy.

Settings that are left out keep their default, unknown settings are errors. A single part can be read with e.g. `Parser.ParseFile<TaskConfiguration>(path)`.

For `NSGAIILLM`, the connection to the LLM is part of the algorithm section (see [geo-torus-volume-nsgaiillm.yaml](src/Demo/sample-configs/geo-torus-volume-nsgaiillm.yaml)):

```yaml
algorithm:
  type: NSGAIILLM
  llm:
    provider: openrouter                 # openrouter | groq | gemini | openai | custom
    model: openrouter/free               # required for all providers except openrouter
    endpoint: https://openrouter.ai/api/v1   # default: the provider's; required for custom
    apiKeyVariable: OPENROUTER_API_KEY   # environment variable with the key (default: the provider's)
    # apiKey: ...                        # or the key itself; keep such files out of version control
    timeoutSeconds: 120
```

`LlmSettings.FromConfiguration(config.Llm)` (GPSR.Llm) turns it into endpoint, model and key. Plain HTTP endpoints are only accepted for localhost. Without an `llm` section the demo falls back to the environment variables `LLM_PROVIDER`, `LLM_MODEL` and `<PROVIDER>_API_KEY`.

## Demo

```sh
cd src/Demo
dotnet run -c Release                                                   # configured in code
dotnet run -c Release -- sample-configs/geo-torus-volume-nsgaii.yaml    # configured by a file
```

More examples are in [src/Demo/sample-configs](src/Demo/sample-configs).
