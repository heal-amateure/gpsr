using GPSR.Core;
using GPSR.Core.Algorithms;
using GPSR.Core.Configuration;
using GPSR.Core.Operators;
using GPSR.Data;
using GPSR.Data.Configuration;
using GPSR.Utils;
using GPSR.Utils.Configuration;
using System.Globalization;
using ModelingTask = GPSR.Core.Task;

namespace GPSR.Tests.Configuration {
  public class ConfigurationTests {

    private const string Json = """
      {
        "algorithm": {
          "type": "GA", "generations": 3, "elites": 2, "crossoverRate": 0.5,
          "select": "RandomSelection", "mutators": ["MutateReplaceSubtree"], "optimizer": null,
          "selectedNonterminals": ["Addition", "*"], "selectedTerminals": ["Variable"]
        },
        "task": {
          "targetVariable": "y", "inputVariables": ["a", "n"], "metric": "PearsonR2",
          "optimizationTargets": ["Accuracy", "Complexity"], "optimizationTargetWeights": { "Accuracy": 0.7, "Complexity": 0.3 },
          "variableLimits": { "a": [-1, 2.5] },
          "partitioning": { "training": { "count": 6 }, "test": { "start": 6 } }
        },
        "dataSource": { "type": "DataSet", "version": 1.0, "filePath": "data.csv" }
      }
      """;

    private const string Yaml = """
      algorithm:
        type: ga
        generations: 3
        elites: 2
        crossoverRate: .5
        select: RandomSelection
        mutators: [MutateReplaceSubtree]
        optimizer: null
        selectedNonterminals: [Addition, "*"]
        selectedTerminals:
          - Variable
      task:
        targetVariable: y   # not a boolean
        inputVariables: [a, n]
        metric: PearsonR2
        optimizationTargets: [Accuracy, Complexity]
        optimizationTargetWeights: { Accuracy: 0.7, Complexity: 0.3 }
        variableLimits: { a: [-1, 2.5] }
        partitioning:
          training: { count: 6 }
          test: { start: 6 }
      dataSource:
        version: 1.0
        filePath: data.csv
      """;

    [Theory]
    [InlineData(Json)]
    [InlineData(Yaml)]
    public void Parse_ReadsAllSections(string text) {
      var config = Parser.Parse<GpsrConfiguration>(text);

      var ga = Assert.IsType<GAAlgorithmConfiguration>(config.Algorithm);
      Assert.Equal(3, ga.Generations);
      Assert.Equal(2, ga.Elites);
      Assert.Equal(0.5, ga.CrossoverRate);
      Assert.Equal(1000, ga.PopulationSize); // default
      Assert.Equal(Selection.RandomSelection, ga.Select);
      Assert.Equal(Mutation.MutateReplaceSubtree, Assert.Single(ga.Mutators));
      Assert.Null(ga.Optimizer);
      Assert.Equal([Functions.Addition, Functions.Multiplication], ga.SelectedNonterminals);
      Assert.Equal([Terminal.Variable], ga.SelectedTerminals);
      Assert.IsType<GA>(Algorithm.Create(ga));

      Assert.Equal(["a", "n"], config.Task.InputVariables);
      Assert.Equal(Tuple.Create(-1.0, 2.5), config.Task.VariableLimits["a"]);
      Assert.Equal(6, config.Task.Partitioning.Training.Count);
      Assert.Equal(6, config.Task.Partitioning.Test!.Start);

      var dataSet = Assert.IsType<DataSetConfiguration>(config.DataSource);
      Assert.Equal("1.0", dataSet.Version);

      var task = new ModelingTask(config.Task);
      Assert.Equal(["y", "Complexity"], task.OptimizationTargets);
      Assert.Equal(0.7, task.OptimizationTargetWeights["y"]);
      Assert.Equal(OptimizationDirection.Maximize, task.OptimizationDirection); // from the metric
    }

    [Theory]
    [InlineData("GA", typeof(GA))]
    [InlineData("NSGAII", typeof(NSGAII))]
    [InlineData("NSGAIILLM", typeof(NSGAIILLM))]
    public void Type_SelectsAlgorithm(string type, Type expected) {
      var config = Parser.Parse<AlgorithmConfiguration>($"type: {type}"); // a single part without sections
      Assert.IsType(expected, Algorithm.Create(config));
    }

    [Fact]
    public void Parse_SinglePartFromCompleteFile() {
      Assert.Equal("y", Parser.Parse<TaskConfiguration>(Json).TargetVariable);
      Assert.Throws<ConfigurationException>(() => Parser.Parse<NSGAIIAlgorithmConfiguration>(Json)); // is a GA
    }

    [Theory]
    [InlineData("", "empty")]
    [InlineData("{ \"type\": ", "Invalid JSON")]
    [InlineData("a: [1", "Invalid YAML")]
    [InlineData("generations: 5", "algorithm.type is missing")]
    [InlineData("type: PSO", "NSGAII")]
    [InlineData("{ type: GA, generatons: 5 }", "generatons")]
    [InlineData("{ type: NSGAII, elites: 5 }", "elites")] // not a setting of NSGA-II
    [InlineData("{ type: GA, generations: many }", "algorithm.generations")]
    [InlineData("{ type: GA, generations: null }", "algorithm.generations")]
    [InlineData("{ type: GA, evaluate: null }", "evaluate")]
    [InlineData("{ type: GA, select: Best }", "TournamentSelection")]
    [InlineData("{ type: GA, crossover: Cross_Simple }", "Cross_Bezier")] // wrong signature
    [InlineData("{ type: GA, selectedNonterminals: [Foo] }", "Foo")]
    [InlineData("{ type: GA, mutationRate: 1.5 }", "mutationRate")]
    [InlineData("{ task: { targetVariable: y, inputVariables: [x] } }", "'algorithm' is missing")]
    public void Parse_ReportsErrors(string text, string expected) {
      // the JSON-like inputs with unquoted names are YAML flow mappings
      IParser parser = text.StartsWith("{ \"") || text == "" ? new JsonParser() : new YamlParser();
      var ex = Assert.Throws<ConfigurationException>(() => text == "" ? Parser.Parse<AlgorithmConfiguration>(text) : parser.Parse<AlgorithmConfiguration>(text));
      Assert.Contains(expected, ex.Message);
    }

    [Theory]
    [InlineData("DataStream")]
    [InlineData("DataBuffer")]
    public void PlannedDataSources_AreReported(string type) {
      var ex = Assert.Throws<ConfigurationException>(() => Parser.Parse<DataSourceConfiguration>($"type: {type}"));
      Assert.Contains("not supported yet", ex.Message);
    }

    [Fact]
    public void SampleConfigurations_AreValid() {
      var files = Directory.GetFiles(Path.Combine(AppContext.BaseDirectory, "sample-configs"));
      Assert.Equal(3, files.Length);
      foreach (var file in files) {
        var config = Parser.ParseFile(file);
        // relative to the configuration file, not to the working directory
        Assert.Equal(Path.Combine(AppContext.BaseDirectory, "sample-data"),
          Path.GetDirectoryName(((DataSetConfiguration)config.DataSource).ResolveFilePath()));
      }
    }

    [Fact]
    public void Update_ChangesNestedConfigurationsInPlace() {
      var config = Parser.Parse<GpsrConfiguration>(Json);
      var task = new ModelingTask(config.Task);
      int updates = 0;
      config.Updated += (_, _) => updates++;

      config.Update(Parser.Parse<GpsrConfiguration>(Json.Replace("PearsonR2", "RMSE").Replace("\"a\", \"n\"", "\"a\", \"b\"")));

      Assert.Equal(1, updates);
      Assert.Equal(EvaluationMetric.RMSE, task.Score.Metric);
      Assert.Equal(1, task.VariableIndices["b"]);
      Assert.Throws<ArgumentException>(() => config.Algorithm.Update(new NSGAIIAlgorithmConfiguration()));
    }

    [Fact]
    public void Partition_IsReproducibleAndDisjoint() {
      var ds = CreateData(20);
      var task = new ModelingTask(new TaskConfiguration {
        TargetVariable = "y", InputVariables = ["x"],
        Partitioning = new() { Shuffle = true, ShuffleSeed = 3, Training = new() { Count = 15 }, Test = new() { Start = 15 } }
      });

      var (training, test) = task.Partition(ds);
      Assert.Equal(15, training.RowCount);
      Assert.Equal(5, test!.RowCount);
      var x = training.GetDoubleSeries("x").Values;
      Assert.Equal(Enumerable.Range(0, 20).Select(i => (double)i), x.Concat(test.GetDoubleSeries("x").Values).Order());
      Assert.Equal(x, task.Partition(ds).Training.GetDoubleSeries("x").Values);

      task.Configuration.Partitioning.Test!.Count = 6;
      Assert.Throws<ArgumentOutOfRangeException>(() => task.Partition(ds));
    }

    [Fact]
    public void ReadDataset_IsIndependentOfCulture() {
      string file = Path.GetTempFileName();
      var culture = CultureInfo.CurrentCulture;
      try {
        File.WriteAllText(file, "x;y\n1.5;2\n");
        CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("de-DE");
        var ds = ProtoDataReader.ReadDataset(new DataSetConfiguration { FilePath = file, Id = "id", Description = "d" });
        Assert.Equal(1.5, ds.GetDoubleSeries("x").Values[0]);
        Assert.Equal(("id", "d", Path.GetFileNameWithoutExtension(file)), (ds.Id, ds.Description, ds.Name));
      } finally {
        CultureInfo.CurrentCulture = culture;
        File.Delete(file);
      }
    }

    [Theory]
    [InlineData(AlgorithmType.GA)]
    [InlineData(AlgorithmType.NSGAII)]
    public void Algorithms_AreDeterministicForEveryDegreeOfParallelism(AlgorithmType type) {
      (string, double, int) Run(int seed, int degreeOfParallelism) {
        AlgorithmConfiguration config = type == AlgorithmType.GA
          ? new GAAlgorithmConfiguration { Select = Selection.ProportionalSelection } : new NSGAIIAlgorithmConfiguration();
        config.Generations = 5;
        config.PopulationSize = 40;
        config.SymbolCount = 15;
        config.Seed = seed;
        config.MaxDegreeOfParallelism = degreeOfParallelism;
        var alg = Algorithm.Create(config);
        var task = new ModelingTask(new TaskConfiguration { TargetVariable = "y", InputVariables = ["x"], OptimizationTargets = ["Accuracy", "Complexity"] });
        alg.Fit(task, CreateData(50), CancellationToken.None).GetAwaiter().GetResult();
        return (alg.BestProgramRPN, alg.MeanLength, alg.EvaluationCount);
      }

      var sequential = Run(1, 1);
      Assert.Equal(sequential, Run(1, -1));
      Assert.Equal(sequential, Run(1, 3));
      Assert.NotEqual(sequential, Run(2, -1));
    }

    private static DataSet CreateData(int rows) {
      var x = new Series<double> { Name = "x" };
      var y = new Series<double> { Name = "y" };
      for (int i = 0; i < rows; i++) {
        x.Values.Add(i);
        y.Values.Add(3 * i + Math.Sin(i));
      }
      return new DataSet { Series = new Dictionary<string, ISeries> { ["x"] = x, ["y"] = y } };
    }
  }
}
