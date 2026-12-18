using GPSR.Core;
using GPSR.Core.Algorithms;
using GPSR.Core.Configuration;
using GPSR.Core.Operators;
using GPSR.Data;
using GPSR.Utils;

namespace GPSR.Demo {
  // Variant a: everything is configured in code.
  public static class ProgrammaticDemo {
    public static void Run() {
      // >= 0: reproducible, < 0: random (a new seed for every run)
      const int dataSeed = -1;
      const int algorithmSeed = -1;
      int effectiveDataSeed = FastRandom.ResolveSeed(dataSeed);
      var dataRng = new FastRandom(effectiveDataSeed);


      // --- setup sample data set "geotorus"
      var targetVariable = GeoTorus_TargetVariable_Volume;
      var inputVariables = InputVariables["GeoTorus_Volume"];
      var allVariables = inputVariables.Append(targetVariable).ToList();

      DataSet ds = ProtoDataReader.ReadDataset_Numeric(dataRng, Datasets["GeoTorusLarge"], allVariables);


      // --- configure data set and modeling task
      DataSet sds = ds.Shuffle(dataRng);
      DataSet trainingSet = sds.Subset(0, 1000);
      DataSet testSet = sds.Subset(2000, 1000);
      Core.Task modelingTask = new Core.Task(new TaskConfiguration {
        Name = "GPSR",
        TargetVariable = targetVariable,
        InputVariables = inputVariables,
        OptimizationTargets = [OptimizationTarget.Accuracy, OptimizationTarget.Complexity],
        OptimizationTargetWeights = new() { ["Accuracy"] = 0.6, ["Complexity"] = 0.3 },
        Metric = EvaluationMetric.NMSE,
        OptimizationDirection = OptimizationDirection.Minimize
        // VariableLimits: not set, taken from the training data
      });


      // --- configure the algorithm
      //     alternatives: GAAlgorithmConfiguration -> new GA(...),
      //                   NSGAIILLMAlgorithmConfiguration (see LlmVariation.cs) -> new NSGAIILLM(...)
      var alg = new NSGAII(new NSGAIIAlgorithmConfiguration {
        // gp hyperparameters
        Generations = 50,
        PopulationSize = 250,
        SymbolCount = 25,
        NestingDepth = 8,
        CrossoverRate = 0.9,
        MutationRate = 0.25,

        // gp symbol set (grammar)
        SelectedNonterminals = [
          Functions.Addition,
          Functions.Subtraction,
          Functions.Multiplication,
          Functions.AnalyticQuotient,
          Functions.ProtectedLogarithm,
          Functions.ProtectedExponential,
          Functions.Sine,
          Functions.Cosine,
          Functions.Tangent,
          Functions.HyperbolicTangent,
        ],
        SelectedTerminals = [
          Terminal.Variable,
          Terminal.Constant
        ],

        // gp operators
        Breed = Creation.BreedConstrained,
        Optimizer = Optimization.OptimizeCoefficientsAndConstants,
        Crossover = Crossing.Cross,
        Mutators = [Mutation.MutateReplaceSubtree, Mutation.MutateTerminateSubtree],
        Evaluate = Evaluation.EvaluateProgram,

        // algorithm options
        LogStatistics = true,
        Seed = algorithmSeed,
        MaxDegreeOfParallelism = -1,
        PerformSimplification = false,
        OptimizationIterations = 10
      });

      Program.RunAndReport(alg, modelingTask, trainingSet, testSet);
    }



    // =============================================================================================

    private static string DataPath(string file) =>
      Path.Combine(AppContext.BaseDirectory, "sample-data", file);

    public static Dictionary<string, string> Datasets = new Dictionary<string, string>()
    {
      { "Resinet", DataPath("resinet.csv") }
      ,{ "GeoTorus", DataPath("geo-torus.csv") }
      ,{ "GeoTorusLarge", DataPath("geo-torus-large.csv") }
    };

    public static Dictionary<string, List<string>> InputVariables = new Dictionary<string, List<string>>()
    {
       { "Resinet_BasicVariableSet_PvProduction", new List<string>() { "globalRadiation", "globalRadiationSum1h", "relativeHumidity", "airTemperature", "oneHourPrecipitationSum", "age", "dayLength", "hoursAfterSunrise" } }
      ,{ "Resinet_BasicVariableSet_PowerConsumption", new List<string>() { "globalRadiation", "relativeHumidity", "airTemperature", "oneHourPrecipitationSum", "age", "dayLength", "hoursAfterSunrise" } }
      ,{ "Resinet_BasicVariableSet_BatterySOC", new List<string>() { "globalRadiation", "globalRadiationSum1h", "globalRadiationSum2h", "globalRadiationSum3h", "globalRadiationSumFrame07to12h", "globalRadiationSumFrame13to24h", "relativeHumidity", "airTemperature", "oneHourPrecipitationSum", "age", "dayLength", "hoursAfterSunrise" } }
      ,{ "Resinet_ReducedVariableSet_PvProduction", new List<string>() { "globalRadiation", "age", "hoursAfterSunrise" } }
      ,{ "Resinet_ReducedVariableSet_PowerConsumption", new List<string>() { "dayLength", "hoursAfterSunrise" } }
      ,{ "Resinet_ReducedVariableSet_BatterySOC", new List<string>() { "globalRadiation", "globalRadiationSum2h", "globalRadiationSumFrame07to12h" } }
      ,{ "GeoTorus_Surface", new List<string>() { "r", "R" } }
      ,{ "GeoTorus_Volume", new List<string>() { "r", "R" } }      
    };

    public static string Resinet_TargetVariable_PvProduction = "pvProduction";
    public static string Resinet_TargetVariable_PowerConsumption = "powerConsumption";
    public static string Resinet_TargetVariable_BatterySOC = "batterySOC";
    public static string GeoTorus_TargetVariable_Surface = "A";
    public static string GeoTorus_TargetVariable_Volume = "V";    
  }
}
