using GPSR.Core.Algorithms;
using GPSR.Core.Configuration;
using GPSR.Data;
using GPSR.Data.Configuration;

namespace GPSR.Demo {
  // Variant b: algorithm, task and data source are configured by a single JSON or YAML file.
  public static class FileBasedDemo {
    public static void Run(string configurationFile) {
      GpsrConfiguration config = Parser.ParseFile(configurationFile);

      // Settings can still be changed in code at this point, e.g. config.Algorithm.Generations = 10;

      var modelingTask = new Core.Task(config.Task);
      DataSet ds = ProtoDataReader.ReadDataset((DataSetConfiguration)config.DataSource, modelingTask.VariableIndices.Keys);
      var (trainingSet, testSet) = modelingTask.Partition(ds);
      if (modelingTask.EffectiveShuffleSeed is int shuffleSeed)
        Console.WriteLine($"Shuffle seed:       {shuffleSeed}{(config.Task.Partitioning.ShuffleSeed < 0 ? " (random)" : "")}");

      // NSGAIILLM: connect to the LLM given in algorithm.llm (or by environment variables).
      using var llm = config.Algorithm is NSGAIILLMAlgorithmConfiguration c ? LlmVariation.Attach(c) : null;

      Program.RunAndReport(Algorithm.Create(config.Algorithm), modelingTask, trainingSet, testSet);
    }
  }
}
