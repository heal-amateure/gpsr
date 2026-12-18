using GPSR.Core.Algorithms;
using GPSR.Core.Configuration;
using GPSR.Data;
using System.Diagnostics;

namespace GPSR.Demo {
  // Usage:
  //   GPSR.Demo                  programmatic configuration (ProgrammaticDemo.cs)
  //   GPSR.Demo <config file>    file-based configuration (FileBasedDemo.cs), e.g.
  //                              GPSR.Demo sample-configs/geo-torus-volume-nsgaii.yaml
  public class Program {
    public static void Main(string[] args) {
      if (args.Length == 0) ProgrammaticDemo.Run();
      else FileBasedDemo.Run(args[0]);
    }

    // Runs the configured algorithm and prints its results; shared by both variants.
    public static void RunAndReport(Algorithm alg, Core.Task modelingTask, DataSet trainingSet, DataSet? testSet) {

      // --- run gp algorithm
      Console.WriteLine($"Starting GPSR ({alg.Configuration.Type})...");
      Console.WriteLine("(press any key to stop computation)\n");

      Stopwatch sw = new Stopwatch();
      bool k = false;
      var cts = new CancellationTokenSource();
      sw.Start();
      System.Threading.Tasks.Task t = alg.Fit(modelingTask, trainingSet, cts.Token); // gp algorithm execution

      while (!k && !t.IsCompleted) {
        k = !Console.IsInputRedirected && Console.KeyAvailable;
        t.Wait(100);
      }
      cts.Cancel();
      t.Wait(); // the current generation is completed before the algorithm stops
      sw.Stop();


      // --- print training results/stats
      // Models are selected on the training data only: the best one by the task metric and the one
      // with the shortest description length (Kronberger et al. 2026). The test set only scores them.
      alg.ComputeScores();
      var best = alg.GetBestProgram(alg.Task.Metric);
      var bestDL = alg.GetBestProgram(Core.EvaluationMetric.DL);

      Console.WriteLine();
      Console.WriteLine();
      Console.WriteLine("Training Results:");
      Console.WriteLine();
      Console.WriteLine($"Seed:               {alg.EffectiveSeed}{(alg.Configuration.Seed < 0 ? " (random)" : "")}");
      Console.WriteLine($"Evaluations:        {alg.EvaluationCount}");
      Console.WriteLine($"Runtime:            {(sw.ElapsedMilliseconds / 1000.0):f8} seconds");
      Console.WriteLine($"Time / Evaluation:  {(sw.ElapsedMilliseconds / 1000.0 / alg.EvaluationCount):f8} seconds");
      Console.WriteLine($"Eval Metric:        {alg.Task.Metric}");
      Console.WriteLine($"Eval Criteria:      {string.Join(", ", alg.Task.OptimizationTargets)}");
      Console.WriteLine();
      Console.WriteLine($"Best Program RPN:   {best}");
      Console.WriteLine($"Best Program INF:   {best.ToInfixString()}");
      Console.WriteLine();
      PrintScores(best);

      Console.WriteLine("Training Results (best DL):");
      Console.WriteLine();
      Console.WriteLine($"Best Program RPN:   {bestDL}");
      Console.WriteLine($"Best Program INF:   {bestDL.ToInfixString()}");
      Console.WriteLine();
      PrintScores(bestDL);

      // --- print test results/stats of the models selected on the training data
      if (testSet == null) return;
      Console.WriteLine($"Test Results (best {alg.Task.Metric} on training):");
      Console.WriteLine();
      PrintScores(alg.Score(best, testSet));

      Console.WriteLine("Test Results (best DL on training):");
      Console.WriteLine();
      PrintScores(alg.Score(bestDL, testSet));
    }

    private static void PrintScores(Core.RPN<Core.Symbol> p) {
      Console.WriteLine($"NMSE:               {p.NMSE}");
      Console.WriteLine($"RMSE:               {p.RMSE}");
      Console.WriteLine($"MAE:                {p.MAE}");
      Console.WriteLine($"MRE:                {p.MRE}");
      Console.WriteLine($"Pearson R:          {p.PearsonR}");
      Console.WriteLine($"Pearson R2:         {p.PearsonR2}");
      Console.WriteLine($"R2:                 {p.R2}");
      Console.WriteLine($"DL:                 {p.DL}");
      Console.WriteLine();
    }
  }
}
