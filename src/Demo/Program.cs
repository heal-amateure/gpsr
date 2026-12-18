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
      alg.ComputeScores();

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
      Console.WriteLine($"Best Program RPN:   {alg.BestProgramRPN}");
      Console.WriteLine($"Best Program INF:   {alg.BestProgram}");
      Console.WriteLine();
      PrintScores(alg);

      // --- print test results/stats
      if (testSet == null) return;
      alg.ComputeScores(testSet);
      Console.WriteLine("Test Results:");
      Console.WriteLine();
      PrintScores(alg);

      // --- print test results/stats with DL as the evaluation metric
      alg.Task.Metric = Core.EvaluationMetric.DL;      
      Console.WriteLine("Test Results (DL):");
      Console.WriteLine();      
      Console.WriteLine($"Best Program INF:   {alg.BestProgram}");
      PrintScores(alg);
    }

    private static void PrintScores(Algorithm alg) {
      Console.WriteLine($"Best NMSE:          {alg.BestProgramNMSE}");
      Console.WriteLine($"Best RMSE:          {alg.BestProgramRMSE}");
      Console.WriteLine($"Best MAE:           {alg.BestProgramMAE}");
      Console.WriteLine($"Best MRE:           {alg.BestProgramMRE}");
      Console.WriteLine($"Best Pearson R:     {alg.BestProgramPearsonR}");
      Console.WriteLine($"Best Pearson R2:    {alg.BestProgramPearsonR2}");
      Console.WriteLine($"Best R2:            {alg.BestProgramR2}");
      Console.WriteLine($"Best DL:            {alg.BestProgramDL}");
      Console.WriteLine();
    }
  }
}
