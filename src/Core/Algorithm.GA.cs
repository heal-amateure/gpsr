using GPSR.Core.Operators;
using GPSR.Utils;
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Text;

namespace GPSR.Core {
  public partial class Algorithm {

    public void RunParallelDeterministic(CancellationToken ct) {
      int eliteCount = Math.Clamp(Elites, 0, PopulationSize);
      var score = Task.Score;

      double[] fitScores = GetScores(Task.Metric);
      double[] fitScoresNew = new double[PopulationSize];

      RPN<Symbol>[] populationNew = new RPN<Symbol>[PopulationSize];

      // Initialize() places the best initial program in slot zero.
      RPN<Symbol> bestSolution = population[0].CloneDeepWithResults();

      double bestFitScore = fitScores[0];
      int crossoverFailed = 0;

      for (int g = 0; g < Generations; g++) {
        if (ct.IsCancellationRequested) break;

        double sumFitScores = score.GetScoreSum(fitScores);

        Selection.fitScoreSum = sumFitScores;
        Selection.fitScores = fitScores.ToList();

        // Rank the current population from best to worst.
        int[] rankedIndices = Enumerable.Range(0, PopulationSize).ToArray();

        Array.Sort(rankedIndices, (a, b) => {
          if (score.IsBetter(fitScores[a], fitScores[b])) {
            return -1;
          }

          if (score.IsBetter(fitScores[b], fitScores[a])) {
            return 1;
          }

          // Deterministic tie handling.
          return a.CompareTo(b);
        });

        // Copy the best Elites programs without modifying them.
        for (int e = 0; e < eliteCount; e++) {
          int sourceIndex = rankedIndices[e];
          populationNew[e] = population[sourceIndex].CloneDeepWithResults();
          fitScoresNew[e] = fitScores[sourceIndex];
        }

        // Each slot is only written by its corresponding Parallel.For
        // iteration, so these arrays do not require locking.
        int[] evaluationCounts = new int[PopulationSize];

        int[] crossoverFailures = new int[PopulationSize];

        Parallel.For(eliteCount, PopulationSize, new ParallelOptions { MaxDegreeOfParallelism = MaxDegreeOfParallelism }, i => {
          // The RNG stream belongs to (generation, population index),
          // not to the worker thread executing this iteration.
          rng.Value = new FastRandom(DeriveDeterministicSeed(DeterministicSeed, g, i));

          // Retry until this population slot receives a valid program.
          // The RNG is deliberately created outside this loop so retries
          // advance the slot's stream instead of repeating forever.
          while (true) {
            int c1Idx = Select(this, population, Task);
            int c2Idx = Select(this, population, Task);

            RPN<Symbol> c1 = population[c1Idx];
            RPN<Symbol> c2 = population[c2Idx];

            // Always initialize the offspring. In the existing parallel
            // implementation populationNew[i] can otherwise retain an old
            // program when crossover is not selected.
            RPN<Symbol> offspring = c1.CloneDeep();

            if (Rng.NextDouble() < CrossoverRate) {
              RPN<Symbol> crossed = Crossover(this, c1, c2);

              if (crossed != null) {
                offspring = crossed;
              } else {
                crossoverFailures[i]++;
              }
            }

            if (Rng.NextDouble() < MutationRate) {
              if (Mutators.Count > 0) {
                var mutator = Mutators[Rng.Next(0, Mutators.Count)];
                offspring = mutator(this, offspring);
              } else {
                offspring = Mutate(this, offspring);
              }
            }

            if (PerformSimplification) {
              offspring = Simplification.Simplify(offspring);
            }

            double f;

            if (Optimizer != null) {
              var optimizedResult = Optimizer(this, offspring, Task, DataRecord);
              offspring = optimizedResult.Item1;
              f = optimizedResult.Item2;
              evaluationCounts[i] += OptimizationIterations;
            } else {
              f = Evaluate(this, offspring, Task, DataRecord);
              evaluationCounts[i]++;
            }


            if (!double.IsNaN(f)) {
              populationNew[i] = offspring;
              fitScoresNew[i] = f;
              break;
            }

            // Do not recreate the RNG here. The next retry must continue
            // consuming this population slot's deterministic stream.
          }
        });

        // Perform the reduction after Parallel.For and scan in index
        // order. This gives deterministic tie handling and removes the
        // bestSolution lock from the parallel hot path.
        for (int i = eliteCount; i < PopulationSize; i++) {
          double f = fitScoresNew[i];

          if (score.IsBetter(f, bestFitScore)) {
            bestFitScore = f;
            bestSolution = populationNew[i].CloneDeepWithResults();
          }
        }

        int generationalEvaluationCount = 0;

        for (int i = eliteCount; i < PopulationSize; i++) {
          generationalEvaluationCount += evaluationCounts[i];
          crossoverFailed += crossoverFailures[i];
        }

        EvaluationCount += generationalEvaluationCount;

        // Swap generations.
        var tmpPopulation = population;
        population = populationNew;
        populationNew = tmpPopulation;

        var tmpFitScores = fitScores;
        fitScores = fitScoresNew;
        fitScoresNew = tmpFitScores;

        if (LogStatistics) {
          Console.WriteLine(
            $"Gen: {g + 1:d4}, " +
            $"Score ({score.Name}): {bestSolution.Score:f4}, " +
            $"PR: {bestSolution.PearsonR:f4}, " +
            $"PR2: {bestSolution.PearsonR2:f4}, " +
            $"NMSE: {bestSolution.NMSE:f4}, " +
            $"LD: {bestSolution.LD:f2}, " +
            $"MeanSize: {population.Select(x => x.Count).Average():f2}, " +
            $"MedSize: {population.Select(x => x.Count).Median():f2}");
        }
      }

      // Ensure public BestProgram/score properties see the global best.
      population[0] = bestSolution.CloneDeepWithResults();

      if (LogStatistics) {
        Console.WriteLine();
        Console.WriteLine($"Crossover Failed: {crossoverFailed}");
      }
    }

    public void RunParallel(CancellationToken ct) {
      double[] fitScores = GetScores(Task.Metric);
      double[] fitScoresNew = fitScores.ToArray(); // pre-fill so no slot is ever zero     
      RPN<Symbol>[] populationNew = population.Select(pi => (RPN<Symbol>)pi.Clone()).ToArray();
      var bestSolution = (RPN<Symbol>)population.First().CloneDeepWithResults(); // take the first (elite or random)
      double bestFitScore = fitScores.First(); // take the first (elite or random)      
      int crossoverFailed = 0;

      // Pre-fill all elite slots: populationNew[1..Elites-1] are Clone() objects with zero
      // stats that the loop never overwrites. After the first swap those zeros end up in
      // population[], corrupting every statistic property that reads the array.
      for (int e = 1; e < Elites; e++) {
        populationNew[e] = (RPN<Symbol>)population[e].CloneDeepWithResults();
        fitScoresNew[e] = fitScores[e];
      }
      populationNew[0] = (RPN<Symbol>)bestSolution.CloneDeepWithResults();
      fitScoresNew[0] = bestFitScore;

      for (int g = 0; g < Generations; g++) // g = generation
      {
        if (ct.IsCancellationRequested) break;

        int generationalEvaluationCount = 0;
        double sumFitScores = Task.Score.GetScoreSum(fitScores);
        var fitScoresList = fitScores.ToList();

        Selection.fitScoreSum = sumFitScores;
        Selection.fitScores = fitScoresList;
        ParallelOptions parallelOptions = new ParallelOptions { MaxDegreeOfParallelism = MaxDegreeOfParallelism };

        var rangePartitioner = Partitioner.Create(Elites, PopulationSize);
        Parallel.ForEach(rangePartitioner, parallelOptions,
          () => 0,
          (range, state, localEvaluationCount) => {
            for (int i = range.Item1; i < range.Item2;) {

              // select
              var c1Idx = Select(this, population, Task);
              var c2Idx = Select(this, population, Task);

              var c1 = population[c1Idx];
              var c2 = population[c2Idx];
              var f1 = fitScores[c1Idx];
              var f2 = fitScores[c2Idx];

              // cross
              if (Rng.NextDouble() < CrossoverRate) {
                RPN<Symbol> offspring = Crossover(this, c1, c2);
                //var diff = offspring.Count - (c1.Count + c2.Count) / 2.0;
                //sizeDiffAfterCrossover.Add(diff);
                if (offspring == null) {
                  offspring = (RPN<Symbol>)c1.CloneDeep(); // safe fallback: use parent
                  Interlocked.Increment(ref crossoverFailed);
                }
                populationNew[i] = offspring;
              }

              // mutate
              if (Rng.NextDouble() < MutationRate) {
                // select mutator from list or use default
                if (Mutators.Count > 0) {
                  var mutator = Mutators[Rng.Next(0, Mutators.Count)];
                  populationNew[i] = mutator(this, populationNew[i]);
                } else {
                  populationNew[i] = Mutate(this, populationNew[i]);
                }

                //var diff = populationNew[i].Count - population[i].Count;
                //sizeDiffAfterMutation.Add(diff);
              }


              // simplify
              if (PerformSimplification)
                populationNew[i] = Simplification.Simplify(populationNew[i]);


              // evaluate                        
              double f = double.NaN;
              if (Optimizer != null) {
                var optimizedResult = Optimizer(this, populationNew[i], Task, DataRecord);
                populationNew[i] = optimizedResult.Item1;
                f = optimizedResult.Item2;
              } else {
                f = Evaluate(this, populationNew[i], Task, DataRecord);
              }
              localEvaluationCount++;


              if (!double.IsNaN(f)) {
                //if (f > Math.Min(f1, f2)) { // OS              
                if (Task.Score.IsBetter(f, bestFitScore)) { // f > bestFitScore if Pearson R is used
                  lock (bestSolutionLocker) {
                    if (Task.Score.IsBetter(f, bestFitScore)) { // f > bestFitScore if Pearson R is used
                      bestFitScore = f;
                      bestSolution = (RPN<Symbol>)populationNew[i].CloneDeepWithResults();
                    }
                  }
                }
                fitScoresNew[i] = f;
                i++;
                //} // OS
              } else {
                //Console.WriteLine("Evaluation resulted in NaN.");
                //Console.WriteLine(populationNew[i].ToInfixString());
              }
            }
            return localEvaluationCount;
          }, (localEvaluationCount) => {
            lock (locker) generationalEvaluationCount += localEvaluationCount;
          });
        // swap 
        var tmpPopulation = population;
        var tmpFitScores = fitScores;
        population = populationNew;
        fitScores = fitScoresNew;
        populationNew = tmpPopulation;
        fitScoresNew = tmpFitScores;

        // keep all elite slots: slot 0 = best overall; slots 1..Elites-1 = recently evaluated
        // offspring so they always carry up-to-date stats (never stale zero-metrics Clones).
        for (int e = 1; e < Elites; e++) {
          populationNew[e] = (RPN<Symbol>)population[Elites + e - 1].CloneDeepWithResults();
          fitScoresNew[e] = fitScores[Elites + e - 1];
        }
        populationNew[0] = (RPN<Symbol>)bestSolution.CloneDeepWithResults();
        fitScoresNew[0] = bestFitScore;

        EvaluationCount += generationalEvaluationCount;

        if (LogStatistics) {
          Console.WriteLine($"Gen: {g + 1:d4}, Score ({Task.Score.Name}): {bestSolution.Score:f4}, PR: {bestSolution.PearsonR:f4}, PR2: {bestSolution.PearsonR2:f4}, NMSE: {bestSolution.NMSE:f4}, LD: {bestSolution.LD:f2}, MeanSize: {population.Select(x => x.Count).Average():f2}, MedSize: {population.Select(x => x.Count).Median():f2}");
        }
      }

      // Sync the final best solution into population[0] so that the public statistics
      // properties always reflect the overall best found during the run.
      population[0] = (RPN<Symbol>)bestSolution.CloneDeepWithResults();
      fitScores[0] = bestFitScore;

      if (LogStatistics) {
        Console.WriteLine();
        Console.WriteLine($"Crossover Failed: {crossoverFailed}");
      }
    }

    public void Run() {
      var score = Task.Score;

      double[] fitScores = GetScores(Task.Metric);
      RPN<Symbol>[] populationNew = population.Select(pi => (RPN<Symbol>)pi.Clone()).ToArray();
      double[] fitScoresNew = fitScores.ToArray(); // pre-fill so no slot is ever zero
      double bestFitScore = fitScores.Aggregate((a, b) => score.IsBetter(a, b) ? a : b);
      var bestSolution = (RPN<Symbol>)population[Array.IndexOf(fitScores, bestFitScore)].CloneDeepWithResults();

      // Pre-fill all elite slots: populationNew[1..Elites-1] are Clone() objects with zero
      // stats that the loop never overwrites, causing zero stats in population[] after the swap.
      for (int e = 1; e < Elites; e++) {
        populationNew[e] = (RPN<Symbol>)population[e].CloneDeepWithResults();
        fitScoresNew[e] = fitScores[e];
      }
      populationNew[0] = (RPN<Symbol>)bestSolution.CloneDeepWithResults();
      fitScoresNew[0] = bestFitScore;

      for (int g = 0; g < Generations; g++) // g = generation
      {
        // recompute selection weights each generation from the current population scores
        double sumFitScores = score.GetScoreSum(fitScores);
        var fitScoresList = fitScores.ToList();

        Selection.fitScoreSum = sumFitScores;
        Selection.fitScores = fitScoresList;

        int i = Elites;
        int generationalEvaluationCount = 0;
        do {
          //var c1Idx = SelectProportionalIdx(fitScoresList, sumFitScores, modelingTask);
          //var c2Idx = SelectProportionalIdx(fitScoresList, sumFitScores, modelingTask);
          var c1Idx = Select(this, population, Task);
          var c2Idx = Select(this, population, Task);
          var c1 = population[c1Idx];
          var c2 = population[c2Idx];

          // crossover — fall back to a parent clone when no operator crosspoint exists
          RPN<Symbol> offspring = Crossover(this, c1, c2);
          if (offspring != null) {
            populationNew[i] = offspring;// score.IsBetter(GetScore(result.Item1, Task.Metric), GetScore(result.Item2, Task.Metric))
                                         //? result.Item1 : result.Item2;
          } else {
            populationNew[i] = (RPN<Symbol>)c1.CloneDeep(); // safe fallback: use parent
          }

          // mutate
          if (Rng.NextDouble() < MutationRate) {
            // select mutator from list or use default
            if (Mutators.Count > 0) {
              var mutator = Mutators[Rng.Next(0, Mutators.Count)];
              populationNew[i] = mutator(this, populationNew[i]);
            } else {
              populationNew[i] = Mutate(this, populationNew[i]);
            }
          }

          // Evaluate
          double f = Evaluate(this, populationNew[i], Task, DataRecord);
          generationalEvaluationCount++;

          // perform constant optimization
          if (Optimizer != null) {
            var optimizedResult = Optimizer(this, populationNew[i], Task, DataRecord);
            populationNew[i] = optimizedResult.Item1;
            f = optimizedResult.Item2;
          }

          if (!double.IsNaN(f)) {
            if (score.IsBetter(f, bestFitScore)) {
              bestFitScore = f;
              bestSolution = (RPN<Symbol>)populationNew[i].CloneDeepWithResults();
            }
            fitScoresNew[i] = f;
            i++;
          }
        } while (i < populationNew.Length);

        // swap 
        var tmpPopulation = population;
        var tmpFitScores = fitScores;
        population = populationNew;
        fitScores = fitScoresNew;
        populationNew = tmpPopulation;
        fitScoresNew = tmpFitScores;

        // keep all elite slots — also refresh fitScoresNew so next gen has no stale zeros
        Array.Copy(fitScores, fitScoresNew, PopulationSize);
        for (int e = 1; e < Elites; e++) {
          populationNew[e] = (RPN<Symbol>)population[Elites + e - 1].CloneDeepWithResults();
          fitScoresNew[e] = fitScores[Elites + e - 1];
        }
        populationNew[0] = (RPN<Symbol>)bestSolution.CloneDeepWithResults();
        fitScoresNew[0] = bestFitScore;

        EvaluationCount += generationalEvaluationCount;

        if (LogStatistics) Console.WriteLine($"Generation: {g:d4}, Evaluations: {generationalEvaluationCount:d4}, Score: {bestFitScore:f12}");
      }

      // Sync the final best solution into population[0] so that the public statistics
      // properties always reflect the overall best found during the run.
      population[0] = (RPN<Symbol>)bestSolution.CloneDeepWithResults();
      fitScores[0] = bestFitScore;
    }

  }
}
