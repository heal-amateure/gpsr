using System.Runtime.InteropServices;

namespace GPSR.Utils {
  public static class Statistics {
    public static int Max(int a, int b) {
      return a > b ? a : b;
    }

    public static int Min(int a, int b) {
      return a < b ? a : b;
    }

    public static double ComputeMean(IEnumerable<double> values) {
      var cleanValues = values.Where(x => !double.IsNaN(x)).ToList();
      if (cleanValues.Count > 0) {
        return cleanValues.Average();
      }
      else {
        return double.NaN;
      }
    }

    public static double ComputeMedian(IEnumerable<double> values) {
      var cleanValues = values.Where(x => !double.IsNaN(x)).ToList();
      double median = 0.0;
      if (cleanValues.Count > 0) {
        cleanValues.Sort();
        if (cleanValues.Count % 2 == 0)
          median = (cleanValues[cleanValues.Count / 2 - 1] + cleanValues[cleanValues.Count / 2]) / 2.0;
        else median = cleanValues[(cleanValues.Count / 2)];
        return median;
      }
      else {
        return double.NaN;
      }
    }

    public static double ComputeMean(IEnumerable<int> values) {
      var cleanValues = values.Where(x => !double.IsNaN(x)).ToList();
      if (cleanValues.Count > 0) {
        return cleanValues.Average();
      }
      else {
        return double.NaN;
      }
    }

    public static double ComputeStandardDeviation(IEnumerable<double> values) {
      var cleanValues = values.Where(x => !double.IsNaN(x)).ToList();
      if (cleanValues.Count > 0) {
        double mean = cleanValues.Average();
        return Math.Sqrt(cleanValues.Average(x => Math.Pow(x - mean, 2)));
      }
      else {
        return double.NaN;
      }
    }

    public static List<double> ComputeNumericalDifferentiation(IEnumerable<double> values) {
      var valueList = values.Where(x => !double.IsNaN(x)).ToList();
      var diffs = new List<double>();
      for (int i = 1; i < valueList.Count; i++) {
        diffs.Add(valueList[i] - valueList[i - 1]);
      }
      return diffs;
    }

    public static IEnumerable<double> NumericalDifferentiation(this IEnumerable<double> source) {
      return ComputeNumericalDifferentiation(source);
    }

    public static double StandardDeviation(this IEnumerable<double> source) {
      return ComputeStandardDeviation(source);
    }

    public static double Mean(this IEnumerable<double> source) {
      return ComputeMean(source);
    }

    public static double Median(this IEnumerable<double> source) {
      return ComputeMedian(source);
    }

    public static double Mean(this IEnumerable<int> source) {
      return ComputeMean(source);
    }

    public static double Median(this IEnumerable<int> source) {
      var cleanValues = source.ToList();
      double median = 0.0;
      if (cleanValues.Count > 0) {
        cleanValues.Sort();
        if (cleanValues.Count % 2 == 0)
          median = (cleanValues[cleanValues.Count / 2 - 1] + cleanValues[cleanValues.Count / 2]) / 2.0;
        else median = cleanValues[(cleanValues.Count / 2)];
        return median;
      }
      else {
        return double.NaN;
      }
    }

    public static double Q1(this IEnumerable<double> source) {
      double median = source.Median();
      var q1 = source.Where(x => x < median);
      if (q1.Any()) return q1.Median();
      else return median;
    }

    public static double Q3(this IEnumerable<double> source) {
      double median = source.Median();
      var q3 = source.Where(x => x > median);
      if (q3.Any()) return q3.Median();
      else return median;
    }

    public static double IQR(this IEnumerable<double> source) {
      return source.Q3() - source.Q1();
    }

    public static double Covariance(IEnumerable<double> x, IEnumerable<double> y) {
      var xl = x.Where(_x => !double.IsNaN(_x)).ToList();
      var yl = y.Where(_y => !double.IsNaN(_y)).ToList();

      var xm = xl.Average();
      var ym = yl.Average();

      double sum = 0.0;
      for (int i = 0; i < xl.Count; i++) {
        sum += (xl[i] - xm) * (yl[i] - ym);
      }
      return sum / (xl.Count - 1);
    }

    public static IEnumerable<double> GetRanks(IEnumerable<double> x) {
      var sorted = x.ToList();
      sorted.Sort();

      var ranks = new List<double>();
      foreach (var i in x) {
        var idx = sorted.FindIndex(ii => ii == i);
        ranks.Add(idx);
      }
      return ranks;
    }

    public static IEnumerable<double> GetRanksDesc(IEnumerable<double> x) {
      var sorted = x.ToList();
      sorted = sorted.OrderByDescending(y => y).ToList();

      var ranks = new List<double>();
      foreach (var i in x) {
        var idx = sorted.FindIndex(ii => ii == i);
        ranks.Add(idx);
      }
      return ranks;
    }

    public static double PearsonR_Depr(List<double> x, List<double> y) {
      int n = x.Count;
      if (n != y.Count || n == 0) return 0.0;//return -1.0;

      double sx = 0.0, sy = 0.0;
      for (int i = 0; i < n; i++) {
        sx += x[i];
        sy += y[i];
      }
      double mx = sx / n;
      double my = sy / n;

      double num = 0.0, den1 = 0.0, den2 = 0.0;
      for (int i = 0; i < n; i++) {
        double dx = x[i] - mx;
        double dy = y[i] - my;
        num  += dx * dy;
        den1 += dx * dx;
        den2 += dy * dy;
      }
      double den = Math.Sqrt(den1 * den2);

      if (den == 0 || double.IsNaN(den) || double.IsInfinity(den) || double.IsNaN(num) || double.IsInfinity(num)) {
        //return -1.0;
        return 0.0;
      }

      return Math.Clamp(num / den, -1.0, 1.0);
    }

    public static double PearsonR(List<double> x, List<double> y) {
      int n = x.Count;

      //if (x is null)
      //  throw new ArgumentNullException(nameof(x));
      //if (y is null)
      //  throw new ArgumentNullException(nameof(y));
      //if (n != y.Count)
      //  throw new ArgumentException("Lists have to contain the same number of elements");
      //if (n < 2)
      //  return double.NaN;

      ReadOnlySpan<double> xs = CollectionsMarshal.AsSpan(x);
      ReadOnlySpan<double> ys = CollectionsMarshal.AsSpan(y);

      double meanX = 0.0;
      double meanY = 0.0;
      double sumSqX = 0.0;
      double sumSqY = 0.0;
      double sumCo = 0.0;

      for (int i = 0; i < n; i++) {
        double xi = xs[i];
        double yi = ys[i];

        double dx = xi - meanX;
        double dy = yi - meanY;

        double invCount = 1.0 / (i + 1);

        meanX += dx * invCount;
        meanY += dy * invCount;

        sumSqX += dx * (xi - meanX);
        sumSqY += dy * (yi - meanY);
        sumCo += dx * (yi - meanY);
      }

      if (sumSqX <= 0.0 || sumSqY <= 0.0)
        return double.NaN;

      double den = Math.Sqrt(sumSqX * sumSqY);
      return Math.Clamp(sumCo / den, -1.0, 1.0);
    }

    // Coefficient of determination R² = 1 - SS_res / SS_tot, with SS_res = Σ(actual - predicted)² and
    // SS_tot = Σ(actual - mean(actual))². Unlike Pearson r², it is not symmetric and penalises bias and
    // wrong scaling: 1 is a perfect fit, 0 is as good as predicting the mean, and it is negative for
    // models worse than the mean. NaN if actual is constant or the lists are empty or of unequal length.
    public static double R2(List<double> actual, List<double> predicted) {
      int n = actual.Count;
      if (n == 0 || predicted.Count != n) return double.NaN;

      ReadOnlySpan<double> a = CollectionsMarshal.AsSpan(actual);
      ReadOnlySpan<double> p = CollectionsMarshal.AsSpan(predicted);

      double mean = 0.0;
      for (int i = 0; i < n; i++) mean += a[i];
      mean /= n;

      double ssRes = 0.0, ssTot = 0.0;
      for (int i = 0; i < n; i++) {
        double error = a[i] - p[i];
        double deviation = a[i] - mean;
        ssRes += error * error;
        ssTot += deviation * deviation;
      }

      if (ssTot <= 0.0 || !double.IsFinite(ssRes)) return double.NaN;
      return 1.0 - ssRes / ssTot;
    }

    public static double NMSE_Deprecated(List<double> actual, List<double> predicted) {
      int n = actual.Count;
      if (predicted.Count != n || n == 0) return double.NaN;

      double mean = 0.0;
      for (int i = 0; i < n; i++) mean += actual[i];
      mean /= n;

      double mse = 0.0, var = 0.0;
      for (int i = 0; i < n; i++) {
        double d = predicted[i] - actual[i];
        double dv = actual[i] - mean;
        mse += d * d;
        var += dv * dv;
      }
      if (var == 0.0) return double.NaN;
      return mse / var;
    }

    public static double NMSE(List<double> actual, List<double> predicted) {
      int n = actual.Count;

      //if (actual is null)
      //  throw new ArgumentNullException(nameof(actual));
      //if (predicted is null)
      //  throw new ArgumentNullException(nameof(predicted));
      //if (n == 0 || predicted.Count != n)
      //  return double.NaN;

      ReadOnlySpan<double> a = CollectionsMarshal.AsSpan(actual);
      ReadOnlySpan<double> p = CollectionsMarshal.AsSpan(predicted);

      double sumActual = 0.0;
      double sumActualSq = 0.0;
      double sumErrorSq = 0.0;

      for (int i = 0; i < n; i++) {
        double ai = a[i];
        double error = p[i] - ai;

        sumActual += ai;
        sumActualSq += ai * ai;
        sumErrorSq += error * error;
      }

      double varianceNumerator = sumActualSq - (sumActual * sumActual / n);

      if (varianceNumerator <= 0.0)
        return double.NaN;

      return sumErrorSq / varianceNumerator;
    }

    public static double NMSE_FastStable(List<double> actual, List<double> predicted) {
      if (actual is null)
        throw new ArgumentNullException(nameof(actual));

      if (predicted is null)
        throw new ArgumentNullException(nameof(predicted));

      int n = actual.Count;

      if (n == 0 || predicted.Count != n)
        return double.NaN;

      ReadOnlySpan<double> a = CollectionsMarshal.AsSpan(actual);
      ReadOnlySpan<double> p = CollectionsMarshal.AsSpan(predicted);

      double sumActual = 0.0;

      for (int i = 0; i < n; i++)
        sumActual += a[i];

      double mean = sumActual / n;

      double sumErrorSq = 0.0;
      double sumDeviationSq = 0.0;

      for (int i = 0; i < n; i++) {
        double ai = a[i];
        double error = p[i] - ai;
        double deviation = ai - mean;

        sumErrorSq += error * error;
        sumDeviationSq += deviation * deviation;
      }

      if (sumDeviationSq <= 0.0)
        return double.NaN;

      return sumErrorSq / sumDeviationSq;
    }

    public static double RMSE(List<double> actual, List<double> predicted) {
      int n = actual.Count;

      if (n == 0 || predicted.Count != n)
        return double.NaN;

      double sse = 0.0;

      for (int i = 0; i < n; i++) {
        double e = predicted[i] - actual[i];
        sse += e * e;
      }

      return Math.Sqrt(sse / n);
    }

    public static double RMSE_Fast(List<double> actual, List<double> predicted) {
      int n = actual.Count;

      if (n == 0 || predicted.Count != n)
        return double.NaN;

      ReadOnlySpan<double> a = CollectionsMarshal.AsSpan(actual);
      ReadOnlySpan<double> p = CollectionsMarshal.AsSpan(predicted);

      double sse = 0.0;

      for (int i = 0; i < n; i++) {
        double e = p[i] - a[i];
        sse += e * e;
      }

      return Math.Sqrt(sse / n);
    }

    public static double MRE(List<double> actual, List<double> predicted) {
      int n = actual.Count;
      if (predicted.Count != n || n == 0) return double.NaN;
      
      double mre = 0.0;
      for (int i = 0; i < n; i++) {
        mre += Math.Abs(actual[i] - predicted[i]) / Math.Abs(actual[i]);
      }
      return mre / n;
    }

    public static double MAE(List<double> actual, List<double> predicted) {
      int n = actual.Count;
      if (predicted.Count != n || n == 0) return double.NaN;

      double mae = 0.0;
      for (int i = 0; i < n; i++) {
        mae += Math.Abs(actual[i] - predicted[i]);
      }
      return mae / n;
    }

    public static double Spearman(IEnumerable<double> x, IEnumerable<double> y) {
      var xr = GetRanks(x);
      var yr = GetRanks(y);

      return Covariance(xr, yr) / (xr.StandardDeviation() * yr.StandardDeviation());
    }

    public static long GetBinomealCoefficient(long N, long K) {
      // This function gets the total number of unique combinations based upon N and K.
      // N is the total number of items.
      // K is the size of the group.
      // Total number of unique combinations = N! / ( K! (N - K)! ).
      // This function is less efficient, but is more likely to not overflow when N and K are large.
      // Taken from:  http://blog.plover.com/math/choose.html
      //
      long r = 1;
      long d;
      if (K > N) return 0;
      for (d = 1; d <= K; d++) {
        r *= N--;
        r /= d;
      }
      return r;
    }

    // Feature scaling (https://en.wikipedia.org/wiki/Feature_scaling)

    // min-max scaling or normalization
    public static IEnumerable<double> Normalize(this IEnumerable<double> source) {
      var normalized = new List<double>();

      double min = source.Min();
      double max = source.Max();
      double diff = max - min;

      foreach (var item in source) normalized.Add((item - min) / diff);

      return normalized;
    }

    public static IEnumerable<double> NormalizeMean(this IEnumerable<double> source) {
      var normalized = new List<double>();

      double min = source.Min();
      double max = source.Max();
      double diff = max - min;
      double mean = source.Mean();

      foreach (var item in source) normalized.Add((item - mean) / diff);

      return normalized;
    }

    public static IEnumerable<double> Standardize(this IEnumerable<double> source) {
      var standardized = new List<double>();

      double mean = source.Mean();
      double sd = source.StandardDeviation();

      foreach (var item in source) standardized.Add((item - mean) / sd);

      return standardized;
    }

    public static IEnumerable<double> ScaleToUnitLength(this IEnumerable<double> source) {
      var scaled = new List<double>();

      double sum = source.Sum();
      double factor = 1 / sum;
      foreach (var item in source) scaled.Add(item * factor);

      return scaled;
    }
  }
}
