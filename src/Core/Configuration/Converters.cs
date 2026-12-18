using System.Reflection;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace GPSR.Core.Configuration {

  internal abstract class ReadOnlyConverter<T> : JsonConverter<T> {
    public override void Write(Utf8JsonWriter writer, T value, JsonSerializerOptions options) =>
      throw new NotSupportedException("Configurations can only be read.");

    protected static string ReadName(ref Utf8JsonReader reader) =>
      reader.TokenType == JsonTokenType.String ? reader.GetString()! : throw new JsonException("A name is expected.");
  }

  // Operators by method name, e.g. "TournamentSelection": all public static methods of the operator
  // class whose signature fits the delegate type can be used.
  internal class OperatorConverter<TDelegate>(Type operators) : ReadOnlyConverter<TDelegate> where TDelegate : Delegate {
    private readonly Dictionary<string, TDelegate> known = operators
      .GetMethods(BindingFlags.Public | BindingFlags.Static)
      .Select(m => (m.Name, Operator: (TDelegate?)Delegate.CreateDelegate(typeof(TDelegate), m, throwOnBindFailure: false)))
      .Where(x => x.Operator != null)
      .ToDictionary(x => x.Name, x => x.Operator!, StringComparer.OrdinalIgnoreCase);

    public override TDelegate Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options) {
      string name = ReadName(ref reader);
      return known.TryGetValue(name, out var op) ? op
        : throw new JsonException($"Unknown operator '{name}' (known: {string.Join(", ", known.Keys)}).");
    }
  }

  // Functions by name ("Addition") or symbol ("+")
  internal class FunctionConverter : ReadOnlyConverter<Function> {
    public override Function Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options) {
      string name = ReadName(ref reader);
      return Functions.All.FirstOrDefault(x => x.Name.Equals(name, StringComparison.OrdinalIgnoreCase) || x.Symbol == name)
        ?? throw new JsonException($"Unknown function '{name}' (known: {string.Join(", ", Functions.All.Select(x => x.Name))}).");
    }
  }

  // [min, max]
  internal class RangeConverter : ReadOnlyConverter<Tuple<double, double>> {
    public override Tuple<double, double> Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options) {
      var values = JsonSerializer.Deserialize<double[]>(ref reader, options)!;
      return values.Length == 2 ? Tuple.Create(values[0], values[1]) : throw new JsonException("A range is written as [min, max].");
    }
  }

  // Also accepts unquoted numbers as text, e.g. version: 1.0
  internal class TextConverter : ReadOnlyConverter<string> {
    public override string Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options) => reader.TokenType switch {
      JsonTokenType.String => reader.GetString()!,
      JsonTokenType.Number => Encoding.UTF8.GetString(reader.ValueSpan),
      _ => throw new JsonException("A text is expected.")
    };
  }
}
