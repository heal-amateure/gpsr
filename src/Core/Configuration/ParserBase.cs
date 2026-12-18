using GPSR.Utils.Configuration;
using System.Text.Json.Nodes;

namespace GPSR.Core.Configuration {
  // A concrete parser only translates its format into a JsonNode tree; everything else (names,
  // types, validation) is the same for all formats, see ConfigurationBinder.
  public abstract class ParserBase : IParser {
    private static readonly Lazy<HttpClient> http = new(() => new HttpClient { Timeout = TimeSpan.FromSeconds(30) });

    protected abstract JsonNode? ParseTree(string text);

    public IConfiguration Parse(Uri uri) => Parse<GpsrConfiguration>(uri);

    public T Parse<T>(Uri uri) where T : IConfiguration {
      uri = ToAbsolute(uri);
      return Parse<T>(ReadText(uri), uri);
    }

    public IConfiguration Parse(string text) => Parse<GpsrConfiguration>(text);

    public T Parse<T>(string text) where T : IConfiguration => Parse<T>(text, null);

    internal T Parse<T>(string text, Uri? source) where T : IConfiguration {
      try {
        return ConfigurationBinder.Bind<T>(ParseTree(text), source?.AbsoluteUri);
      } catch (ConfigurationException ex) when (source != null) {
        throw new ConfigurationException($"{source.LocalPath}: {ex.Message}", ex);
      }
    }

    internal static Uri ToAbsolute(Uri uri) {
      ArgumentNullException.ThrowIfNull(uri);
      return uri.IsAbsoluteUri ? uri : new Uri(Path.GetFullPath(uri.OriginalString));
    }

    internal static string ReadText(Uri uri) {
      if (uri.IsFile) return File.ReadAllText(uri.LocalPath);
      if (uri.Scheme == Uri.UriSchemeHttp || uri.Scheme == Uri.UriSchemeHttps) return http.Value.GetStringAsync(uri).GetAwaiter().GetResult();
      throw new NotSupportedException($"Cannot read a configuration from a '{uri.Scheme}' URI.");
    }
  }
}
