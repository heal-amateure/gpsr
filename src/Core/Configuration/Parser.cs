using GPSR.Utils.Configuration;

namespace GPSR.Core.Configuration {
  // Entry point for reading configurations: chooses the parser by file extension or, if there is
  // none (text, URLs), by content. See IParser for the meaning of T.
  public static class Parser {

    public static GpsrConfiguration ParseFile(string path) => ParseFile<GpsrConfiguration>(path);

    public static T ParseFile<T>(string path) where T : IConfiguration => Parse<T>(new Uri(Path.GetFullPath(path)));

    public static IConfiguration Parse(Uri uri) => Parse<GpsrConfiguration>(uri);

    public static IConfiguration Parse(string text) => Parse<GpsrConfiguration>(text);

    public static T Parse<T>(Uri uri) where T : IConfiguration {
      uri = ParserBase.ToAbsolute(uri);
      string text = ParserBase.ReadText(uri);
      return GetParser(uri, text).Parse<T>(text, uri);
    }

    public static T Parse<T>(string text) where T : IConfiguration => GetParser(text).Parse<T>(text);

    #region Helper

    private static readonly YamlParser yamlParser = new();
    private static readonly JsonParser jsonParser = new();

    private static ParserBase GetParser(Uri uri, string text) => Path.GetExtension(uri.AbsolutePath).ToLowerInvariant() switch {
      ".yaml" or ".yml" => yamlParser,
      ".json" => jsonParser,
      _ => GetParser(text)
    };

    private static ParserBase GetParser(string text) {
      if (string.IsNullOrWhiteSpace(text)) throw new ConfigurationException("The configuration is empty.");
      return text.TrimStart()[0] == '{' ? jsonParser : yamlParser;
    }

    #endregion Helper
  }
}
