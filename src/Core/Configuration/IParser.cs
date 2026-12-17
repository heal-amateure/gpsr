using System;
using System.Collections.Generic;
using System.Text;

namespace GPSR.Core.Configuration {
  public interface IParser {
    IConfiguration Parse(Uri uri);

    T Parse<T>(Uri uri) where T : IConfiguration;

    IConfiguration Parse(string text);

    T Parse<T>(string text) where T : IConfiguration;
  }
}
