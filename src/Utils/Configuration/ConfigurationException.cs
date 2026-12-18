namespace GPSR.Utils.Configuration {
  public class ConfigurationException : Exception {
    public ConfigurationException(string message, Exception? innerException = null) : base(message, innerException) { }
  }
}
