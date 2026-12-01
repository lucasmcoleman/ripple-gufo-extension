#ifndef RICURSIVE_TESTS_PATHS_HPP_
#define RICURSIVE_TESTS_PATHS_HPP_

#include <cstdlib>
#include <string>

namespace ricursive_test {

inline std::string EnvOr(const char* name, const std::string& fallback) {
  const char* v = std::getenv(name);
  return v != nullptr && *v != '\0' ? v : fallback;
}
/// Root of the fixture/oracle tree (fixtures/, oracle/, perf/, ref/). Set RICURSIVE_STAGE;
/// the default is ./ricursive-stage relative to the working directory.
inline std::string StageDir() { return EnvOr("RICURSIVE_STAGE", "ricursive-stage"); }
/// Tiny GGUF fixtures (tinyA.gguf, tinyB*.gguf).
inline std::string FixtureDir() { return EnvOr("RICURSIVE_FIXTURES", StageDir() + "/fixtures"); }
/// llama.cpp logits and token files (*.seqN.i32, *.seqN.llama.f32).
inline std::string OracleOutDir() { return EnvOr("RICURSIVE_ORACLE_OUT", StageDir() + "/oracle/out"); }
/// Scratch directory for sparse stand-ins.
inline std::string S1Dir() { return EnvOr("RICURSIVE_S1_DIR", StageDir() + "/s1-host"); }
inline std::string HeadPlain() {
  return EnvOr("RICURSIVE_HEAD_PLAIN", StageDir() + "/ref/llamacpp/q4km-head-16MB.bin");
}
inline std::string HeadAd() {
  return EnvOr("RICURSIVE_HEAD_AD", StageDir() + "/ref/gguf-heads/ad-q4km/head-16MB.bin");
}

}  // namespace ricursive_test

#endif  // RICURSIVE_TESTS_PATHS_HPP_
