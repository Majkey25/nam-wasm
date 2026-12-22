/**
 * strtod() for the whole module, through -Wl,--wrap=strtod.
 *
 * Loading a model converts every weight with strtod() (nlohmann::json), and
 * musl does that in software 128-bit long double, which was most of the load.
 * std::from_chars rounds correctly too and needs no long double.
 *
 * libc keeps every case where the two could differ in value, end pointer or
 * errno: anything but a fully consumed number strictly inside the normal range.
 */

#include <cfloat>
#include <charconv>
#include <cmath>
#include <cstring>

extern "C" double __real_strtod(const char* str, char** end);

extern "C" double __wrap_strtod(const char* str, char** end)
{
  const char* const last = str + std::strlen(str);
  double value = 0.0;
  const std::from_chars_result result = std::from_chars(str, last, value);

  if (result.ec != std::errc() || result.ptr != last || !(std::fabs(value) > DBL_MIN && std::fabs(value) < DBL_MAX))
    return __real_strtod(str, end);

  if (end != nullptr)
    *end = const_cast<char*>(last);
  return value;
}
