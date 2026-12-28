/* NanoVDB's C accessors, for reading .nvdb files. build.zig translates them to Zig. */
#define PNANOVDB_C
#define PNANOVDB_BUF_BOUNDS_CHECK

/* For Windows, PNanoVDB.h uses `static inline __forceinline`. In Zig's headers __forceinline is
 * `extern` too, which can't go with `static`. The header does without it on other systems. */
#include <stdint.h>
#undef _WIN32

#include <nanovdb/PNanoVDB.h>
