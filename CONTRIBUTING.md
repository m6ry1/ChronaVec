# Contributing to ChronaVec

Contributions to **[m6ry1/ChronaVec](https://github.com/m6ry1/ChronaVec)** are welcome!

1. Keep the core engine zero-dependency Modern C++20 (STL only).
2. Compile cleanly with `-std=c++20 -O3 -Wall -Wextra -Wpedantic -Werror`.
3. Preserve MVCC time-travel invariants: never mutate or delete historical `DocVersion` entries in place.
4. Run `make test` and `make demo` locally before opening a pull request.
