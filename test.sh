#!/bin/sh
# Compile and run the tests. Needs kotlinc (Kotlin 2.0 or later) and Java 17 or later.
set -eu
rm -rf build/test
kotlinc -jvm-target 17 -Werror -d build/test src/main/kotlin src/test/kotlin
kotlin -cp build/test io.github.zips.hybridsearch.HybridIndexTestKt
