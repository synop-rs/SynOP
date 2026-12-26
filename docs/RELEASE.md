# SynOP Release Runbook (`0.1.0` / `0.1.0-alpha.1`)

This document provides the end-to-end release checklist and exact publish commands for all **7 host languages** of SynOP.

> **License Reminder:** All packages distribute under `MIT + NO CLAUDE License (MITNC-1.0)` (`LICENSE` at repository root). Verify every package manifest points to `LICENSE` (never `MIT OR Apache-2.0`).

---

## 0. Pre-Release Checklist

Run all local verification gates with `CUDA_VISIBLE_DEVICES=` (when sharing a workstation with active GPU workloads):

```bash
# 1. Rust workspace & C99 FFI release library
CUDA_VISIBLE_DEVICES= cargo build --release -p synop-ffi
CUDA_VISIBLE_DEVICES= cargo test --workspace --no-fail-fast

# 2. TypeScript dry-run tarball
CUDA_VISIBLE_DEVICES= bash -c 'cd ts && npm pack --dry-run'

# 3. C# / .NET 8 + Unity NuGet package (0 warnings)
CUDA_VISIBLE_DEVICES= dotnet pack csharp/src/SynOP/SynOP.csproj -c Release -o /tmp/synop_nuget
rm -rf /tmp/synop_nuget

# 4. C99 / C++20 CMake build + all 14 ctest suites
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build
CUDA_VISIBLE_DEVICES= cmake --build cpp/build -j
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build --output-on-failure

# 5. Go cgo suite
CUDA_VISIBLE_DEVICES= bash -c 'cd go && go test -v ./...'

# 6. Java 23 Panama FFM build & POM generation
CUDA_VISIBLE_DEVICES= bash -c 'cd jvm && ./gradlew :synop-java:generatePomFileForMavenJavaPublication :synop-java:test'
```

---

## 1. Python — PyPI (`synop-rs==0.1.0`)

PyPI publishing is automated via **OIDC Trusted Publisher** in `.github/workflows/release.yml` (do not rename or break that workflow).

- **Trigger:** Push an annotated release tag `v0.1.0`:
  ```bash
  git tag -a v0.1.0 -m "SynOP v0.1.0 (Unstable / Alpha)"
  git push origin v0.1.0
  ```
- **Artifacts built by CI:** `sdist`, `manylinux` Linux `x86_64` (Python 3.11 / 3.12 / 3.13), macOS `arm64`, Windows `x64`.
- **Post-publish verification:**
  ```bash
  uv pip install --upgrade synop-rs==0.1.0
  python -c "import synop; print(synop.__version__)"
  ```

---

## 2. Rust — crates.io (22 Workspace Crates, `0.1.0`)

Crates must be published in topological dependency order using `scripts/publish_crates.py`:

```bash
# Dry-run verification across all 22 crates
CUDA_VISIBLE_DEVICES= python3 scripts/publish_crates.py --dry-run

# Live publish (requires `cargo login` / CARGO_REGISTRY_TOKEN)
CUDA_VISIBLE_DEVICES= python3 scripts/publish_crates.py --execute
```

---

## 3. TypeScript / Node.js — npm (`@synop-rs/synop@0.1.0-alpha.1`)

Published under the `next` dist-tag (`publishConfig` in `ts/package.json`):

```bash
# Build TypeScript declarations and JS output
CUDA_VISIBLE_DEVICES= bash -c 'cd ts && npm run build:ts'

# Inspect tarball contents and size
CUDA_VISIBLE_DEVICES= bash -c 'cd ts && npm pack --dry-run'

# Publish to npm under the `next` tag
CUDA_VISIBLE_DEVICES= bash -c 'cd ts && npm publish --access public --tag next'
```

Consumer install:
```bash
npm install @synop-rs/synop@next
```

---

## 4. C# / .NET 8 + Unity — NuGet (`SynOP.0.1.0-alpha.1.nupkg`)

`csharp/src/SynOP/SynOP.csproj` packs both `netstandard2.1` (Unity / IL2CPP AOT) and `net8.0`, embedding `LICENSE` at the package root.

```bash
# Pack Release NuGet package
CUDA_VISIBLE_DEVICES= dotnet pack csharp/src/SynOP/SynOP.csproj -c Release -o dist/nuget

# Push to NuGet.org
CUDA_VISIBLE_DEVICES= dotnet nuget push dist/nuget/SynOP.0.1.0-alpha.1.nupkg \
  --api-key "$NUGET_API_KEY" \
  --source https://api.nuget.org/v3/index.json \
  --skip-duplicate
```

Consumer install:
```bash
dotnet add package SynOP --version 0.1.0-alpha.1
```

---

## 5. Java 23 Panama FFM — Maven Central (`rs.synop:synop-java:0.1.0-alpha.1`)

`jvm/synop-java/build.gradle.kts` configures `maven-publish` with `group = "rs.synop"`, `artifactId = "synop-java"`, `version = "0.1.0-alpha.1"`, `sourcesJar`, and full POM metadata.

```bash
# Verify local Maven staging (JAR, sources JAR, POM)
CUDA_VISIBLE_DEVICES= bash -c 'cd jvm && ./gradlew :synop-java:publishToMavenLocal'

# Build staging bundle for Maven Central Portal (with GPG signing configured)
CUDA_VISIBLE_DEVICES= bash -c 'cd jvm && ./gradlew :synop-java:publishAllPublicationsToMavenRepository'
```

Consumer coordinate (`build.gradle.kts`):
```kotlin
implementation("rs.synop:synop-java:0.1.0-alpha.1")
```

---

## 6. Go 1.22+ `cgo` — Go Module Proxy (`github.com/synop-rs/SynOP/go@v0.1.0-alpha.1`)

Because the Go module lives in the `go/` subdirectory (`go/go.mod`), Go module resolution requires a path-prefixed tag `go/v0.1.0-alpha.1`:

```bash
git tag -a go/v0.1.0-alpha.1 -m "SynOP Go cgo bindings v0.1.0-alpha.1"
git push origin go/v0.1.0-alpha.1

# Trigger Go module proxy indexing
GOPROXY=https://proxy.golang.org go list -m github.com/synop-rs/SynOP/go@v0.1.0-alpha.1
```

Consumer install:
```bash
go get github.com/synop-rs/SynOP/go@v0.1.0-alpha.1
```

---

## 7. C99 / C++20 — CMake SDK Tarball (`synop_cpp 0.1.0`)

`cpp/CMakeLists.txt` exports install rules via `GNUInstallDirs` for both `cpp/include/synop/` and `generated/include/`.

```bash
# Stage headers into a standalone SDK prefix
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build -DCMAKE_INSTALL_PREFIX=dist/synop-cpp-sdk
CUDA_VISIBLE_DEVICES= cmake --install cpp/build

# Bundle with release libsynop_ffi shared library and LICENSE
mkdir -p dist/synop-cpp-sdk/lib
cp target/release/libsynop_ffi.so dist/synop-cpp-sdk/lib/
cp LICENSE dist/synop-cpp-sdk/
tar -czf dist/synop-c-cpp-sdk-0.1.0-linux-x86_64.tar.gz -C dist synop-cpp-sdk
```

Cross-platform `libsynop_ffi` binaries (`linux-x86_64`, `macos-arm64`, `windows-x64`), C99/C++20 header archives, the NuGet `.nupkg`, and the npm `.tgz` are automatically built and attached to the GitHub Release by `.github/workflows/release-polyglot.yml` on every `v*` tag push.
