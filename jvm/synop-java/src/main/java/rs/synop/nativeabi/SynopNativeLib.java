package rs.synop.nativeabi;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Resolves and loads {@code libsynop_ffi} into a process-lifetime Panama FFM {@link SymbolLookup}.
 */
public final class SynopNativeLib {
    private static final Linker LINKER = Linker.nativeLinker();
    private static final SymbolLookup LOOKUP = loadLibrary();

    private SynopNativeLib() {}

    public static Linker linker() {
        return LINKER;
    }

    public static SymbolLookup lookup() {
        return LOOKUP;
    }

    /**
     * Binds a C99 symbol from {@code libsynop_ffi} to a Panama FFM downcall {@link MethodHandle}.
     */
    @SuppressWarnings("restricted")
    public static MethodHandle downcall(String name, FunctionDescriptor descriptor) {
        MemorySegment symbol = LOOKUP.find(name).orElseThrow(() ->
                new UnsatisfiedLinkError("Missing native symbol in libsynop_ffi: " + name));
        return LINKER.downcallHandle(symbol, descriptor);
    }

    @SuppressWarnings("restricted")
    private static SymbolLookup loadLibrary() {
        String libFile = platformLibraryFileName();
        List<Path> candidates = new ArrayList<>();

        // 1. Explicit library path override
        String explicitPath = System.getenv("SYNOP_FFI_LIB_PATH");
        if (explicitPath != null && !explicitPath.isBlank()) {
            Path p = Path.of(explicitPath).toAbsolutePath().normalize();
            if (Files.isRegularFile(p)) {
                return SymbolLookup.libraryLookup(p, Arena.global());
            }
            candidates.add(p);
        }

        // 2. Repository root target/debug and target/release
        String repoRoot = System.getenv("SYNOP_REPO_ROOT");
        if (repoRoot != null && !repoRoot.isBlank()) {
            Path root = Path.of(repoRoot);
            candidates.add(root.resolve("target").resolve("debug").resolve(libFile));
            candidates.add(root.resolve("target").resolve("release").resolve(libFile));
        }

        // 3. Relative workspace paths
        candidates.add(Path.of("..", "target", "debug", libFile));
        candidates.add(Path.of("..", "target", "release", libFile));
        candidates.add(Path.of("..", "..", "target", "debug", libFile));
        candidates.add(Path.of("..", "..", "target", "release", libFile));
        candidates.add(Path.of("target", "debug", libFile));
        candidates.add(Path.of("target", "release", libFile));

        for (Path candidate : candidates) {
            Path normalized = candidate.toAbsolutePath().normalize();
            if (Files.isRegularFile(normalized)) {
                return SymbolLookup.libraryLookup(normalized, Arena.global());
            }
        }

        // 4. Fallback to JVM loader lookup and native linker default lookup
        return SymbolLookup.loaderLookup().or(LINKER.defaultLookup());
    }

    private static String platformLibraryFileName() {
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        if (os.contains("win")) {
            return "synop_ffi.dll";
        }
        if (os.contains("mac") || os.contains("darwin")) {
            return "libsynop_ffi.dylib";
        }
        return "libsynop_ffi.so";
    }
}
