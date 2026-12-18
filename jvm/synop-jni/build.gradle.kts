plugins {
    `java-library`
}

java {
    toolchain {
        languageVersion.set(JavaLanguageVersion.of(23))
    }
}

dependencies {
    testImplementation(platform("org.junit:junit-bom:5.11.3"))
    testImplementation("org.junit.jupiter:junit-jupiter")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

tasks.withType<JavaCompile>().configureEach {
    // Keep bytecode compatible with Android ART (Java 17) while building on JDK 23.
    options.release.set(17)
    options.compilerArgs.addAll(listOf("-Xlint:all", "-Werror"))
}

val nativeBuildDir = layout.buildDirectory.dir("native-jni")

val buildJniNative by tasks.registering(Exec::class) {
    description = "Compile C99 Android/JVM JNI bridge (libsynop_jni.so) against jni.h and libsynop_ffi.so"
    val repoRoot = rootProject.file("..").absolutePath
    val outDir = nativeBuildDir.get().asFile
    inputs.files(file("native/synop_jni.c"), file("native/CMakeLists.txt"))
    outputs.dir(outDir)
    doFirst {
        outDir.mkdirs()
    }
    commandLine(
        "bash", "-c",
        """
        set -euo pipefail
        cmake -S "${file("native").absolutePath}" -B "${outDir.absolutePath}" \
            -DSYNOP_REPO_ROOT="${repoRoot}" \
            -DJAVA_HOME="${System.getProperty("java.home")}"
        cmake --build "${outDir.absolutePath}" -j
        """.trimIndent()
    )
}

tasks.test {
    dependsOn(buildJniNative)
    useJUnitPlatform()
    val repoRoot = rootProject.file("..").absolutePath
    val jniOut = nativeBuildDir.get().asFile.absolutePath
    val ffiDebug = "$repoRoot/target/debug"
    systemProperty("java.library.path", "$jniOut:$ffiDebug")
    environment("SYNOP_REPO_ROOT", repoRoot)
    environment("SYNOP_JNI_LIB_DIR", jniOut)
    testLogging {
        events("passed", "skipped", "failed")
    }
}
