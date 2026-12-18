plugins {
    kotlin("multiplatform")
}

kotlin {
    jvmToolchain(23)

    compilerOptions {
        freeCompilerArgs.add("-Xexpect-actual-classes")
        allWarningsAsErrors.set(true)
    }

    // Linux host builds enable jvm() so Android SDK / macOS Xcode are not required for jvmTest.
    // Ready-to-wire androidMain (delegating to :synop-jni) and iosMain (delegating to
    // rs.synop.cinterop) actual source sets live under src/androidMain and src/iosMain.
    jvm {
        testRuns["test"].executionTask.configure {
            useJUnitPlatform()
            jvmArgs("--enable-native-access=ALL-UNNAMED")
            environment("SYNOP_REPO_ROOT", rootProject.file("..").absolutePath)
            testLogging {
                events("passed", "skipped", "failed")
            }
        }
    }

    sourceSets {
        val commonMain by getting {
            kotlin.srcDir(rootProject.file("../generated/kotlin"))
        }
        val commonTest by getting {
            dependencies {
                implementation(kotlin("test"))
            }
        }
        val jvmMain by getting {
            dependencies {
                api(project(":synop-java"))
            }
        }
        val jvmTest by getting {
            dependencies {
                implementation(kotlin("test-junit5"))
                implementation(project.dependencies.platform("org.junit:junit-bom:5.11.3"))
                implementation("org.junit.jupiter:junit-jupiter")
                runtimeOnly("org.junit.platform:junit-platform-launcher")
            }
        }
    }
}
