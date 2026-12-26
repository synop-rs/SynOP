plugins {
    `java-library`
    `maven-publish`
}

group = "rs.synop"
version = "0.1.0-alpha.1"

java {
    toolchain {
        languageVersion.set(JavaLanguageVersion.of(23))
    }
    withSourcesJar()
}

sourceSets {
    main {
        java {
            srcDir(rootProject.file("../generated/java"))
        }
    }
}

dependencies {
    testImplementation(platform("org.junit:junit-bom:5.11.3"))
    testImplementation("org.junit.jupiter:junit-jupiter")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

tasks.withType<JavaCompile>().configureEach {
    options.compilerArgs.addAll(listOf("-Xlint:all", "-Werror"))
}

tasks.test {
    useJUnitPlatform()
    jvmArgs("--enable-native-access=ALL-UNNAMED")
    environment("SYNOP_REPO_ROOT", rootProject.file("..").absolutePath)
    testLogging {
        events("passed", "skipped", "failed")
    }
}

publishing {
    publications {
        create<MavenPublication>("mavenJava") {
            from(components["java"])
            artifactId = "synop-java"
            pom {
                name.set("SynOP Java 23 Panama FFM")
                description.set("Zero-JNI Java 23+ Foreign Function & Memory (Panama FFM) bindings for SynOP")
                url.set("https://github.com/synop-rs/SynOP")
                licenses {
                    license {
                        name.set("MIT + NO CLAUDE License (MITNC-1.0)")
                        url.set("https://github.com/synop-rs/SynOP/blob/main/LICENSE")
                    }
                }
                developers {
                    developer {
                        id.set("synop-rs")
                        name.set("SynOP Contributors")
                        url.set("https://github.com/synop-rs/SynOP")
                    }
                }
                scm {
                    connection.set("scm:git:https://github.com/synop-rs/SynOP.git")
                    developerConnection.set("scm:git:ssh://git@github.com/synop-rs/SynOP.git")
                    url.set("https://github.com/synop-rs/SynOP")
                }
            }
        }
    }
}
