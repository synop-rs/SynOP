pluginManagement {
    repositories {
        gradlePluginPortal()
        mavenCentral()
    }
}

dependencyResolutionManagement {
    repositories {
        mavenCentral()
    }
}

rootProject.name = "synop-jvm"

include(":synop-java")
include(":synop-jni")
include(":synop-kmp")
