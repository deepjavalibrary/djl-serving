plugins {
    `kotlin-dsl`
    java
}

group = "org.example"
version = "1.0-SNAPSHOT"

repositories {
    mavenCentral()
    mavenLocal()
    maven("https://central.sonatype.com/repository/maven-snapshots/")
}

// With -Pstaging, use the released DJL version, like the main build does.
val djlVersion = libs.versions.djl.get() + if (project.hasProperty("staging")) "" else "-SNAPSHOT"

dependencies {
    implementation(platform("ai.djl:bom:${djlVersion}"))
    implementation("ai.djl:api")
    implementation(libs.slf4j.api)

    testImplementation(libs.slf4j.simple)
    testImplementation(libs.testng) {
        exclude(group = "junit", module = "junit")
    }
}

tasks {
    test {
        useTestNG {
            //suiteXmlFiles = listOf(File(rootDir, "testng.xml")) //This is how to add custom testng.xml
        }
    }
}
