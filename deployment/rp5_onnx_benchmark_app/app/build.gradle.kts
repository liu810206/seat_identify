plugins {
    id("com.android.application")
}

android {
    namespace = "com.example.rp5benchmark"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.example.rp5benchmark"
        minSdk = 30
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

dependencies {
    // ONNX Runtime Mobile from Maven Central
    implementation("com.microsoft.onnxruntime:onnxruntime-mobile:1.19.0")
    implementation("androidx.appcompat:appcompat:1.7.0")
}
