# Preserve SynOP JNI bridge entry points and JavaVM callback interface methods.
-keep class rs.synop.jni.SynopJniBridge {
    *;
}

-keep interface rs.synop.jni.SynopEnvCallback {
    public int onReset(int, boolean, long, float[]);
    public int onStep(int, float[], float[], float[]);
}

-keep class * implements rs.synop.jni.SynopEnvCallback {
    public int onReset(int, boolean, long, float[]);
    public int onStep(int, float[], float[], float[]);
}
