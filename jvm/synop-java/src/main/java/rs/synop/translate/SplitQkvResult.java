package rs.synop.translate;

import java.util.Arrays;

/**
 * Split {@code (Q, K, V)} weight projection buffers produced by
 * {@code synop_translate_split_fused_qkv_f32}.
 */
public record SplitQkvResult(float[] q, float[] k, float[] v) {
    public SplitQkvResult {
        q = q == null ? new float[0] : q.clone();
        k = k == null ? new float[0] : k.clone();
        v = v == null ? new float[0] : v.clone();
    }

    @Override
    public float[] q() {
        return q.clone();
    }

    @Override
    public float[] k() {
        return k.clone();
    }

    @Override
    public float[] v() {
        return v.clone();
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) {
            return true;
        }
        if (!(o instanceof SplitQkvResult other)) {
            return false;
        }
        return Arrays.equals(q, other.q)
                && Arrays.equals(k, other.k)
                && Arrays.equals(v, other.v);
    }

    @Override
    public int hashCode() {
        int result = Arrays.hashCode(q);
        result = 31 * result + Arrays.hashCode(k);
        result = 31 * result + Arrays.hashCode(v);
        return result;
    }

    @Override
    public String toString() {
        return "SplitQkvResult[qLen=" + q.length + ", kLen=" + k.length + ", vLen=" + v.length + "]";
    }
}
