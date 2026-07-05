package com.yourownai.distance;

/**
 * Core math used by every index: how "close" are two vectors?
 * Smaller return value = more similar, for all three metrics below
 * (cosine is converted from similarity to a distance so every index
 * can just call one of these and always minimize the result).
 */
public final class DistanceMetrics {

    private DistanceMetrics() {}

    public enum Metric {
        EUCLIDEAN,
        COSINE,
        MANHATTAN
    }

    public static float distance(float[] a, float[] b, Metric metric) {
        switch (metric) {
            case EUCLIDEAN:
                return euclidean(a, b);
            case MANHATTAN:
                return manhattan(a, b);
            case COSINE:
                return cosineDistance(a, b);
            default:
                throw new IllegalArgumentException("Unknown metric: " + metric);
        }
    }

    public static float euclidean(float[] a, float[] b) {
        checkDims(a, b);
        float sum = 0f;
        for (int i = 0; i < a.length; i++) {
            float diff = a[i] - b[i];
            sum += diff * diff;
        }
        return (float) Math.sqrt(sum);
    }

    public static float manhattan(float[] a, float[] b) {
        checkDims(a, b);
        float sum = 0f;
        for (int i = 0; i < a.length; i++) {
            sum += Math.abs(a[i] - b[i]);
        }
        return sum;
    }

    /**
     * Cosine SIMILARITY ranges from -1 (opposite) to 1 (identical direction).
     * We return 1 - similarity so that 0 = identical and higher = further apart,
     * matching the "smaller is closer" convention used by the other metrics.
     */
    public static float cosineDistance(float[] a, float[] b) {
        checkDims(a, b);
        float dot = 0f, normA = 0f, normB = 0f;
        for (int i = 0; i < a.length; i++) {
            dot += a[i] * b[i];
            normA += a[i] * a[i];
            normB += b[i] * b[i];
        }
        if (normA == 0f || normB == 0f) {
            return 1f; // treat zero-vectors as maximally distant
        }
        float similarity = dot / (float) (Math.sqrt(normA) * Math.sqrt(normB));
        return 1f - similarity;
    }

    private static void checkDims(float[] a, float[] b) {
        if (a.length != b.length) {
            throw new IllegalArgumentException(
                "Dimension mismatch: " + a.length + " vs " + b.length);
        }
    }
}