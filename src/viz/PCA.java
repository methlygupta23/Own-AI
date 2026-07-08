package com.yourownai.viz;

import java.util.Random;

/**
 * Reduces high-dimensional vectors (e.g. 768D embeddings) down to 2D
 * points, so they can be plotted on a normal x/y scatter chart.
 *
 * Mental model: picture your vectors as a cloud of points floating in
 * high-dimensional space. PCA finds the direction that cloud is most
 * "stretched out" in (the 1st principal component), then the next-most
 * stretched direction perpendicular to the first (2nd component).
 * Projecting every point onto just those two directions gives you a
 * 2D "shadow" of the cloud that keeps as much of its shape as possible.
 *
 * This implementation uses POWER ITERATION rather than a full
 * eigendecomposition solver. Power iteration is a simple, iterative
 * way to find a matrix's dominant eigenvector: repeatedly multiply a
 * random vector by the matrix and renormalize - it provably converges
 * toward the eigenvector with the largest eigenvalue. To get the
 * SECOND component, we "deflate" the covariance matrix (subtract out
 * what the first component already explains) and repeat.
 *
 * This is a standard, legitimate technique - just easier to implement
 * correctly than a general eigensolver, and all we need here is the
 * top 2 components anyway.
 */
public class PCA {

    private final Random random;

    public PCA() {
        this(new Random(42)); // fixed seed = reproducible results while learning
    }

    public PCA(Random random) {
        this.random = random;
    }

    /**
     * Reduces a set of vectors to 2D coordinates.
     * @param vectors  n vectors, each of the same dimension d
     * @return          n points, each a [x, y] pair
     */
    public float[][] reduceTo2D(float[][] vectors) {
        int n = vectors.length;
        if (n == 0) return new float[0][];
        int d = vectors[0].length;

        // Step 1: center the data - subtract the mean so the cloud is
        // centered on the origin. PCA only cares about spread/direction,
        // not absolute position, so this keeps the math clean.
        double[] mean = new double[d];
        for (float[] v : vectors) {
            for (int j = 0; j < d; j++) mean[j] += v[j];
        }
        for (int j = 0; j < d; j++) mean[j] /= n;

        double[][] centered = new double[n][d];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < d; j++) {
                centered[i][j] = vectors[i][j] - mean[j];
            }
        }

        // Step 2: build the covariance matrix (d x d).
        // covariance[a][b] tells us how dimensions a and b vary together.
        double[][] covariance = new double[d][d];
        for (int a = 0; a < d; a++) {
            for (int b = a; b < d; b++) {
                double sum = 0;
                for (int i = 0; i < n; i++) {
                    sum += centered[i][a] * centered[i][b];
                }
                double value = sum / n;
                covariance[a][b] = value;
                covariance[b][a] = value; // covariance matrix is symmetric
            }
        }

        // Step 3: find the top 2 principal components via power iteration.
        double[] pc1 = powerIteration(covariance, d);
        double eigenvalue1 = rayleighQuotient(covariance, pc1);

        double[][] deflated = deflate(covariance, pc1, eigenvalue1, d);
        double[] pc2 = powerIteration(deflated, d);

        // Step 4: project every centered point onto pc1 and pc2 - this
        // is just a dot product, giving us the point's coordinate along
        // each of those two directions.
        float[][] result = new float[n][2];
        for (int i = 0; i < n; i++) {
            double x = dot(centered[i], pc1);
            double y = dot(centered[i], pc2);
            result[i][0] = (float) x;
            result[i][1] = (float) y;
        }
        return result;
    }

    /** Finds the dominant eigenvector of a symmetric matrix via power iteration. */
    private double[] powerIteration(double[][] matrix, int d) {
        double[] vector = randomUnitVector(d);

        int maxIterations = 200;
        double tolerance = 1e-10;

        for (int iter = 0; iter < maxIterations; iter++) {
            double[] next = multiply(matrix, vector);
            double norm = norm(next);

            if (norm < tolerance) {
                // Degenerate direction (e.g. all points identical) - bail out safely.
                return vector;
            }
            for (int i = 0; i < d; i++) next[i] /= norm;

            double diff = 0;
            for (int i = 0; i < d; i++) diff += Math.abs(next[i] - vector[i]);
            vector = next;

            if (diff < tolerance) break; // converged
        }
        return vector;
    }

    /** Removes the contribution of a found eigenvector so the next power iteration finds a different one. */
    private double[][] deflate(double[][] matrix, double[] eigenvector, double eigenvalue, int d) {
        double[][] deflated = new double[d][d];
        for (int i = 0; i < d; i++) {
            for (int j = 0; j < d; j++) {
                deflated[i][j] = matrix[i][j] - eigenvalue * eigenvector[i] * eigenvector[j];
            }
        }
        return deflated;
    }

    private double rayleighQuotient(double[][] matrix, double[] vector) {
        double[] mv = multiply(matrix, vector);
        double numerator = dot(mv, vector);
        double denominator = dot(vector, vector);
        return denominator == 0 ? 0 : numerator / denominator;
    }

    private double[] multiply(double[][] matrix, double[] vector) {
        int d = vector.length;
        double[] result = new double[d];
        for (int i = 0; i < d; i++) {
            double sum = 0;
            for (int j = 0; j < d; j++) sum += matrix[i][j] * vector[j];
            result[i] = sum;
        }
        return result;
    }

    private double dot(double[] a, double[] b) {
        double sum = 0;
        for (int i = 0; i < a.length; i++) sum += a[i] * b[i];
        return sum;
    }

    private double dot(float[] a, double[] b) {
        double sum = 0;
        for (int i = 0; i < a.length; i++) sum += a[i] * b[i];
        return sum;
    }

    private double norm(double[] v) {
        double sum = 0;
        for (double x : v) sum += x * x;
        return Math.sqrt(sum);
    }

    private double[] randomUnitVector(int d) {
        double[] v = new double[d];
        for (int i = 0; i < d; i++) v[i] = random.nextDouble() - 0.5;
        double n = norm(v);
        for (int i = 0; i < d; i++) v[i] /= n;
        return v;
    }
}