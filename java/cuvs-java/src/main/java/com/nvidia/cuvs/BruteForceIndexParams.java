/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package com.nvidia.cuvs;

import com.nvidia.cuvs.CagraIndexParams.CuvsDistanceType;
import java.util.Collections;
import java.util.EnumSet;
import java.util.Objects;
import java.util.Set;

/**
 * Supplemental parameters to build BRUTEFORCE index.
 *
 * @since 25.02
 */
public class BruteForceIndexParams {

  private final int numWriterThreads;
  private final CuvsDistanceType metric;

  private BruteForceIndexParams(int writerThreads, CuvsDistanceType metric) {
    this.numWriterThreads = writerThreads;
    this.metric = metric;
  }

  @Override
  public String toString() {
    return "BruteForceIndexParams [numWriterThreads="
        + numWriterThreads
        + ", metric="
        + metric
        + "]";
  }

  /**
   * Gets the number of threads used to build the index.
   */
  public int getNumWriterThreads() {
    return numWriterThreads;
  }

  /**
   * Gets the distance metric the index is built with.
   *
   * @return the distance metric
   * @since 27.02
   */
  public CuvsDistanceType getMetric() {
    return metric;
  }

  /**
   * Builder configures and creates an instance of {@link BruteForceIndexParams}.
   */
  public static class Builder {

    // Metrics brute force supports both with and without a prefilter. Most others fail as soon as
    // a prefilter is used, and LpUnexpanded needs a metric argument this API does not take.
    // L2SqrtExpanded is left out too: unfiltered searches with topK above the row count return a
    // padding slot as a result, and filtered searches can lose an exact match to a NaN distance.
    private static final Set<CuvsDistanceType> SUPPORTED_METRICS =
        Collections.unmodifiableSet(
            EnumSet.of(
                CuvsDistanceType.L2Expanded,
                CuvsDistanceType.InnerProduct,
                CuvsDistanceType.CosineExpanded));

    private int numWriterThreads = 2;
    private CuvsDistanceType metric = CuvsDistanceType.L2Expanded;

    /**
     * Sets the number of writer threads to use for indexing.
     *
     * @param numWriterThreads number of writer threads to use
     * @return an instance of Builder
     */
    public Builder withNumWriterThreads(int numWriterThreads) {
      this.numWriterThreads = numWriterThreads;
      return this;
    }

    /**
     * Sets the distance metric to build the index with. The default is {@link
     * CuvsDistanceType#L2Expanded}.
     *
     * <p>The supported metrics are {@link CuvsDistanceType#L2Expanded}, {@link
     * CuvsDistanceType#InnerProduct} and {@link CuvsDistanceType#CosineExpanded}.
     *
     * <p>The index keeps its metric when it is serialized, and searches return distances in that
     * metric: smaller is closer for {@link CuvsDistanceType#L2Expanded} and {@link
     * CuvsDistanceType#CosineExpanded}, larger is closer for {@link
     * CuvsDistanceType#InnerProduct}.
     *
     * <p>Cosine distance is undefined for a zero vector, so {@link
     * CuvsDistanceType#CosineExpanded} does not support zero vectors in the dataset or the
     * queries; results involving them are unspecified.
     *
     * @param metric the distance metric
     * @return an instance of Builder
     * @throws IllegalArgumentException if {@code metric} is not one of the supported metrics
     * @since 27.02
     */
    public Builder withMetric(CuvsDistanceType metric) {
      Objects.requireNonNull(metric, "metric");
      if (!SUPPORTED_METRICS.contains(metric)) {
        throw new IllegalArgumentException(
            "Unsupported brute-force metric " + metric + "; supported: " + SUPPORTED_METRICS);
      }
      this.metric = metric;
      return this;
    }

    /**
     * Builds an instance of {@link BruteForceIndexParams}.
     *
     * @return an instance of {@link BruteForceIndexParams}
     */
    public BruteForceIndexParams build() {
      return new BruteForceIndexParams(numWriterThreads, metric);
    }
  }
}
