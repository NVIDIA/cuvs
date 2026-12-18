/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package com.nvidia.cuvs;

/**
 * Parameters for product quantizer (PQ) training. Pass an instance to
 * {@link CagraIndex#makePqDataset(CagraIndex.PaddedDatasetHandle, ProductQuantizerParams)} to
 * control how a CAGRA-Q dataset is compressed. Instances are immutable; create one with a
 * {@link Builder}.
 */
public class ProductQuantizerParams {
  private final int pqBits;
  private final int pqDim;
  private final boolean useSubspaces;
  private final boolean useVq;
  private final int vqNCenters;
  private final int kmeansNIters;
  private final int maxTrainPointsPerPqCode;
  private final int maxTrainPointsPerVqCluster;

  private ProductQuantizerParams(Builder builder) {
    this.pqBits = builder.pqBits;
    this.pqDim = builder.pqDim;
    this.useSubspaces = builder.useSubspaces;
    this.useVq = builder.useVq;
    this.vqNCenters = builder.vqNCenters;
    this.kmeansNIters = builder.kmeansNIters;
    this.maxTrainPointsPerPqCode = builder.maxTrainPointsPerPqCode;
    this.maxTrainPointsPerVqCluster = builder.maxTrainPointsPerVqCluster;
  }

  /**
   * Gets the bit length of the vector element after compression by PQ.
   *
   * @return the bit length of the vector element after compression by PQ
   */
  public int getPqBits() {
    return pqBits;
  }

  /**
   * Gets the dimensionality of the vector after compression by PQ. When zero, an optimal value is
   * selected using a heuristic.
   *
   * @return the dimensionality of the vector after compression by PQ
   */
  public int getPqDim() {
    return pqDim;
  }

  /**
   * Gets whether one PQ codebook is used for each subspace. When false, a single PQ codebook is
   * used.
   *
   * @return true if PQ uses one codebook per subspace
   */
  public boolean getUseSubspaces() {
    return useSubspaces;
  }

  /**
   * Gets whether vector quantization (VQ, using k-means) is applied before PQ. When false, only
   * product quantization is used.
   *
   * @return true if VQ is used before PQ
   */
  public boolean getUseVq() {
    return useVq;
  }

  /**
   * Gets the vector quantization (VQ) codebook size, the number of "coarse cluster centers". When
   * zero, an optimal value is selected using a heuristic. When one, only product quantization is
   * used.
   *
   * @return the VQ codebook size
   */
  public int getVqNCenters() {
    return vqNCenters;
  }

  /**
   * Gets the number of iterations searching for k-means centers, in both the VQ and PQ phases.
   *
   * @return the number of k-means iterations
   */
  public int getKmeansNIters() {
    return kmeansNIters;
  }

  /**
   * Gets the maximum number of data points used per PQ code when training the PQ codebook. More
   * points can improve codebook quality but increase build time.
   *
   * @return the maximum number of training points per PQ code
   */
  public int getMaxTrainPointsPerPqCode() {
    return maxTrainPointsPerPqCode;
  }

  /**
   * Gets the maximum number of data points used per VQ cluster when training the VQ codebook.
   *
   * @return the maximum number of training points per VQ cluster
   */
  public int getMaxTrainPointsPerVqCluster() {
    return maxTrainPointsPerVqCluster;
  }

  /** Builder configures and creates an instance of {@link ProductQuantizerParams}. */
  public static class Builder {
    private int pqBits = 8;
    private int pqDim = 0;
    private boolean useSubspaces = true;
    private boolean useVq = false;
    private int vqNCenters = 0;
    private int kmeansNIters = 25;
    private int maxTrainPointsPerPqCode = 256;
    private int maxTrainPointsPerVqCluster = 1024;

    /** Creates a builder with the default parameter values. */
    public Builder() {}

    /**
     * Sets the bit length of the vector element after compression by PQ. Possible values are in
     * [4, 16]. Fewer bits give a smaller index and faster search but lower recall. Defaults to 8.
     *
     * @param value the bit length of the vector element after compression by PQ
     * @return this builder
     */
    public Builder withPqBits(int value) {
      this.pqBits = value;
      return this;
    }

    /**
     * Sets the dimensionality of the vector after compression by PQ. When zero, an optimal value is
     * selected using a heuristic. The dataset dimension must be a multiple of this value. Defaults
     * to 0.
     *
     * @param value the dimensionality of the vector after compression by PQ
     * @return this builder
     */
    public Builder withPqDim(int value) {
      this.pqDim = value;
      return this;
    }

    /**
     * Sets whether to use one PQ codebook for each subspace. When false, a single PQ codebook is
     * used. Defaults to true.
     *
     * @param value whether to use one PQ codebook per subspace
     * @return this builder
     */
    public Builder withUseSubspaces(boolean value) {
      this.useSubspaces = value;
      return this;
    }

    /**
     * Sets whether to apply vector quantization (VQ, using k-means) before PQ. When false, only
     * product quantization is used. Defaults to false.
     *
     * @param value whether to use VQ before PQ
     * @return this builder
     */
    public Builder withUseVq(boolean value) {
      this.useVq = value;
      return this;
    }

    /**
     * Sets the vector quantization (VQ) codebook size, the number of "coarse cluster centers". When
     * zero, an optimal value is selected using a heuristic. When one, only product quantization is
     * used. Defaults to 0.
     *
     * @param value the VQ codebook size
     * @return this builder
     */
    public Builder withVqNCenters(int value) {
      this.vqNCenters = value;
      return this;
    }

    /**
     * Sets the number of iterations searching for k-means centers, in both the VQ and PQ phases.
     * Defaults to 25.
     *
     * @param value the number of k-means iterations
     * @return this builder
     */
    public Builder withKmeansNIters(int value) {
      this.kmeansNIters = value;
      return this;
    }

    /**
     * Sets the maximum number of data points used per PQ code when training the PQ codebook. More
     * points can improve codebook quality but increase build time. Defaults to 256.
     *
     * @param value the maximum number of training points per PQ code
     * @return this builder
     */
    public Builder withMaxTrainPointsPerPqCode(int value) {
      this.maxTrainPointsPerPqCode = value;
      return this;
    }

    /**
     * Sets the maximum number of data points used per VQ cluster when training the VQ codebook.
     * Defaults to 1024.
     *
     * @param value the maximum number of training points per VQ cluster
     * @return this builder
     */
    public Builder withMaxTrainPointsPerVqCluster(int value) {
      this.maxTrainPointsPerVqCluster = value;
      return this;
    }

    /**
     * Builds a {@link ProductQuantizerParams} with the values set on this builder.
     *
     * @return a new {@link ProductQuantizerParams}
     */
    public ProductQuantizerParams build() {
      return new ProductQuantizerParams(this);
    }
  }
}
