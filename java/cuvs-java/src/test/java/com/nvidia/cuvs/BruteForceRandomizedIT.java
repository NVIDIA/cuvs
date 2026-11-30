/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package com.nvidia.cuvs;

import static com.carrotsearch.randomizedtesting.RandomizedTest.assumeTrue;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import com.carrotsearch.randomizedtesting.RandomizedRunner;
import com.nvidia.cuvs.CagraIndexParams.CuvsDistanceType;
import com.nvidia.cuvs.spi.CuVSProvider;
import java.lang.invoke.MethodHandles;
import java.util.Arrays;
import java.util.BitSet;
import java.util.Map;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

@RunWith(RandomizedRunner.class)
public class BruteForceRandomizedIT extends CuVSTestCase {

  private static final Logger log = LoggerFactory.getLogger(MethodHandles.lookup().lookupClass());

  @Before
  public void setup() {
    assumeTrue(isLinuxSupportedArch());
    initializeRandom();
    log.trace("Random context initialized for test.");
    CuVSProvider.provider().enableRMMPooledMemory(10, 60);
  }

  @After
  public void cleanup() {
    CuVSProvider.provider().resetRMMPooledMemory();
  }

  @Test
  public void testResultsTopKWithRandomValues() throws Throwable {
    boolean useNativeMemoryDatasets[] = {true, false};
    for (int i = 0; i < 10; i++) {
      for (boolean use : useNativeMemoryDatasets) {
        tmpResultsTopKWithRandomValues(use);
      }
    }
  }

  private void tmpResultsTopKWithRandomValues(boolean useNativeMemoryDataset) throws Throwable {
    int DATASET_SIZE_LIMIT = 10_000;
    int DIMENSIONS_LIMIT = 2048;
    int NUM_QUERIES_LIMIT = 10;
    int TOP_K_LIMIT = 64; // nocommit This fails beyond 64

    int datasetSize = random.nextInt(DATASET_SIZE_LIMIT) + 1;
    int dimensions = random.nextInt(DIMENSIONS_LIMIT) + 1;
    int numQueries = random.nextInt(NUM_QUERIES_LIMIT) + 1;
    int topK = Math.min(random.nextInt(TOP_K_LIMIT) + 1, datasetSize);
    boolean usePrefilter = random.nextBoolean();
    CuvsDistanceType metric = BRUTE_FORCE_METRICS.get(random.nextInt(BRUTE_FORCE_METRICS.size()));
    if (datasetSize < topK) datasetSize = topK;

    BitSet[] prefilters = null;
    if (usePrefilter) {
      prefilters = new BitSet[numQueries];
      for (int i = 0; i < numQueries; i++) {
        BitSet randomFilter = new BitSet(datasetSize);
        for (int j = 0; j < datasetSize; j++) {
          randomFilter.set(j, random.nextBoolean());
        }
        prefilters[i] = randomFilter;
      }
    }

    // Generate a random dataset
    float[][] vectors = generateData(random, datasetSize, dimensions);

    // Generate random query vectors
    float[][] queries = generateData(random, numQueries, dimensions);

    log.debug("Dataset size: {}x{}", datasetSize, dimensions);
    log.debug("Query size: {}x{}", numQueries, dimensions);
    log.debug("TopK: {}", topK);
    log.debug("Metric: {}", metric);
    log.debug("Use native memory dataset? " + useNativeMemoryDataset);

    // Debugging: Log dataset and queries
    if (log.isDebugEnabled()) {
      log.debug("Dataset:");
      for (float[] row : vectors) {
        log.debug(java.util.Arrays.toString(row));
      }
      log.debug("Queries:");
      for (float[] query : queries) {
        log.debug(java.util.Arrays.toString(query));
      }
    }
    // Sanity checks
    assert vectors.length > 0 : "Dataset is empty.";
    assert queries.length > 0 : "Queries are empty.";
    assert dimensions > 0 : "Invalid dimensions.";
    assert topK > 0 && topK <= datasetSize : "Invalid topK value.";

    // Create CuVS index and query
    try (CuVSResources resources = CheckedCuVSResources.create()) {

      BruteForceQuery query =
          new BruteForceQuery.Builder(resources)
              .withTopK(topK)
              .withQueryVectors(queries)
              .withPrefilters(prefilters, vectors.length)
              .build();

      BruteForceIndexParams indexParams =
          new BruteForceIndexParams.Builder().withNumWriterThreads(32).withMetric(metric).build();

      BruteForceIndex index;
      if (useNativeMemoryDataset) {
        var datasetBuilder =
            CuVSMatrix.hostBuilder(vectors.length, vectors[0].length, CuVSMatrix.DataType.FLOAT);
        for (float[] v : vectors) {
          datasetBuilder.addVector(v);
        }
        index =
            BruteForceIndex.newBuilder(resources)
                .withDataset(datasetBuilder.build())
                .withIndexParams(indexParams)
                .build();
      } else {
        index =
            BruteForceIndex.newBuilder(resources)
                .withDataset(vectors)
                .withIndexParams(indexParams)
                .build();
      }

      log.trace("Index built successfully. Executing search...");
      SearchResults results = index.search(query);

      checkAgainstExact(metric, results, vectors, queries, prefilters, topK);
    }
  }

  /**
   * Checks each query's results against distances computed in double: every result passes the
   * filter, is reported with its true distance, is at least as close as the true k-th neighbor,
   * and comes in closest-first order; and the search returns min(topK, rows passing the filter)
   * results. Comparing distances rather than ids keeps the check stable under ties.
   */
  private static void checkAgainstExact(
      CuvsDistanceType metric,
      SearchResults results,
      float[][] vectors,
      float[][] queries,
      BitSet[] prefilters,
      int topK) {
    // InnerProduct is the only supported metric where a larger value is closer.
    int closer = metric == CuvsDistanceType.InnerProduct ? -1 : 1;
    for (int q = 0; q < queries.length; q++) {
      float[] query = queries[q];
      BitSet filter = prefilters == null ? null : prefilters[q];
      double[] exact = new double[vectors.length];
      double[] passing = new double[vectors.length];
      int numPassing = 0;
      for (int i = 0; i < vectors.length; i++) {
        exact[i] = exactDistance(metric, query, vectors[i]);
        if (filter == null || filter.get(i)) {
          passing[numPassing++] = closer * exact[i];
        }
      }
      Arrays.sort(passing, 0, numPassing);
      int expectedCount = Math.min(topK, numPassing);

      Map<Integer, Float> result = results.getResults().get(q);
      assertEquals(metric + ": result count of query " + q, expectedCount, result.size());
      double previous = Double.NEGATIVE_INFINITY;
      for (Map.Entry<Integer, Float> e : result.entrySet()) {
        int id = e.getKey();
        String what = metric + ": query " + q + ", id " + id;
        assertTrue(what + " out of range", id >= 0 && id < vectors.length);
        assertTrue(what + " filtered out", filter == null || filter.get(id));
        double tolerance = tolerance(metric, query, vectors[id]);
        assertEquals(what + " distance", exact[id], e.getValue(), tolerance);
        assertTrue(
            what + " is farther than the k-th neighbor",
            closer * exact[id] <= passing[expectedCount - 1] + tolerance);
        assertTrue(what + " out of order", closer * e.getValue() >= previous - tolerance);
        previous = closer * e.getValue();
      }
    }
  }

  /**
   * How far a float32 GPU distance may be from the exact one. L2Expanded and InnerProduct are
   * computed from dot products and norms, so their error scales with the vectors' magnitude, not
   * with the distance.
   */
  private static double tolerance(CuvsDistanceType metric, float[] a, float[] b) {
    double normA = 0, normB = 0;
    for (int i = 0; i < a.length; i++) {
      normA += (double) a[i] * a[i];
      normB += (double) b[i] * b[i];
    }
    return switch (metric) {
      case L2Expanded -> 1e-4 * (normA + normB);
      case InnerProduct -> 1e-4 * Math.sqrt(normA * normB);
      default -> 1e-4;
    };
  }
}
