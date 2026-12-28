/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package com.nvidia.cuvs;

import static com.carrotsearch.randomizedtesting.RandomizedTest.assumeTrue;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import com.nvidia.cuvs.CagraIndexParams.CuvsDistanceType;
import com.nvidia.cuvs.spi.CuVSProvider;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.Comparator;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.function.Consumer;
import java.util.function.LongToIntFunction;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

public class BruteForceAndSearchIT extends CuVSTestCase {

  @Before
  public void setup() {
    assumeTrue("not supported on " + System.getProperty("os.name"), isLinuxSupportedArch());
    CuVSProvider.provider().enableRMMPooledMemory(10, 60);
  }

  @After
  public void cleanup() {
    CuVSProvider.provider().resetRMMPooledMemory();
  }

  // Sample data and query
  private static final float[][] dataset = {
    {0.74021935f, 0.9209938f},
    {0.03902049f, 0.9689629f},
    {0.92514056f, 0.4463501f},
    {0.6673192f, 0.10993068f}
  };
  private static final float[][] queries = {
    {0.48216683f, 0.0428398f},
    {0.5084142f, 0.6545497f},
    {0.51260436f, 0.2643005f},
    {0.05198065f, 0.5789965f}
  };

  private static void indexAndQueryOnce(
      CuVSResources resources, BruteForceQuery cuvsQuery, List<Map<Integer, Float>> expectedResults)
      throws Throwable {
    indexAndQueryOnce(
        resources,
        new BruteForceIndexParams.Builder().withNumWriterThreads(32).build(),
        cuvsQuery,
        actual -> checkResults(expectedResults, actual));
  }

  /**
   * Builds an index, serializes and reloads it, and passes the results of searching both the
   * reloaded and the original index to {@code check}.
   */
  private static void indexAndQueryOnce(
      CuVSResources resources,
      BruteForceIndexParams indexParams,
      BruteForceQuery cuvsQuery,
      Consumer<List<Map<Integer, Float>>> check)
      throws Throwable {
    // Create the index with the dataset
    try (BruteForceIndex index =
        BruteForceIndex.newBuilder(resources)
            .withDataset(dataset)
            .withIndexParams(indexParams)
            .build()) {

      // Saving the index on to the disk.
      Path indexFile = Path.of(UUID.randomUUID() + ".bf");
      try {
        try (var outputStream = Files.newOutputStream(indexFile)) {
          index.serialize(outputStream);
        }

        // Loading a BRUTEFORCE index from disk.
        try (var inputStream = Files.newInputStream(indexFile);
            BruteForceIndex loadedIndex =
                BruteForceIndex.newBuilder(resources).from(inputStream).build()) {

          // search the loaded index
          SearchResults results = loadedIndex.search(cuvsQuery);
          check.accept(results.getResults());

          // search the first index
          results = index.search(cuvsQuery);
          check.accept(results.getResults());
        }
      } finally {
        Files.deleteIfExists(indexFile);
      }
    }
  }

  /**
   * A basic test that checks the whole flow - from indexing to search.
   */
  @Test
  public void testIndexingAndSearchingFlow() throws Throwable {
    // Expected search results
    final List<Map<Integer, Float>> expectedResults =
        List.of(
            Map.of(3, 0.038782537f, 2, 0.35904616f, 0, 0.83774555f),
            Map.of(0, 0.12472606f, 2, 0.21700788f, 1, 0.3191862f),
            Map.of(3, 0.047766685f, 2, 0.20332813f, 0, 0.48305476f),
            Map.of(1, 0.15224183f, 0, 0.5906347f, 3, 0.5986643f));
    for (int j = 0; j < 10; j++) {

      try (CuVSResources resources = CheckedCuVSResources.create()) {
        BruteForceQuery cuvsQuery =
            new BruteForceQuery.Builder(resources)
                .withTopK(3)
                .withQueryVectors(queries)
                .withMapping(SearchResults.IDENTITY_MAPPING)
                .build();
        indexAndQueryOnce(resources, cuvsQuery, expectedResults);
      }
    }
  }

  @Test
  public void testIndexingAndSearchingWithFiltering() throws Throwable {
    final BitSet prefilter = new BitSet();
    prefilter.set(0);
    prefilter.set(1);
    prefilter.clear(2);
    prefilter.set(3);

    final List<Map<Integer, Float>> expectedResultsWithFiltering =
        List.of(
            Map.of(0, 0.83774555f, 1, 1.0540828f, 3, 0.038782537f),
            Map.of(0, 0.12472606f, 1, 0.3191862f, 3, 0.32186073f),
            Map.of(0, 0.48305476f, 1, 0.7208309f, 3, 0.047766685f),
            Map.of(0, 0.5906347f, 1, 0.15224195f, 3, 0.5986643f));

    for (int j = 0; j < 10; j++) {
      try (CuVSResources resources = CheckedCuVSResources.create()) {
        BruteForceQuery cuvsQuery =
            new BruteForceQuery.Builder(resources)
                .withTopK(3)
                .withQueryVectors(queries)
                .withPrefilters(
                    new BitSet[] {prefilter, prefilter, prefilter, prefilter}, dataset.length)
                .withMapping(SearchResults.IDENTITY_MAPPING)
                .build();
        indexAndQueryOnce(resources, cuvsQuery, expectedResultsWithFiltering);
      }
    }
  }

  /**
   * Builds with each metric that a dense float index is commonly searched with and checks the
   * neighbors, their order and their distances against an exact computation, also after a
   * serialization round trip, which must keep the metric.
   */
  @Test
  public void testMetrics() throws Throwable {
    for (CuvsDistanceType metric : BRUTE_FORCE_METRICS) {
      checkMetric(metric, 3, null);
    }
  }

  /**
   * Asks for more neighbors than the index has rows, so the search pads the results. The padding
   * must not show up as results.
   */
  @Test
  public void testMetricsWithTopKAboveRowCount() throws Throwable {
    for (CuvsDistanceType metric : BRUTE_FORCE_METRICS) {
      checkMetric(metric, dataset.length + 2, null);
    }
  }

  /**
   * Filters out all but two documents and asks for three, so one result slot stays empty. Empty
   * slots carry the farthest possible distance, which is the lowest float for InnerProduct, and
   * must not show up as results.
   */
  @Test
  public void testMetricsWithFilterLeavingEmptySlots() throws Throwable {
    BitSet prefilter = new BitSet(dataset.length);
    prefilter.set(0);
    prefilter.set(3);
    for (CuvsDistanceType metric : BRUTE_FORCE_METRICS) {
      checkMetric(metric, 3, prefilter);
    }
  }

  @Test
  public void testDefaultMetricIsL2Expanded() {
    assertEquals(
        CuvsDistanceType.L2Expanded, new BruteForceIndexParams.Builder().build().getMetric());
  }

  /**
   * The other metrics fail in a filtered search, need a metric argument the API does not take, or
   * are not supported by brute force at all, so the builder rejects them up front.
   */
  @Test
  public void testUnsupportedMetricsAreRejected() {
    var unsupported = EnumSet.complementOf(EnumSet.copyOf(BRUTE_FORCE_METRICS));
    assertTrue(unsupported.contains(CuvsDistanceType.LpUnexpanded));
    assertTrue(unsupported.contains(CuvsDistanceType.L2SqrtExpanded));
    for (CuvsDistanceType metric : unsupported) {
      var builder = new BruteForceIndexParams.Builder();
      var e = assertThrows(IllegalArgumentException.class, () -> builder.withMetric(metric));
      assertTrue(e.getMessage(), e.getMessage().contains(metric.name()));
    }
    assertThrows(
        NullPointerException.class, () -> new BruteForceIndexParams.Builder().withMetric(null));
  }

  private static void checkMetric(CuvsDistanceType metric, int topK, BitSet prefilter)
      throws Throwable {
    List<Map<Integer, Float>> expected = exactTopK(metric, topK, prefilter);
    BruteForceIndexParams indexParams =
        new BruteForceIndexParams.Builder().withNumWriterThreads(32).withMetric(metric).build();
    try (CuVSResources resources = CheckedCuVSResources.create()) {
      BruteForceQuery.Builder queryBuilder =
          new BruteForceQuery.Builder(resources)
              .withTopK(topK)
              .withQueryVectors(queries)
              .withMapping(SearchResults.IDENTITY_MAPPING);
      if (prefilter != null) {
        queryBuilder.withPrefilters(new BitSet[] {prefilter}, dataset.length);
      }
      indexAndQueryOnce(
          resources,
          indexParams,
          queryBuilder.build(),
          actual -> {
            checkResults(expected, actual);
            for (int q = 0; q < expected.size(); q++) {
              assertEquals(
                  metric + ": result order of query " + q,
                  new ArrayList<>(expected.get(q).keySet()),
                  new ArrayList<>(actual.get(q).keySet()));
            }
          });
    }
  }

  /**
   * Returns, for each query, the {@code topK} nearest documents that pass {@code prefilter},
   * closest first, with their distances in {@code metric}.
   */
  private static List<Map<Integer, Float>> exactTopK(
      CuvsDistanceType metric, int topK, BitSet prefilter) {
    List<Map<Integer, Float>> expected = new ArrayList<>();
    for (float[] query : queries) {
      Map<Integer, Double> distances = new LinkedHashMap<>();
      for (int doc = 0; doc < dataset.length; doc++) {
        if (prefilter == null || prefilter.get(doc)) {
          distances.put(doc, exactDistance(metric, query, dataset[doc]));
        }
      }
      Comparator<Map.Entry<Integer, Double>> closestFirst = Map.Entry.comparingByValue();
      if (metric == CuvsDistanceType.InnerProduct) {
        closestFirst = closestFirst.reversed();
      }
      Map<Integer, Float> topKOfQuery = new LinkedHashMap<>();
      distances.entrySet().stream()
          .sorted(closestFirst)
          .limit(topK)
          .forEach(e -> topKOfQuery.put(e.getKey(), e.getValue().floatValue()));
      expected.add(topKOfQuery);
    }
    return expected;
  }

  /**
   * Test for the prefilter buffer under-allocation.
   */
  @Test
  public void testPrefilterWithTrailingZeroWords() throws Throwable {
    // 128 documents => the concatenated bitmap spans multiple 64-bit words. Each document i sits at
    // (i, 0), so document i is at squared-L2 distance (i - 64)^2 from the query below.
    int numDocs = 128;
    float[][] largeDataset = new float[numDocs][2];
    for (int i = 0; i < numDocs; i++) {
      largeDataset[i] = new float[] {i, 0.0f};
    }
    // Query sits on the (excluded) nearest document id 64; the only allowed document, id 0, is the
    // farthest of all - so any leaked document from the corrupted high words would displace it.
    float[][] localQueries = {{64.0f, 0.0f}};

    // Allow only document 0. All higher bits are 0, so BitSet.toLongArray() drops the trailing
    // words covering documents 64..127 - exactly the region the buggy copy fills from adjacent host
    // memory.
    BitSet prefilter = new BitSet(numDocs);
    prefilter.set(0);

    // id 0 is at squared-L2 distance 64^2 = 4096 from the query.
    List<Map<Integer, Float>> expected = List.of(Map.of(0, 4096.0f));

    BruteForceIndexParams indexParams =
        new BruteForceIndexParams.Builder().withNumWriterThreads(32).build();

    for (int j = 0; j < 20; j++) {
      try (CuVSResources resources = CheckedCuVSResources.create();
          BruteForceIndex index =
              BruteForceIndex.newBuilder(resources)
                  .withDataset(largeDataset)
                  .withIndexParams(indexParams)
                  .build()) {
        BruteForceQuery cuvsQuery =
            new BruteForceQuery.Builder(resources)
                .withTopK(1)
                .withQueryVectors(localQueries)
                .withPrefilters(new BitSet[] {prefilter}, numDocs)
                .withMapping(SearchResults.IDENTITY_MAPPING)
                .build();

        // With the bug, an excluded high-index document (closer than id 0) can appear here.
        SearchResults results = index.search(cuvsQuery);
        checkResults(expected, results.getResults());
      }
    }
  }

  @Test
  public void testIndexingAndSearchingWithFunctionMapping() throws Throwable {
    // Expected search results
    final List<Map<Integer, Float>> expectedResults =
        List.of(
            Map.of(0, 0.038782537f, 3, 0.35904616f, 1, 0.83774555f),
            Map.of(1, 0.12472606f, 3, 0.21700788f, 2, 0.3191862f),
            Map.of(0, 0.047766685f, 3, 0.20332813f, 1, 0.48305476f),
            Map.of(2, 0.15224183f, 1, 0.5906347f, 0, 0.5986643f));
    LongToIntFunction rotate = l -> (int) ((l + 1) % dataset.length);

    for (int j = 0; j < 10; j++) {
      try (CuVSResources resources = CheckedCuVSResources.create()) {
        BruteForceQuery cuvsQuery =
            new BruteForceQuery.Builder(resources)
                .withTopK(3)
                .withQueryVectors(queries)
                .withMapping(rotate)
                .build();
        indexAndQueryOnce(resources, cuvsQuery, expectedResults);
      }
    }
  }

  @Test
  public void testIndexingAndSearchingWithListMapping() throws Throwable {
    // Expected search results
    final List<Map<Integer, Float>> expectedResults =
        List.of(
            Map.of(1, 0.038782537f, 2, 0.35904616f, 4, 0.83774555f),
            Map.of(4, 0.12472606f, 2, 0.21700788f, 3, 0.3191862f),
            Map.of(1, 0.047766685f, 2, 0.20332813f, 4, 0.48305476f),
            Map.of(3, 0.15224183f, 4, 0.5906347f, 1, 0.5986643f));
    var mappings = List.of(4, 3, 2, 1);
    LongToIntFunction rotate = SearchResults.mappingsFromList(mappings);

    for (int j = 0; j < 10; j++) {
      try (CuVSResources resources = CheckedCuVSResources.create()) {
        BruteForceQuery cuvsQuery =
            new BruteForceQuery.Builder(resources)
                .withTopK(3)
                .withQueryVectors(queries)
                .withMapping(rotate)
                .build();
        indexAndQueryOnce(resources, cuvsQuery, expectedResults);
      }
    }
  }
}
