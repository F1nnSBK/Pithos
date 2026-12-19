package org.pithos;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

class PithosContainerTest {

    @Test
    void testSingleFileContainerRoundtrip(@TempDir Path tempDir) throws IOException {
        Path containerPath = tempDir.resolve("test_collection.pithos");
        int dimension = 128;
        int[] tiers = { 64, 128 };
        int numRecords = 500;

        Random rng = new Random(42);
        List<VectorRecord> records = new ArrayList<>(numRecords);
        for (int i = 0; i < numRecords; i++) {
            float[] vec = new float[dimension];
            float norm = 0.0f;
            for (int d = 0; d < dimension; d++) {
                vec[d] = rng.nextFloat() * 2.0f - 1.0f;
                norm += vec[d] * vec[d];
            }
            norm = (float) Math.sqrt(norm);
            for (int d = 0; d < dimension; d++) {
                vec[d] /= norm;
            }
            records.add(new VectorRecord(1000L + i, vec));
        }

        String userMetadata = "{\"collection\": \"cats_vs_dogs\", \"encoder\": \"dinov3\", \"version\": 1}";
        byte[] payload = "arbitrary_binary_metadata_payload_12345".getBytes();

        // 1. Write single-file container
        PithosContainer.writeContainer(
                containerPath,
                dimension,
                tiers,
                records,
                PithosContainer.METRIC_COSINE,
                0, // 1-bit
                VectorDb.SIDECAR_FP8,
                payload,
                "raw",
                userMetadata);

        assertTrue(Files.exists(containerPath));
        assertTrue(PithosContainer.isPithosContainer(containerPath));

        // 2. Load via FlatIndex.mapFile
        FlatIndex index = FlatIndex.mapFile(containerPath.toString(), null, 0);
        assertNotNull(index);
        assertEquals(dimension, index.getDimension());
        assertEquals(numRecords, index.size());
        assertTrue(index.isSingleFileContainer());
        assertNotNull(index.getUserMetadataJson());
        assertTrue(index.getUserMetadataJson().contains("cats_vs_dogs"));
        assertNotNull(index.getMetadataPayloadSegment());
        assertEquals(payload.length, index.getMetadataPayloadSegment().byteSize());

        // 3. Search single-file container
        float[] query = records.get(0).vector();
        Index.SearchResult result = index.search(query, 5).get(0);
        assertNotNull(result);
        assertEquals(1000L, result.id()); // Exact match for top 1

        index.close();
    }

    @Test
    void testSingleFileContainerFP16And2BitQJL(@TempDir Path tempDir) throws IOException {
        Path containerPath = tempDir.resolve("qjl_fp16.pithos");
        int dimension = 64;
        int[] tiers = { 64 };
        int numRecords = 100;

        Random rng = new Random(1337);
        List<VectorRecord> records = new ArrayList<>(numRecords);
        for (int i = 0; i < numRecords; i++) {
            float[] vec = new float[dimension];
            for (int d = 0; d < dimension; d++) {
                vec[d] = (float) rng.nextGaussian();
            }
            records.add(new VectorRecord(5000L + i, vec));
        }

        PithosContainer.writeContainer(
                containerPath,
                dimension,
                tiers,
                records,
                PithosContainer.METRIC_L2,
                1, // 2-bit QJL
                VectorDb.SIDECAR_FP16,
                null,
                null,
                "{\"metric\": \"l2\"}");

        assertTrue(PithosContainer.isPithosContainer(containerPath));

        FlatIndex index = FlatIndex.mapFile(containerPath.toString(), null, 0);
        assertNotNull(index);
        assertEquals(numRecords, index.size());
        assertEquals(VectorDb.SIDECAR_FP16, index.getSidecarMode());

        float[] query = records.get(10).vector();
        Index.SearchResult top = index.search(query, 1).get(0);
        assertEquals(5010L, top.id());

        index.close();
    }

    @Test
    void testGate0PrefixRoutingVerification(@TempDir Path tempDir) throws IOException {
        Path containerPath = tempDir.resolve("prefix_routing_test.pithos");
        int dimension = 128;
        int[] tiers = { 64, 128 };
        int numRecords = 2000;

        Random rng = new Random(999);
        List<VectorRecord> records = new ArrayList<>(numRecords);
        for (int i = 0; i < numRecords; i++) {
            float[] vec = new float[dimension];
            float norm = 0.0f;
            for (int d = 0; d < dimension; d++) {
                vec[d] = rng.nextFloat() * 2.0f - 1.0f;
                norm += vec[d] * vec[d];
            }
            norm = (float) Math.sqrt(norm);
            for (int d = 0; d < dimension; d++) {
                vec[d] /= norm;
            }
            records.add(new VectorRecord(10000L + i, vec));
        }

        // Write single-file container with prefix table
        PithosContainer.writeContainer(
                containerPath,
                dimension,
                tiers,
                records,
                PithosContainer.METRIC_COSINE,
                0, // 1-bit
                VectorDb.SIDECAR_FP8,
                null,
                null,
                "{\"test\": \"gate0_prefix_routing\"}");

        assertTrue(Files.exists(containerPath));

        // Map container
        FlatIndex index = FlatIndex.mapFile(containerPath.toString(), null, 0);
        assertNotNull(index);
        assertTrue(index.hasPrefixTable(), "Prefix table must be active");
        assertNotNull(index.getPrefixOffsetsSegment());
        assertNotNull(index.getPrefixPostingsSegment());
        assertEquals(PithosContainer.MIH_OFFSETS_BYTES, index.getPrefixOffsetsSegment().byteSize());
        assertEquals(numRecords * 4L * PithosContainer.NUM_MIH_CHUNKS, index.getPrefixPostingsSegment().byteSize());

        // Batch search across multiple queries
        float[][] queries = new float[10][dimension];
        for (int q = 0; q < 10; q++) {
            queries[q] = records.get(q * 50).vector();
        }

        List<Index.SearchResult>[] batchResults = index.batchSearch(queries, 5);
        assertEquals(10, batchResults.length);
        for (int q = 0; q < 10; q++) {
            assertNotNull(batchResults[q]);
            assertFalse(batchResults[q].isEmpty());
            assertEquals(10000L + (q * 50), batchResults[q].get(0).id(), "Exact top 1 match must be found");
        }

        index.close();
    }

    @Test
    void testSub64BitTiersAndMihRouting(@TempDir Path tempDir) throws IOException {
        Path containerPath = tempDir.resolve("sub64_tiers.pithos");
        int dimension = 128;
        int[] tiers = { 32, 64, 96, 128 };
        int numRecords = 2500;

        Random rng = new Random(2026);
        List<VectorRecord> records = new ArrayList<>(numRecords);
        for (int i = 0; i < numRecords; i++) {
            float[] vec = new float[dimension];
            float norm = 0.0f;
            for (int d = 0; d < dimension; d++) {
                vec[d] = (float) rng.nextGaussian();
                norm += vec[d] * vec[d];
            }
            norm = (float) Math.sqrt(norm);
            for (int d = 0; d < dimension; d++) {
                vec[d] /= norm;
            }
            records.add(new VectorRecord(20000L + i, vec));
        }

        PithosContainer.writeContainer(
                containerPath,
                dimension,
                tiers,
                records,
                PithosContainer.METRIC_COSINE,
                0, // 1-bit
                VectorDb.SIDECAR_FP4,
                null,
                null,
                "{\"test\": \"sub64_tiers\"}");

        FlatIndex index = FlatIndex.mapFile(containerPath.toString(), null, 0);
        assertNotNull(index);
        assertTrue(index.isSidecarInWhtSpace(), "New FP4 container sidecar must be tagged in WHT space");

        for (int q = 0; q < 20; q++) {
            int targetIdx = q * 100;
            List<Index.SearchResult> res = index.search(records.get(targetIdx).vector(), 5);
            assertFalse(res.isEmpty());
            assertEquals(20000L + targetIdx, res.get(0).id(),
                    "Sub-64-bit tiers + WHT-FP4 sidecar must find exact vector at query " + q);
        }

        index.setPrefixRoutingMinSize(2048L);
        for (int q = 0; q < 20; q++) {
            int targetIdx = q * 100;
            List<Index.SearchResult> res = index.search(records.get(targetIdx).vector(), 5);
            assertFalse(res.isEmpty());
            assertEquals(20000L + targetIdx, res.get(0).id(),
                    "Sub-64-bit tiers + explicit Gate-0 MIH routing must find exact vector at query " + q);
        }

        index.close();
    }

    @Test
    void testTransformOperatorUnsortedPrefixEnergyAndBackProject() {
        // 1. Verify computeCumulativeEnergy preserves coordinate prefix order (no global eigenvalue sort)
        // Row 0 has energy 1^2 = 1; Row 1 has energy 3^2 = 9. Total = 10.
        // Unsorted prefix energy at k=0 must be 1/10 = 0.1f (NOT 9/10 = 0.9f as sorted SVD would yield).
        float[] weights = new float[] {
                1.0f, 0.0f,
                0.0f, 3.0f
        };
        float[] cumEnergy = TransformOperator.computeCumulativeEnergy(weights, 2, 2);
        assertEquals(2, cumEnergy.length);
        assertEquals(0.1f, cumEnergy[0], 1e-5f, "Cumulative energy must reflect actual coordinate prefix 0");
        assertEquals(1.0f, cumEnergy[1], 1e-5f);

        // 2. Verify preconditionAndRotate + backProject is an exact orthogonal inverse
        // Test both power-of-two blocks (tiers = {32, 64, 128}) and non-power-of-two Kronecker blocks (tiers = {50, 100})
        int[][] tierConfigs = {
                { 32, 64, 96, 128 },
                { 50, 100 }
        };
        Random rng = new Random(77);
        for (int[] tiers : tierConfigs) {
            int dim = tiers[tiers.length - 1];
            TransformOperator op = new TransformOperator(dim, tiers);
            float[] x = new float[dim];
            float normX = 0.0f;
            for (int i = 0; i < dim; i++) {
                x[i] = (float) rng.nextGaussian();
                normX += x[i] * x[i];
            }
            float[] z = op.preconditionAndRotate(x);
            float normZ = 0.0f;
            for (int i = 0; i < dim; i++) {
                normZ += z[i] * z[i];
            }
            assertEquals(normX, normZ, 1e-3f, "Orthogonal rotation must preserve L2 norm squared for dim=" + dim);

            float[] xRec = op.backProject(z);
            for (int i = 0; i < dim; i++) {
                assertEquals(x[i], xRec[i], 1e-4f, "backProject(preconditionAndRotate(x)) mismatch at dim=" + dim + " i=" + i);
            }
        }
    }

    @Test
    void testDecoupledRoutingMeanHighRecallOnAnisotropicVectors(@TempDir Path tempDir) throws IOException {
        int dim = 384;
        int[] tiers = { 64, 128, 256, 384 };
        int numDb = 5000;
        int numQueries = 50;
        int k = 10;

        Random rng = new Random(12345);
        float[] meanShift = new float[dim];
        for (int d = 0; d < dim; d++) {
            meanShift[d] = (float) (rng.nextGaussian() * 0.06);
        }
        float[][] centroids = new float[40][dim];
        for (int c = 0; c < centroids.length; c++) {
            for (int d = 0; d < dim; d++) {
                centroids[c][d] = meanShift[d] + (float) (rng.nextGaussian() * 0.04);
            }
        }

        List<VectorRecord> records = new ArrayList<>(numDb);
        float[][] dbVecs = new float[numDb][dim];
        for (int i = 0; i < numDb; i++) {
            float[] c = centroids[rng.nextInt(centroids.length)];
            float normSq = 0.0f;
            for (int d = 0; d < dim; d++) {
                float v = c[d] + (float) (rng.nextGaussian() * 0.025);
                dbVecs[i][d] = v;
                normSq += v * v;
            }
            float inv = 1.0f / (float) Math.sqrt(normSq);
            for (int d = 0; d < dim; d++) {
                dbVecs[i][d] *= inv;
            }
            records.add(new VectorRecord(i, dbVecs[i]));
        }

        float[][] queries = new float[numQueries][dim];
        int[][] gt = new int[numQueries][k];
        for (int q = 0; q < numQueries; q++) {
            float[] c = centroids[rng.nextInt(centroids.length)];
            float normSq = 0.0f;
            for (int d = 0; d < dim; d++) {
                float v = c[d] + (float) (rng.nextGaussian() * 0.025);
                queries[q][d] = v;
                normSq += v * v;
            }
            float inv = 1.0f / (float) Math.sqrt(normSq);
            for (int d = 0; d < dim; d++) {
                queries[q][d] *= inv;
            }
            Integer[] idx = new Integer[numDb];
            float[] sims = new float[numDb];
            for (int i = 0; i < numDb; i++) {
                idx[i] = i;
                float dot = 0.0f;
                for (int d = 0; d < dim; d++) {
                    dot += queries[q][d] * dbVecs[i][d];
                }
                sims[i] = dot;
            }
            java.util.Arrays.sort(idx, (a, b) -> Float.compare(sims[b], sims[a]));
            for (int j = 0; j < k; j++) {
                gt[q][j] = idx[j];
            }
        }

        for (int qMode : new int[] { 0, 1 }) {
            Path path = tempDir.resolve("aniso_qmode_" + qMode + ".pithos");
            PithosContainer.writeContainer(
                    path, dim, tiers, records,
                    PithosContainer.METRIC_COSINE, qMode, VectorDb.SIDECAR_FP8,
                    null, null, "{\"test\": \"anisotropic_decoupled_centering\"}");

            try (FlatIndex index = FlatIndex.mapFile(path.toString(), null, 0)) {
                assertTrue(index.hasRoutingMean(), "Container with FP8 sidecar must store decoupled routing_mean");
                List<Index.SearchResult>[] results = index.batchSearch(queries, k);
                double recallSum = 0.0;
                for (int q = 0; q < numQueries; q++) {
                    java.util.Set<Long> gtSet = new java.util.HashSet<>();
                    for (int j = 0; j < k; j++) gtSet.add((long) gt[q][j]);
                    int hits = 0;
                    for (Index.SearchResult r : results[q]) {
                        if (gtSet.contains(r.id())) hits++;
                    }
                    recallSum += hits / (double) k;
                }
                double recall10 = recallSum / numQueries;
                assertTrue(recall10 >= 0.90,
                        "Expected Recall@10 >= 0.90 for qMode=" + qMode + " FP8, got " + recall10);
            }
        }
    }

    @Test
    void testExplicitGate0PrefixRoutingRunsPass2(@TempDir Path tempDir) throws IOException {
        int dim = 128;
        int[] tiers = { 64, 128 };
        int numDb = 3000;
        Random rng = new Random(404);
        List<VectorRecord> records = new ArrayList<>(numDb);
        for (int i = 0; i < numDb; i++) {
            float[] v = new float[dim];
            float normSq = 0.0f;
            for (int d = 0; d < dim; d++) {
                v[d] = (float) rng.nextGaussian();
                normSq += v[d] * v[d];
            }
            float inv = 1.0f / (float) Math.sqrt(normSq);
            for (int d = 0; d < dim; d++) v[d] *= inv;
            records.add(new VectorRecord(50_000L + i, v));
        }

        Path path = tempDir.resolve("gate0_explicit.pithos");
        PithosContainer.writeContainer(
                path, dim, tiers, records,
                PithosContainer.METRIC_COSINE, 0, VectorDb.SIDECAR_FP8,
                null, null, "{\"test\": \"gate0_pass2\"}");

        try (FlatIndex index = FlatIndex.mapFile(path.toString(), null, 0)) {
            index.setPrefixRoutingMinSize(1000L);
            assertEquals(1000L, index.getPrefixRoutingMinSize());
            for (int q = 0; q < 20; q++) {
                int target = q * 100;
                List<Index.SearchResult> res = index.search(records.get(target).vector(), 5);
                assertFalse(res.isEmpty());
                assertEquals(50_000L + target, res.get(0).id(), "Explicit Gate-0 routing must recover exact top-1");
            }
        }
    }

    @Test
    void testQueryPlanetaryGridAndQuantizeWithRoutingMean(@TempDir Path tempDir) throws IOException {
        int dim = 128;
        int[] tiers = { 64, 128 };
        int numDb = 500;
        Random rng = new Random(909);

        float[] base = new float[dim];
        for (int d = 0; d < dim; d++) {
            base[d] = (float) rng.nextGaussian();
        }

        List<VectorRecord> records = new ArrayList<>(numDb);
        for (int i = 0; i < numDb; i++) {
            float[] v = new float[dim];
            float normSq = 0.0f;
            for (int d = 0; d < dim; d++) {
                float val = base[d] + (float) (rng.nextGaussian() * 0.08);
                v[d] = val;
                normSq += val * val;
            }
            float inv = 1.0f / (float) Math.sqrt(normSq);
            for (int d = 0; d < dim; d++) {
                v[d] *= inv;
            }
            records.add(new VectorRecord(i, v));
        }

        Path path = tempDir.resolve("planetary_routing_mean.pithos");
        PithosContainer.writeContainer(
                path, dim, tiers, records,
                PithosContainer.METRIC_COSINE, 0, VectorDb.SIDECAR_FP8,
                null, null, "{\"test\": \"planetary_routing_mean\"}");

        try (FlatIndex index = FlatIndex.mapFile(path.toString(), null, 0);
             Arena arena = Arena.ofConfined()) {
            assertTrue(index.hasRoutingMean());

            MemorySegment tier0 = MemorySegment.ofAddress(index.getTierAddress(0)).reinterpret(index.getTierByteSize(0));
            MemorySegment tier1 = MemorySegment.ofAddress(index.getTierAddress(1)).reinterpret(index.getTierByteSize(1));
            for (int i : new int[] { 0, 17, 250, 499 }) {
                long[] packed = index.transformAndQuantizeQuery(records.get(i).vector());
                assertEquals(2, packed.length);
                long w0 = tier0.get(ValueLayout.JAVA_LONG, i * 8L);
                long w1 = tier1.get(ValueLayout.JAVA_LONG, i * 8L);
                int hamming = Long.bitCount(packed[0] ^ w0) + Long.bitCount(packed[1] ^ w1);
                assertEquals(0, hamming, "transformAndQuantizeQuery must match centered binary tier for record " + i);
            }

            float[][] queries = new float[8][];
            int[] families = new int[8];
            int[] thresholds = new int[8];
            for (int f = 0; f < 8; f++) {
                queries[f] = records.get(0).vector();
                families[f] = f;
                thresholds[f] = 0;
            }
            MemorySegment votingMask = arena.allocate(numDb);
            long resonant = index.queryPlanetaryGrid(queries, families, thresholds, votingMask);
            assertTrue(resonant >= 1L, "Exact self-voting on routing_mean container must produce >= 1 resonant hit");
            assertEquals((byte) 0xFF, votingMask.get(ValueLayout.JAVA_BYTE, 0L));
        }
    }
}
