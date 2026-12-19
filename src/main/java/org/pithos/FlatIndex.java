package org.pithos;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.stream.IntStream;

/// # FlatIndex
///
/// High-performance off-heap memory-mapped multi-tier binary vector index implementing the **3-Gate Read-Path Cascade**:
///
/// ### 3-Gate Read-Path Architecture:
/// 1. **Gate 1 (Metadata & Tombstone Filter):** Reads the 64-bit metadata word m_i. If the tombstone bit `(m_i & 1) == 1`,
///    the record is skipped in zero cycles without accessing tier memory.
/// 2. **Gate 2 (Matryoshka Early-Exit Hamming Scan):** Computes cumulative Hamming distance across active tiers up to T(τ):
///    `d_H(q, d) = ∑_{t=0}^{T(τ)} ∑_{l=0}^{W_t-1} popcount(q_{t, l} ⊕ d_{t, l})`
///    If the running distance exceeds the current top-k threshold (`d_H > d_limit`), computation aborts early.
/// 3. **Gate 3 (Exact In-Engine Reranking):**
///    - **FP16 Sidecar Path:** Exact Euclidean L2 distance calculated directly from IEEE 754 half-precision floats:
///      `d_L2²(q, x) = ∑_{d=0}^{D-1} (q_d - fp16ToFloat(x_d^fp16))²`
///    - **Asymmetric Fallback Path:** Exact continuous query against normalized binary/ternary coordinates.
///
/// Scans execute in parallel across batches or disjoint index chunks with bounded per-query candidate heaps.
public class FlatIndex implements Index {

    public static final float[] FP8_E4M3_LUT = new float[256];
    public static final float[] FP4_E2M1_LUT = VectorDb.FP4_E2M1_TABLE;
    public static final long DEFAULT_PREFIX_ROUTING_MIN_SIZE = 500_000L;

    static {
        for (int i = 0; i < 256; i++) {
            FP8_E4M3_LUT[i] = VectorDb.decodeFP8_E4M3((byte) i);
        }
    }

    private final MemorySegment baseSegment;
    private final MemorySegment idsSegment;
    private final MemorySegment[] tierSegments;
    private final MemorySegment metadataSegment;
    private final MemorySegment fp16Segment;
    private final MemorySegment fp8Segment;
    private final MemorySegment fp4Segment;
    private final int sidecarMode;
    private final String userMetadataJson;
    private final MemorySegment metadataPayloadSegment;
    private final boolean isSingleFileContainer;
    private final MemorySegment prefixOffsetsSegment;
    private final MemorySegment prefixPostingsSegment;
    private final boolean hasPrefixTable;

    private final byte planetId;
    private final long planetRadius;
    private final int dimension;
    private final int numTiers;
    private final int[] tiers;
    private final long size;

    private final TransformOperator transformOperator;
    private final float[] cumulativeEnergy;
    private double targetEnergyBudget = 0.90;
    private final int qMode;
    private final int[] tierLongs;
    private final int[] tierOffsets;
    private final int[] tierSizes;
    private final ByteBuffer[] tierVectors;



    private static final ThreadLocal<long[]> VISITED_SCRATCH = ThreadLocal.withInitial(() -> new long[1024]);
    private static final ThreadLocal<float[]> QUERY_LUT_SCRATCH = new ThreadLocal<>();
    private static final ThreadLocal<float[]> DB_FLOAT_SCRATCH = new ThreadLocal<>();
    private static final ThreadLocal<float[]> CENTERED_QUERY_SCRATCH = new ThreadLocal<>();
    private final float[] routingMean;
    private volatile long prefixRoutingMinSize = DEFAULT_PREFIX_ROUTING_MIN_SIZE;
    private final boolean sidecarInWhtSpace;
    private final boolean allTiers64Aligned;
    private final int totalTierLongs;
    private final int numWorkers;
    private volatile long chunkSize = 20000;

    /// Sets the parallel chunk size for work distribution across parallel worker threads.
    ///
    /// @param chunkSize number of records processed per parallel task
    public void setChunkSize(long chunkSize) {
        if (chunkSize <= 0) {
            throw new IllegalArgumentException("Chunk size must be greater than zero");
        }
        this.chunkSize = chunkSize;
    }

    /// Sets the target cumulative spectral energy budget τ ∈ (0, 1] for Matryoshka early-exit tier truncation.
    ///
    /// @param tau cumulative variance budget (e.g. `0.90` captures 90% of spectral variance)
    public void setTargetEnergyBudget(double tau) {
        if (tau <= 0.0 || tau > 1.0) {
            throw new IllegalArgumentException("Energy budget tau must be in (0, 1]");
        }
        this.targetEnergyBudget = tau;
    }

    /// Returns the active sidecar storage format mode.
    public int getSidecarMode() {
        return sidecarMode;
    }

    /// Returns the embedded user metadata JSON string, or null if none.
    public String getUserMetadataJson() {
        return userMetadataJson;
    }

    /// Returns the raw off-heap metadata payload segment, or null if none.
    public MemorySegment getMetadataPayloadSegment() {
        return metadataPayloadSegment;
    }

    /// Returns true if this index was loaded from a universal single-file container.
    public boolean isSingleFileContainer() {
        return isSingleFileContainer;
    }

    /// Returns true if FP8/FP4 sidecars are stored in orthogonally rotated WHT space.
    public boolean isSidecarInWhtSpace() {
        return sidecarInWhtSpace;
    }

    /// Returns true if this index applies decoupled corpus mean-centering for binary routing.
    public boolean hasRoutingMean() {
        return routingMean != null;
    }

    /// Transforms and 1-bit quantizes a query in the index's binary routing space.
    public long[] transformAndQuantizeQuery(float[] query) {
        return transformOperator.quantize1Bit(computeRoutingZ(query, null));
    }

    /// Returns the minimum index size at which Gate 0 MIH prefix routing is enabled.
    public long getPrefixRoutingMinSize() {
        return prefixRoutingMinSize;
    }

    /// Configures the minimum index size required before Gate 0 MIH prefix routing activates.
    public void setPrefixRoutingMinSize(long minSize) {
        if (minSize < 0) {
            throw new IllegalArgumentException("prefixRoutingMinSize must be non-negative: " + minSize);
        }
        this.prefixRoutingMinSize = minSize;
    }

    public FlatIndex(MemorySegment baseSegment, MemorySegment idsSegment, MemorySegment[] tierSegments,
            MemorySegment metadataSegment, MemorySegment fp16Segment,
            byte planetId, long planetRadius, int dimension, int numTiers, int[] tiers, long size,
            float[] cumulativeEnergy, int qMode) {
        this(baseSegment, idsSegment, tierSegments, metadataSegment, fp16Segment, null, null,
                planetId, planetRadius, dimension, numTiers, tiers, size, cumulativeEnergy, qMode,
                fp16Segment != null ? VectorDb.SIDECAR_FP16 : VectorDb.SIDECAR_NONE);
    }

    public FlatIndex(MemorySegment baseSegment, MemorySegment idsSegment, MemorySegment[] tierSegments,
            MemorySegment metadataSegment, MemorySegment fp16Segment, MemorySegment fp8Segment, MemorySegment fp4Segment,
            byte planetId, long planetRadius, int dimension, int numTiers, int[] tiers, long size,
            float[] cumulativeEnergy, int qMode, int sidecarMode) {
        this(baseSegment, idsSegment, tierSegments, metadataSegment, fp16Segment, fp8Segment, fp4Segment,
                planetId, planetRadius, dimension, numTiers, tiers, size, cumulativeEnergy, qMode, sidecarMode, null, null);
    }

    public FlatIndex(MemorySegment baseSegment, MemorySegment idsSegment, MemorySegment[] tierSegments,
            MemorySegment metadataSegment, MemorySegment fp16Segment, MemorySegment fp8Segment, MemorySegment fp4Segment,
            byte planetId, long planetRadius, int dimension, int numTiers, int[] tiers, long size,
            float[] cumulativeEnergy, int qMode, int sidecarMode, String userMetadataJson, MemorySegment metadataPayloadSegment) {
        this(baseSegment, idsSegment, tierSegments, metadataSegment, fp16Segment, fp8Segment, fp4Segment,
                planetId, planetRadius, dimension, numTiers, tiers, size, cumulativeEnergy, qMode, sidecarMode,
                userMetadataJson, metadataPayloadSegment, null, null);
    }

    public FlatIndex(MemorySegment baseSegment, MemorySegment idsSegment, MemorySegment[] tierSegments,
            MemorySegment metadataSegment, MemorySegment fp16Segment, MemorySegment fp8Segment, MemorySegment fp4Segment,
            byte planetId, long planetRadius, int dimension, int numTiers, int[] tiers, long size,
            float[] cumulativeEnergy, int qMode, int sidecarMode, String userMetadataJson, MemorySegment metadataPayloadSegment,
            MemorySegment prefixOffsetsSegment, MemorySegment prefixPostingsSegment) {
        this(baseSegment, idsSegment, tierSegments, metadataSegment, fp16Segment, fp8Segment, fp4Segment,
                planetId, planetRadius, dimension, numTiers, tiers, size, cumulativeEnergy, qMode, sidecarMode,
                userMetadataJson, metadataPayloadSegment, prefixOffsetsSegment, prefixPostingsSegment, null);
    }

    public FlatIndex(MemorySegment baseSegment, MemorySegment idsSegment, MemorySegment[] tierSegments,
            MemorySegment metadataSegment, MemorySegment fp16Segment, MemorySegment fp8Segment, MemorySegment fp4Segment,
            byte planetId, long planetRadius, int dimension, int numTiers, int[] tiers, long size,
            float[] cumulativeEnergy, int qMode, int sidecarMode, String userMetadataJson, MemorySegment metadataPayloadSegment,
            MemorySegment prefixOffsetsSegment, MemorySegment prefixPostingsSegment, float[] routingMean) {
        this.baseSegment = baseSegment;
        this.idsSegment = idsSegment;
        this.tierSegments = tierSegments;
        this.metadataSegment = metadataSegment;
        this.fp16Segment = fp16Segment;
        this.fp8Segment = fp8Segment;
        this.fp4Segment = fp4Segment;
        this.sidecarMode = sidecarMode;
        this.planetId = planetId;
        this.planetRadius = planetRadius;
        this.dimension = dimension;
        this.numTiers = numTiers;
        this.tiers = tiers;
        this.size = size;
        this.cumulativeEnergy = cumulativeEnergy;
        this.qMode = qMode;
        this.userMetadataJson = userMetadataJson;
        this.metadataPayloadSegment = metadataPayloadSegment;
        this.routingMean = (routingMean != null) ? Arrays.copyOf(routingMean, routingMean.length) : null;
        this.isSingleFileContainer = (userMetadataJson != null || metadataPayloadSegment != null);
        this.sidecarInWhtSpace = !this.isSingleFileContainer
                || (userMetadataJson != null
                        && (userMetadataJson.contains("\"space\": \"wht\"")
                                || userMetadataJson.contains("\"space\":\"wht\"")));
        this.prefixOffsetsSegment = prefixOffsetsSegment;
        this.prefixPostingsSegment = prefixPostingsSegment;
        this.hasPrefixTable = (prefixOffsetsSegment != null && prefixPostingsSegment != null);

        this.tierLongs = new int[numTiers];
        boolean aligned64 = true;
        int prevBoundVal = 0;
        for (int idx = 0; idx < numTiers; idx++) {
            int width = tiers[idx] - prevBoundVal;
            if ((width & 63) != 0) {
                aligned64 = false;
            }
            this.tierLongs[idx] = (width + 63) / 64;
            prevBoundVal = tiers[idx];
        }
        this.allTiers64Aligned = aligned64;

        this.tierOffsets = new int[numTiers];
        this.tierSizes = new int[numTiers];
        this.tierVectors = new ByteBuffer[numTiers];

        int offset = 0;
        for (int idx = 0; idx < numTiers; idx++) {
            this.tierOffsets[idx] = offset;
            this.tierSizes[idx] = tiers[idx] - (idx == 0 ? 0 : tiers[idx - 1]);
            this.tierVectors[idx] = tierSegments[idx].asByteBuffer();
            offset += this.tierLongs[idx];
        }
        this.totalTierLongs = offset;

        this.transformOperator = new TransformOperator(dimension, tiers);
        this.numWorkers = Runtime.getRuntime().availableProcessors();
    }

    private long[] packQueryByTiers(long[] rawPacked) {
        if (allTiers64Aligned) {
            return rawPacked;
        }
        long[] perTier = new long[totalTierLongs];
        int startDim = 0;
        for (int t = 0; t < numTiers; t++) {
            int width = tierSizes[t];
            int count = tierLongs[t];
            int base = tierOffsets[t];
            for (int l = 0; l < count; l++) {
                perTier[base + l] = TransformOperator.extractTierWord(rawPacked, startDim, width, l);
            }
            startDim = tiers[t];
        }
        return perTier;
    }

    static long readTierWord(MemorySegment seg, long offset, int validBytes) {
        if (validBytes >= 8) {
            return seg.get(ValueLayout.JAVA_LONG_UNALIGNED, offset);
        } else if (validBytes == 4) {
            return seg.get(ValueLayout.JAVA_INT_UNALIGNED, offset) & 0xFFFFFFFFL;
        } else {
            long word = 0L;
            for (int b = 0; b < validBytes; b++) {
                word |= ((long) seg.get(ValueLayout.JAVA_BYTE, offset + b) & 0xFFL) << (b * 8);
            }
            return word;
        }
    }

    /// Returns the virtual memory address of the given tier segment for zero-copy DMA/FPGA access.
    public long getTierAddress(int tierIdx) {
        if (tierIdx < 0 || tierIdx >= numTiers)
            return 0;
        return tierSegments[tierIdx].address();
    }

    /// Returns the byte size of the given tier segment.
    public long getTierByteSize(int tierIdx) {
        if (tierIdx < 0 || tierIdx >= numTiers)
            return 0;
        return tierSegments[tierIdx].byteSize();
    }

    /// Returns the virtual memory address of the metadata column segment.
    public long getMetadataAddress() {
        return metadataSegment != null ? metadataSegment.address() : 0L;
    }

    /// Returns the byte size of the metadata column segment.
    public long getMetadataByteSize() {
        return metadataSegment != null ? metadataSegment.byteSize() : 0L;
    }

    /// Returns the virtual memory address of the IDs column segment.
    public long getIdsAddress() {
        return idsSegment.address();
    }

    /// Returns the byte size of the IDs column segment.
    public long getIdsByteSize() {
        return idsSegment.byteSize();
    }

    /// Returns true if this index contains a direct-mapped Gate 0 prefix table.
    public boolean hasPrefixTable() {
        return hasPrefixTable;
    }

    /// Returns the virtual memory segment holding the 16-bit prefix offset array (65537 int32s).
    public MemorySegment getPrefixOffsetsSegment() {
        return prefixOffsetsSegment;
    }

    /// Returns the virtual memory segment holding the prefix postings array.
    public MemorySegment getPrefixPostingsSegment() {
        return prefixPostingsSegment;
    }

    /// Returns the `TransformOperator` configured for this index.
    public TransformOperator getTransformOperator() {
        return transformOperator;
    }

    /// Maps an existing multi-tier index from disk off-heap into virtual memory.
    ///
    /// @param basePath filepath without suffix
    /// @param weights optional projection weights for SVD energy calculation
    /// @param loraDim bottleneck dimension
    /// @return memory-mapped `FlatIndex`
    /// @throws IOException on I/O error
    public static FlatIndex mapFile(String basePath, float[] weights, int loraDim) throws IOException {
        Path mainPath = Path.of(basePath);
        if (!Files.exists(mainPath) && Files.exists(Path.of(basePath + ".pithos"))) {
            mainPath = Path.of(basePath + ".pithos");
        }
        if (!Files.exists(mainPath)) {
            throw new IOException("Base file path does not exist: " + basePath);
        }

        boolean isPithosExt = mainPath.toString().endsWith(".pithos");
        boolean isPithosMagic = PithosContainer.isPithosContainer(mainPath);

        // 1. Check if this is a Single-File .pithos Container (DIOGENES magic or .pithos extension)
        if (isPithosMagic || isPithosExt) {
            try (FileChannel channel = FileChannel.open(mainPath, StandardOpenOption.READ)) {
                PithosContainer.Superblock sb = PithosContainer.readSuperblock(channel);
                PithosContainer.validateTrailer(channel, sb.tocOffset(), sb.tocLength());
                String tocJson = PithosContainer.readTocJson(channel, sb.tocOffset(), sb.tocLength());

                long totalRecords = sb.numVectors();
                int dimension = sb.dimension();
                int numTiers = sb.numTiers();
                int[] tiers = sb.tiers();
                int qMode = sb.qMode();
                int sidecarMode = sb.sidecarType();

                long fileSize = channel.size();
                Arena indexArena = Arena.ofAuto();
                MemorySegment containerSegment = channel.map(FileChannel.MapMode.READ_ONLY, 0, fileSize, indexArena);

                long idsOffset = PithosContainer.align64(PithosContainer.SUPERBLOCK_SIZE);
                long idsLength = totalRecords * 8L;
                if (idsOffset + idsLength > fileSize || idsOffset < 0 || idsLength < 0) {
                    throw new IOException("Corrupt container: IDs segment exceeds file size (offset=" + idsOffset + ", len=" + idsLength + ", file=" + fileSize + ")");
                }
                MemorySegment idsSegment = containerSegment.asSlice(idsOffset, idsLength);

                MemorySegment[] tierSegments = new MemorySegment[numTiers];
                int prevBound = 0;
                long currentOffset = PithosContainer.align64(idsOffset + idsLength);
                for (int k = 0; k < numTiers; k++) {
                    int width = tiers[k] - prevBound;
                    long bytesPerRecord = switch (qMode) {
                        case 1 -> 2L * ((width + 7) / 8);
                        case 2 -> (width * 4L);
                        default -> (width + 7) / 8;
                    };
                    long tierLen = totalRecords * bytesPerRecord;
                    if (currentOffset + tierLen > fileSize || currentOffset < 0 || tierLen < 0) {
                        throw new IOException("Corrupt container: Tier " + k + " segment exceeds file size (offset=" + currentOffset + ", len=" + tierLen + ", file=" + fileSize + ")");
                    }
                    tierSegments[k] = containerSegment.asSlice(currentOffset, tierLen);
                    currentOffset = PithosContainer.align64(currentOffset + tierLen);
                    prevBound = tiers[k];
                }

                MemorySegment fp16Segment = null;
                MemorySegment fp8Segment = null;
                MemorySegment fp4Segment = null;
                if (sidecarMode == VectorDb.SIDECAR_FP16) {
                    long sidecarLen = totalRecords * dimension * 2L;
                    if (currentOffset + sidecarLen > fileSize || currentOffset < 0 || sidecarLen < 0) {
                        throw new IOException("Corrupt container: FP16 sidecar segment exceeds file size");
                    }
                    fp16Segment = containerSegment.asSlice(currentOffset, sidecarLen);
                    currentOffset = PithosContainer.align64(currentOffset + sidecarLen);
                } else if (sidecarMode == VectorDb.SIDECAR_FP8) {
                    long sidecarLen = totalRecords * dimension * 1L;
                    if (currentOffset + sidecarLen > fileSize || currentOffset < 0 || sidecarLen < 0) {
                        throw new IOException("Corrupt container: FP8 sidecar segment exceeds file size");
                    }
                    fp8Segment = containerSegment.asSlice(currentOffset, sidecarLen);
                    currentOffset = PithosContainer.align64(currentOffset + sidecarLen);
                } else if (sidecarMode == VectorDb.SIDECAR_FP4) {
                    int blockSize = 16;
                    int numBlocks = (dimension + blockSize - 1) / blockSize;
                    long sidecarLen = totalRecords * (numBlocks * 9L);
                    if (currentOffset + sidecarLen > fileSize || currentOffset < 0 || sidecarLen < 0) {
                        throw new IOException("Corrupt container: FP4 sidecar segment exceeds file size");
                    }
                    fp4Segment = containerSegment.asSlice(currentOffset, sidecarLen);
                    currentOffset = PithosContainer.align64(currentOffset + sidecarLen);
                }

                PithosContainer.Section prefixSec = PithosContainer.extractPrefixTableSection(tocJson);
                MemorySegment prefixOffsetsSegment = null;
                MemorySegment prefixPostingsSegment = null;
                if (prefixSec.offset() > 0 && prefixSec.length() >= PithosContainer.MIH_OFFSETS_BYTES) {
                    long offSegLen = PithosContainer.MIH_OFFSETS_BYTES;
                    long postSegLen = totalRecords * 4L * PithosContainer.NUM_MIH_CHUNKS;
                    if (prefixSec.offset() + offSegLen + postSegLen > fileSize || prefixSec.offset() < 0) {
                        throw new IOException("Corrupt container: Prefix table segment exceeds file size");
                    }
                    prefixOffsetsSegment = containerSegment.asSlice(prefixSec.offset(), offSegLen);
                    prefixPostingsSegment = containerSegment.asSlice(prefixSec.offset() + offSegLen, postSegLen);
                }

                PithosContainer.Section metaSec = PithosContainer.extractMetadataSection(tocJson);
                MemorySegment metadataPayloadSegment = null;
                if (metaSec.offset() > 0 && metaSec.length() > 0) {
                    if (metaSec.offset() + metaSec.length() > fileSize || metaSec.offset() < 0) {
                        throw new IOException("Corrupt container: Metadata segment exceeds file size");
                    }
                    metadataPayloadSegment = containerSegment.asSlice(metaSec.offset(), metaSec.length());
                }

                float[] cumulativeEnergy = new float[numTiers];
                if (weights != null) {
                    float[] allPhi = TransformOperator.computeCumulativeEnergy(weights, dimension, loraDim);
                    for (int k = 0; k < numTiers; k++) {
                        cumulativeEnergy[k] = allPhi[tiers[k] - 1];
                    }
                } else {
                    for (int k = 0; k < numTiers; k++) {
                        cumulativeEnergy[k] = (float) tiers[k] / dimension;
                    }
                }

                float[] routingMean = PithosContainer.extractRoutingMean(tocJson, dimension);

                return new FlatIndex(containerSegment, idsSegment, tierSegments, null, fp16Segment, fp8Segment, fp4Segment,
                        (byte) 0, 0L, dimension, numTiers, tiers, totalRecords, cumulativeEnergy, qMode, sidecarMode,
                        tocJson, metadataPayloadSegment, prefixOffsetsSegment, prefixPostingsSegment, routingMean);
            } catch (Exception e) {
                if (isPithosExt || isPithosMagic) {
                    throw new IOException("Failed to load Pithos container '" + mainPath + "': " + e.getMessage(), e);
                }
            }
        }

        // 2. Legacy Multi-File PLAN Layout Fallback
        Arena indexArena = Arena.ofAuto();
        MemorySegment mappedBase;
        try (FileChannel channel = FileChannel.open(mainPath, StandardOpenOption.READ)) {
            mappedBase = channel.map(FileChannel.MapMode.READ_ONLY, 0, 64, indexArena);
        }

        byte m0 = mappedBase.get(ValueLayout.JAVA_BYTE, 0);
        byte m1 = mappedBase.get(ValueLayout.JAVA_BYTE, 1);
        byte m2 = mappedBase.get(ValueLayout.JAVA_BYTE, 2);
        byte m3 = mappedBase.get(ValueLayout.JAVA_BYTE, 3);
        if (m0 != 'P' || m1 != 'L' || m2 != 'A' || m3 != 'N') {
            throw new IllegalArgumentException("Invalid file format for '" + mainPath + "': file is neither a valid single-file .pithos container nor a legacy multi-file PLAN index");
        }

        byte planetId = mappedBase.get(ValueLayout.JAVA_BYTE, 4);
        long totalRecords = mappedBase.get(ValueLayout.JAVA_LONG_UNALIGNED, 5);
        long planetRadius = mappedBase.get(ValueLayout.JAVA_LONG_UNALIGNED, 13);
        int dimension = mappedBase.get(ValueLayout.JAVA_INT_UNALIGNED, 21);
        int numTiers = mappedBase.get(ValueLayout.JAVA_INT_UNALIGNED, 25);

        int[] tiers = new int[numTiers];
        for (int i = 0; i < numTiers; i++) {
            tiers[i] = mappedBase.get(ValueLayout.JAVA_INT_UNALIGNED, 29 + (i * 4));
        }

        byte qModeByte = mappedBase.get(ValueLayout.JAVA_BYTE, 61);
        int qMode = qModeByte & 0xFF;

        Path idsPath = Path.of(basePath + "_ids.bin");
        MemorySegment idsSegment;
        try (FileChannel channel = FileChannel.open(idsPath, StandardOpenOption.READ)) {
            idsSegment = channel.map(FileChannel.MapMode.READ_ONLY, 0, totalRecords * 8, indexArena);
        }

        Path metadataPath = Path.of(basePath + "_metadata.bin");
        MemorySegment metadataSegment;
        try (FileChannel channel = FileChannel.open(metadataPath, StandardOpenOption.READ)) {
            metadataSegment = channel.map(FileChannel.MapMode.READ_ONLY, 0, totalRecords * 8, indexArena);
        }

        MemorySegment[] tierSegments = new MemorySegment[numTiers];
        int prevBound = 0;
        for (int k = 0; k < numTiers; k++) {
            int width = tiers[k] - prevBound;
            Path tierPath = Path.of(basePath + "_tier_" + k + ".bin");
            long bytesPerRecord = switch (qMode) {
                case 1 -> 2L * ((width + 7) / 8);
                case 2 -> (width * 4L);
                default -> (width + 7) / 8;
            };
            try (FileChannel channel = FileChannel.open(tierPath, StandardOpenOption.READ)) {
                tierSegments[k] = channel.map(FileChannel.MapMode.READ_ONLY, 0, totalRecords * bytesPerRecord,
                        indexArena);
            }
            prevBound = tiers[k];
        }

        float[] cumulativeEnergy = new float[numTiers];
        if (weights != null) {
            float[] allPhi = TransformOperator.computeCumulativeEnergy(weights, dimension, loraDim);
            for (int k = 0; k < numTiers; k++) {
                cumulativeEnergy[k] = allPhi[tiers[k] - 1];
            }
        } else {
            for (int k = 0; k < numTiers; k++) {
                cumulativeEnergy[k] = (float) tiers[k] / dimension;
            }
        }

        byte sidecarModeByte = mappedBase.get(ValueLayout.JAVA_BYTE, 62);
        int sidecarMode = sidecarModeByte & 0xFF;

        MemorySegment fp16Segment = null;
        Path fp16Path = Path.of(basePath + "_fp16.bin");
        if (Files.exists(fp16Path)) {
            try (FileChannel channel = FileChannel.open(fp16Path, StandardOpenOption.READ)) {
                fp16Segment = channel.map(FileChannel.MapMode.READ_ONLY, 0, totalRecords * dimension * 2L,
                        indexArena);
            }
        }

        MemorySegment fp8Segment = null;
        Path fp8Path = Path.of(basePath + "_fp8.bin");
        if (Files.exists(fp8Path)) {
            try (FileChannel channel = FileChannel.open(fp8Path, StandardOpenOption.READ)) {
                fp8Segment = channel.map(FileChannel.MapMode.READ_ONLY, 0, totalRecords * dimension * 1L,
                        indexArena);
            }
        }

        MemorySegment fp4Segment = null;
        Path fp4Path = Path.of(basePath + "_fp4.bin");
        if (Files.exists(fp4Path)) {
            int numBlocks = (dimension + 15) / 16;
            long bytesPerRecord = numBlocks * 9L;
            try (FileChannel channel = FileChannel.open(fp4Path, StandardOpenOption.READ)) {
                fp4Segment = channel.map(FileChannel.MapMode.READ_ONLY, 0, totalRecords * bytesPerRecord,
                        indexArena);
            }
        }

        return new FlatIndex(mappedBase, idsSegment, tierSegments, metadataSegment, fp16Segment, fp8Segment, fp4Segment,
                planetId, planetRadius, dimension, numTiers, tiers, totalRecords, cumulativeEnergy, qMode, sidecarMode);
    }

    @Override
    public void insert(VectorRecord record) {
        throw new UnsupportedOperationException("Insert is not supported on read-only memory-mapped Index.");
    }

    @Override
    public List<SearchResult> search(float[] query, int k) {
        List<SearchResult>[] results = batchSearch(new float[][] { query }, k);
        return results[0];
    }

    @Override
    @SuppressWarnings("unchecked")
    public List<SearchResult>[] batchSearch(float[][] queries, int k) {
        if (queries == null || queries.length == 0)
            return new List[0];
        if (k <= 0 || size == 0) {
            List<SearchResult>[] empty = new List[queries.length];
            Arrays.fill(empty, List.of());
            return empty;
        }

        if (hasPrefixTable && size >= prefixRoutingMinSize) {
            return searchWithPrefixRouting(queries, k);
        }

        return searchLinearScanParallel(queries, k);
    }

    private List<SearchResult> rerankGate3(
            float[] query,
            float[] zQuery,
            int[] topDists,
            long[] topRowIds,
            int validCandidates,
            int k) {
        if (qMode == 2) {
            int limit = Math.min(k, validCandidates);
            List<SearchResult> queryResults = new ArrayList<>(limit);
            for (int i = 0; i < limit; i++) {
                long rowIdx = topRowIds[i];
                long recordId = idsSegment.get(ValueLayout.JAVA_LONG, rowIdx * 8L);
                queryResults.add(new SearchResult(recordId, topDists[i]));
            }
            return queryResults;
        }

        // Gate 3: Precision Sidecar Reranking with Early Distance Cutoff (zero syscalls, zero boxing)
        double[] bestDists = new double[k];
        long[] bestRowIds = new long[k];
        Arrays.fill(bestDists, Double.MAX_VALUE);

        float[] sidecarQuery = sidecarInWhtSpace ? zQuery : query;

        if (fp8Segment != null) {
            int lutSize = dimension * 256;
            float[] queryLut = QUERY_LUT_SCRATCH.get();
            if (queryLut == null || queryLut.length < lutSize) {
                queryLut = new float[lutSize];
                QUERY_LUT_SCRATCH.set(queryLut);
            }
            for (int d = 0; d < dimension; d++) {
                float qVal = sidecarQuery[d];
                int dBase = d << 8;
                for (int b = 0; b < 256; b++) {
                    float diff = qVal - FP8_E4M3_LUT[b];
                    queryLut[dBase | b] = diff * diff;
                }
            }
            for (int cIdx = 0; cIdx < validCandidates; cIdx++) {
                long rowIdx = topRowIds[cIdx];
                double currentLimit = bestDists[k - 1];
                double dist = computeExactL2FP8_LUT(queryLut, rowIdx, currentLimit);
                if (dist < currentLimit) {
                    int pos = k - 1;
                    while (pos > 0 && dist < bestDists[pos - 1]) {
                        bestDists[pos] = bestDists[pos - 1];
                        bestRowIds[pos] = bestRowIds[pos - 1];
                        pos--;
                    }
                    bestDists[pos] = dist;
                    bestRowIds[pos] = rowIdx;
                }
            }
        } else if (fp4Segment != null) {
            int numBlocks = (dimension + 15) / 16;
            int bytesPerRecord = numBlocks * 9;
            byte[] localFp4 = new byte[bytesPerRecord];
            for (int cIdx = 0; cIdx < validCandidates; cIdx++) {
                long rowIdx = topRowIds[cIdx];
                double currentLimit = bestDists[k - 1];
                double dist = computeExactL2FP4(sidecarQuery, rowIdx, localFp4, numBlocks, currentLimit);
                if (dist < currentLimit) {
                    int pos = k - 1;
                    while (pos > 0 && dist < bestDists[pos - 1]) {
                        bestDists[pos] = bestDists[pos - 1];
                        bestRowIds[pos] = bestRowIds[pos - 1];
                        pos--;
                    }
                    bestDists[pos] = dist;
                    bestRowIds[pos] = rowIdx;
                }
            }
        } else if (fp16Segment != null) {
            for (int cIdx = 0; cIdx < validCandidates; cIdx++) {
                long rowIdx = topRowIds[cIdx];
                double currentLimit = bestDists[k - 1];
                double dist = computeExactL2FP16(query, rowIdx, currentLimit);
                if (dist < currentLimit) {
                    int pos = k - 1;
                    while (pos > 0 && dist < bestDists[pos - 1]) {
                        bestDists[pos] = bestDists[pos - 1];
                        bestRowIds[pos] = bestRowIds[pos - 1];
                        pos--;
                    }
                    bestDists[pos] = dist;
                    bestRowIds[pos] = rowIdx;
                }
            }
        } else {
            double queryL2Norm = 0.0;
            double querySum = 0.0;
            for (float val : zQuery) {
                queryL2Norm += val * val;
                querySum += val;
            }
            for (int cIdx = 0; cIdx < validCandidates; cIdx++) {
                long rowIdx = topRowIds[cIdx];
                double currentLimit = bestDists[k - 1];
                double dist = computeAsymmetricL2DistanceOffHeap(zQuery, queryL2Norm, querySum, rowIdx);
                if (dist < currentLimit || (dist == currentLimit && rowIdx < bestRowIds[k - 1])) {
                    int pos = k - 1;
                    while (pos > 0 && (dist < bestDists[pos - 1] || (dist == bestDists[pos - 1] && rowIdx < bestRowIds[pos - 1]))) {
                        bestDists[pos] = bestDists[pos - 1];
                        bestRowIds[pos] = bestRowIds[pos - 1];
                        pos--;
                    }
                    bestDists[pos] = dist;
                    bestRowIds[pos] = rowIdx;
                }
            }
        }

        List<SearchResult> queryResults = new ArrayList<>(k);
        for (int i = 0; i < k; i++) {
            if (bestDists[i] != Double.MAX_VALUE) {
                long recordId = idsSegment.get(ValueLayout.JAVA_LONG, bestRowIds[i] * 8L);
                queryResults.add(new SearchResult(recordId, (int) (bestDists[i] * 1000000.0)));
            }
        }
        return queryResults;
    }

    private float[] computeRoutingZ(float[] query, float[] uncenteredZ) {
        if (routingMean == null) {
            return (uncenteredZ != null) ? uncenteredZ : transformOperator.preconditionAndRotate(query);
        }
        float[] centered = CENTERED_QUERY_SCRATCH.get();
        if (centered == null || centered.length != dimension) {
            centered = new float[dimension];
            CENTERED_QUERY_SCRATCH.set(centered);
        }
        for (int d = 0; d < dimension; d++) {
            centered[d] = query[d] - routingMean[d];
        }
        return transformOperator.preconditionAndRotate(centered);
    }

    private int candidateCount(int k) {
        boolean hasSidecar = (fp16Segment != null || fp8Segment != null || fp4Segment != null);
        long target;
        if (hasSidecar) {
            target = Math.max(600L, 60L * k);
        } else {
            target = Math.max(64L, 4L * k);
        }
        return (int) Math.min(size, target);
    }

    /// Inserts (dist, rowIdx) into a fixed-size binary max-heap where index 0 holds the worst distance.
    private static void offerMaxHeap(int[] heapDists, long[] heapRows, int capacity, int dist, long rowIdx) {
        if (dist >= heapDists[0]) {
            return;
        }
        int idx = 0;
        int half = capacity >>> 1;
        while (idx < half) {
            int child = (idx << 1) + 1;
            int right = child + 1;
            if (right < capacity && heapDists[right] > heapDists[child]) {
                child = right;
            }
            if (dist >= heapDists[child]) {
                break;
            }
            heapDists[idx] = heapDists[child];
            heapRows[idx] = heapRows[child];
            idx = child;
        }
        heapDists[idx] = dist;
        heapRows[idx] = rowIdx;
    }

    /// Compacts non-sentinel entries to the prefix [0..count) and returns the valid candidate count.
    private static int compactHeap(int[] heapDists, long[] heapRows, int capacity) {
        int write = 0;
        for (int i = 0; i < capacity; i++) {
            if (heapDists[i] != Integer.MAX_VALUE) {
                heapDists[write] = heapDists[i];
                heapRows[write] = heapRows[i];
                write++;
            }
        }
        return write;
    }

    private record ChunkCandidates(int[] dists, long[] rowIds) {
    }

    private int activeTierIndex() {
        for (int i = 0; i < numTiers; i++) {
            if (cumulativeEnergy[i] >= targetEnergyBudget) {
                return i;
            }
        }
        return 0;
    }

    private void scanLinearRange1BitAligned(
            long startIdx,
            long endIdx,
            int activeT,
            long[] bQuery,
            int[] heapDists,
            long[] heapRows,
            int kCandidate) {
        MemorySegment[] segs = this.tierSegments;
        int[] longsPerTier = this.tierLongs;
        int[] offsets = this.tierOffsets;

        if (activeT == 3 && longsPerTier[0] == 1 && longsPerTier[1] == 1 && longsPerTier[2] == 2 && longsPerTier[3] == 2) {
            MemorySegment s0 = segs[0];
            MemorySegment s1 = segs[1];
            MemorySegment s2 = segs[2];
            MemorySegment s3 = segs[3];
            long q0 = bQuery[0];
            long q1 = bQuery[1];
            long q2a = bQuery[2];
            long q2b = bQuery[3];
            long q3a = bQuery[4];
            long q3b = bQuery[5];

            for (long rowIdx = startIdx; rowIdx < endIdx; rowIdx++) {
                int limit = heapDists[0];
                long off8 = rowIdx << 3;
                int dist = Long.bitCount(q0 ^ s0.get(ValueLayout.JAVA_LONG, off8));
                if (dist >= limit) continue;
                dist += Long.bitCount(q1 ^ s1.get(ValueLayout.JAVA_LONG, off8));
                if (dist >= limit) continue;
                long off16 = rowIdx << 4;
                dist += Long.bitCount(q2a ^ s2.get(ValueLayout.JAVA_LONG, off16))
                      + Long.bitCount(q2b ^ s2.get(ValueLayout.JAVA_LONG, off16 + 8L));
                if (dist >= limit) continue;
                dist += Long.bitCount(q3a ^ s3.get(ValueLayout.JAVA_LONG, off16))
                      + Long.bitCount(q3b ^ s3.get(ValueLayout.JAVA_LONG, off16 + 8L));
                if (dist < limit) {
                    offerMaxHeap(heapDists, heapRows, kCandidate, dist, rowIdx);
                }
            }
            return;
        }

        for (long rowIdx = startIdx; rowIdx < endIdx; rowIdx++) {
            int limit = heapDists[0];
            int totalDist = 0;
            for (int tierIdx = 0; tierIdx <= activeT; tierIdx++) {
                int numLongs = longsPerTier[tierIdx];
                int off = offsets[tierIdx];
                MemorySegment seg = segs[tierIdx];
                long baseOffset = rowIdx * (numLongs * 8L);
                for (int l = 0; l < numLongs; l++) {
                    totalDist += Long.bitCount(bQuery[off + l] ^ seg.get(ValueLayout.JAVA_LONG, baseOffset + (l * 8L)));
                }
                if (totalDist >= limit) {
                    break;
                }
            }
            if (totalDist < limit) {
                offerMaxHeap(heapDists, heapRows, kCandidate, totalDist, rowIdx);
            }
        }
    }

    private void scanLinearRange2BitAligned(
            long startIdx,
            long endIdx,
            int activeT,
            long[] bQuery,
            long[] bQueryMask,
            int[] heapDists,
            long[] heapRows,
            int kCandidate) {
        MemorySegment[] segs = this.tierSegments;
        int[] longsPerTier = this.tierLongs;
        int[] offsets = this.tierOffsets;

        for (long rowIdx = startIdx; rowIdx < endIdx; rowIdx++) {
            int limit = heapDists[0];
            int totalDist = 0;
            for (int tierIdx = 0; tierIdx <= activeT; tierIdx++) {
                int numLongs = longsPerTier[tierIdx];
                int off = offsets[tierIdx];
                MemorySegment seg = segs[tierIdx];
                long baseOffset = rowIdx * (numLongs * 16L);
                long maskBase = baseOffset + (numLongs * 8L);
                for (int l = 0; l < numLongs; l++) {
                    long dbSign = seg.get(ValueLayout.JAVA_LONG, baseOffset + (l * 8L));
                    long dbMask = seg.get(ValueLayout.JAVA_LONG, maskBase + (l * 8L));
                    long qSign = bQuery[off + l];
                    long qMask = bQueryMask[off + l];
                    totalDist += 4 * Long.bitCount(dbMask & qMask & (dbSign ^ qSign)) + Long.bitCount(dbMask ^ qMask);
                }
                if (totalDist >= limit) {
                    break;
                }
            }
            if (totalDist < limit) {
                offerMaxHeap(heapDists, heapRows, kCandidate, totalDist, rowIdx);
            }
        }
    }

    private void scanLinearRange(
            long startIdx,
            long endIdx,
            int activeT,
            float[] zRoute,
            long[] bQuery,
            long[] bQueryMask,
            int[] heapDists,
            long[] heapRows,
            int kCandidate) {
        if (metadataSegment == null && allTiers64Aligned) {
            if (qMode == 0) {
                scanLinearRange1BitAligned(startIdx, endIdx, activeT, bQuery, heapDists, heapRows, kCandidate);
                return;
            } else if (qMode == 1) {
                scanLinearRange2BitAligned(startIdx, endIdx, activeT, bQuery, bQueryMask, heapDists, heapRows, kCandidate);
                return;
            }
        }
        for (long rowIdx = startIdx; rowIdx < endIdx; rowIdx++) {
            evaluateCandidateGate2Heap(rowIdx, activeT, zRoute, bQuery, bQueryMask, heapDists, heapRows, kCandidate);
        }
    }

    private void evaluateCandidateGate2Heap(
            long rowIdx,
            int activeT,
            float[] zRoute,
            long[] bQuery,
            long[] bQueryMask,
            int[] heapDists,
            long[] heapRows,
            int kCandidate) {
        if (metadataSegment != null && (metadataSegment.get(ValueLayout.JAVA_LONG, rowIdx * 8L) & 1L) == 1L) {
            return;
        }
        int currentLimit = heapDists[0];
        int totalDist = 0;

        if (qMode == 1) {
            for (int tierIdx = 0; tierIdx <= activeT; tierIdx++) {
                int numLongs = tierLongs[tierIdx];
                int width = tierSizes[tierIdx];
                int offset = tierOffsets[tierIdx];
                MemorySegment tierSeg = tierSegments[tierIdx];
                int tierDist = 0;
                if ((width & 63) == 0) {
                    long baseOffset = rowIdx * (numLongs * 16L);
                    for (int l = 0; l < numLongs; l++) {
                        long dbSign = tierSeg.get(ValueLayout.JAVA_LONG, baseOffset + (l * 8L));
                        long dbMask = tierSeg.get(ValueLayout.JAVA_LONG, baseOffset + (numLongs * 8L) + (l * 8L));
                        long qSign = bQuery[offset + l];
                        long qMask = bQueryMask[offset + l];
                        tierDist += 4 * Long.bitCount(dbMask & qMask & (dbSign ^ qSign)) + Long.bitCount(dbMask ^ qMask);
                    }
                } else {
                    int halfBytes = (width + 7) / 8;
                    long baseOffset = rowIdx * (2L * halfBytes);
                    for (int l = 0; l < numLongs; l++) {
                        int validBytes = Math.min(8, halfBytes - l * 8);
                        int remBits = Math.min(64, width - (l << 6));
                        long bitMask = (remBits == 64) ? -1L : ((1L << remBits) - 1L);
                        long dbSign = readTierWord(tierSeg, baseOffset + (l * 8L), validBytes) & bitMask;
                        long dbMask = readTierWord(tierSeg, baseOffset + halfBytes + (l * 8L), validBytes) & bitMask;
                        long qSign = bQuery[offset + l] & bitMask;
                        long qMask = bQueryMask[offset + l] & bitMask;
                        tierDist += 4 * Long.bitCount(dbMask & qMask & (dbSign ^ qSign)) + Long.bitCount(dbMask ^ qMask);
                    }
                }
                totalDist += tierDist;
                if (totalDist >= currentLimit) {
                    return;
                }
            }
        } else if (qMode == 2) {
            float[] dbFloat = DB_FLOAT_SCRATCH.get();
            if (dbFloat == null || dbFloat.length < dimension) {
                dbFloat = new float[dimension];
                DB_FLOAT_SCRATCH.set(dbFloat);
            }
            int dimOffset = 0;
            for (int tierIdx = 0; tierIdx < numTiers; tierIdx++) {
                int width = tierSizes[tierIdx];
                long baseOffset = rowIdx * (width * 4L);
                MemorySegment.copy(tierSegments[tierIdx], ValueLayout.JAVA_FLOAT, baseOffset, dbFloat, dimOffset, width);
                dimOffset += width;
            }
            totalDist = (int) (transformOperator.computeL2Float(zRoute, dbFloat) * 1000f);
        } else {
            for (int tierIdx = 0; tierIdx <= activeT; tierIdx++) {
                int numLongs = tierLongs[tierIdx];
                int width = tierSizes[tierIdx];
                int offset = tierOffsets[tierIdx];
                MemorySegment tierSeg = tierSegments[tierIdx];
                int tierDist = 0;
                if ((width & 63) == 0) {
                    long baseOffset = rowIdx * (numLongs * 8L);
                    for (int l = 0; l < numLongs; l++) {
                        long dbWord = tierSeg.get(ValueLayout.JAVA_LONG, baseOffset + (l * 8L));
                        tierDist += Long.bitCount(bQuery[offset + l] ^ dbWord);
                    }
                } else {
                    int tierBytes = (width + 7) / 8;
                    long baseOffset = rowIdx * tierBytes;
                    for (int l = 0; l < numLongs; l++) {
                        int validBytes = Math.min(8, tierBytes - l * 8);
                        int remBits = Math.min(64, width - (l << 6));
                        long bitMask = (remBits == 64) ? -1L : ((1L << remBits) - 1L);
                        long dbWord = readTierWord(tierSeg, baseOffset + (l * 8L), validBytes) & bitMask;
                        tierDist += Long.bitCount((bQuery[offset + l] ^ dbWord) & bitMask);
                    }
                }
                totalDist += tierDist;
                if (totalDist >= currentLimit) {
                    return;
                }
            }
        }

        if (totalDist < currentLimit) {
            offerMaxHeap(heapDists, heapRows, kCandidate, totalDist, rowIdx);
        }
    }

    private List<SearchResult> searchSingleQueryLinear(float[] query, int activeT, int k, int kCandidate, boolean parallelize) {
        if (kCandidate <= 0 || size == 0) {
            return List.of();
        }
        float[] zQuery = transformOperator.preconditionAndRotate(query);
        float[] zRoute = computeRoutingZ(query, zQuery);
        long[] bQuery = null;
        long[] bQueryMask = null;
        if (qMode == 1) {
            float qThreshold = TransformOperator.calculatePercentileThreshold(zRoute, 0.20f);
            long[][] packed = transformOperator.quantize2Bit(zRoute, qThreshold);
            bQuery = packQueryByTiers(packed[0]);
            bQueryMask = packQueryByTiers(packed[1]);
        } else if (qMode == 0) {
            bQuery = packQueryByTiers(transformOperator.quantize1Bit(zRoute));
        }

        int[] heapDists = new int[kCandidate];
        long[] heapRows = new long[kCandidate];
        Arrays.fill(heapDists, Integer.MAX_VALUE);

        if (parallelize && size > 4096) {
            long targetChunk = Math.max(4096L, Math.min(chunkSize, (size + (numWorkers * 2L) - 1L) / (numWorkers * 2L)));
            int numChunks = (int) ((size + targetChunk - 1L) / targetChunk);
            final long[] finalBQuery = bQuery;
            final long[] finalBQueryMask = bQueryMask;

            List<ChunkCandidates> partialResults = IntStream.range(0, numChunks).parallel().mapToObj(c -> {
                long startIdx = c * targetChunk;
                long endIdx = Math.min(startIdx + targetChunk, size);
                int[] localDists = new int[kCandidate];
                long[] localRows = new long[kCandidate];
                Arrays.fill(localDists, Integer.MAX_VALUE);
                scanLinearRange(startIdx, endIdx, activeT, zRoute, finalBQuery, finalBQueryMask, localDists, localRows, kCandidate);
                return new ChunkCandidates(localDists, localRows);
            }).toList();

            for (ChunkCandidates chunk : partialResults) {
                int[] cd = chunk.dists();
                long[] cr = chunk.rowIds();
                for (int i = 0; i < kCandidate; i++) {
                    int d = cd[i];
                    if (d != Integer.MAX_VALUE) {
                        offerMaxHeap(heapDists, heapRows, kCandidate, d, cr[i]);
                    }
                }
            }
        } else {
            scanLinearRange(0, size, activeT, zRoute, bQuery, bQueryMask, heapDists, heapRows, kCandidate);
        }

        int validCandidates = compactHeap(heapDists, heapRows, kCandidate);
        if (qMode == 2 && validCandidates > 1) {
            // qMode=2 bypasses sidecar reranking, so sort compacted candidates ascending by distance
            Integer[] order = new Integer[validCandidates];
            for (int i = 0; i < validCandidates; i++) order[i] = i;
            Arrays.sort(order, (a, b) -> Integer.compare(heapDists[a], heapDists[b]));
            int[] sortedDists = new int[validCandidates];
            long[] sortedRows = new long[validCandidates];
            for (int i = 0; i < validCandidates; i++) {
                sortedDists[i] = heapDists[order[i]];
                sortedRows[i] = heapRows[order[i]];
            }
            return rerankGate3(query, zQuery, sortedDists, sortedRows, validCandidates, k);
        }
        return rerankGate3(query, zQuery, heapDists, heapRows, validCandidates, k);
    }

    @SuppressWarnings("unchecked")
    private List<SearchResult>[] searchLinearScanParallel(float[][] queries, int k) {
        int numQueries = queries.length;
        int activeT = activeTierIndex();
        int kCandidate = candidateCount(k);

        List<SearchResult>[] finalResults = new List[numQueries];
        if (numQueries == 1) {
            finalResults[0] = searchSingleQueryLinear(queries[0], activeT, k, kCandidate, true);
            return finalResults;
        }

        IntStream.range(0, numQueries).parallel().forEach(q ->
                finalResults[q] = searchSingleQueryLinear(queries[q], activeT, k, kCandidate, false));
        return finalResults;
    }

    /// Evaluates queries using Gate 0 Multi-Index Hashing (MIH) 4x8 prefix routing with query-directed margin probing.
    @SuppressWarnings("unchecked")
    private List<SearchResult>[] searchWithPrefixRouting(float[][] queries, int k) {
        int numQueries = queries.length;
        List<SearchResult>[] finalResults = new List[numQueries];

        final int activeT = activeTierIndex();
        final int kCandidate = candidateCount(k);
        final int minHamming1Buckets = 16;
        final int maxGate0Candidates = (int) Math.min(size, Math.max((long) kCandidate * 40L, size / 8L));
        final int pass3Target = (int) Math.min(size, (long) kCandidate * 4L);

        IntStream.range(0, numQueries).parallel().forEach(q -> {
            float[] query = queries[q];
            float[] zQuery = transformOperator.preconditionAndRotate(query);
            float[] zRoute = computeRoutingZ(query, zQuery);

            long[] bQuery;
            long[] bQueryMask = null;
            int[] queryChunkKeys = new int[4];
            if (qMode == 1) { // 2-bit QJL
                float qThreshold = TransformOperator.calculatePercentileThreshold(zRoute, 0.20f);
                long[][] packed = transformOperator.quantize2Bit(zRoute, qThreshold);
                long w0 = packed[0][0];
                queryChunkKeys[0] = (int) (w0 & 0xFFL);
                queryChunkKeys[1] = (int) ((w0 >> 8) & 0xFFL);
                queryChunkKeys[2] = (int) ((w0 >> 16) & 0xFFL);
                queryChunkKeys[3] = (int) ((w0 >> 24) & 0xFFL);
                bQuery = packQueryByTiers(packed[0]);
                bQueryMask = packQueryByTiers(packed[1]);
            } else if (qMode == 0) { // 1-bit
                long[] rawPacked = transformOperator.quantize1Bit(zRoute);
                long w0 = rawPacked[0];
                queryChunkKeys[0] = (int) (w0 & 0xFFL);
                queryChunkKeys[1] = (int) ((w0 >> 8) & 0xFFL);
                queryChunkKeys[2] = (int) ((w0 >> 16) & 0xFFL);
                queryChunkKeys[3] = (int) ((w0 >> 24) & 0xFFL);
                bQuery = packQueryByTiers(rawPacked);
            } else {
                bQuery = null;
                int k32 = 0;
                for (int bit = 0; bit < Math.min(32, dimension); bit++) {
                    if (zRoute[bit] >= 0.0f) {
                        k32 |= (1 << bit);
                    }
                }
                queryChunkKeys[0] = (k32 & 0xFF);
                queryChunkKeys[1] = ((k32 >> 8) & 0xFF);
                queryChunkKeys[2] = ((k32 >> 16) & 0xFF);
                queryChunkKeys[3] = ((k32 >> 24) & 0xFF);
            }

            int[] heapDists = new int[kCandidate];
            long[] heapRows = new long[kCandidate];
            Arrays.fill(heapDists, Integer.MAX_VALUE);

            int visitedWords = (int) ((size + 63) >>> 6);
            long[] visited = VISITED_SCRATCH.get();
            if (visited == null || visited.length < visitedWords) {
                visited = new long[visitedWords];
                VISITED_SCRATCH.set(visited);
            } else {
                Arrays.fill(visited, 0, visitedWords, 0L);
            }

            int gatheredCount = 0;

            // Pass 1: Exact matches across all 4 chunks (4 buckets total)
            for (int c = 0; c < 4; c++) {
                int qKey = queryChunkKeys[c];
                long chunkOffBase = c * (256L + 1L) * 4L;
                long chunkPostBase = (long) c * size * 4L;
                int start = prefixOffsetsSegment.get(ValueLayout.JAVA_INT_UNALIGNED, chunkOffBase + (qKey * 4L));
                int end = prefixOffsetsSegment.get(ValueLayout.JAVA_INT_UNALIGNED, chunkOffBase + ((qKey + 1) * 4L));
                for (int p = start; p < end; p++) {
                    int rowIdxInt = prefixPostingsSegment.get(ValueLayout.JAVA_INT_UNALIGNED, chunkPostBase + (p * 4L));
                    if (rowIdxInt < 0 || rowIdxInt >= size) continue;
                    int wordIdx = rowIdxInt >>> 6;
                    long mask = 1L << (rowIdxInt & 63);
                    if ((visited[wordIdx] & mask) != 0) continue;
                    visited[wordIdx] |= mask;
                    gatheredCount++;
                    evaluateCandidateGate2Heap(rowIdxInt & 0xFFFFFFFFL, activeT, zRoute, bQuery, bQueryMask, heapDists, heapRows, kCandidate);
                }
            }

            // Rank all 32 prefix bits globally by ascending margin |zRoute[d]|
            int prefixDims = Math.min(32, dimension);
            int[] globalBits = new int[prefixDims];
            for (int d = 0; d < prefixDims; d++) {
                globalBits[d] = d;
            }
            for (int i = 1; i < prefixDims; i++) {
                int keyDim = globalBits[i];
                float keyMargin = Math.abs(zRoute[keyDim]);
                int j = i - 1;
                while (j >= 0 && Math.abs(zRoute[globalBits[j]]) > keyMargin) {
                    globalBits[j + 1] = globalBits[j];
                    j--;
                }
                globalBits[j + 1] = keyDim;
            }

            // Pass 2: Always probe at least minHamming1Buckets lowest-margin Hamming-1 buckets (unless maxGate0Candidates reached)
            int probes = Math.min(minHamming1Buckets, prefixDims);
            for (int idx = 0; idx < probes && gatheredCount < maxGate0Candidates; idx++) {
                int d = globalBits[idx];
                int c = d >>> 3;
                int bit = d & 7;
                int bKey = queryChunkKeys[c] ^ (1 << bit);
                long chunkOffBase = c * (256L + 1L) * 4L;
                long chunkPostBase = (long) c * size * 4L;
                int start = prefixOffsetsSegment.get(ValueLayout.JAVA_INT_UNALIGNED, chunkOffBase + (bKey * 4L));
                int end = prefixOffsetsSegment.get(ValueLayout.JAVA_INT_UNALIGNED, chunkOffBase + ((bKey + 1) * 4L));
                for (int p = start; p < end; p++) {
                    int rowIdxInt = prefixPostingsSegment.get(ValueLayout.JAVA_INT_UNALIGNED, chunkPostBase + (p * 4L));
                    if (rowIdxInt < 0 || rowIdxInt >= size) continue;
                    int wordIdx = rowIdxInt >>> 6;
                    long mask = 1L << (rowIdxInt & 63);
                    if ((visited[wordIdx] & mask) != 0) continue;
                    visited[wordIdx] |= mask;
                    gatheredCount++;
                    evaluateCandidateGate2Heap(rowIdxInt & 0xFFFFFFFFL, activeT, zRoute, bQuery, bQueryMask, heapDists, heapRows, kCandidate);
                }
            }

            // Pass 3: Hamming-2 neighbor buckets if still undersaturated below pass3Target
            if (gatheredCount < pass3Target) {
                int[][] sortedBits = new int[4][8];
                for (int c = 0; c < 4; c++) {
                    for (int b = 0; b < 8; b++) {
                        sortedBits[c][b] = b;
                    }
                    int baseDim = c * 8;
                    for (int i = 1; i < 8; i++) {
                        int keyBit = sortedBits[c][i];
                        float keyMargin = (baseDim + keyBit < dimension) ? Math.abs(zRoute[baseDim + keyBit]) : Float.MAX_VALUE;
                        int j = i - 1;
                        while (j >= 0) {
                            int prevBit = sortedBits[c][j];
                            float prevMargin = (baseDim + prevBit < dimension) ? Math.abs(zRoute[baseDim + prevBit]) : Float.MAX_VALUE;
                            if (prevMargin <= keyMargin) break;
                            sortedBits[c][j + 1] = prevBit;
                            j--;
                        }
                        sortedBits[c][j + 1] = keyBit;
                    }
                }
                outerPass3:
                for (int r1 = 0; r1 < 8; r1++) {
                    for (int r2 = r1 + 1; r2 < 8; r2++) {
                        for (int c = 0; c < 4; c++) {
                            int b1 = sortedBits[c][r1];
                            int b2 = sortedBits[c][r2];
                            int bKey = queryChunkKeys[c] ^ (1 << b1) ^ (1 << b2);
                            long chunkOffBase = c * (256L + 1L) * 4L;
                            long chunkPostBase = (long) c * size * 4L;
                            int start = prefixOffsetsSegment.get(ValueLayout.JAVA_INT_UNALIGNED, chunkOffBase + (bKey * 4L));
                            int end = prefixOffsetsSegment.get(ValueLayout.JAVA_INT_UNALIGNED, chunkOffBase + ((bKey + 1) * 4L));
                            for (int p = start; p < end; p++) {
                                int rowIdxInt = prefixPostingsSegment.get(ValueLayout.JAVA_INT_UNALIGNED, chunkPostBase + (p * 4L));
                                if (rowIdxInt < 0 || rowIdxInt >= size) continue;
                                int wordIdx = rowIdxInt >>> 6;
                                long mask = 1L << (rowIdxInt & 63);
                                if ((visited[wordIdx] & mask) != 0) continue;
                                visited[wordIdx] |= mask;
                                gatheredCount++;
                                evaluateCandidateGate2Heap(rowIdxInt & 0xFFFFFFFFL, activeT, zRoute, bQuery, bQueryMask, heapDists, heapRows, kCandidate);
                            }
                            if (gatheredCount >= pass3Target) break outerPass3;
                        }
                    }
                }
            }

            int validCandidates = compactHeap(heapDists, heapRows, kCandidate);

            if (validCandidates == 0) {
                int limit = (int) Math.min(size, kCandidate);
                for (int i = 0; i < limit; i++) {
                    heapRows[i] = i;
                    heapDists[i] = 0;
                }
                validCandidates = limit;
            }

            finalResults[q] = rerankGate3(query, zQuery, heapDists, heapRows, validCandidates, k);
        });

        return finalResults;
    }

    private double computeExactL2FP8_LUT(float[] queryLut, long rowIdx, double currentLimit) {
        long rowOffset = rowIdx * (long) dimension;
        double sum = 0.0;
        int d = 0;
        for (; d + 7 < dimension; d += 8) {
            int b0 = fp8Segment.get(ValueLayout.JAVA_BYTE, rowOffset + d) & 0xFF;
            int b1 = fp8Segment.get(ValueLayout.JAVA_BYTE, rowOffset + d + 1) & 0xFF;
            int b2 = fp8Segment.get(ValueLayout.JAVA_BYTE, rowOffset + d + 2) & 0xFF;
            int b3 = fp8Segment.get(ValueLayout.JAVA_BYTE, rowOffset + d + 3) & 0xFF;
            int b4 = fp8Segment.get(ValueLayout.JAVA_BYTE, rowOffset + d + 4) & 0xFF;
            int b5 = fp8Segment.get(ValueLayout.JAVA_BYTE, rowOffset + d + 5) & 0xFF;
            int b6 = fp8Segment.get(ValueLayout.JAVA_BYTE, rowOffset + d + 6) & 0xFF;
            int b7 = fp8Segment.get(ValueLayout.JAVA_BYTE, rowOffset + d + 7) & 0xFF;
            sum += queryLut[(d << 8) | b0] + queryLut[((d + 1) << 8) | b1]
                 + queryLut[((d + 2) << 8) | b2] + queryLut[((d + 3) << 8) | b3]
                 + queryLut[((d + 4) << 8) | b4] + queryLut[((d + 5) << 8) | b5]
                 + queryLut[((d + 6) << 8) | b6] + queryLut[((d + 7) << 8) | b7];
            if (sum > currentLimit) {
                return sum;
            }
        }
        for (; d < dimension; d++) {
            int b = fp8Segment.get(ValueLayout.JAVA_BYTE, rowOffset + d) & 0xFF;
            sum += queryLut[(d << 8) | b];
        }
        return sum;
    }

    private double computeExactL2FP4(float[] rawQuery, long rowIdx, byte[] localFp4, int numBlocks, double currentLimit) {
        long rowOffset = rowIdx * (numBlocks * 9L);
        MemorySegment.copy(fp4Segment, ValueLayout.JAVA_BYTE, rowOffset, localFp4, 0, numBlocks * 9);
        double sum = 0.0;
        for (int b = 0; b < numBlocks; b++) {
            int blockOffset = b * 9;
            float scale = FP8_E4M3_LUT[localFp4[blockOffset] & 0xFF];
            int blockStart = b * 16;
            for (int j = 0; j < 8; j++) {
                byte packed = localFp4[blockOffset + 1 + j];
                int n0 = packed & 0xF;
                int n1 = (packed >>> 4) & 0xF;
                int d0 = blockStart + j * 2;
                int d1 = blockStart + j * 2 + 1;
                if (d0 < dimension) {
                    float diff = rawQuery[d0] - (FP4_E2M1_LUT[n0] * scale);
                    sum += diff * diff;
                }
                if (d1 < dimension) {
                    float diff = rawQuery[d1] - (FP4_E2M1_LUT[n1] * scale);
                    sum += diff * diff;
                }
            }
            if (sum > currentLimit) {
                return sum;
            }
        }
        return sum;
    }

    private double computeExactL2FP16(float[] rawQuery, long rowIdx, double currentLimit) {
        long rowOffset = rowIdx * dimension * 2L;
        double sum = 0.0;
        for (int d = 0; d < dimension; d++) {
            short fp16Val = fp16Segment.get(ValueLayout.JAVA_SHORT, rowOffset + d * 2L);
            float dbVal = Float.float16ToFloat(fp16Val);
            double diff = rawQuery[d] - dbVal;
            sum += diff * diff;
            if ((d & 7) == 7 && sum > currentLimit) {
                return sum;
            }
        }
        return sum;
    }

    private double computeAsymmetricL2DistanceOffHeap(float[] query, double queryL2Norm, double querySum, long rowIdx) {
        int totalMaskPopcount = 0;

        if (qMode == 1) { // 2-bit mode
            double sumPositive = 0.0;
            double sumActive = 0.0;
            int tierStartDim = 0;
            for (int tierIdx = 0; tierIdx < numTiers; tierIdx++) {
                int numLongs = tierLongs[tierIdx];
                int width = tierSizes[tierIdx];
                int halfBytes = (width + 7) / 8;
                long baseOffset = rowIdx * (2L * halfBytes);

                for (int l = 0; l < numLongs; l++) {
                    int validBytes = Math.min(8, halfBytes - l * 8);
                    int limit = Math.min(64, width - (l << 6));
                    long limitMask = limit == 64 ? -1L : (1L << limit) - 1L;
                    long mask = readTierWord(tierSegments[tierIdx], baseOffset + halfBytes + (l * 8L), validBytes) & limitMask;
                    if (mask == 0L)
                        continue;

                    totalMaskPopcount += Long.bitCount(mask);
                    long word = readTierWord(tierSegments[tierIdx], baseOffset + (l * 8L), validBytes) & limitMask;

                    int bitOffset = tierStartDim + (l << 6);
                    long active = mask;
                    while (active != 0) {
                        int bitIdx = Long.numberOfTrailingZeros(active);
                        float qVal = query[bitOffset + bitIdx];
                        sumActive += qVal;
                        if (((word >>> bitIdx) & 1L) != 0L) {
                            sumPositive += qVal;
                        }
                        active &= active - 1;
                    }
                }
                tierStartDim += width;
            }
            double invSqrtM = totalMaskPopcount > 0 ? 1.0 / Math.sqrt(totalMaskPopcount) : 0.0;
            double bNormSq = totalMaskPopcount > 0 ? 1.0 : 0.0;
            return bNormSq + queryL2Norm + invSqrtM * (2.0 * sumActive - 4.0 * sumPositive);
        } else { // 1-bit mode
            double sumPositive = 0.0;
            int tierStartDim = 0;
            for (int tierIdx = 0; tierIdx < numTiers; tierIdx++) {
                int numLongs = tierLongs[tierIdx];
                int width = tierSizes[tierIdx];
                int tierBytes = (width + 7) / 8;
                long baseOffset = rowIdx * tierBytes;

                for (int l = 0; l < numLongs; l++) {
                    int validBytes = Math.min(8, tierBytes - l * 8);
                    int limit = Math.min(64, width - (l << 6));
                    long limitMask = limit == 64 ? -1L : (1L << limit) - 1L;
                    long word = readTierWord(tierSegments[tierIdx], baseOffset + (l * 8L), validBytes) & limitMask;
                    int bitOffset = tierStartDim + (l << 6);
                    long active = word;
                    while (active != 0) {
                        int bitIdx = Long.numberOfTrailingZeros(active);
                        sumPositive += query[bitOffset + bitIdx];
                        active &= active - 1;
                    }
                }
                tierStartDim += width;
            }
            double invSqrtD = 1.0 / Math.sqrt(query.length);
            return 1.0 + queryL2Norm + invSqrtD * (2.0 * querySum - 4.0 * sumPositive);
        }
    }

    @Override
    public long queryPlanetaryGrid(float[][] queries, int[] families, int[] thresholds, MemorySegment votingMask) {
        return queryPlanetaryGrid(queries, families, thresholds, 0L, votingMask);
    }

    @Override
    public long queryPlanetaryGrid(float[][] queries, int[] families, int[] thresholds, long rawMaskAddress, MemorySegment votingMask) {
        final MemorySegment finalVotingMask = (votingMask == null && rawMaskAddress != 0L)
                ? MemorySegment.ofAddress(rawMaskAddress).reinterpret(size)
                : votingMask;

        if (queries == null || queries.length == 0 || size == 0) {
            return 0;
        }

        int numQueries = queries.length;
        long[][] bQueries = new long[numQueries][];
        long[][] bQueriesMask = new long[numQueries][];
        for (int q = 0; q < numQueries; q++) {
            float[] z = computeRoutingZ(queries[q], null);
            if (qMode == 1) {
                float qThreshold = TransformOperator.calculatePercentileThreshold(z, 0.20f);
                long[][] packed = transformOperator.quantize2Bit(z, qThreshold);
                bQueries[q] = packQueryByTiers(packed[0]);
                bQueriesMask[q] = packQueryByTiers(packed[1]);
            } else {
                bQueries[q] = packQueryByTiers(transformOperator.quantize1Bit(z));
            }
        }

        int activeT = activeTierIndex();
        long currentChunkSize = this.chunkSize;
        long numChunks = (size + currentChunkSize - 1) / currentChunkSize;

        // Disjoint index chunks own distinct byte offsets in finalVotingMask, eliminating shared locks and merge passes
        return IntStream.range(0, (int) numChunks).parallel().mapToLong(c -> {
            long startIdx = c * currentChunkSize;
            long endIdx = Math.min(startIdx + currentChunkSize, size);
            return executeVotingRange(startIdx, endIdx, activeT, numQueries, bQueries, bQueriesMask, families, thresholds, finalVotingMask);
        }).sum();
    }

    private long executeVotingRange(long startIdx, long endIdx, int activeT, int numQueries,
            long[][] bQueries, long[][] bQueriesMask, int[] families, int[] thresholds, MemorySegment finalVotingMask) {
        long[] dbWords = new long[totalTierLongs];
        long[] dbMasks = new long[totalTierLongs];

        MemorySegment metaSeg = this.metadataSegment;
        MemorySegment[] localTiers = this.tierSegments;
        long resonantCount = 0;

        for (long i = startIdx; i < endIdx; i++) {
            long metaVal = (metaSeg != null) ? metaSeg.get(ValueLayout.JAVA_LONG, i * 8L) : 2L;
            if ((metaVal & 1L) == 1L) {
                if (finalVotingMask != null) {
                    finalVotingMask.set(ValueLayout.JAVA_BYTE, i, (byte) 0);
                }
                continue;
            }

            if (qMode == 1) {
                for (int tierIdx = 0; tierIdx <= activeT; tierIdx++) {
                    int numLongs = tierLongs[tierIdx];
                    int width = tierSizes[tierIdx];
                    int offset = tierOffsets[tierIdx];
                    MemorySegment tierSeg = localTiers[tierIdx];
                    if ((width & 63) == 0) {
                        long baseOffset = i * (numLongs * 16L);
                        MemorySegment.copy(tierSeg, ValueLayout.JAVA_LONG, baseOffset, dbWords, offset, numLongs);
                        MemorySegment.copy(tierSeg, ValueLayout.JAVA_LONG, baseOffset + (numLongs * 8L), dbMasks, offset, numLongs);
                    } else {
                        int halfBytes = (width + 7) / 8;
                        long baseOffset = i * (2L * halfBytes);
                        for (int l = 0; l < numLongs; l++) {
                            int validBytes = Math.min(8, halfBytes - l * 8);
                            int remBits = Math.min(64, width - (l << 6));
                            long bitMask = (remBits == 64) ? -1L : ((1L << remBits) - 1L);
                            dbWords[offset + l] = readTierWord(tierSeg, baseOffset + (l * 8L), validBytes) & bitMask;
                            dbMasks[offset + l] = readTierWord(tierSeg, baseOffset + halfBytes + (l * 8L), validBytes) & bitMask;
                        }
                    }
                }
            } else {
                for (int tierIdx = 0; tierIdx <= activeT; tierIdx++) {
                    int numLongs = tierLongs[tierIdx];
                    int width = tierSizes[tierIdx];
                    int offset = tierOffsets[tierIdx];
                    MemorySegment tierSeg = localTiers[tierIdx];
                    if ((width & 63) == 0) {
                        long baseOffset = i * (numLongs * 8L);
                        MemorySegment.copy(tierSeg, ValueLayout.JAVA_LONG, baseOffset, dbWords, offset, numLongs);
                    } else {
                        int tierBytes = (width + 7) / 8;
                        long baseOffset = i * tierBytes;
                        for (int l = 0; l < numLongs; l++) {
                            int validBytes = Math.min(8, tierBytes - l * 8);
                            int remBits = Math.min(64, width - (l << 6));
                            long bitMask = (remBits == 64) ? -1L : ((1L << remBits) - 1L);
                            dbWords[offset + l] = readTierWord(tierSeg, baseOffset + (l * 8L), validBytes) & bitMask;
                        }
                    }
                }
            }

            byte maskVal = 0;
            for (int q = 0; q < numQueries; q++) {
                int totalDist = 0;
                boolean earlyExit = false;

                for (int tierIdx = 0; tierIdx <= activeT; tierIdx++) {
                    int numLongs = tierLongs[tierIdx];
                    int offset = tierOffsets[tierIdx];
                    int tierDist = 0;
                    if (qMode == 1) {
                        for (int l = 0; l < numLongs; l++) {
                            long qSign = bQueries[q][offset + l];
                            long qMask = bQueriesMask[q][offset + l];
                            long dbSign = dbWords[offset + l];
                            long dbMask = dbMasks[offset + l];

                            long mask4 = dbMask & qMask & (dbSign ^ qSign);
                            long mask1 = dbMask ^ qMask;
                            tierDist += 4 * Long.bitCount(mask4) + Long.bitCount(mask1);
                        }
                    } else {
                        for (int l = 0; l < numLongs; l++) {
                            tierDist += Long.bitCount(bQueries[q][offset + l] ^ dbWords[offset + l]);
                        }
                    }
                    totalDist += tierDist;

                    if (totalDist > thresholds[q]) {
                        earlyExit = true;
                        break;
                    }
                }

                if (!earlyExit) {
                    maskVal |= (byte) (1 << families[q]);
                }
            }
            if (finalVotingMask != null) {
                finalVotingMask.set(ValueLayout.JAVA_BYTE, i, maskVal);
            }
            if (Integer.bitCount(maskVal & 0xFF) >= 5) {
                resonantCount++;
            }
        }
        return resonantCount;
    }

    @Override
    public int getDimension() {
        return dimension;
    }

    @Override
    public long size() {
        return size;
    }

    @Override
    public byte getPlanetId() {
        return planetId;
    }

    @Override
    public long getPlanetRadius() {
        return planetRadius;
    }

    @Override
    public int getTierCount() {
        return numTiers;
    }

    @Override
    public void close() {
        if (cudaInitialized && deviceTierBuffers != null) {
            for (long devicePtr : deviceTierBuffers) {
                if (devicePtr != 0L) {
                    CudaMemoryManager.freeDevice(devicePtr);
                }
            }
            deviceTierBuffers = null;
            cudaInitialized = false;
        }
    }

    // =========================================================================
    // CUDA Acceleration Implementation & CPU Fallback
    // =========================================================================

    private static final int GPU_BATCH_THRESHOLD = 100;
    private static final int MIN_DIMENSION_FOR_GPU = 64;

    private long[] deviceTierBuffers;
    private boolean cudaInitialized = false;

    private synchronized void ensureCudaInitialized() {
        if (cudaInitialized || CudaDeviceManager.isAvailable() == 0) {
            return;
        }
        long[] buffers = new long[tierVectors.length];
        try {
            for (int i = 0; i < tierVectors.length; i++) {
                ByteBuffer tierBuffer = tierVectors[i];
                long ptr = CudaMemoryManager.allocDevice(tierBuffer.capacity());
                if (ptr == 0L) {
                    throw new IllegalStateException("Failed to allocate CUDA device buffer for tier " + i);
                }
                buffers[i] = ptr;
                long hostPtr = CudaMemoryManager.getDirectBufferAddress(tierBuffer);
                if (CudaMemoryManager.copyToDevice(ptr, hostPtr, tierBuffer.capacity()) != 0) {
                    throw new IllegalStateException("Failed to upload tier " + i + " to CUDA device");
                }
            }
            this.deviceTierBuffers = buffers;
            this.cudaInitialized = true;
        } catch (RuntimeException _) {
            for (long ptr : buffers) {
                if (ptr != 0L) {
                    CudaMemoryManager.freeDevice(ptr);
                }
            }
        }
    }

    @Override
    @SuppressWarnings("unchecked")
    public List<SearchResult>[] cudaBatchSearch(float[][] queries, int k) {
        if (queries == null || queries.length < GPU_BATCH_THRESHOLD || dimension < MIN_DIMENSION_FOR_GPU
                || qMode != 0 || size == 0 || k <= 0 || CudaDeviceManager.isAvailable() == 0) {
            return batchSearch(queries, k);
        }

        ensureCudaInitialized();
        if (!cudaInitialized || deviceTierBuffers == null) {
            return batchSearch(queries, k);
        }

        int numQueries = queries.length;
        int dbCount = Math.toIntExact(size);
        long queriesBytes = (long) numQueries * totalTierLongs * Long.BYTES;
        long distancesBytes = (long) numQueries * dbCount * Integer.BYTES;

        float[][] zQueries = new float[numQueries][];
        ByteBuffer queryBuffer = ByteBuffer.allocateDirect(Math.toIntExact(queriesBytes))
                .order(ByteOrder.nativeOrder());
        for (int q = 0; q < numQueries; q++) {
            zQueries[q] = transformOperator.preconditionAndRotate(queries[q]);
            float[] zRoute = computeRoutingZ(queries[q], zQueries[q]);
            long[] bQuery = packQueryByTiers(transformOperator.quantize1Bit(zRoute));
            for (long word : bQuery) {
                queryBuffer.putLong(word);
            }
        }
        queryBuffer.rewind();

        long deviceQueries = 0L;
        long deviceDistances = 0L;
        try {
            deviceQueries = CudaMemoryManager.allocDevice(queriesBytes);
            deviceDistances = CudaMemoryManager.allocDevice(distancesBytes);
            if (deviceQueries == 0L || deviceDistances == 0L) {
                return batchSearch(queries, k);
            }

            long queryBufferPtr = CudaMemoryManager.getDirectBufferAddress(queryBuffer);
            if (CudaMemoryManager.copyToDevice(deviceQueries, queryBufferPtr, queriesBytes) != 0) {
                return batchSearch(queries, k);
            }

            int status = pithos_cuda_launch_batch_hamming(
                    deviceTierBuffers, deviceQueries, deviceDistances,
                    dbCount, numQueries, tierVectors.length, tierOffsets, tierSizes);
            if (status != 0) {
                return batchSearch(queries, k);
            }

            ByteBuffer distanceBuffer = ByteBuffer.allocateDirect(Math.toIntExact(distancesBytes))
                    .order(ByteOrder.nativeOrder());
            long distanceBufferPtr = CudaMemoryManager.getDirectBufferAddress(distanceBuffer);
            if (CudaMemoryManager.copyFromDevice(distanceBufferPtr, deviceDistances, distancesBytes) != 0) {
                return batchSearch(queries, k);
            }

            int kCandidate = candidateCount(k);

            List<SearchResult>[] results = new List[numQueries];
            for (int q = 0; q < numQueries; q++) {
                int[] heapDists = new int[kCandidate];
                long[] heapRows = new long[kCandidate];
                Arrays.fill(heapDists, Integer.MAX_VALUE);

                for (int rowIdx = 0; rowIdx < dbCount; rowIdx++) {
                    if (metadataSegment != null && (metadataSegment.get(ValueLayout.JAVA_LONG, rowIdx * 8L) & 1L) == 1L) {
                        continue;
                    }
                    int dist = distanceBuffer.getInt((rowIdx * numQueries + q) * Integer.BYTES);
                    offerMaxHeap(heapDists, heapRows, kCandidate, dist, rowIdx);
                }

                int validCandidates = compactHeap(heapDists, heapRows, kCandidate);
                results[q] = rerankGate3(queries[q], zQueries[q], heapDists, heapRows, validCandidates, k);
            }
            return results;
        } finally {
            if (deviceQueries != 0L) {
                CudaMemoryManager.freeDevice(deviceQueries);
            }
            if (deviceDistances != 0L) {
                CudaMemoryManager.freeDevice(deviceDistances);
            }
        }
    }

    @Override
    public long cudaQueryPlanetaryGrid(float[][] queries, int[] families, int[] thresholds, MemorySegment votingMask) {
        return cudaQueryPlanetaryGrid(queries, families, thresholds, 0L, votingMask);
    }

    @Override
    public long cudaQueryPlanetaryGrid(float[][] queries, int[] families, int[] thresholds, long rawMaskAddress, MemorySegment votingMask) {
        if (queries == null || queries.length < GPU_BATCH_THRESHOLD || dimension < MIN_DIMENSION_FOR_GPU
                || qMode != 0 || size == 0 || CudaDeviceManager.isAvailable() == 0) {
            return queryPlanetaryGrid(queries, families, thresholds, rawMaskAddress, votingMask);
        }

        ensureCudaInitialized();
        if (!cudaInitialized || deviceTierBuffers == null) {
            return queryPlanetaryGrid(queries, families, thresholds, rawMaskAddress, votingMask);
        }

        int numQueries = queries.length;
        int dbCount = Math.toIntExact(size);
        long queriesBytes = (long) numQueries * totalTierLongs * Long.BYTES;
        long intArrayBytes = (long) numQueries * Integer.BYTES;

        ByteBuffer queryBuffer = ByteBuffer.allocateDirect(Math.toIntExact(queriesBytes))
                .order(ByteOrder.nativeOrder());
        for (float[] query : queries) {
            float[] z = computeRoutingZ(query, null);
            long[] bQuery = packQueryByTiers(transformOperator.quantize1Bit(z));
            for (long word : bQuery) {
                queryBuffer.putLong(word);
            }
        }
        queryBuffer.rewind();

        ByteBuffer familiesBuffer = ByteBuffer.allocateDirect(Math.toIntExact(intArrayBytes))
                .order(ByteOrder.nativeOrder());
        for (int family : families) {
            familiesBuffer.putInt(family);
        }
        familiesBuffer.rewind();

        ByteBuffer thresholdsBuffer = ByteBuffer.allocateDirect(Math.toIntExact(intArrayBytes))
                .order(ByteOrder.nativeOrder());
        for (int threshold : thresholds) {
            thresholdsBuffer.putInt(threshold);
        }
        thresholdsBuffer.rewind();

        long deviceQueries = 0L;
        long deviceFamilies = 0L;
        long deviceThresholds = 0L;
        long deviceVotingMask = 0L;
        try {
            deviceQueries = CudaMemoryManager.allocDevice(queriesBytes);
            deviceFamilies = CudaMemoryManager.allocDevice(intArrayBytes);
            deviceThresholds = CudaMemoryManager.allocDevice(intArrayBytes);
            deviceVotingMask = CudaMemoryManager.allocDevice(size);
            if (deviceQueries == 0L || deviceFamilies == 0L || deviceThresholds == 0L || deviceVotingMask == 0L) {
                return queryPlanetaryGrid(queries, families, thresholds, rawMaskAddress, votingMask);
            }

            if (CudaMemoryManager.copyToDevice(deviceQueries, CudaMemoryManager.getDirectBufferAddress(queryBuffer), queriesBytes) != 0
                    || CudaMemoryManager.copyToDevice(deviceFamilies, CudaMemoryManager.getDirectBufferAddress(familiesBuffer), intArrayBytes) != 0
                    || CudaMemoryManager.copyToDevice(deviceThresholds, CudaMemoryManager.getDirectBufferAddress(thresholdsBuffer), intArrayBytes) != 0) {
                return queryPlanetaryGrid(queries, families, thresholds, rawMaskAddress, votingMask);
            }

            int status = pithos_cuda_launch_voting(
                    deviceTierBuffers, deviceQueries, deviceFamilies, deviceThresholds,
                    deviceVotingMask, dbCount, numQueries, families.length, totalTierLongs);
            if (status != 0) {
                return queryPlanetaryGrid(queries, families, thresholds, rawMaskAddress, votingMask);
            }

            ByteBuffer votingBuffer = ByteBuffer.allocateDirect(dbCount).order(ByteOrder.nativeOrder());
            if (CudaMemoryManager.copyFromDevice(CudaMemoryManager.getDirectBufferAddress(votingBuffer), deviceVotingMask, size) != 0) {
                return queryPlanetaryGrid(queries, families, thresholds, rawMaskAddress, votingMask);
            }

            final MemorySegment finalVotingMask = (votingMask == null && rawMaskAddress != 0L)
                    ? MemorySegment.ofAddress(rawMaskAddress).reinterpret(size)
                    : votingMask;

            long count = 0;
            for (int i = 0; i < dbCount; i++) {
                boolean tombstoned = metadataSegment != null && (metadataSegment.get(ValueLayout.JAVA_LONG, i * 8L) & 1L) == 1L;
                byte v = tombstoned ? 0 : votingBuffer.get(i);
                if (Integer.bitCount(v & 0xFF) >= 5) {
                    count++;
                }
                if (finalVotingMask != null) {
                    finalVotingMask.set(ValueLayout.JAVA_BYTE, i, v);
                }
            }
            return count;
        } finally {
            if (deviceQueries != 0L) {
                CudaMemoryManager.freeDevice(deviceQueries);
            }
            if (deviceFamilies != 0L) {
                CudaMemoryManager.freeDevice(deviceFamilies);
            }
            if (deviceThresholds != 0L) {
                CudaMemoryManager.freeDevice(deviceThresholds);
            }
            if (deviceVotingMask != 0L) {
                CudaMemoryManager.freeDevice(deviceVotingMask);
            }
        }
    }

    private static int pithos_cuda_launch_batch_hamming(
        long[] deviceTierBuffers, long deviceQueries, long deviceDistances,
        int numDbVectors, int numQueries, int numTiers, int[] tierOffsets, int[] tierSizes
    ) {
        return CudaNativeBindings.pithos_cuda_launch_batch_hamming(
            deviceTierBuffers, deviceQueries, deviceDistances,
            numDbVectors, numQueries, numTiers, tierOffsets, tierSizes
        );
    }

    private static int pithos_cuda_launch_voting(
        long[] deviceTierBuffers, long deviceQueries, long deviceFamilies, long deviceThresholds,
        long deviceVotingMask, int numDbVectors, int numQueries, int numFamilies, int numWordsPerVector
    ) {
        return CudaNativeBindings.pithos_cuda_launch_voting(
            deviceTierBuffers, deviceQueries, deviceFamilies, deviceThresholds,
            deviceVotingMask, numDbVectors, numQueries, numFamilies, numWordsPerVector
        );
    }
}