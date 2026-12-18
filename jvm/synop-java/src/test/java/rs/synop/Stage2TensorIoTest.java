package rs.synop;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalLong;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import rs.synop.core.Tensor;
import rs.synop.io.GgmlConstants;
import rs.synop.io.GgufFile;
import rs.synop.io.GgufTensorInfo;
import rs.synop.io.GgufWriter;
import rs.synop.io.IoFormatCatalog;
import rs.synop.io.MmapFile;
import rs.synop.io.ParallelBatchIndices;
import rs.synop.io.SafetensorsBundle;
import rs.synop.io.SynopIo;
import rs.synop.linalg.BsrMatrix;
import rs.synop.linalg.CooMatrix;
import rs.synop.linalg.CscMatrix;
import rs.synop.linalg.CsrMatrix;
import rs.synop.linalg.EighDecomposition;
import rs.synop.linalg.EinsumSpecInfo;
import rs.synop.linalg.KnnResult;
import rs.synop.linalg.KrylovSolution;
import rs.synop.linalg.Linalg;
import rs.synop.linalg.LinalgTelemetryInfo;
import rs.synop.linalg.LuDecomposition;
import rs.synop.linalg.MatrixSqrtResult;
import rs.synop.linalg.QrDecomposition;
import rs.synop.linalg.RadiusNeighbor;
import rs.synop.linalg.SlogdetResult;
import rs.synop.linalg.SparseShape;
import rs.synop.linalg.SvdDecomposition;
import rs.synop.linalg.TensorBackendCatalog;
import rs.synop.linalg.TensorMetaInfo;
import rs.synop.nativeabi.NativeIo;
import rs.synop.nativeabi.NativeTensor;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

final class Stage2TensorIoTest {

    @Test
    void allNinePodStructLayoutsMatchC99StaticAssertsByteForByte() {
        // synop_c_tensor.h (6 PODs)
        assertEquals(184L, NativeTensor.TENSOR_META_INFO_LAYOUT.byteSize());
        assertEquals(24L, NativeTensor.LINALG_TELEMETRY_INFO_LAYOUT.byteSize());
        assertEquals(16L, NativeTensor.SLOGDET_RESULT_LAYOUT.byteSize());
        assertEquals(16L, NativeTensor.KRYLOV_STATS_LAYOUT.byteSize());
        assertEquals(16L, NativeTensor.RADIUS_NEIGHBOR_LAYOUT.byteSize());
        assertEquals(48L, NativeTensor.TENSOR_BACKEND_CATALOG_LAYOUT.byteSize());

        // synop_c_io.h (3 PODs)
        assertEquals(36L, NativeIo.GGML_CONSTANTS_LAYOUT.byteSize());
        assertEquals(288L, NativeIo.GGUF_TENSOR_INFO_LAYOUT.byteSize());
        assertEquals(60L, NativeIo.IO_FORMAT_CATALOG_LAYOUT.byteSize());
    }

    @Test
    void einsumSpecMetaInfoAndTelemetryCounters() {
        EinsumSpecInfo spec = Linalg.parseEinsumSpec("ij,jk->ik", new int[] {2, 2}).unwrap();
        assertEquals("ik", spec.outputSubscripts());
        assertEquals(2L, spec.inputCount());

        try (Tensor a = Tensor.fromF32(new float[] {1f, 2f, 3f, 4f, 5f, 6f}, new long[] {2, 3}).unwrap();
             Tensor b = Tensor.fromF32(new float[] {7f, 8f, 9f, 10f, 11f, 12f}, new long[] {3, 2}).unwrap();
             Tensor out = Linalg.einsum("ij,jk->ik", a, b).unwrap()) {
            assertArrayEquals(new long[] {2, 2}, out.shape().unwrap());
            assertArrayEquals(new float[] {58f, 64f, 139f, 154f}, out.toF32Array().unwrap(), 1e-4f);

            TensorMetaInfo meta = Linalg.tensorMetaInfo(out).unwrap();
            assertEquals(2, meta.rank());
            assertEquals(4L, meta.numel());
            assertEquals(16L, meta.byteLen());
            assertEquals(0L, meta.byteOffset());
            assertTrue(meta.isContiguous());
            assertFalse(meta.isConjugated());
            assertFalse(meta.isNegated());
            assertEquals(2L, meta.dims()[0]);
            assertEquals(2L, meta.dims()[1]);
            assertFalse(meta.storageFormat().isBlank());
        }

        LinalgTelemetryInfo telem = Linalg.telemetryCounters().unwrap();
        assertTrue(telem.cusolverHandleCreates() >= 0L);
        assertTrue(telem.cusolverSvdCalls() >= 0L);
        assertTrue(telem.gpuKrylovKernelLaunches() >= 0L);
    }

    @Test
    void exactLinearAlgebraDecompositionsSolversNormsAndMatrixFunctions() {
        // 2x2 SPD matrix A = [[4, 2], [2, 3]], det = 8
        float[] spdData = new float[] {4f, 2f, 2f, 3f};
        float[] rhsVec = new float[] {8f, 7f}; // A * [1.25, 1.5]^T = [8, 7]

        try (Tensor a = Tensor.fromF32(spdData, new long[] {2, 2}).unwrap();
             Tensor b = Tensor.fromF32(rhsVec, new long[] {2, 1}).unwrap()) {

            // Cholesky lower & upper: L * L^T = A
            try (Tensor cholL = Linalg.cholesky(a, false).unwrap();
                 Tensor cholU = Linalg.cholesky(a, true).unwrap()) {
                float[] lVals = cholL.toF32Array().unwrap();
                assertEquals(2.0f, lVals[0], 1e-4f);
                assertEquals(0.0f, lVals[1], 1e-4f);
                assertEquals(1.0f, lVals[2], 1e-4f);
                assertEquals((float) Math.sqrt(2.0), lVals[3], 1e-4f);

                float[] uVals = cholU.toF32Array().unwrap();
                assertEquals(2.0f, uVals[0], 1e-4f);
                assertEquals(1.0f, uVals[1], 1e-4f);
                assertEquals(0.0f, uVals[2], 1e-4f);
                assertEquals((float) Math.sqrt(2.0), uVals[3], 1e-4f);

                // Triangular solve: L y = b
                try (Tensor y = Linalg.triangularSolve(cholL, b, false, false).unwrap()) {
                    float[] yVals = y.toF32Array().unwrap();
                    assertEquals(4.0f, yVals[0], 1e-4f);
                    assertEquals(3.0f / (float) Math.sqrt(2.0), yVals[1], 1e-4f);
                }
            }

            // LU factorization
            try (LuDecomposition lu = Linalg.lu(a).unwrap()) {
                assertEquals(2, lu.pivotIndices().length);
                assertTrue(Math.abs(lu.sign()) == 1.0);
                assertArrayEquals(new long[] {2, 2}, lu.l().shape().unwrap());
                assertArrayEquals(new long[] {2, 2}, lu.u().shape().unwrap());
            }

            // QR factorization
            try (QrDecomposition qr = Linalg.qr(a, true).unwrap();
                 Tensor recon = qr.q().matmul(qr.r()).unwrap()) {
                assertArrayEquals(spdData, recon.toF32Array().unwrap(), 1e-4f);
            }

            // Symmetric eigendecomposition: trace = 7, det = 8
            try (EighDecomposition eigh = Linalg.eigh(a).unwrap()) {
                float[] vals = eigh.eigenvalues().toF32Array().unwrap();
                assertEquals(2, vals.length);
                assertEquals(7.0f, vals[0] + vals[1], 1e-4f);
                assertEquals(8.0f, vals[0] * vals[1], 1e-4f);
            }

            // SVD
            try (SvdDecomposition svd = Linalg.svd(a, false).unwrap()) {
                float[] s = svd.s().toF32Array().unwrap();
                assertEquals(2, s.length);
                assertTrue(s[0] >= s[1] && s[1] > 0f);
                assertEquals(8.0f, s[0] * s[1], 1e-4f);
            }

            // Solve A x = b -> [1.25, 1.5]
            try (Tensor x = Linalg.solve(a, b).unwrap()) {
                assertArrayEquals(new float[] {1.25f, 1.5f}, x.toF32Array().unwrap(), 1e-4f);
            }

            // Inverse & Pseudoinverse: A * A^-1 = I
            try (Tensor aInv = Linalg.inv(a).unwrap();
                 Tensor prod = a.matmul(aInv).unwrap()) {
                assertArrayEquals(new float[] {1f, 0f, 0f, 1f}, prod.toF32Array().unwrap(), 1e-4f);
            }
            try (Tensor aPinv = Linalg.pinv(a, 1e-6).unwrap();
                 Tensor prod = a.matmul(aPinv).unwrap()) {
                assertArrayEquals(new float[] {1f, 0f, 0f, 1f}, prod.toF32Array().unwrap(), 1e-3f);
            }

            // det & slogdet
            assertEquals(8.0, Linalg.det(a).unwrap(), 1e-4);
            SlogdetResult sd = Linalg.slogdet(a).unwrap();
            assertEquals(1.0, sd.sign(), 1e-6);
            assertEquals(Math.log(8.0), sd.logabsdet(), 1e-4);

            // Matrix norms (Frobenius & spectral) + nuclear norm + cond
            double frob = Linalg.matrixNorm(a).unwrap();
            assertEquals(Math.sqrt(16 + 4 + 4 + 9), frob, 1e-4);
            double spectral = Linalg.matrixNorm(a, 2.0).unwrap();
            assertTrue(spectral > 0.0 && spectral <= frob + 1e-4);
            double nuc = Linalg.nuclearNorm(a).unwrap();
            assertEquals(7.0, nuc, 1e-4); // SPD nuclear norm == trace
            double cond = Linalg.cond(a).unwrap();
            assertTrue(cond > 1.0 && Double.isFinite(cond));

            // Matrix exponential: exp(diag(0, 1)) = diag(1, e)
            try (Tensor diag = Tensor.fromF32(new float[] {0f, 0f, 0f, 1f}, new long[] {2, 2}).unwrap();
                 Tensor expm = Linalg.matrixExp(diag).unwrap()) {
                assertArrayEquals(
                        new float[] {1f, 0f, 0f, (float) Math.E},
                        expm.toF32Array().unwrap(),
                        1e-4f);
            }

            // SPD matrix square root & inverse square root: sqrt * invSqrt = I
            try (MatrixSqrtResult ms = Linalg.matrixSqrtSpd(a, 1e-7).unwrap();
                 Tensor sq = ms.sqrt().matmul(ms.sqrt()).unwrap();
                 Tensor id = ms.sqrt().matmul(ms.invSqrt()).unwrap()) {
                assertArrayEquals(spdData, sq.toF32Array().unwrap(), 1e-3f);
                assertArrayEquals(new float[] {1f, 0f, 0f, 1f}, id.toF32Array().unwrap(), 1e-3f);
            }

            // Newton-Schulz orthogonalization (Muon quintic polynomial keeps Gram nearly diagonal)
            try (Tensor ortho = Linalg.newtonSchulzOrthogonalize(a, 5, 1e-7).unwrap();
                 Tensor gram = ortho.matmul(ortho, true).unwrap()) {
                assertArrayEquals(new long[] {2, 2}, ortho.shape().unwrap());
                assertTrue(ortho.assertFinite().isOk());
                float[] gVals = gram.toF32Array().unwrap();
                assertTrue(gVals[0] > 0.3f && gVals[0] < 1.5f, "diag0=" + gVals[0]);
                assertTrue(gVals[3] > 0.3f && gVals[3] < 1.5f, "diag1=" + gVals[3]);
                assertEquals(0.0f, gVals[1], 0.1f);
                assertEquals(0.0f, gVals[2], 0.1f);
            }
        }
    }

    @Test
    void krylovSolversRandomizedSpectralAndScaledGroupedGemm() {
        // SPD 2x2: A = [[4, 1], [1, 3]], x = [1, 2] -> b = [6, 7]
        try (Tensor a = Tensor.fromF32(new float[] {4f, 1f, 1f, 3f}, new long[] {2, 2}).unwrap();
             Tensor b = Tensor.fromF32(new float[] {6f, 7f}, new long[] {2}).unwrap()) {

            try (KrylovSolution cg = Linalg.solveCg(a, b, 50, 1e-6, 1e-9).unwrap()) {
                assertArrayEquals(new float[] {1f, 2f}, cg.solution().toF32Array().unwrap(), 1e-3f);
                assertTrue(cg.stats().relResidual() < 1e-4);
                assertTrue(cg.stats().iterations() >= 1);
            }

            try (KrylovSolution gmres = Linalg.solveGmres(a, b, 4, 20, 1e-6).unwrap()) {
                assertArrayEquals(new float[] {1f, 2f}, gmres.solution().toF32Array().unwrap(), 1e-3f);
                assertTrue(gmres.stats().relResidual() < 1e-4);
            }

            // Hutchinson trace estimator on 2x2 with trace = 7
            double estTrace = Linalg.hutchinsonTrace(a, 64, 42L).unwrap();
            assertTrue(Double.isFinite(estTrace));
            assertEquals(7.0, estTrace, 3.0);

            // Randomized SVD on rank-2 4x4 matrix
            float[] mat4 = new float[] {
                3f, 0f, 0f, 0f,
                0f, 2f, 0f, 0f,
                0f, 0f, 0.1f, 0f,
                0f, 0f, 0f, 0.05f
            };
            try (Tensor m4 = Tensor.fromF32(mat4, new long[] {4, 4}).unwrap();
                 SvdDecomposition rsvd = Linalg.randomizedSvd(m4, 2, 2, 2, 7L).unwrap()) {
                float[] s = rsvd.s().toF32Array().unwrap();
                assertEquals(2, s.length);
                assertEquals(3.0f, s[0], 0.1f);
                assertEquals(2.0f, s[1], 0.1f);
            }

            // Scaled MM: (2 * I) @ (3 * A) = 6 * A
            try (Tensor id = Tensor.fromF32(new float[] {1f, 0f, 0f, 1f}, new long[] {2, 2}).unwrap();
                 Tensor smm = Linalg.scaledMm(id, a, 2.0f, 3.0f, "f32").unwrap()) {
                assertArrayEquals(new float[] {24f, 6f, 6f, 18f}, smm.toF32Array().unwrap(), 1e-4f);
            }

            // Grouped MM (MoE): 2 experts, 3 tokens (2 for expert 0, 1 for expert 1)
            try (Tensor xPacked = Tensor.fromF32(new float[] {1f, 2f, 3f, 4f, 5f, 6f}, new long[] {3, 2}).unwrap();
                 Tensor w0 = Tensor.fromF32(new float[] {1f, 0f, 0f, 1f}, new long[] {2, 2}).unwrap();
                 Tensor w1 = Tensor.fromF32(new float[] {2f, 0f, 0f, 2f}, new long[] {2, 2}).unwrap();
                 Tensor gmm = Linalg.groupedMm(xPacked, new Tensor[] {w0, w1}, new int[] {2, 3}, false).unwrap()) {
                assertArrayEquals(new long[] {3, 2}, gmm.shape().unwrap());
                assertArrayEquals(
                        new float[] {1f, 2f, 3f, 4f, 10f, 12f},
                        gmm.toF32Array().unwrap(),
                        1e-4f);
            }
        }
    }

    @Test
    void sparseMatricesCsrCooCscBsrRoundtripAndSpmmSpmvSddmm() {
        // Dense 2x3: [[1, 0, 2], [0, 3, 0]]
        float[] denseVals = new float[] {1f, 0f, 2f, 0f, 3f, 0f};
        try (Tensor dense = Tensor.fromF32(denseVals, new long[] {2, 3}).unwrap();
             Tensor rhs = Tensor.fromF32(new float[] {1f, 2f, 3f, 4f, 5f, 6f}, new long[] {3, 2}).unwrap();
             Tensor vec = Tensor.fromF32(new float[] {10f, 20f, 30f}, new long[] {3}).unwrap();
             Tensor lhs = Tensor.fromF32(new float[] {1f, 2f, 3f, 4f}, new long[] {2, 2}).unwrap();
             Tensor sddmmRhs = Tensor.fromF32(new float[] {1f, 0f, 0f, 1f, 1f, 1f}, new long[] {3, 2}).unwrap()) {

            // CSR
            CsrMatrix csr = Linalg.csrFromDense(dense, 0.0f).unwrap();
            try {
                assertTrue(csr.isValid());
                assertEquals(new SparseShape(2L, 3L), csr.shape().unwrap());
                assertEquals(3L, csr.nnz().unwrap());

                try (CsrMatrix csrT = csr.transpose().unwrap()) {
                    assertEquals(new SparseShape(3L, 2L), csrT.shape().unwrap());
                    assertEquals(3L, csrT.nnz().unwrap());
                }

                // SpMM: [[1,0,2],[0,3,0]] @ [[1,2],[3,4],[5,6]] = [[11,14],[9,12]]
                try (Tensor ySpmm = csr.spmm(rhs).unwrap()) {
                    assertArrayEquals(new float[] {11f, 14f, 9f, 12f}, ySpmm.toF32Array().unwrap(), 1e-4f);
                }

                // SpMV: [[1,0,2],[0,3,0]] @ [10,20,30] = [70, 60]
                try (Tensor ySpmv = csr.spmv(vec).unwrap()) {
                    assertArrayEquals(new float[] {70f, 60f}, ySpmv.toF32Array().unwrap(), 1e-4f);
                }

                // SDDMM
                try (CsrMatrix sddmmOut = csr.sddmm(lhs, sddmmRhs).unwrap()) {
                    assertEquals(new SparseShape(2L, 3L), sddmmOut.shape().unwrap());
                    assertEquals(3L, sddmmOut.nnz().unwrap());
                }

                // CSR -> CSC via both CsrMatrix.toCsc and CscMatrix.fromCsr
                try (CscMatrix csc1 = csr.toCsc().unwrap();
                     CscMatrix csc2 = Linalg.cscFromCsr(csr).unwrap();
                     Tensor yCsc = csc2.spmm(rhs).unwrap()) {
                    assertEquals(new SparseShape(2L, 3L), csc1.shape().unwrap());
                    assertEquals(3L, csc1.nnz().unwrap());
                    assertEquals(new SparseShape(2L, 3L), csc2.shape().unwrap());
                    assertEquals(3L, csc2.nnz().unwrap());
                    assertArrayEquals(new float[] {11f, 14f, 9f, 12f}, yCsc.toF32Array().unwrap(), 1e-4f);
                }
            } finally {
                csr.close();
            }
            // Idempotent close & post-close error check
            csr.close();
            assertFalse(csr.isValid());
            assertEquals(SynopStatus.ERR_NULL_POINTER, csr.nnz().error().status());

            // COO -> CSR
            try (CooMatrix coo = Linalg.newCooMatrix(
                            2, 3,
                            new int[] {0, 0, 1},
                            new int[] {0, 2, 1},
                            new float[] {1f, 2f, 3f})
                    .unwrap();
                 CsrMatrix fromCoo = coo.toCsr().unwrap();
                 Tensor yFromCoo = fromCoo.spmv(vec).unwrap()) {
                assertEquals(new SparseShape(2L, 3L), coo.shape().unwrap());
                assertEquals(3L, coo.nnz().unwrap());
                assertArrayEquals(new float[] {70f, 60f}, yFromCoo.toF32Array().unwrap(), 1e-4f);
            }

            // BSR: 1x1 block of size 2x2 = [[2, 0], [0, 3]]
            try (BsrMatrix bsr = Linalg.newBsrMatrix(
                            1, 1, 2, 2,
                            new int[] {0, 1},
                            new int[] {0},
                            new float[] {2f, 0f, 0f, 3f})
                    .unwrap();
                 Tensor x2 = Tensor.fromF32(new float[] {1f, 2f, 3f, 4f}, new long[] {2, 2}).unwrap();
                 Tensor yBsr = bsr.spmm(x2).unwrap()) {
                assertEquals(new SparseShape(2L, 2L), bsr.shape().unwrap());
                assertEquals(4L, bsr.nnz().unwrap());
                assertArrayEquals(new float[] {2f, 4f, 9f, 12f}, yBsr.toF32Array().unwrap(), 1e-4f);
            }
        }
    }

    @Test
    void spatialGraphPrimitivesAndBackendCatalog() {
        // 4 points in 2D: (0,0), (1,0), (0,1), (10,10)
        float[] pts = new float[] {
            0f, 0f,
            1f, 0f,
            0f, 1f,
            10f, 10f
        };
        float[] qrs = new float[] {0.1f, 0.1f};

        try (Tensor points = Tensor.fromF32(pts, new long[] {4, 2}).unwrap();
             Tensor queries = Tensor.fromF32(qrs, new long[] {1, 2}).unwrap()) {

            // kNN
            KnnResult knn = Linalg.knnSearch(points, queries, 2).unwrap();
            assertEquals(2, knn.indices().length);
            assertEquals(0, knn.indices()[0]);
            assertTrue(knn.distsSq()[0] <= knn.distsSq()[1]);

            // Radius search (r = 1.5 catches points 0, 1, 2 but not 3)
            List<RadiusNeighbor> neighbors = Linalg.radiusSearch(points, queries, 1.5f).unwrap();
            assertEquals(3, neighbors.size());
            assertTrue(neighbors.stream().allMatch(n -> n.queryIdx() == 0 && n.dist() <= 1.5));

            // Ball query
            int[] ball = Linalg.ballQuery(points, queries, 1.5f, 2).unwrap();
            assertEquals(2, ball.length);
            assertTrue(ball[0] >= 0 && ball[0] < 3);

            // Farthest point sampling
            int[] fps = Linalg.farthestPointSampling(points, 2, 0).unwrap();
            assertArrayEquals(new int[] {0, 3}, fps);

            // Scatter reduce & scatter softmax
            try (Tensor src = Tensor.fromF32(new float[] {1f, 2f, 3f, 4f, 5f, 6f}, new long[] {3, 2}).unwrap();
                 Tensor summed = Linalg.scatterReduce(src, new int[] {0, 0, 1}, 2, "sum").unwrap();
                 Tensor probs = Linalg.scatterSoftmax(src, new int[] {0, 0, 1}, 2).unwrap()) {
                assertArrayEquals(new float[] {4f, 6f, 5f, 6f}, summed.toF32Array().unwrap(), 1e-4f);
                float[] p = probs.toF32Array().unwrap();
                // Edges 0 and 1 belong to dst 0 -> their probs per column sum to 1
                assertEquals(1.0f, p[0] + p[2], 1e-4f);
                assertEquals(1.0f, p[1] + p[3], 1e-4f);
                // Edge 2 is sole edge for dst 1 -> prob = 1
                assertEquals(1.0f, p[4], 1e-4f);
                assertEquals(1.0f, p[5], 1e-4f);
            }
        }

        TensorBackendCatalog cat = Linalg.backendCatalog().unwrap();
        assertEquals(45, cat.pubUseSymbolCount());
        assertTrue(cat.linalgBackendsRegistered());
        assertTrue(cat.sparseSpatialBackendsRegistered());
        assertTrue(cat.cusolverVtableBytes() > 0);
        assertTrue(cat.tensorMetaBytes() > 0);
    }

    @Test
    void safetensorsMemoryAndDiskRoundtripWithMmap(@TempDir Path tmpDir) {
        float[] wData = new float[] {1.5f, -2.5f, 3.0f, 4.25f};
        float[] bData = new float[] {0.25f, -0.75f};

        try (Tensor w = Tensor.fromF32(wData, new long[] {2, 2}).unwrap();
             Tensor b = Tensor.fromF32(bData, new long[] {2}).unwrap()) {
            Map<String, Tensor> tensors = new LinkedHashMap<>();
            tensors.put("layer.weight", w);
            tensors.put("layer.bias", b);
            Map<String, String> meta = Map.of("framework", "synop-java", "stage", "2");

            // In-memory serialize -> deserialize
            byte[] serialized = SynopIo.serializeSafetensors(tensors, meta).unwrap();
            assertTrue(serialized.length > 32);

            try (SafetensorsBundle bundle = SynopIo.deserializeSafetensors(serialized).unwrap()) {
                assertTrue(bundle.isValid());
                assertEquals(2L, bundle.length().unwrap());
                assertEquals(List.of("layer.bias", "layer.weight"), bundle.keys().unwrap());
                assertEquals("layer.bias", bundle.keyAt(0L).unwrap());

                try (Tensor rw = bundle.getTensor("layer.weight").unwrap();
                     Tensor rb = bundle.getTensor("layer.bias").unwrap()) {
                    assertArrayEquals(new long[] {2, 2}, rw.shape().unwrap());
                    assertArrayEquals(wData, rw.toF32Array().unwrap(), 1e-6f);
                    assertArrayEquals(bData, rb.toF32Array().unwrap(), 1e-6f);
                }
            }

            // Disk save -> load + MmapFile zero-copy read verification
            Path stFile = tmpDir.resolve("weights.safetensors");
            assertTrue(SynopIo.saveSafetensors(stFile, tensors, meta).isOk());

            try (SafetensorsBundle loaded = SynopIo.loadSafetensors(stFile).unwrap();
                 Tensor rw = loaded.getTensor("layer.weight").unwrap()) {
                assertEquals(2L, loaded.length().unwrap());
                assertArrayEquals(wData, rw.toF32Array().unwrap(), 1e-6f);
            }

            MmapFile mmap = SynopIo.openMmap(stFile).unwrap();
            try {
                assertTrue(mmap.isValid());
                assertFalse(mmap.isEmpty().unwrap());
                long fileLen = mmap.length().unwrap();
                assertEquals(serialized.length, fileLen);
                byte[] header8 = mmap.readBytes(0L, 8L).unwrap();
                assertEquals(8, header8.length);
                byte[] allBytes = mmap.readAllBytes().unwrap();
                assertEquals(fileLen, allBytes.length);
            } finally {
                mmap.close();
            }
            mmap.close();
            assertFalse(mmap.isValid());
            assertEquals(SynopStatus.ERR_NULL_POINTER, mmap.length().error().status());
        }
    }

    @Test
    void ggufV3WriterAndParserMemoryAndDiskRoundtrip(@TempDir Path tmpDir) {
        GgmlConstants ggml = SynopIo.ggmlConstants().unwrap();
        assertEquals(0, ggml.f32());
        assertTrue(ggml.q4_0() > 0);
        assertTrue(ggml.q8_0() > 0);

        Optional<String> sfF32 = SynopIo.ggmlTypeToStorageFormat(ggml.f32()).unwrap();
        assertTrue(sfF32.isPresent());
        assertFalse(sfF32.get().isBlank());
        assertTrue(SynopIo.ggmlTypeToStorageFormat(999999).unwrap().isEmpty());

        OptionalLong bytesF32 = SynopIo.ggmlTensorByteLen(ggml.f32(), 16L).unwrap();
        assertEquals(OptionalLong.of(64L), bytesF32);
        assertTrue(SynopIo.ggmlTensorByteLen(999999, 16L).unwrap().isEmpty());

        float[] embedVals = new float[] {0.5f, 1.0f, -1.5f, 2.0f, 2.5f, -3.0f};
        Path ggufPath = tmpDir.resolve("mini.gguf");
        byte[] rawGguf;

        try (Tensor embed = Tensor.fromF32(embedVals, new long[] {2, 3}).unwrap();
             GgufWriter writer = SynopIo.newGgufWriter().unwrap()) {
            assertTrue(writer.isValid());
            assertTrue(writer.addMetaStr("general.architecture", "synop-test").isOk());
            assertTrue(writer.addMetaU32("synop.layers", 4).isOk());
            assertTrue(writer.addMetaF32("synop.rope_theta", 10000.0f).isOk());
            assertTrue(writer.addMetaBool("synop.tie_embeddings", true).isOk());
            assertTrue(writer.addDenseTensor("tok_embeddings.weight", embed).isOk());

            rawGguf = writer.finishBytes().unwrap();
            assertTrue(rawGguf.length > 64);
            assertTrue(writer.save(ggufPath).isOk());
        }

        // Parse from memory
        try (GgufFile parsed = SynopIo.parseGguf(rawGguf).unwrap()) {
            assertTrue(parsed.isValid());
            assertEquals(3, parsed.version().unwrap());
            assertTrue(parsed.dataSectionOffset().unwrap() > 0L);
            assertEquals(1L, parsed.tensorCount().unwrap());

            GgufTensorInfo info = parsed.tensorInfoAt(0L).unwrap();
            assertEquals("tok_embeddings.weight", info.name());
            assertEquals(2, info.rank());
            assertArrayEquals(new long[] {2L, 3L}, info.dims());
            assertEquals(ggml.f32(), info.ggmlType());
            assertEquals(24L, info.byteLen());
            assertTrue(info.hasStorageFormat());

            byte[] payload = parsed.tensorBytes("tok_embeddings.weight").unwrap();
            assertEquals(24, payload.length);
            ByteBuffer bb = ByteBuffer.wrap(payload).order(ByteOrder.LITTLE_ENDIAN);
            float[] decoded = new float[6];
            bb.asFloatBuffer().get(decoded);
            assertArrayEquals(embedVals, decoded, 1e-6f);
        }

        // Load from disk
        try (GgufFile loaded = SynopIo.loadGguf(ggufPath).unwrap()) {
            assertEquals(3, loaded.version().unwrap());
            assertEquals(1L, loaded.tensorCount().unwrap());
            assertEquals("tok_embeddings.weight", loaded.tensorInfoAt(0L).unwrap().name());
        }
    }

    @Test
    void parallelDataLoaderSamplersAndIoFormatCatalog() {
        // Sequential sampler
        int[] seq = SynopIo.buildSampleIndices(6, "sequential", 0L, 0L, 1, 0, false, false).unwrap();
        assertArrayEquals(new int[] {0, 1, 2, 3, 4, 5}, seq);

        // Deterministic Philox shuffle
        int[] shuf1 = SynopIo.buildSampleIndices(8, "philox_shuffle", 123L, 0L, 1, 0, true, false).unwrap();
        int[] shuf2 = SynopIo.buildSampleIndices(8, "philox_shuffle", 123L, 0L, 1, 0, true, false).unwrap();
        assertEquals(8, shuf1.length);
        assertArrayEquals(shuf1, shuf2);

        // Distributed shard
        int[] shard0 = SynopIo.buildSampleIndices(8, "distributed_shard", 42L, 0L, 2, 0, false, false).unwrap();
        int[] shard1 = SynopIo.buildSampleIndices(8, "distributed_shard", 42L, 0L, 2, 1, false, false).unwrap();
        assertEquals(4, shard0.length);
        assertEquals(4, shard1.length);

        // Invalid sampler rejected cleanly
        SynopResult<int[]> badSampler = SynopIo.buildSampleIndices(8, "invalid_kind", 0L, 0L, 1, 0, false, false);
        assertTrue(badSampler.isErr());
        assertEquals(SynopStatus.ERR_INVALID_ARG, badSampler.error().status());

        // ParallelDataLoader batch indices
        ParallelBatchIndices batches = SynopIo.parallelBatchIndices(10, 3, 2, false, "sequential", 0L, 0L).unwrap();
        assertEquals(4, batches.numBatches());
        assertEquals(10, batches.flatIndices().length);
        assertEquals(5, batches.batchOffsets().length);
        assertArrayEquals(new int[] {0, 1, 2}, batches.batchAt(0));
        assertArrayEquals(new int[] {9}, batches.batchAt(3));

        // Format catalog
        IoFormatCatalog cat = SynopIo.formatCatalog().unwrap();
        GgmlConstants ggml = SynopIo.ggmlConstants().unwrap();
        assertEquals(29, cat.pubUseSymbolCount());
        assertEquals(ggml.f32(), cat.ggmlTypeF32());
        assertEquals(ggml.q4_0(), cat.ggmlTypeQ4_0());
        assertEquals(ggml.iq2Xxs(), cat.ggmlTypeIq2Xxs());
        assertTrue(cat.ggufTensorInfoBytes() > 0);
        assertTrue(cat.mmapFileBytes() > 0);
    }
}
